"""Analytic JAX halo templates and an explicit shared singular-integration route."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ..statistics import BankReductions, SignalBankResult, residual_blocks
from .base import BankAccumulator, EngineContext, checked_positions
from .fft import convolution_fft_shape
from .jax_profiles import build_light_evaluator, verification_points
from ...optics.fine import FinePSF
from ...scene.halo_numerics import spherical_deflections


class JaxTemplateEngine:
    kind = "jax"

    def __init__(self, context: EngineContext, *, batch_size: int, progress: bool) -> None:
        jax.config.update("jax_enable_x64", True)
        if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.context, self.batch_size, self.progress = context, int(batch_size), progress
        self._closed = False
        scene = context.smooth_scene
        if scene.plane_count > 2 or context.hypothesis_redshift != scene.spec.lens.redshift:
            raise ValueError("JAX templates require a two-plane scene and a lens-plane subhalo")
        singular_halos = context.smooth_scene.perturbers
        if (context.hypothesis_model.type in ("PointMass", "SIS")
                or any(halo.model.type in ("PointMass", "SIS") for halo in singular_halos)):
            from .reference import ReferenceEngine
            self._integrated_reference = ReferenceEngine(context, workers=1, progress=progress)
            return
        self._integrated_reference = None
        self._shape_native = scene.spec.grid.shape
        from ...scene.rendering import RenderGeometry
        self._geometry = context.renderer.geometry or RenderGeometry.from_bindings(
            scene.spec.grid, context.model_kernels, context.truth_kernels)
        self._shape_render = self._geometry.shape
        render_grid = self._geometry.grid()
        n_pix = self._shape_render[0] * self._shape_render[1]
        coordinates = np.asarray(render_grid.over_sampled, dtype=float)
        self._sub_per_pix = coordinates.shape[0] // n_pix
        if (coordinates.shape[0] != n_pix * self._sub_per_pix or
                not bool(np.all(np.asarray(render_grid.over_sampler.sub_is_uniform)))):
            raise ValueError("JAX templates require uniform over-sampling with consecutive-block binning")
        macro = np.asarray(scene.tracer.deflections_yx_2d_from(grid=render_grid.over_sampled), dtype=float)
        traced = coordinates - macro
        from ...scene.image_profile import ImageLightProfile
        source_profiles = [profile for key, group in scene.light_groups.items() if group.plane == "source"
                           for profile in scene.light_profiles[key]]
        points = verification_points(traced, [profile for profile in source_profiles
                                             if isinstance(profile, ImageLightProfile)])
        self._light_evaluators = {
            key: tuple(build_light_evaluator(profile, points) for profile in scene.light_profiles[key])
            for key, group in scene.light_groups.items() if group.plane == "source"}
        self._model_slots = self._kernel_slots(context.model_kernels)
        self._truth_slots = None if context.truth_kernels is None else self._kernel_slots(context.truth_kernels)
        self._radial_tables: OrderedDict[float, Any] = OrderedDict()
        self._coords, self._alpha_macro_fit = jnp.asarray(coordinates), jnp.asarray(macro)
        self._device = self._coords.device
        self._smooth_cells = None
        self._bias_adu = None
        if self._geometry.rendering.factor > 1:
            # The lens-plane halo changes only source light. Subtract on the same
            # lattice before the linear response, so a vanishing source gives
            # exactly zero even in front of bright, mismatched lens light.
            self._smooth_cells = jax.jit(self._images)(jnp.zeros_like(self._coords))
            if context.mismatched:
                self._bias_adu = jnp.asarray(context.bias_adu)
        self._mu0_flat = None if self._smooth_cells is not None else jnp.asarray(
            np.asarray(context.mean_model_adu, dtype=float).reshape(-1))
        self._mask_flat_idx = jnp.asarray(np.flatnonzero(context.data_space.mask.reshape(-1)))
        self._scale_source = float(context.exposure.exposure_time_s)
        self._gain = float(context.exposure.detector.gain_e_per_adu)
        self._model_constant = self._constant(context.model_constant_adu)
        self._truth_constant = self._constant(context.truth_constant_adu) if context.mismatched else None
        self._signals = jax.jit(jax.vmap(self._signal_for_position, in_axes=(0, None)))
        self._reductions = None
        self._bias_whitened = None
        if context.data_space.whitener.mode == "diagonal":
            self._sigma_masked = jnp.asarray(context.data_space.whitener.sigma)
            self._basis_data = jnp.asarray(context.workspace.basis_data)
            self._basis_prior = jnp.asarray(context.workspace.basis_prior)
            self._bias_whitened = None if context.bias_whitened is None else jnp.asarray(context.bias_whitened)
            self._reductions = jax.jit(jax.vmap(self._reduction_for_position, in_axes=(0, None)))

    @staticmethod
    def _constant(value):
        return float(value) if np.ndim(value) == 0 else jnp.asarray(np.asarray(value, dtype=float).reshape(-1))

    def _kernel_slots(self, binding):
        slots = []
        for index, kernel in enumerate(binding.kernels):
            groups = tuple(key for key in self._light_evaluators if binding.group_index[key] == index)
            if not groups:
                continue
            shape = convolution_fft_shape(self._geometry.light_shape, kernel.shape)
            slots.append((jnp.asarray(np.fft.rfft2(kernel.kernel, s=shape)), kernel, shape, groups))
        return tuple(slots)

    def _images(self, alpha_sub):
        traced = self._coords - self._alpha_macro_fit - alpha_sub
        images = {}
        n_pix = self._shape_render[0] * self._shape_render[1]
        for group, evaluators in self._light_evaluators.items():
            brightness = jnp.zeros(traced.shape[0])
            for evaluator in evaluators:
                brightness = brightness + evaluator(traced)
            if self._geometry.rendering.factor > 1:
                images[group] = self._geometry.cell_means(brightness)
            else:
                image = brightness.reshape(n_pix, self._sub_per_pix).mean(axis=1)
                images[group] = image.reshape(self._shape_render)
        return images

    def _convolution(self, images, slots):
        terms = []
        for kernel_fft, kernel, shape, groups in slots:
            image = images[groups[0]]
            for group in groups[1:]:
                image = image + images[group]
            image_fft = jnp.fft.rfft2(image, s=shape)
            convolved = jnp.fft.irfft2(image_fft * kernel_fft, s=shape)
            if isinstance(kernel, FinePSF):
                terms.append(kernel.readout(convolved, self._shape_native, self._geometry.padding))
            else:
                crop_y = kernel.shape[0] // 2 + self._geometry.padding[0]
                crop_x = kernel.shape[1] // 2 + self._geometry.padding[1]
                terms.append(convolved[crop_y:crop_y + self._shape_native[0], crop_x:crop_x + self._shape_native[1]])
        total = terms[0]
        for term in terms[1:]:
            total = total + term
        return total

    def _signal_for_position(self, position_yx, alpha_radial):
        delta = self._coords - position_yx[None, :]
        alpha_sub = spherical_deflections(self.context.hypothesis_model.type, delta, alpha_radial, jnp)
        images = self._images(alpha_sub)
        if self._smooth_cells is not None:
            changes = {key: image - self._smooth_cells[key] for key, image in images.items()}

            def template(slots):
                rate = self._convolution(changes, slots)
                return rate.reshape(-1)[self._mask_flat_idx] * self._scale_source / self._gain

            signal = template(self._model_slots)
            if self._truth_slots is None:
                return signal
            return jnp.stack((signal, template(self._truth_slots) + self._bias_adu), axis=0)
        model = self._convolution(images, self._model_slots)
        mu_model = model.reshape(-1) * self._scale_source / self._gain + self._model_constant
        signal = (mu_model - self._mu0_flat)[self._mask_flat_idx]
        if self._truth_slots is None:
            return signal
        truth = self._convolution(images, self._truth_slots)
        mu_truth = truth.reshape(-1) * self._scale_source / self._gain + self._truth_constant
        residual = (mu_truth - self._mu0_flat)[self._mask_flat_idx]
        return jnp.stack((signal, residual), axis=0)

    def _reduction_for_position(self, position_yx, alpha_radial):
        signal = self._signal_for_position(position_yx, alpha_radial)
        if self._truth_slots is None:
            model_whitened = signal / self._sigma_masked
            data_whitened = None
        else:
            model_whitened = signal[0] / self._sigma_masked
            data_whitened = signal[1] / self._sigma_masked
        sr, sp = residual_blocks(model_whitened, self._basis_data, self._basis_prior)
        raw = jnp.sum(model_whitened * model_whitened)
        raw = jnp.where((raw == 0.0) & jnp.any(model_whitened != 0.0), jnp.nan, raw)
        reductions = {"raw": raw,
                      "profiled": jnp.sum(sr * sr) + jnp.sum(sp * sp),
                      "finite": jnp.all(jnp.isfinite(model_whitened))}
        if data_whitened is not None:
            dr, dp = residual_blocks(data_whitened, self._basis_data, self._basis_prior)
            reductions["signal_data_residual_inner"] = jnp.sum(sr * dr) + jnp.sum(sp * dp)
            reductions["data_raw"] = jnp.sum(data_whitened * data_whitened)
            reductions["data_profiled"] = jnp.sum(dr * dr) + jnp.sum(dp * dp)
            reductions["data_finite"] = jnp.all(jnp.isfinite(data_whitened))
        if self._bias_whitened is not None:
            br, bp = residual_blocks(self._bias_whitened, self._basis_data, self._basis_prior)
            reductions["signal_bias_residual_inner"] = sr @ br + sp @ bp
        return reductions

    def _table(self, mass):
        table = self._radial_tables.pop(float(mass), None)
        if table is None:
            halo = self.context.hypothesis(mass, (0.0, 0.0))
            table = {key: jnp.asarray(value) for key, value in halo.lensing().parameters.items()}
        self._radial_tables[float(mass)] = table
        while len(self._radial_tables) > 8:
            self._radial_tables.popitem(last=False)
        return table

    def evaluate(self, positions_yx: np.ndarray, masses_msun: Sequence[float]) -> list[SignalBankResult]:
        if self._closed:
            raise RuntimeError("JAX engine is closed")
        if self._integrated_reference is not None:
            return self._integrated_reference.evaluate(positions_yx, masses_msun)
        positions = checked_positions(positions_yx)
        masses = tuple(masses_msun)
        if not masses:
            raise ValueError("masses_msun must be non-empty")
        for mass in masses:
            self.context.hypothesis(mass, tuple(positions[0]))
        batches = tuple(jnp.asarray(positions[start:start + self.batch_size])
                        for start in range(0, len(positions), self.batch_size))
        progress = None
        if self.progress:
            from tqdm.auto import tqdm
            progress = tqdm(total=len(masses) * len(positions), desc="Fisher templates")
        results = []
        try:
            for mass in masses:
                table, bank = self._table(mass), BankAccumulator(self.context)
                if self._reductions is not None:
                    pending = None
                    for batch in batches:
                        current = self._reductions(batch, table)
                        if pending is not None:
                            self._consume_reductions(bank, pending[0], pending[1], table)
                            if progress is not None:
                                progress.update(pending[0]["raw"].shape[0])
                        pending = (current, batch)
                    if pending is not None:
                        self._consume_reductions(bank, pending[0], pending[1], table)
                        if progress is not None:
                            progress.update(pending[0]["raw"].shape[0])
                else:
                    for batch in batches:
                        for signal in np.asarray(self._signals(batch, table)):
                            bank.add_signal(signal)
                        if progress is not None:
                            progress.update(len(batch))
                results.append(bank.finish())
        finally:
            if progress is not None:
                progress.close()
        return results

    def _consume_reductions(self, bank, reductions, batch, table):
        materialized = self._materialize(reductions)
        workspace = self.context.workspace
        uncertain, _ = workspace.refinement_mask(materialized, bias_whitened=self.context.bias_whitened)
        if workspace.exact_refinement_available and np.any(uncertain):
            # Only numerically difficult batches cross the device/host image
            # boundary. Batch size remains bounded; ordinary banks stream scalars.
            vectors = np.asarray(self._signals(batch, table))
            sigma = self.context.data_space.whitener.sigma
            signal = vectors[:, 0, :] / sigma if self.context.mismatched else vectors / sigma
            data = vectors[:, 1, :] / sigma if self.context.mismatched else None
            bank.add_result(workspace.evaluate_bank(signal, data_whitened=data,
                                                    bias_whitened=self.context.bias_whitened))
        else:
            bank.add_reductions(materialized)

    @staticmethod
    def _materialize(reductions):
        return BankReductions(**{name: np.asarray(values, dtype=bool if name in ("finite", "data_finite") else float)
                                 for name, values in reductions.items()})

    def describe(self) -> Mapping[str, Any]:
        if self._integrated_reference is not None:
            return dict(self._integrated_reference.describe()) | {
                "requested_kind": self.kind, "execution_route": "shared-adaptive-singular-brightness",
                "device": "cpu", "jax_accelerated": False}
        record = {"kind": self.kind, "batch_size": self.batch_size, "radial_samples": 0,
                "halo_evaluation": "analytic-profile-specific", "native_binning": "uniform-block-mean",
                "device": str(jax.devices()[0]), "projection": self.context.data_space.whitener.mode}
        if self._geometry.rendering.factor > 1:
            record.update(native_binning="after-psf", jax_accelerated=True, execution_route="fine-linear-fft",
                          device=str(self._device), platform=self._device.platform)
        return record

    def close(self) -> None:
        if self._closed:
            return
        if self._integrated_reference is not None:
            self._integrated_reference.close()
            self._closed = True
            return
        for function in (self._signals, self._reductions):
            if function is not None:
                function.clear_cache()
        self._signals = self._reductions = None
        self._radial_tables.clear()
        self._light_evaluators.clear()
        self._model_slots = self._truth_slots = ()
        for name in ("_coords", "_alpha_macro_fit", "_log_radii", "_mu0_flat", "_mask_flat_idx",
                     "_model_constant", "_truth_constant", "_sigma_masked", "_basis_data", "_basis_prior",
                     "_bias_whitened", "_smooth_cells", "_bias_adu"):
            setattr(self, name, None)
        self._closed = True
