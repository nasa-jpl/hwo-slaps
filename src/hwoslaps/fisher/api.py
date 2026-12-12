"""Prepare reusable smooth-scene forecasts and evaluate supplied halo masses."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
from os import PathLike
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from .._version import __version__
from ..config.checks import ConfigError
from ..config.schema import ConfigSource, EngineConfig, resolve_config
from ..identity import array_digest, json_ready, validate_file_manifest, validate_loaded_file
from ..observation.normalization import resolve_observing
from ..observation.observation import Observation, observe
from ..optics.fine import FinePSF
from ..scene.builder import Scene, build_scene, native_sampling_variation
from ..scene.cosmology import Cosmology
from ..scene.critical_curve import effective_einstein_radius
from ..scene.halos import Halo, make_halo
from ..scene.image_source import frozen_value, load_scene_image_assets
from ..scene.perturbers import realize_perturbers
from ..scene.rendering import RenderGeometry, response_identity
from ..scene.spec import SceneSpec
from ..scene.subhalo import validate_named_radius
from ..spectra.bandpass import build_bandpass
from .data_space import (DataSpace, all_pixels_mask, annulus_mask, build_data_space,
                         grid_centre_yx, load_noise_covariance, psf_border_mask, source_snr_mask)
from .engines.base import EngineContext, TemplateEngine, make_engine
from .nuisances import NuisanceDesign, build_nuisance_design, resolve_nuisances
from .positions import PositionSet, explicit_positions, grid_positions, ring_positions
from .psf_pair import PsfPair, bind_psfs, truth_provider, validate_psf_pair_files
from .renderer import SceneRenderer
from .result import ForecastResult
from .statistics import ProfileLikelihoodWorkspace

__all__ = ["Execution", "PreparedForecast", "forecast", "prepare_forecast"]


@dataclass(frozen=True)
class Execution:
    """Choose the forecast engine and its execution controls.

    Parameters
    ----------
    engine : {'reference', 'jax'}
        Template evaluation backend. JAX execution requires its supported runtime.
    reference_workers : int
        Positive number of reference workers; one evaluates in the calling process.
    batch_size : int
        Positive number of positions in a JAX evaluation batch.
    progress : bool
        Whether the engine reports progress.

    Notes
    -----
    Execution controls do not change the scientific configuration identity.
    """
    engine: Literal["reference", "jax"] = "reference"
    reference_workers: int = 1
    batch_size: int = 16
    progress: bool = False

    def __post_init__(self) -> None:
        if self.engine not in ("reference", "jax"):
            raise ValueError(f"engine must be reference or jax, got {self.engine!r}")
        for name in ("reference_workers", "batch_size"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
        if not isinstance(self.progress, bool):
            raise ValueError("progress must be a bool")


@dataclass(frozen=True, eq=False)
class PreparedForecast:
    """Reuse a prepared scene, detector response and nuisance projection.

    Created by ``prepare_forecast``. The smooth observation, model mean and
    noise map are in ADU; positions use ``(y, x)`` arcsec in the hypothesis's own plane.
    The record captures the configuration, input-file and kernel identities.
    Forecast and simulation entry points revalidate these captured inputs.

    Notes
    -----
    Use this value as a context manager, or call ``close()`` to release its
    engine resources. ``config`` returns a copy of the effective configuration.
    """
    _config: EngineConfig
    scene: Scene
    psfs: PsfPair
    observation: Observation
    positions: PositionSet
    renderer: SceneRenderer
    data_space: DataSpace
    nuisances: NuisanceDesign
    workspace: ProfileLikelihoodWorkspace
    mean_model_adu: np.ndarray
    engine: TemplateEngine
    execution: Execution
    record: Mapping[str, Any]

    @property
    def config(self) -> EngineConfig:
        return deepcopy(self._config)

    @property
    def mean_truth_adu(self) -> np.ndarray:
        return self.observation.expected_adu

    @property
    def sigma_adu(self) -> np.ndarray:
        return self.observation.noise_map_adu

    @property
    def mask(self) -> np.ndarray:
        return self.data_space.mask

    def hypothesis(self, mass_msun: float, position_yx: tuple[float, float]) -> Halo:
        spec = self.scene.spec
        redshift = spec.lens.redshift if spec.subhalo_redshift is None else spec.subhalo_redshift
        return make_halo(spec.subhalo, mass_msun, position_yx, redshift=redshift,
                         source_redshift=spec.source.redshift, cosmology=self.scene.cosmology)

    def validate_identity(self) -> None:
        obs = self.observation
        if (obs.kind != "expected" or obs.subhalo is not None or obs.exposure != self.renderer.exposure
                or obs.config_digest != self.record["config_digest"]):
            raise ValueError("the observation is not the smooth baseline of this preparation")
        if self.renderer.geometry.to_mapping() != json_ready(self.record["rendering"]):
            raise ValueError("the render geometry changed; prepare the forecast again")
        if self._config.observation.rendering.factor > 1:
            if obs.geometry != self.renderer.geometry or obs.response_digest() != self.record["baseline_digest"]:
                raise ValueError("the fine observation differs from the prepared baseline")
        for side, binding in (("truth", self.psfs.truth_kernels), ("model", self.psfs.model_kernels)):
            recorded = self.record[side + "_kernels"]
            if binding.to_mapping() != json_ready(recorded):
                raise ValueError(f"the {side} kernel changed; prepare the forecast again")
            for index, kernel in enumerate(binding.kernels):
                recorded_digest = self.record[side + "_convolver_digests"][index]
                if isinstance(kernel, FinePSF):
                    changed = array_digest(kernel.kernel) != recorded_digest
                else:
                    changed = any(array_digest(np.asarray(convolver.kernel.native)) != recorded_digest
                                  for convolver in kernel.convolvers())
                if changed:
                    raise ValueError(f"the {side} convolver kernel {index} changed; prepare the forecast again")
        validate_file_manifest(self.record["file_digests"])

    def close(self) -> None:
        self.engine.close()

    def __enter__(self) -> PreparedForecast:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _positions(spec: Any, scene: Scene) -> PositionSet:
    centre = scene.spec.lens_centre
    if spec.kind == "grid":
        return grid_positions(centre, spacing_arcsec=spec.spacing_arcsec, half_width_arcsec=spec.half_width_arcsec,
                              annulus=spec.annulus)
    if spec.kind == "ring":
        if spec.radius == "einstein_radius":
            radius = scene.einstein_radius()
        elif spec.radius == "critical_curve":
            radius = effective_einstein_radius(scene.spec, scene.cosmology)
        else:
            radius = spec.radius
        return ring_positions(centre, count=spec.count, radius_arcsec=radius, offset_arcsec=spec.offset_arcsec)
    return explicit_positions(spec.positions_yx, centre)


def _mask(spec: Any, scene: Scene, observation: Observation, psfs: PsfPair) -> np.ndarray:
    shape = scene.spec.grid.shape
    if spec.kind == "all_pixels":
        return all_pixels_mask(shape)
    if spec.kind == "source_snr":
        source_adu = observation.exposure.signal_adu(observation.light_rate_by_plane_e_per_s["source"])
        return source_snr_mask(source_adu, observation.noise_map_adu, spec.snr_min)
    if spec.kind == "annulus":
        y, x = observation.pixel_centres_yx()
        centre = scene.spec.lens_centre if spec.about == "lens" else grid_centre_yx(y, x)
        return annulus_mask(y, x, centre_yx=centre, inner_arcsec=spec.inner_arcsec, outer_arcsec=spec.outer_arcsec)
    kernel_shape = tuple(2 * max(kernel.padding[axis] for kernel in psfs.model_kernels.kernels) + 1
                         for axis in (0, 1))
    return psf_border_mask(shape, kernel_shape)


def _convolver_digest(kernel):
    if isinstance(kernel, FinePSF):
        return array_digest(kernel.kernel)
    return array_digest(np.asarray(kernel.convolver().kernel.native))


def _constant(renderer: SceneRenderer, scene: Scene, binding: Any) -> float | np.ndarray:
    offset = renderer.exposure.background_adu
    if not scene.spec.lens.light or renderer.geometry.rendering.factor > 1:
        # On the fine path the JAX templates use source differences and the
        # prepared smooth bias. Invariant lens light cancels before convolution.
        return offset
    return offset + renderer.exposure.signal_adu(renderer.light_rate(scene, binding, planes=("lens",)))


def prepare_forecast(config: ConfigSource, *, execution: Execution = Execution(),
                     base_dir: PathLike[str] | None = None) -> PreparedForecast:
    """Prepare the smooth scene and linear-Gaussian forecast workspace.

    Parameters
    ----------
    config : EngineConfig, mapping, path or sequence of paths
        Engine inputs with a forecast section. YAML files compose in order.
    execution : Execution
        Engine, worker and batch controls.
    base_dir : path-like or None
        Directory for relative paths in Python mappings. YAML paths belong
        to their declaring files; Python paths default to the current directory.

    Returns
    -------
    PreparedForecast
        Prepared scene, truth/model PSFs, smooth observation, data space,
        nuisance design and engine with captured input identities.

    Notes
    -----
    Close the returned value or use it in a ``with`` block. A changed referenced
    file or kernel requires a new preparation.
    """
    resolved = deepcopy(resolve_config(config, base_dir=base_dir))
    if resolved.forecast is None:
        raise ConfigError("forecast", "a forecast section is required to prepare a forecast")
    if not isinstance(execution, Execution):
        raise TypeError("execution must be an Execution")
    if resolved.forecast.positions.kind == "ring":
        validate_named_radius(resolved.forecast.positions.radius, lens_redshift=resolved.scene.lens.redshift,
                              subhalo_redshift=resolved.scene.subhalo_redshift, path="forecast.positions.radius")
    identity = resolved.capture_identity()
    config_digest = identity["config_digest"]
    comparison_digest = identity["comparison_digest"]
    file_digests = identity["file_digests"]
    bandpass = None if resolved.instrument.bandpass is None else build_bandpass(resolved.instrument.bandpass)
    if bandpass is not None:
        for path, digest in bandpass.file_digests.items():
            validate_loaded_file(path, digest, file_digests)
    assets = load_scene_image_assets(resolved.scene)
    for path, asset in assets.items():
        validate_loaded_file(path, asset.digest, file_digests)
    cosmology = Cosmology(resolved.cosmology)
    truth = truth_provider(resolved, bandpass=bandpass)
    setup = resolve_observing(resolved.scene, resolved.instrument, resolved.observation, truth=truth,
                              bandpass=bandpass, assets=assets, expected_file_digests=file_digests)
    for path, digest in setup.file_digests.items():
        validate_loaded_file(path, digest, file_digests)
    perturbers = realize_perturbers(setup.scene, cosmology, seed=resolved.seed)
    rendering = resolved.observation.rendering
    psfs = bind_psfs(resolved, setup.scene, setup.instrument, truth=truth, loaded_seds=setup.loaded_seds)
    geometry = RenderGeometry.from_bindings(setup.scene.grid, psfs.truth_kernels, psfs.model_kernels,
                                            rendering=rendering)
    smooth = build_scene(setup.scene, cosmology, subhalo=None, perturbers=perturbers, assets=assets,
                         loaded_seds=setup.loaded_seds, geometry=geometry)
    sampling = native_sampling_variation(smooth)
    observation = observe(smooth, psfs.truth_kernels, setup.exposure, config_digest=config_digest,
                          photometry=setup.photometry, sampling=sampling, geometry=geometry)
    renderer = SceneRenderer(setup.scene, cosmology, perturbers, setup.exposure, assets=assets,
                             loaded_seds=setup.loaded_seds, geometry=geometry)
    mean_model = renderer.mean_adu(smooth, psfs.model_kernels) if psfs.mismatched else observation.expected_adu
    mean_model.flags.writeable = False
    positions = _positions(resolved.forecast.positions, smooth)
    mask = _mask(resolved.forecast.mask, smooth, observation, psfs)
    covariance_path = resolved.forecast.noise_covariance
    covariance = None if covariance_path is None else load_noise_covariance(
        covariance_path, mask.size, file_sha256=file_digests[str(covariance_path)])
    data_space = build_data_space(mask, observation.noise_map_adu, covariance)
    parameters = resolve_nuisances(setup.scene, resolved.forecast.nuisances, psfs)
    design = build_nuisance_design(parameters, renderer=renderer, smooth_scene=smooth, psfs=psfs)
    workspace = ProfileLikelihoodWorkspace(data_space.whiten(data_space.design(design.images)),
                                           design.prior_precision, design.names)
    bias_adu = data_space.flatten(observation.expected_adu - mean_model) if psfs.mismatched else None
    bias = data_space.whiten(bias_adu) if psfs.mismatched else None
    hypothesis_redshift = setup.scene.lens.redshift if setup.scene.subhalo_redshift is None else setup.scene.subhalo_redshift
    model_constant = _constant(renderer, smooth, psfs.model_kernels)
    truth_constant = _constant(renderer, smooth, psfs.truth_kernels) if psfs.mismatched else model_constant
    context = EngineContext(renderer=renderer, smooth_scene=smooth, hypothesis_model=setup.scene.subhalo,
                            hypothesis_redshift=hypothesis_redshift, source_redshift=setup.scene.source.redshift,
                            cosmology=cosmology, model_kernels=psfs.model_kernels,
                            truth_kernels=psfs.truth_kernels if psfs.mismatched else None,
                            exposure=setup.exposure, mean_model_adu=mean_model, data_space=data_space,
                            workspace=workspace, bias_whitened=bias, lens_centre_yx=setup.scene.lens_centre,
                            domain_radius_arcsec=positions.domain_radius_arcsec, model_constant_adu=model_constant,
                            truth_constant_adu=truth_constant, bias_adu=bias_adu)
    record = {"config_digest": config_digest, "comparison_digest": comparison_digest, "rendering": geometry.to_mapping(),
              "file_digests": file_digests, "psf_relation": psfs.relation,
              "truth_kernels": psfs.truth_kernels.to_mapping(), "model_kernels": psfs.model_kernels.to_mapping(),
              "truth_convolver_digests": [_convolver_digest(kernel) for kernel in psfs.truth_kernels.kernels],
              "model_convolver_digests": [_convolver_digest(kernel) for kernel in psfs.model_kernels.kernels],
              "nuisance_names": list(design.names), "mask_digest": data_space.digest(),
              "pixel_count": data_space.pixel_count, "sampling": dict(observation.sampling)}
    if rendering.factor > 1:
        record["baseline_digest"] = observation.response_digest()
    validate_psf_pair_files(psfs, file_digests)
    engine = make_engine(execution.engine, context, execution)
    prepared = PreparedForecast(resolved, smooth, psfs, observation, positions, renderer, data_space,
                                design, workspace, mean_model, engine, execution, frozen_value(record))
    try:
        prepared.validate_identity()
    except BaseException:
        prepared.close()
        raise
    return prepared


def _provenance(prepared: PreparedForecast, positions: PositionSet) -> dict[str, Any]:
    spec = prepared.scene.spec
    covariance = prepared._config.forecast.noise_covariance
    draw = prepared.psfs.model.knowledge_error
    condition = prepared.workspace.condition_number
    exposure = prepared.observation.exposure
    comparison_inputs = {
        "trial_model": {"model": prepared._config.to_mapping()["scene"]["subhalo"],
                        "redshift": spec.lens.redshift if spec.subhalo_redshift is None else spec.subhalo_redshift,
                        "source_redshift": spec.source.redshift, "cosmology": prepared.scene.cosmology.to_mapping()},
        "truth_psf": prepared.psfs.truth_kernels.to_mapping(),
        "fitted_psf": prepared.psfs.model_kernels.single.kernel_identity().to_mapping() |
                      {"sha256": prepared.record["model_convolver_digests"][0]}
                      if len(prepared.psfs.model_kernels.kernels) == 1 else None,
        "detector_geometry": {"shape": list(spec.grid.shape), "pixel_scale_arcsec": spec.grid.pixel_scale_arcsec},
        "response": response_identity(prepared.scene, prepared.record["rendering"]),
        "noise": {"units": "e_per_s", "digest": array_digest(np.asarray(prepared.sigma_adu) *
                  float(exposure.detector.gain_e_per_adu) / float(exposure.exposure_time_s)),
                  "covariance": None if covariance is None else prepared.record["file_digests"][str(covariance)],
                  "fiducial": "smooth_scene"},
        "nuisance_constraints": {parameter.name: {"kind": "flat"} if parameter.prior_sigma is None else
                                 {"kind": "gaussian_penalty", "sigma": parameter.prior_sigma}
                                 for parameter in prepared.nuisances.parameters},
        "statistic": {"name": "profiled_linear_gaussian_q", "amplitude": "signed_profiled_linear",
                      "nuisances": "first_order", "q": "one_sided_positive_amplitude"},
    }
    if prepared.observation.geometry is not None:
        comparison_inputs["fitted_psf_binding"] = prepared.psfs.model_kernels.to_mapping()
        comparison_inputs["detector_geometry"]["phase_yx"] = list(prepared.observation.geometry.rendering.phase_yx)
    return {key: json_ready(prepared.record[key]) for key in ("config_digest", "comparison_digest", "file_digests", "sampling")} | {
        "truth_kernels": prepared.psfs.truth_kernels.to_mapping(), "model_kernels": prepared.psfs.model_kernels.to_mapping(),
        "psf_relation": prepared.psfs.relation, "knowledge_error": None if draw is None else draw.to_mapping(),
        "spectral": prepared.psfs.spectral, "photometry": None if prepared.observation.photometry is None else prepared.observation.photometry.to_mapping(),
        "rendering": json_ready(prepared.record["rendering"]),
        "statistic": "profiled_linear_gaussian_q", "halo_model": spec.subhalo.type,
        "subhalo_redshift": spec.lens.redshift if spec.subhalo_redshift is None else spec.subhalo_redshift,
        "mass_definition": spec.subhalo.mass_definition, "perturbers": [halo.to_mapping() for halo in prepared.scene.perturbers],
        "cosmology": prepared.scene.cosmology.to_mapping(),
        "source_model": {"components": [component.type for component in spec.source.light],
                         "profiled_parameters": sum(name.startswith("source.light.") for name in prepared.nuisances.names)},
        "coordinate_order": "y,x", "units": {"mass": "solar_mass", "position": "arcsec"},
        "engine": dict(prepared.engine.describe()) | {"reference_workers": prepared.execution.reference_workers,
                                                     "batch_size": prepared.execution.batch_size}, "nuisance_names": list(prepared.nuisances.names),
        "nuisance_rank": prepared.workspace.nuisance_rank,
        "normalized_design_condition_number": condition if np.isfinite(condition) else None,
        "nuisance_projection": {"method": "column_scaled_augmented_svd_residual",
                                "singular_values": prepared.workspace.normalized_singular_values.tolist(),
                                "relative_rank_tolerance": prepared.workspace.rank_relative_tolerance,
                                "rank_at_refined_tolerance": prepared.workspace.rank_at_refined_tolerance,
                                "rank_tolerance_sensitive": prepared.workspace.rank_tolerance_sensitive,
                                "residual_relative_error_bound": prepared.workspace.residual_relative_error_bound,
                                "relative_precision_target": prepared.workspace.relative_precision_target,
                                "exact_refinement_available": prepared.workspace.exact_refinement_available,
                                "exact_refinement_max_work": 32768,
                                "zero_information_policy": "exact_zero_augmented_residual"},
        "mask": {"kind": prepared._config.forecast.mask.kind, "pixel_count": prepared.record["pixel_count"],
                 "digest": prepared.record["mask_digest"]},
        "noise_covariance": None if covariance is None else prepared.record["file_digests"][str(covariance)],
        "positions": {"kind": positions.kind, "count": len(positions), "domain_radius_arcsec": positions.domain_radius_arcsec},
        "hwoslaps_version": __version__, "comparison_inputs": comparison_inputs,
    }


def forecast(prepared: PreparedForecast, *, masses_msun: ArrayLike,
             positions: PositionSet | ArrayLike | None = None) -> ForecastResult:
    """Evaluate profiled template statistics at the requested masses and positions.

    Parameters
    ----------
    prepared : PreparedForecast
        Open preparation whose captured input identities still match.
    masses_msun : array-like
        Nonempty one-dimensional vector of positive finite masses in solar
        masses, using the configured halo's mass convention.
    positions : PositionSet, array-like or None
        Positions in ``(y, x)`` arcsec order, within the prepared domain.
        An array has shape ``(n_positions, 2)``; None uses the prepared layout.

    Returns
    -------
    ForecastResult
        Read-only mass-by-position statistics and captured provenance. Mismatch
        amplitudes are present for declared PSF relations other than ``matched``.

    Notes
    -----
    The caller retains ownership of the preparation; evaluation does not close it.
    """
    if not isinstance(prepared, PreparedForecast):
        raise TypeError("prepare a forecast with prepare_forecast first")
    prepared.validate_identity()
    masses = np.asarray(masses_msun, dtype=float)
    if masses.ndim != 1 or masses.size == 0 or not np.all(np.isfinite(masses)) or np.any(masses <= 0.0):
        raise ValueError("masses_msun must be a non-empty vector of positive finite masses")
    selected = prepared.positions if positions is None else positions
    if not isinstance(selected, PositionSet):
        selected = explicit_positions(selected, prepared.scene.spec.lens_centre)
    radii = np.hypot(*(selected.positions_yx - prepared.scene.spec.lens_centre).T)
    if np.max(radii) > prepared.positions.domain_radius_arcsec + 1.0e-12:
        raise ValueError("positions lie outside the prepared domain")
    banks = prepared.engine.evaluate(selected.positions_yx, masses)
    def stack(name: str) -> np.ndarray | None:
        if getattr(banks[0], name) is None:
            return None
        return np.stack([getattr(bank, name) for bank in banks])
    return ForecastResult(masses, selected, stack("fisher_raw"), stack("fisher_profiled"),
                          stack("amplitude_hat"), stack("amplitude_spurious"), prepared.psfs.relation,
                          prepared._config.to_mapping(), _provenance(prepared, selected),
                          projection_error_bound=stack("projection_error_bound"))
