"""Light sampling on emitting sky surrounding a fixed detector footprint."""

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Integral
from typing import Any

import numpy as np

from ..config.checks import Integer, Pair, Real
from .spec import GridSpec

__all__ = ["NATIVE_RENDER_VERSION", "FINE_RENDER_VERSION", "RenderingSpec", "RenderGeometry", "render_scene_light",
           "rendering_geometry", "response_identity"]

NATIVE_RENDER_VERSION = "native_binned_psf_padded_v1"
FINE_RENDER_VERSION = "fine_psf_then_detector_v1"


@dataclass(frozen=True)
class RenderingSpec:
    """Convolution cells per detector pixel side and pointing in detector pixels."""

    factor: int = 1
    phase_yx: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self):
        object.__setattr__(self, "factor", Integer(min=1)(self.factor, "rendering.factor"))
        phase = tuple(Pair(Real())(self.phase_yx, "rendering.phase_yx"))
        if self.factor == 1 and any(phase):
            raise ValueError("native rendering requires a centred detector")
        object.__setattr__(self, "phase_yx", phase)

    def origin(self, detector: GridSpec) -> tuple[float, float]:
        return tuple(value * detector.pixel_scale_arcsec for value in self.phase_yx)

    def to_mapping(self):
        if self.factor == 1:
            return {"operator": NATIVE_RENDER_VERSION}
        return {"operator": FINE_RENDER_VERSION, "factor": self.factor, "phase_yx": list(self.phase_yx)}


def _singular(scene):
    halos = tuple(getattr(scene, "perturbers", ()))
    if getattr(scene, "subhalo", None) is not None:
        halos += (scene.subhalo,)
    declared = getattr(getattr(scene.spec, "subhalo", None), "type", None) in {"PointMass", "SIS"}
    return declared or any(halo.model.type in {"PointMass", "SIS"} for halo in halos)


def response_identity(scene, rendering):
    """Describe the physical light response independently of execution backend."""
    singular = _singular(scene)
    source = {"policy": "uniform_subpixel_mean"}
    if rendering.get("operator") == FINE_RENDER_VERSION:
        if singular:
            raise ValueError("fine rendering does not support PointMass or SIS perturbations")
        fine = {"policy": "uniform_fine_cell_mean"}
        return dict(rendering) | {"over_sample_size": scene.spec.grid.over_sample_size,
                                  "light_integration": {"lens": fine, "source": fine}}
    if singular:
        from .singular_integration import ATOL, MAX_CELLS, MAX_DEPTH, ORDERS, POLICY, RTOL
        source = {"policy": POLICY, "rtol": RTOL, "atol": ATOL, "orders": list(ORDERS),
                  "max_cells": MAX_CELLS, "max_depth": MAX_DEPTH}
    return dict(rendering) | {"over_sample_size": scene.spec.grid.over_sample_size,
                              "light_integration": {"lens": {"policy": "uniform_subpixel_mean"},
                                                    "source": source}}


@dataclass(frozen=True)
class RenderGeometry:
    """A detector at the requested pointing with symmetric margins in native pixels.

    Adding twice each margin preserves the detector's original pixel centres and
    subpixel phases, including for even or rectangular detector shapes.
    """

    detector: GridSpec
    padding: tuple[int, int]
    rendering: RenderingSpec = RenderingSpec()

    def __post_init__(self):
        if len(self.padding) != 2 or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 0
                                         for n in self.padding):
            raise ValueError("render padding must contain two non-negative integers")
        object.__setattr__(self, "padding", tuple(int(n) for n in self.padding))
        if self.detector.over_sample_size % self.rendering.factor:
            raise ValueError("over_sample_size must be a multiple of the rendering factor")

    @classmethod
    def from_bindings(cls, detector: GridSpec, *bindings, rendering=None) -> RenderGeometry:
        return cls.from_kernels(detector, *(kernel for binding in bindings if binding is not None
                                           for kernel in binding.kernels), rendering=rendering)

    @classmethod
    def from_kernels(cls, detector: GridSpec, *kernels, rendering=None) -> RenderGeometry:
        if rendering is None:
            rendering = RenderingSpec(kernels[0].factor if kernels else 1)
        if any(kernel.factor != rendering.factor for kernel in kernels):
            raise ValueError("PSF sampling and the rendering factor differ")
        padding = tuple(max((kernel.padding[axis] for kernel in kernels), default=0) for axis in (0, 1))
        return cls(detector, padding, rendering)

    @property
    def shape(self):
        return tuple(n + 2 * pad for n, pad in zip(self.detector.shape, self.padding, strict=True))

    @property
    def slices(self):
        return tuple(slice(pad, pad + n) for n, pad in zip(self.detector.shape, self.padding, strict=True))

    def grid(self):
        from .builder import over_sampled_grid
        return over_sampled_grid(replace(self.detector, shape=self.shape), origin=self.rendering.origin(self.detector))

    @property
    def light_shape(self):
        return tuple(n * self.rendering.factor for n in self.shape)

    def cell_means(self, brightness):
        """Reorder AutoArray's per-pixel row-major rays to a physical fine image (NumPy or JAX)."""
        ny, nx = self.shape
        f = self.rendering.factor
        rays = self.detector.over_sample_size // f
        blocks = brightness.reshape(ny, nx, f, rays, f, rays)
        return blocks.mean(axis=(3, 5)).transpose(0, 2, 1, 3).reshape(self.light_shape)

    def crop(self, values):
        if tuple(values.shape[:2]) != self.shape:
            raise ValueError(f"rendered array has shape {values.shape}; expected {self.shape}")
        return values[self.slices]

    def pad(self, values, *, fill=0.0):
        if tuple(values.shape) != tuple(self.detector.shape):
            raise ValueError("array shape differs from the detector footprint")
        return np.pad(values, tuple((n, n) for n in self.padding), constant_values=fill)

    def to_mapping(self):
        record = {**self.rendering.to_mapping(), "detector_shape": list(self.detector.shape),
                  "render_shape": list(self.shape), "padding_yx": list(self.padding),
                  "boundary": "render_exterior_light_then_crop"}
        if self.rendering.factor > 1:
            record.update(light_shape=list(self.light_shape),
                          cell_scale_arcsec=self.detector.pixel_scale_arcsec / self.rendering.factor,
                          rays_per_cell_side=self.detector.over_sample_size // self.rendering.factor,
                          axes="row_minus_y_col_plus_x", detector_response="sum_optical_cells_or_sample_effective")
        return record


def rendering_geometry(scene, binding, geometry=None):
    if geometry is None:
        geometry = getattr(scene, "geometry", None)
    required = RenderGeometry.from_bindings(scene.spec.grid, binding,
                                            rendering=None if geometry is None else geometry.rendering)
    if geometry is None:
        return required
    if geometry.detector != scene.spec.grid or any(a < b for a, b in zip(geometry.padding, required.padding)):
        raise ValueError("render geometry does not cover the detector and bound kernel support")
    return geometry


def render_scene_light(scene, geometry: RenderGeometry) -> tuple[Any, dict[str, np.ndarray]]:
    """Evaluate real sky light on the render grid, before any PSF convolution."""
    if geometry.detector != scene.spec.grid:
        raise ValueError("render geometry and scene detector differ")
    original = getattr(scene, "geometry", None)
    if original is not None and geometry.rendering != original.rendering:
        raise ValueError("rendering factor or pointing differs from the scene")
    if geometry.rendering.factor > 1:
        from .builder import group_samples

        if _singular(scene):
            raise ValueError("fine rendering does not support PointMass or SIS perturbations")
        grid = geometry.grid()
        traced = scene.tracer.traced_grid_2d_list_from(grid=grid)
        images = {key: geometry.cell_means(group_samples(scene, traced, key)) for key in scene.light_groups}
        for image in images.values():
            image.setflags(write=False)
        return grid, images
    if geometry.padding == (0, 0):
        return scene.grid, dict(scene.light_images)
    from .builder import native_light_array

    grid = geometry.grid()
    if list(scene.light_groups) == ["source"]:
        images = {"source": native_light_array(scene.tracer.image_2d_from(grid=grid))}
    else:
        traced = scene.tracer.traced_grid_2d_list_from(grid=grid)
        redshifts = {"lens": scene.spec.lens.redshift, "source": scene.spec.source.redshift}
        images = {}
        for key, group in scene.light_groups.items():
            plane_grid = traced[scene.tracer.plane_redshifts.index(redshifts[group.plane])]
            profiles = scene.light_profiles[key]
            image = native_light_array(profiles[0].image_2d_from(grid=plane_grid))
            for profile in profiles[1:]:
                image = image + native_light_array(profile.image_2d_from(grid=plane_grid))
            images[key] = image
    # Scientific dependency on Batch A: a singular-hypothesis cohort uses the
    # same native brightness integral for its smooth and injected emitting sky.
    # There is deliberately no fallback to point samples if that operator fails.
    declared_singular = getattr(getattr(scene.spec, "subhalo", None), "type", None) in {"PointMass", "SIS"}
    if _singular(scene):
        from .singular_integration import correct_group_images
        redshifts = {"lens": scene.spec.lens.redshift, "source": scene.spec.source.redshift}
        images = correct_group_images(scene.tracer, grid, images, scene.light_profiles, scene.light_groups,
                                      redshifts, force=declared_singular)
    for key, image in images.items():
        if not np.all(np.isfinite(image)):
            raise ValueError(f"the {key} padded light image has non-finite values")
        image.setflags(write=False)
    return grid, images
