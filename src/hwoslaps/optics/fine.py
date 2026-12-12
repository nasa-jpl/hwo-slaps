"""Centred optical cell powers and pixel-integrated point responses on a fine lattice."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping

import numpy as np

from ..config.checks import Integer, Real
from ..identity import KernelIdentity, array_digest, json_ready
from ..scene.image_source import frozen_value

__all__ = ["FinePSF", "fine_cell_power"]


@dataclass(frozen=True)
class FineKernelIdentity(KernelIdentity):
    """The scale in the identity is the sample spacing, in arcsec."""

    factor: int
    stage: str

    def to_mapping(self):
        return super().to_mapping() | {"factor": self.factor, "stage": self.stage, "centre": "symmetric"}

    @classmethod
    def from_mapping(cls, mapping):
        if set(mapping) != {"sha256", "shape", "pixel_scale_arcsec", "factor", "stage", "centre"}:
            raise ValueError("invalid fine kernel identity keys")
        if mapping["centre"] != "symmetric" or mapping["stage"] not in ("optical", "effective"):
            raise ValueError("invalid fine kernel centre or stage")
        return cls(mapping["sha256"], tuple(mapping["shape"]), mapping["pixel_scale_arcsec"],
                   Integer(min=2)(mapping["factor"], "fine PSF factor"), mapping["stage"])


def _values(values, factor, stage):
    if np.asarray(values).dtype.kind not in "iuf":
        raise ValueError("fine PSF samples must be real numbers")
    array = np.array(values, dtype=np.float64, copy=True, order="C")
    if array.ndim != 2 or not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError("fine PSF must be a finite non-negative 2-D array")
    if stage == "optical":
        if any(n % 2 != 1 for n in array.shape):
            raise ValueError("an optical cell kernel needs odd sides centred on a sample")
    elif stage == "effective":
        if any(n < factor or (n - factor) % 2 for n in array.shape):
            raise ValueError("an effective PSF needs sides >= factor and of the same parity as factor")
    else:
        raise ValueError("fine PSF stage must be optical or effective")
    return array


def _phase_sums(array, factor, stage):
    # Strided subarrays contain all receiving pixels for one emitting phase.
    if stage == "optical":
        return array.sum()
    return np.asarray([[array[y::factor, x::factor].sum() for x in range(factor)]
                       for y in range(factor)])


@dataclass(frozen=True, eq=False)
class FinePSF:
    """An optical probability mass or a table of pixel fractions, never a native stamp.

    The provider's pixel scale is the *detector* scale. The array spacing is
    pixel_scale_arcsec / factor. The geometric centre of each axis is zero offset.
    For an even factor, the effective response is sampled at half-integer cell
    offsets because a receiving pixel centre lies between two fine-cell centres.
    """

    kernel: np.ndarray
    pixel_scale_arcsec: float
    source: Mapping[str, Any]
    factor: int
    stage: Literal["optical", "effective"]

    def __post_init__(self):
        factor = Integer(min=2)(self.factor, "fine PSF factor")
        scale = Real(min=0, min_open=True)(self.pixel_scale_arcsec, "detector pixel scale")
        array = _values(self.kernel, factor, self.stage)
        sums = _phase_sums(array, factor, self.stage)
        if not np.all(np.abs(sums - 1.0) <= 1e-10):
            raise ValueError("fine PSF must sum to one for every emitting phase")
        if not isinstance(self.source.get("kind"), str) or "captured_power_fraction" not in self.source:
            raise ValueError("fine PSF source must include kind and captured_power_fraction")
        fraction = self.source["captured_power_fraction"]
        if fraction is not None:
            Real(min=0, min_open=True, max=1)(fraction, "captured_power_fraction")
        array.flags.writeable = False
        object.__setattr__(self, "kernel", array)
        object.__setattr__(self, "source", frozen_value(json_ready(self.source)))
        object.__setattr__(self, "pixel_scale_arcsec", scale)
        object.__setattr__(self, "factor", factor)

    @classmethod
    def from_array(cls, values, pixel_scale_arcsec, *, factor, stage, normalize, source=None):
        """Convert optical intensity per arcsec², cell power or pixel fractions once."""
        factor = Integer(min=2)(factor, "fine PSF factor")
        scale = Real(min=0, min_open=True)(pixel_scale_arcsec, "detector pixel scale")
        if not isinstance(normalize, bool):
            raise ValueError("normalize must be true or false")
        if stage not in ("optical_intensity", "optical_power", "effective"):
            raise ValueError("declare optical_intensity, optical_power or effective samples")
        kind = "effective" if stage == "effective" else "optical"
        array = _values(values, factor, kind)
        if stage == "optical_intensity":
            array *= (scale / factor) ** 2
        if normalize:
            sums = _phase_sums(array, factor, kind)
            if not np.all(np.isfinite(sums) & (sums > 0)):
                raise ValueError("fine PSF needs positive finite flux for every emitting phase")
            if kind == "effective":
                for y, x in np.ndindex(sums.shape):
                    array[y::factor, x::factor] /= sums[y, x]
            else:
                array /= sums
        record = dict(source) if source is not None else {"kind": "array", "captured_power_fraction": None}
        record.update(input_stage=stage, normalized=normalize)
        record.setdefault("orientation", "as_supplied_row_minus_y_col_plus_x")
        return cls(array, scale, record, factor, kind)

    @property
    def shape(self):
        return self.kernel.shape

    @property
    def padding(self):
        """Greatest contributing native pixel displacement along each axis."""
        f = self.factor
        if self.stage == "effective":
            return tuple((n + f - 2) // (2 * f) for n in self.shape)
        return tuple((n // 2 + f - 1) // f for n in self.shape)

    def kernel_identity(self):
        return FineKernelIdentity(array_digest(self.kernel), self.shape, self.pixel_scale_arcsec / self.factor,
                                  self.factor, self.stage)

    def readout(self, full, shape, padding=(0, 0)):
        """Read a full linear convolution into a detector cutout (NumPy or JAX).

        Each input brightness is a rate per native pixel. Its flux is 1/f² of
        that value. The optical route sums f² receiving cells. The effective
        route samples the receiving centres exactly once.
        """
        f = self.factor
        ny, nx = shape
        if self.stage == "effective":
            y, x = ((n + f - 2) // 2 + p * f for n, p in zip(self.shape, padding, strict=True))
            return full[y:y + ny * f:f, x:x + nx * f:f] / (f * f)
        y, x = (n // 2 + p * f for n, p in zip(self.shape, padding, strict=True))
        cells = full[y:y + ny * f, x:x + nx * f]
        return cells.reshape(ny, f, nx, f).mean(axis=(1, 3))

    def convolve(self, image, *, derivative=None):
        """Linear convolution with zero beyond the padded sky. Signed derivatives keep their scale."""
        from scipy.signal import fftconvolve

        if image.ndim != 2 or any(n % self.factor for n in image.shape):
            raise ValueError("the emitting image must contain complete detector pixels")
        values = self.kernel if derivative is None else np.asarray(derivative)
        if values.shape != self.shape or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError("invalid fine response or derivative support")
        return self.readout(fftconvolve(image, values, mode="full"), tuple(n // self.factor for n in image.shape))

    def __reduce__(self):
        return (type(self), (self.kernel, self.pixel_scale_arcsec, json_ready(self.source), self.factor, self.stage))


def fine_cell_power(power, *, oversampling: int, factor: int):
    """Rebin HCIPy quadrature cells onto integer offsets about the optical axis.

    The input spans an odd number of native pixels. At even factor the outer
    two output cells are half covered. Split a quadrature cell equally when
    its centre falls on a boundary. No exterior power is invented.
    """
    factor = Integer(min=2)(factor, "fine PSF factor")
    oversampling = Integer(min=1)(oversampling, "detector_oversampling")
    if oversampling % factor:
        raise ValueError("detector_oversampling must be a multiple of the rendering factor")
    width = oversampling // factor
    values = np.asarray(power)
    if (values.ndim != 2 or values.dtype.kind not in "iuf" or not np.isfinite(values).all()
            or np.any(values < 0) or any(n % (2 * oversampling) != oversampling for n in values.shape)):
        raise ValueError("focal power must be finite and non-negative over an odd native footprint")
    values = values.astype(float, copy=False)
    for axis in (0, 1):
        rows = np.moveaxis(values, axis, 0)
        if factor % 2 == 0:
            rows = np.pad(rows, (((width + 1) // 2,) * 2, (0, 0)))
            if width % 2:
                rows = (rows[1:] + rows[:-1]) * 0.5
        values = np.moveaxis(rows.reshape(-1, width, rows.shape[1]).sum(axis=1), 0, axis)
    return values
