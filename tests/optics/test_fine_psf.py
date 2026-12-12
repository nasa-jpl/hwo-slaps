"""Discrete point-source sums and continuous pixel integrals independent of the renderer."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.signal import convolve2d
from scipy.special import erf

from hwoslaps.config.schema import parse_config
from hwoslaps.optics.fine import FinePSF, fine_cell_power
from hwoslaps.scene.rendering import RenderGeometry, RenderingSpec
from hwoslaps.scene.spec import GridSpec


def _direct(brightness, power, factor):
    # Scatter light to physical receiving cells, including known edge losses.
    ny, nx = brightness.shape
    out = np.zeros((ny // factor, nx // factor))
    for iy, ix in np.argwhere(brightness):
        for (dy, dx), weight in np.ndenumerate(power):
            y = iy + dy - power.shape[0] // 2
            x = ix + dx - power.shape[1] // 2
            if 0 <= y < ny and 0 <= x < nx:
                out[y // factor, x // factor] += brightness[iy, ix] * weight / factor**2
    return out


@pytest.mark.parametrize("factor", [2, 3, 4])
def test_asymmetric_point_flux_edge_losses_and_no_second_pixel_integral(factor):
    power = np.arange(1, 36, dtype=float).reshape(7, 5)
    power /= power.sum()
    pixel_response = convolve2d(power, np.ones((factor, factor)), mode="full")
    optical = FinePSF.from_array(power, 0.1, factor=factor, stage="optical_power", normalize=False)
    effective = FinePSF.from_array(pixel_response, 0.1, factor=factor, stage="effective", normalize=False)
    assert optical.padding == effective.padding
    for iy, ix in np.ndindex(factor, factor):
        brightness = np.zeros((8 * factor, 9 * factor))
        brightness[3 * factor + iy, 4 * factor + ix] = 7 * factor**2
        brightness[0, -1] = 2 * factor**2
        expected = _direct(brightness, power, factor)
        assert 7 < expected.sum() < 9
        for psf in (optical, effective):
            actual = psf.convolve(brightness)
            np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-12)
            for axis in np.indices(actual.shape):
                assert (axis * actual).sum() == pytest.approx((axis * expected).sum(), abs=2e-12)
        averaged_twice = convolve2d(pixel_response, np.ones((3, 3)) / 9, mode="same")
        assert np.max(abs(effective.convolve(brightness, derivative=averaged_twice) - expected)) > 0.01


@pytest.mark.parametrize("factor", [2, 3, 4, 8])
def test_gaussian_pixel_integrals_at_all_phases(factor):
    # +/- 5 pixels at sigma .37 omits less than 1e-30 even at the edge phase.
    width = 0.37 * np.sqrt(2)
    def integral(d):
        return (erf((d + 0.5) / width) - erf((d - 0.5) / width)) / 2
    offsets = (np.arange(11 * factor) - (11 * factor - 1) / 2) / factor
    table = np.outer(integral(offsets), integral(offsets))
    kernel = FinePSF.from_array(table, 0.1, factor=factor, stage="effective", normalize=False)
    for y, x in np.ndindex(factor, factor):
        point = np.zeros((12 * factor, 13 * factor))
        point[5 * factor + y, 6 * factor + x] = factor**2
        dy = np.arange(12) + .5 - 5 - (y + .5) / factor
        dx = np.arange(13) + .5 - 6 - (x + .5) / factor
        actual = kernel.convolve(point)
        np.testing.assert_allclose(actual, np.outer(integral(dy), integral(dx)), atol=2e-13, rtol=2e-12)
        assert actual.sum() == pytest.approx(1, abs=2e-13)
        assert np.linalg.norm(actual - np.outer(integral(dy + .5 / factor), integral(dx))) > .01


@pytest.mark.parametrize("factor,width", [(2, 1), (2, 2), (2, 3), (3, 2), (4, 4)])
def test_focal_cell_rebin_against_exact_overlap(factor, width):
    q = factor * width
    def overlap(n):
        edges = np.arange(n * q + 1) - n * q / 2
        centres = np.arange(-(n * factor // 2), n * factor // 2 + 1)[:, None] * width
        return np.maximum(0, np.minimum(edges[1:], centres + width/2) - np.maximum(edges[:-1], centres - width/2))
    power = np.random.default_rng(42).uniform(size=(3 * q, 5 * q))
    result = fine_cell_power(power, oversampling=q, factor=factor)
    np.testing.assert_allclose(result, overlap(3) @ power @ overlap(5).T, atol=2e-13, rtol=2e-12)
    assert result.sum() == pytest.approx(power.sum(), rel=2e-15)


def test_labelling_ray_blocks_to_physical_rows():
    grid = GridSpec((2, 3), 0.1, 6)
    geometry = RenderGeometry(grid, (0, 0), RenderingSpec(3))
    labels = np.arange(12 * 18).reshape(12, 18)
    rays = np.concatenate([labels[y:y+6, x:x+6].ravel() for y in (0, 6) for x in (0, 6, 12)])
    expected = np.array([[labels[y:y+2, x:x+2].mean() for x in range(0, 18, 2)] for y in range(0, 12, 2)])
    np.testing.assert_array_equal(geometry.cell_means(rays), expected)


def test_fine_units_normalization_and_invalid_phases():
    data = np.zeros((3, 3))
    data[1, 1] = 400
    optical = FinePSF.from_array(data, 0.1, factor=2, stage="optical_intensity", normalize=False)
    assert optical.kernel.sum() == pytest.approx(1)
    data[:] = 0
    assert not optical.kernel.flags.writeable and optical.kernel[1, 1] == pytest.approx(1)
    values = np.ones((4, 6))
    values[::2, ::2] = 3
    psf = FinePSF.from_array(values, .05, factor=2, stage="effective", normalize=True)
    np.testing.assert_allclose(psf.kernel, np.full((4, 6), 1 / 6))
    with pytest.raises(ValueError, match="phase"):
        FinePSF.from_array(values / 6, .05, factor=2, stage="effective", normalize=False)
    values[1::2, ::2] = 0
    with pytest.raises(ValueError, match="phase"):
        FinePSF.from_array(values, .05, factor=2, stage="effective", normalize=True)
    for bad in (np.ones((2, 3)), np.ones((3, 3)) * -1, data * np.nan, data.astype(complex)):
        with pytest.raises(ValueError):
            FinePSF.from_array(bad, .05, factor=2, stage="optical_power", normalize=True)
    with pytest.raises(ValueError, match="parity"):
        FinePSF.from_array(np.ones((5, 5)), .05, factor=2, stage="effective", normalize=True)


@pytest.mark.parametrize("stage", ["optical_power", "effective"])
def test_exterior_flat_field_preserves_detected_rate_and_isolated_source_flux(stage):
    from hwoslaps.instrument import Detector
    from hwoslaps.observation.expected import Exposure, convolve_light
    from hwoslaps.optics.kernels import KernelBinding
    from hwoslaps.scene.spec import LightGroup

    f = 4
    power = np.arange(1, 100, dtype=float).reshape(9, 11)
    power /= power.sum()
    values = convolve2d(power, np.ones((f, f))) if stage == "effective" else power
    kernel = FinePSF.from_array(values, .1, factor=f, stage=stage, normalize=False)
    binding = KernelBinding.uniform(kernel, ["source"])
    group = LightGroup(plane="source", sed=None, components=("flat",))
    geometry = RenderGeometry.from_bindings(GridSpec((8, 11), .1, f), binding)
    exposure = Exposure(Detector(2, .2, .001), 30, .1)

    def counts(image):
        rates = convolve_light({"source": image}, {"source": group}, binding, .1)
        return exposure.signal_e(geometry.crop(rates["source"]))

    sky = np.full(geometry.light_shape, 3.5)
    np.testing.assert_allclose(counts(sky), 3.5 * 30, atol=2e-13, rtol=2e-12)
    sky.fill(0)
    sky[4*f+1, 5*f+3] = 6 * f**2
    assert counts(sky).sum() == pytest.approx(180., rel=2e-12)


def test_rendering_schema_never_promotes_native_kernels(minimal_mapping):
    native = parse_config(minimal_mapping)
    assert "rendering" not in native.to_mapping()["observation"]
    assert native.replace({"observation": {"rendering": {"kind": "native"}}}).digest() == native.digest()
    mapping = deepcopy(minimal_mapping)
    mapping["observation"]["rendering"] = {"kind": "fine", "factor": 2}
    with pytest.raises(ValueError, match="fine kernel"):
        parse_config(mapping)
    truth = mapping["psf"]["truth"]
    truth.update(kind="fine_kernel", stage="optical_power", pixel_scale_arcsec=.025)
    with pytest.raises(ValueError, match="centre"):
        parse_config(mapping)
    truth.update(centre="symmetric")
    config = parse_config(mapping)
    assert config.digest() != native.digest()
    assert config.digest() != config.replace({"observation": {"rendering": {"phase_yx": [0, .25]}}}).digest()
    for override in ({"observation": {"rendering": {"kind": "native"}}},
                     {"observation": {"rendering": {"factor": True}}},
                     {"observation": {"rendering": {"phase_yx": [0, np.inf]}}},
                     {"psf": {"truth": {"pixel_scale_arcsec": .05}}},
                     {"psf": {"truth": {"stage": "ambiguous"}}},
                     {"psf": {"model": minimal_mapping["psf"]["truth"]}},
                     {"scene": {"grid": {"over_sample_size": 3}}},
                     {"scene": {"subhalo": {"type": "PointMass"}}},
                     {"scene": {"perturbers": {"halos": [{"type": "PointMass", "mass_msun": 1e8, "centre": [0, 1]}]}}}):
        with pytest.raises(ValueError):
            config.replace(override)


def test_incompatible_optical_sampling_and_singular_perturbations(minimal_mapping, integer_wavefront_truth):
    minimal_mapping["observation"]["rendering"] = {"kind": "fine", "factor": 2}
    minimal_mapping["psf"]["truth"] = integer_wavefront_truth
    fine = parse_config(minimal_mapping)
    with pytest.raises(ValueError, match="detector_oversampling"):
        fine.replace({"psf": {"truth": {"detector_oversampling": 3}}})
    with pytest.raises(ValueError, match="detector_oversampling"):
        fine.replace({"psf": {"model": {**integer_wavefront_truth, "detector_oversampling": 3}}})
    for kind in ("SIS", "PointMass"):
        with pytest.raises(ValueError, match="fine rendering does not support"):
            fine.replace({"scene": {"subhalo": {"type": kind}}})
        with pytest.raises(ValueError, match="fine rendering does not support"):
            fine.replace({"scene": {"perturbers": {"populations": [{"type": kind,
                "mass_function": {"kind": "power_law", "slope": -1.9, "mass_min_msun": 1e7,
                                  "mass_max_msun": 1e8, "count": 1},
                "spatial": {"kind": "uniform_disk", "radius_arcsec": .5}}]}}})
