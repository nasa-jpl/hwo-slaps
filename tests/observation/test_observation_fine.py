"""Fine sampling through simulation, archival reuse, signed responses and profiled templates."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import convolve2d

from hwoslaps.artifacts import load_forecast, load_observation, save_forecast, save_observation
from hwoslaps.fisher.api import Execution, forecast, prepare_forecast
from hwoslaps.identity import array_digest
from hwoslaps.scene.rendering import render_scene_light
from hwoslaps.simulation import simulate

pytestmark = pytest.mark.backend


def _file(path, values, stage, factor):
    np.save(path, values)
    return {"kind": "fine_kernel", "stage": stage, "centre": "symmetric", "path": str(path),
            "pixel_scale_arcsec": .05 / factor, "normalize": False}


def _asymmetric(width):
    y, x = np.mgrid[-4:5, -3:4]
    a = np.exp(-((y - 1.2) ** 2 + (x + .7) ** 2) / (2 * width**2))
    return a / a.sum()


def _fine(mapping, tmp_path, factor=2, mismatch=True):
    m = deepcopy(mapping)
    m["scene"]["grid"].update(shape=[32, 39], over_sample_size=factor * 2)
    m["scene"]["lens"]["light"] = {"bulge": {"type": "Sersic", "centre": [.86, .015],
        "intensity": 3., "ell_comps": [.0, .0], "effective_radius": .04, "sersic_index": .5}}
    m["observation"].update(rendering={"kind": "fine", "factor": factor, "phase_yx": [.25, -.5]},
                            exposure_count=3)
    m["instrument"]["detector"]["gain_e_per_adu"] = 2.4
    truth = _asymmetric(1.2)
    m["psf"] = {"truth": _file(tmp_path / "truth.npy", truth, "optical_power", factor)}
    if mismatch:
        effective = convolve2d(_asymmetric(1.27), np.ones((factor, factor)))
        m["psf"]["model"] = _file(tmp_path / "model.npy", effective, "effective", factor)
    m["forecast"].update(positions={"kind": "explicit", "positions_yx": [[.1, .7], [.3, -.62], [-.75, .1]]},
                         mask={"kind": "psf_border"}, nuisances={"fixed": ["lens.*"]})
    return m


def _detector_rate(samples, weights, f, geometry):
    convolved = convolve2d(samples, weights, mode="same")
    y, x = geometry.shape
    binned = convolved.reshape(y, f, x, f).sum(axis=(1, 3)) / f**2
    py, px = geometry.padding
    ny, nx = geometry.detector.shape
    return binned[py:py+ny, px:px+nx]


@pytest.mark.parametrize("factor", [2, 3])
def test_off_detector_light_counts_mask_and_signed_response(minimal_mapping, tmp_path, factor):
    m = _fine(minimal_mapping, tmp_path, factor)
    with prepare_forecast(m) as p:
        geom = p.renderer.geometry
        assert geom.padding == ((4 + factor - 1) // factor, (3 + factor - 1) // factor)
        assert p.mask.sum() == np.prod(np.array([32, 39]) - 2 * np.array(geom.padding))
        grid, images = render_scene_light(p.scene, geom)
        np.testing.assert_allclose(grid.origin, [.0125, -.025])
        assert images["lens"].shape == geom.light_shape
        obs = p.observation
        assert obs.light_rate_by_plane_e_per_s["lens"][0].max() > .1
        assert obs.geometry == geom and obs.sampling.keys() == images.keys()
        for key in images:
            expected = _detector_rate(images[key], _asymmetric(1.2), factor, geom)
            np.testing.assert_allclose(obs.light_rate_by_plane_e_per_s[key], expected, atol=2e-13, rtol=2e-12)
        total = sum(obs.light_rate_by_plane_e_per_s.values())
        np.testing.assert_array_equal(total, obs.light_rate_e_per_s)
        np.testing.assert_allclose(obs.expected_adu, (total + 1.002) * 900 / 2.4)
        np.testing.assert_allclose(obs.noise_map_adu**2, ((total + 1.002) * 900 + 3 * .2**2) / 2.4**2)
        np.testing.assert_allclose(p.mean_model_adu,
            (_detector_rate(sum(images.values()), _asymmetric(1.27), factor, geom) + 1.002) * 900 / 2.4,
            atol=2e-11, rtol=2e-12)
        signed = np.arange(63, dtype=float).reshape(9, 7) - 31
        expected = _detector_rate(sum(images.values()), signed, factor, geom) * 900 / 2.4
        for binding, derivative in [(p.psfs.truth_kernels, signed),
                                    (p.psfs.model_kernels, convolve2d(signed, np.ones((factor, factor))))]:
            for derivatives in ([derivative], {k: derivative for k in images}):
                np.testing.assert_allclose(p.renderer.derivative_adu(p.scene, binding, derivatives), expected,
                                           rtol=2e-12, atol=1e-8)
        # An independently sized detector with the same physical rays must reproduce the cutout.
        larger = deepcopy(m)
        larger["scene"]["grid"]["shape"] = [42, 49]
        full = simulate(larger, subhalo=None, noise_seed=None)
        np.testing.assert_allclose(obs.light_rate_e_per_s, full.light_rate_e_per_s[5:-5, 5:-5],
                                   rtol=2e-12, atol=2e-13)


@pytest.mark.parametrize("phase", [(0, 0), (.25, 0), (0, .25), (.25, .25), (.5, -.5), (1, -1)])
def test_pointing_translates_detector_not_psf(minimal_mapping, tmp_path, phase):
    m = _fine(minimal_mapping, tmp_path, mismatch=False)
    m["observation"]["rendering"]["phase_yx"] = phase
    shifted = simulate(m, subhalo=None, noise_seed=None)
    m["observation"]["rendering"]["phase_yx"] = [0, 0]
    dy, dx = np.array(phase) * .05
    for galaxy in ("lens", "source"):
        for role in ("light", "mass"):
            for component in m["scene"][galaxy].get(role, {}).values():
                y, x = component["centre"]
                component["centre"] = [y - dy, x - dx]
    centred = simulate(m, subhalo=None, noise_seed=None)
    np.testing.assert_allclose(shifted.light_rate_e_per_s, centred.light_rate_e_per_s, rtol=2e-12, atol=2e-13)
    for key, variation in centred.sampling.items():
        assert shifted.sampling[key] == pytest.approx(variation, rel=2e-12, abs=2e-13)


def test_observe_and_aperture_use_the_scene_pointing(minimal_mapping, tmp_path):
    from hwoslaps.analysis.selection import aperture_mask
    from hwoslaps.observation import observe

    m = _fine(minimal_mapping, tmp_path)
    m["observation"]["rendering"]["phase_yx"] = [.25, .75]
    with prepare_forecast(m) as p:
        obs = p.observation
        kwargs = dict(config_digest=obs.config_digest, photometry=obs.photometry, sampling=obs.sampling)
        actual = observe(p.scene, obs.psfs, obs.exposure, **kwargs)
        assert actual.geometry == obs.geometry
        np.testing.assert_array_equal(actual.expected_adu, obs.expected_adu)
        y, x = np.asarray(p.scene.grid.native).transpose(2, 0, 1)
        mask = aperture_mask(actual, centre_yx=(0., 0.), radius_arcsec=.33)
        np.testing.assert_array_equal(mask, np.hypot(y, x) <= .33)

        centred = replace(obs.geometry.rendering, phase_yx=(0., 0.))
        with pytest.raises(ValueError, match="pointing"):
            observe(p.scene, obs.psfs, obs.exposure, geometry=replace(obs.geometry, rendering=centred), **kwargs)


def test_prepared_forecast_rejects_substituted_baselines(minimal_mapping, tmp_path):
    m = _fine(minimal_mapping, tmp_path)
    with prepare_forecast(m) as p:
        injected = simulate(p, subhalo=p.hypothesis(1e8, (.1, .7)), noise_seed=None)
        shorter = p.config.replace({"observation": {"exposure_time_s": 120.}})
        other = simulate(shorter, subhalo=None, noise_seed=None)
        for obs in (other, injected, p.observation.draw(17)):
            swapped = replace(p, observation=obs)
            with pytest.raises(ValueError, match="baseline"):
                simulate(swapped, subhalo=None, noise_seed=None)
            with pytest.raises(ValueError, match="baseline"):
                forecast(swapped, masses_msun=[1e8])


def test_fine_artifacts_noisy_injection_and_guards(minimal_mapping, tmp_path):
    from hwoslaps import FitSpec, SamplerSettings, fit_observation, validate_nonlinear
    from hwoslaps.inference.api import prepare_case

    m = _fine(minimal_mapping, tmp_path)
    with prepare_forecast(m) as p:
        trial = p.hypothesis(1e8, (.1, .7))
        obs = simulate(p, subhalo=trial, noise_seed=19)
        direct = simulate(m, subhalo=trial, noise_seed=19)
        assert obs.to_mapping() == direct.to_mapping()
        assert obs.sampling == p.observation.sampling
        path = save_observation(obs, tmp_path / "injection.npz")
        decoded = load_observation(path)
        assert decoded.to_mapping() == obs.to_mapping()
        assert decoded.geometry == p.renderer.geometry
        np.testing.assert_array_equal(decoded.data_adu, direct.data_adu)
        assert save_observation(decoded, tmp_path / "again.npz").read_bytes() == path.read_bytes()
        fit = FitSpec(mode="fixed_template")
        settings = dict(fit=fit, sampler=SamplerSettings(), sampler_seed=7, output_dir=tmp_path / "no-fit")
        with pytest.raises(ValueError, match="fine rendering"):
            prepare_case(p, trial, decoded, fit=fit, use_jax=False)
        with pytest.raises(ValueError, match="fine rendering"):
            validate_nonlinear(p, trial, decoded, **settings)
        with pytest.raises(ValueError, match="fine rendering"):
            fit_observation(decoded, model=minimal_mapping, mass_msun=1e8, position_yx=(.1, .7), **settings)
        assert not settings["output_dir"].exists()
        with np.load(path, allow_pickle=False) as archive:
            members = dict(archive)
        meta = json.loads(str(members["metadata_json"]))
        assert meta["version"] == 2
        assert meta["kernels"]["kernels"][0]["identity"]["stage"] == "optical"
        meta["rendering"]["phase_yx"][0] += .5
        np.savez(tmp_path / "wrong.npz", **(members | {"metadata_json": np.asarray(json.dumps(meta))}))
        with pytest.raises(ValueError, match="identity"):
            load_observation(tmp_path / "wrong.npz")
        members["kernel_0"] = members["kernel_0"][::-1]
        np.savez(tmp_path / "swapped.npz", **members)
        with pytest.raises(ValueError, match="identity"):
            load_observation(tmp_path / "swapped.npz")
        result = forecast(p, masses_msun=[1e8])
        reloaded = load_forecast(save_forecast(result, tmp_path / "forecast.npz"))
        np.testing.assert_array_equal(result.q_mismatch, reloaded.q_mismatch)
        assert reloaded.provenance["rendering"] == result.provenance["rendering"]
        assert result.provenance["comparison_inputs"]["response"]["operator"] == "fine_psf_then_detector_v1"


def test_response_file_kernel_and_geometry_changes_are_detected(minimal_mapping, tmp_path):
    m = _fine(minimal_mapping, tmp_path)
    with prepare_forecast(m) as p:
        assert p.record["model_convolver_digests"][0] == array_digest(p.psfs.model_kernels.single.kernel)
        altered = replace(p.renderer.geometry, rendering=replace(p.renderer.geometry.rendering, phase_yx=(0., 0.)))
        with pytest.raises(ValueError, match="geometry"):
            forecast(replace(p, renderer=replace(p.renderer, geometry=altered)), masses_msun=[1e8])
        with pytest.raises(ValueError, match="model kernel"):
            forecast(replace(p, psfs=replace(p.psfs, model_kernels=p.psfs.truth_kernels)), masses_msun=[1e8])
        values = p.psfs.model_kernels.single.kernel
        values.setflags(write=True)
        values[0, 1] += .001
        with pytest.raises(ValueError, match="model kernel"):
            simulate(p, subhalo=None, noise_seed=None)
    with prepare_forecast(m) as p:
        path = Path(m["psf"]["truth"]["path"])
        np.save(path, _asymmetric(1.22))
        with pytest.raises(ValueError, match="changed"):
            forecast(p, masses_msun=[1e8])


def test_pool_preserves_optical_and_effective_model(minimal_mapping, tmp_path):
    m = _fine(minimal_mapping, tmp_path)
    with prepare_forecast(m) as serial, prepare_forecast(m, execution=Execution(reference_workers=2)) as pool:
        expected = forecast(serial, masses_msun=[1e8])
        actual = forecast(pool, masses_msun=[1e8])
    for name in ("fisher_raw", "fisher_profiled", "amplitude_hat", "amplitude_spurious"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


def test_union_support_pointing_and_dense_projection(minimal_mapping, tmp_path):
    m = _fine(minimal_mapping, tmp_path)
    # The truth reaches further in rows and the effective model further in columns.
    weights = np.arange(1, 52, dtype=float).reshape(3, 17)
    effective = convolve2d(weights / weights.sum(), np.ones((2, 2)))
    m["psf"]["model"] = _file(tmp_path / "wider.npy", effective, "effective", 2)
    m["scene"]["grid"]["shape"] = [15, 18]
    m["scene"]["lens"]["mass"]["mass"]["einstein_radius"] = .31
    m["forecast"]["mask"] = {"kind": "annulus", "inner_arcsec": .121, "outer_arcsec": .333, "about": "lens"}
    smooth = simulate(m, subhalo=None, noise_seed=None)
    assert smooth.geometry.padding == (2, 4)
    sigma = smooth.noise_map_adu.ravel()
    covariance = .97 * np.diag(sigma**2) + .03 * np.outer(sigma, sigma)
    np.save(tmp_path / "cov.npy", covariance)
    m["forecast"]["noise_covariance"] = str(tmp_path / "cov.npy")
    with prepare_forecast(m, execution=Execution(engine="jax")) as p:
        np.testing.assert_array_equal(p.mean_truth_adu, smooth.expected_adu)
        rows, cols = np.indices((15, 18))
        radius = .05 * np.hypot(7 - rows + .25, cols - 8.5 - .5)
        np.testing.assert_array_equal(p.mask, (.121 <= radius) & (radius <= .333))
        trial = p.hypothesis(1e8, (.1, .7))
        scene = p.renderer.scene(subhalo=trial)
        model = p.renderer.mean_adu(scene, p.psfs.model_kernels)
        truth = p.renderer.mean_adu(scene, p.psfs.truth_kernels)
        data = np.stack([(image - p.mean_model_adu)[p.mask] for image in (model, truth)], axis=1)
        design = p.nuisances.images[:, p.mask].T
        assert not p.nuisances.prior_precision.any()
        cholesky = np.linalg.cholesky(covariance[np.ix_(p.mask.ravel(), p.mask.ravel())])
        x, b = (np.linalg.solve(cholesky, a) for a in (design, data))
        s, d = (b - x @ np.linalg.lstsq(x, b, rcond=None)[0]).T
        result = forecast(p, masses_msun=[1e8], positions=[[.1, .7]])
        assert result.provenance["engine"]["projection"] == "dense"
        np.testing.assert_allclose(result.fisher_profiled, s @ s, rtol=5e-6, atol=1e-8)
        np.testing.assert_allclose(result.amplitude_hat, (s @ d) / (s @ s), rtol=5e-6, atol=1e-8)


@pytest.mark.parametrize("platform", ["cpu", pytest.param("gpu", marks=pytest.mark.xtx_gpu)])
@pytest.mark.parametrize("kind,asset,mismatch", [("TNFW", False, True), ("NFW", True, False)])
def test_fine_jax_matches_masked_signals_and_statistics(minimal_mapping, tmp_path, image_asset,
                                                        platform, kind, asset, mismatch):
    from hwoslaps.fisher.engines.reference import node_signal

    m = _fine(minimal_mapping, tmp_path, factor=3 if asset else 2, mismatch=mismatch)
    if asset:
        m["scene"]["source"]["light"]["light"] = {"type": "Image", "asset_path": str(image_asset),
            "centre": [-.03, .08], "rotation_deg": 27., "total_flux": .3}
    if kind == "TNFW":
        m["scene"]["subhalo"] = {"type": "TNFW", "concentration": {"kind": "fixed", "value": 20.},
                                 "truncation": {"kind": "tau", "tau": 3.}}
    masses = [1e6, 1e8]
    with prepare_forecast(m) as ref:
        expected = forecast(ref, masses_msun=masses)
        point = tuple(ref.positions.positions_yx[0])
        oracle = node_signal(ref.engine.payload, masses[1], point)
        for chunk in (1, 2):
            with prepare_forecast(m, execution=Execution(engine="jax", batch_size=chunk)) as acc:
                actual = forecast(acc, masses_msun=masses)
                engine = actual.provenance["engine"]
                assert engine["platform"] == platform and engine["jax_accelerated"]
                assert engine["execution_route"] == "fine-linear-fft"
                # Inspect actual masked ADU vectors as well as their projected norms.
                signals = acc.engine._signals(np.asarray([point]), acc.engine._table(masses[1]))
                np.testing.assert_allclose(np.asarray(signals)[0], oracle, rtol=2e-9, atol=2e-9)
                np.testing.assert_array_equal(actual.template_status, expected.template_status)
                for name in ("fisher_raw", "fisher_profiled", "amplitude_hat", "amplitude_spurious", "q_mismatch"):
                    if getattr(expected, name) is not None:
                        np.testing.assert_allclose(getattr(actual, name), getattr(expected, name),
                                                   rtol=5e-6, atol=1e-8, err_msg=name)


@pytest.mark.parametrize("platform", ["cpu", pytest.param("gpu", marks=pytest.mark.xtx_gpu)])
def test_fine_zero_signal_keeps_nullable_sampling_and_zero_information(minimal_mapping, tmp_path, image_asset, platform):
    m = _fine(minimal_mapping, tmp_path)
    m["scene"]["source"]["light"]["light"] = {"type": "Image", "asset_path": str(image_asset),
        "centre": [40., 20.], "rotation_deg": 0., "total_flux": .3}
    m["forecast"]["nuisances"] = {"fixed": ["*"], "background_offset": False}
    for engine in ("reference", "jax"):
        with prepare_forecast(m, execution=Execution(engine=engine)) as p:
            result = forecast(p, masses_msun=[1e8])
            if engine == "jax":
                assert result.provenance["engine"]["platform"] == platform
            assert p.observation.sampling["source"] is None and p.observation.sampling["lens"] > 0
            assert np.linalg.norm(p.mean_model_adu - p.mean_truth_adu) > 0
            assert (result.template_status == "zero_information").all()
            assert (result.fisher_raw == 0).all() and np.isnan(result.amplitude_hat).all()
            saved = save_observation(p.observation, tmp_path / f"{engine}.npz")
            assert load_observation(saved).sampling == p.observation.sampling
