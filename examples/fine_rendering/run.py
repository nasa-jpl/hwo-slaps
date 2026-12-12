"""Compare subpixel operators at fixed detector sampling, scene, mask and noise weights."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.special import erf

from hwoslaps import forecast, load_config, load_forecast, load_observation, prepare_forecast
from hwoslaps import save_forecast, save_observation, simulate
from hwoslaps.artifacts import save_image_asset, write_json, write_yaml
from hwoslaps.identity import array_digest, file_digest
from hwoslaps.scene.image_source import prepare_image_asset

PIXEL = .1  # arcsec
MASSES = (1e7, 1e8)
POSITIONS = ((.51, .17), (-.37, .46), (.13, -.51))
WIDTH = .55  # detector pixels
BASE = Path(__file__).resolve().parents[2] / "configs" / "minimal.yaml"


@dataclass(frozen=True)
class Sampling:
    stage: str
    factor: int
    rays: int
    radius: float = 2.5  # finite optical half-width in detector pixels

    @property
    def label(self):
        return f"{self.stage}-f{self.factor}-r{self.rays}-w{self.radius:g}"


def gaussian(sampling, sigma):
    """Integrate a Gaussian truncated at the same angular edges for all three responses."""
    f, r = sampling.factor, sampling.radius
    # An optical cell centred on an edge is half covered. The effective table
    # also needs the offsets whose receiving boxes only partly overlap the support.
    optical = sampling.stage == "optical_power"
    length = 2 * int(r * f) + 1 + (0 if optical else f - 1)
    offset = (np.arange(length) - (length - 1) / 2) / f
    half = .5 / f if optical else .5
    def integral(edge):
        return erf(np.clip(edge, -r, r) / (np.sqrt(2) * sigma))
    axis = (integral(offset + half) - integral(offset - half)) / (2 * integral(r))
    return np.outer(axis, axis)


def kernel(directory, sampling, mismatch):
    path = directory / ("model.npy" if mismatch else "truth.npy")
    np.save(path, gaussian(sampling, WIDTH * (1.02 if mismatch else 1)))
    spec = dict(path=path.name, pixel_scale_arcsec=PIXEL / sampling.factor, normalize=False,
                file_sha256=file_digest(path))
    if sampling.stage == "native":
        return dict(spec, kind="kernel")
    return dict(spec, kind="fine_kernel", stage=sampling.stage, centre="symmetric")


def image_asset(output):
    y, x = np.indices((48, 48), dtype=float)
    sb = np.exp(-((x - 23.)**2 / 25 + (y - 22.)**2 / 10) / 2)
    sb += .7 * np.exp(-((x - 27.)**2 / 3 + (y - 26.)**2 / 5) / 2)
    # A small deterministic background gives the footprint finder a measurable border RMS.
    sb += np.random.default_rng(42).normal(0., 1e-4, sb.shape)
    return save_image_asset(prepare_image_asset(sb, pixel_scale_arcsec=.012), output / "source.npz")


def inputs(directory, sampling, phase, source):
    """Write portable YAML inputs alongside the exact sampled kernel bytes."""
    directory.mkdir(parents=True)
    config = load_config(BASE).to_mapping()
    grid = config["scene"]["grid"]
    grid.update(shape=[19, 22], over_sample_size=sampling.rays, pixel_scale_arcsec=PIXEL)
    # Native rendering fixes the detector centre. Translate *all* sky coordinates,
    # including the injected halo, into that frame for the same physical pointing.
    origin = np.asarray(phase) * PIXEL if sampling.stage == "native" else np.zeros(2)
    lens = config["scene"]["lens"]["mass"]["main"]
    lens.update(centre=(-origin).tolist(), einstein_radius=.56)
    centre = (np.array([-.027, .042]) - origin).tolist()
    if source == "image":
        light = dict(type="Image", asset_path="../../../source.npz", centre=centre, rotation_deg=23., total_flux=.12)
    else:
        light = dict(type="Exponential", centre=centre, ell_comps=[.11, .24], effective_radius=.046, intensity=5.)
    config["scene"]["source"]["light"] = {"disk": light}
    positions = (np.asarray(POSITIONS) - origin).tolist()
    config["scene"]["injection"] = {"mass_msun": MASSES[1], "position": {"kind": "direct", "centre": positions[0]}}
    config["observation"]["exposure_time_s"] = 600.
    if sampling.stage != "native":
        config["observation"]["rendering"] = dict(kind="fine", factor=sampling.factor, phase_yx=list(phase))
    config["forecast"] = dict(positions=dict(kind="explicit", positions_yx=positions),
                              mask=dict(kind="all_pixels"), nuisances=dict(background_offset=False))
    config["psf"] = dict(truth=kernel(directory, sampling, False))
    write_yaml(directory / "matched.yaml", config)
    config["psf"]["model"] = kernel(directory, sampling, True)
    write_yaml(directory / "mismatch.yaml", config)


def project(prepared, signal, data, sigma):
    """Independent least-squares projection with the supplied fixed pixel weights."""
    if prepared.nuisances.prior_precision.any() or not prepared.mask.all():
        raise ValueError("this example assumes flat nuisance priors and all pixels")
    design = (prepared.nuisances.images / sigma).reshape(len(prepared.nuisances.names), -1).T
    vectors = np.stack((signal / sigma, data / sigma), axis=-1).reshape(-1, 2)
    residual = vectors - design @ np.linalg.lstsq(design, vectors, rcond=None)[0]
    s, d = residual.T
    norm2 = s @ s
    amplitude = (s @ d) / norm2
    return dict(signal_norm=np.linalg.norm(vectors[:, 0]), residual_norm=np.linalg.norm(d - amplitude * s),
                information=norm2, amplitude=amplitude, q=amplitude**2 * norm2)


def peak_mib():
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**20 if sys.platform == "darwin" else 1024)


def measure(directory, relation, reference):
    start = perf_counter()
    with prepare_forecast(directory / f"{relation}.yaml") as p:
        result = forecast(p, masses_msun=MASSES)
        elapsed = perf_counter() - start
        restored = load_forecast(save_forecast(result, directory / f"{relation}.npz"))
        np.testing.assert_array_equal(restored.fisher_profiled, result.fisher_profiled)
        if relation == "matched":
            trial = p.hypothesis(MASSES[1], tuple(p.positions.positions_yx[0]))
            image = simulate(p, subhalo=trial, noise_seed=19)
            loaded = load_observation(save_observation(image, directory / "observation.npz"))
            if image.to_mapping() != loaded.to_mapping():
                raise RuntimeError("observation identity changed in transit")
        if not reference:
            reference.update(sigma=p.sigma_adu, names=p.nuisances.names, mean=p.mean_truth_adu, templates={})
        if reference["names"] != p.nuisances.names:
            raise RuntimeError("nuisance parameters changed during comparison")
        pixel_error = np.linalg.norm(p.mean_truth_adu - reference["mean"]) / np.linalg.norm(reference["mean"])
        records = []
        for i, mass in enumerate(MASSES):
            for j, position in enumerate(p.positions.positions_yx):
                node = p.renderer.scene(subhalo=p.hypothesis(mass, tuple(position)))
                signal = p.renderer.mean_adu(node, p.psfs.model_kernels) - p.mean_model_adu
                truth = p.renderer.mean_adu(node, p.psfs.truth_kernels)
                data = truth - p.mean_model_adu
                template = truth - p.mean_truth_adu
                anchor = reference["templates"].setdefault((i, j), template)
                actual = project(p, signal, data, p.sigma_adu)
                np.testing.assert_allclose(actual["information"], result.fisher_profiled[i, j], rtol=5e-8, atol=1e-10)
                if result.amplitude_hat is not None:
                    np.testing.assert_allclose(actual["amplitude"], result.amplitude_hat[i, j], rtol=5e-8, atol=1e-10)
                fixed = project(p, signal, data, reference["sigma"])
                records.append(dict(mass_msun=mass, y_arcsec=POSITIONS[j][0], x_arcsec=POSITIONS[j][1],
                    pixel_relative_l2=pixel_error, template_relative_l2=np.linalg.norm(template-anchor)/np.linalg.norm(anchor),
                    sigma_sha256=array_digest(reference["sigma"]), nuisance_count=len(p.nuisances.names),
                    forecast_q=actual["q"], elapsed_s=elapsed, peak_rss_mib=peak_mib(), **fixed))
        return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="sweep pointing, rays, PSF resolution and support")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    image_asset(output)
    phases = [(0., 0.), (.25, .75), (.5, .5), (.75, .25)] if args.full else [(.25, .75)]
    high = 16 if args.full else 8
    # The first calculation defines the comparison weights and reference images.
    runs = [Sampling("effective", high, high, 4.5), Sampling("native", 1, 8),
            Sampling("optical_power", 4, 8), Sampling("effective", 4, 8)]
    if args.full:
        runs.extend([Sampling("effective", 2, 2), Sampling("effective", 2, 4), Sampling("effective", 2, 8),
                     Sampling("effective", 4, 4), Sampling("effective", 8, 8), Sampling("effective", 8, 16),
                     Sampling("effective", 8, 8, 4.5)])
    rows = []
    for source in ("arc", "image"):
        for k, phase in enumerate(phases):
            reference = {}
            for sampling in runs:
                directory = output / source / f"p{k}" / sampling.label
                inputs(directory, sampling, phase, source)
                matched = measure(directory, "matched", reference)
                mismatch = measure(directory, "mismatch", reference)
                for left, right in zip(matched, mismatch, strict=True):
                    rows.append(dict(source=source, operator="native" if sampling.factor == 1 else "fine",
                        phase_y=phase[0], phase_x=phase[1], **vars(sampling), **left,
                        mismatch_q=right["q"], mismatch_amplitude=right["amplitude"],
                        mismatch_signal_norm=right["signal_norm"], mismatch_residual_norm=right["residual_norm"],
                        mismatch_forecast_q=right["forecast_q"], mismatch_elapsed_s=right["elapsed_s"],
                        mismatch_peak_rss_mib=right["peak_rss_mib"], delta_q=right["q"] - left["q"]))
                print(source, phase, sampling.label, f"median matched q {np.median([r['q'] for r in matched]):.5g}",
                      flush=True)
    with (output / "convergence.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "run.json", {"phases": phases, "runs": [vars(s) for s in runs], "sigma_pixels": WIDTH,
                                    "model_sigma_pixels": 1.02 * WIDTH, "rows": len(rows)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
