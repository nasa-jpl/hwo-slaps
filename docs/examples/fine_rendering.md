# Convergence before detector integration

How much subhalo information changes when the PSF acts on subpixel light?
This example compares a compact exponential arc and an image source through a
Gaussian PSF with a width of 0.55 detector pixels (standard deviation). The
model either uses the correct PSF or overestimates its width by 2%. All numbers
are illustrative.

## Run the example

From the repository root in the scientific environment, run either the short
comparison or the full sweep. Choose new output directories.

```bash
python examples/fine_rendering/run.py --output out/fine-demo
python examples/fine_rendering/run.py --full --output out/fine-sweep
```

The short run writes 48 rows comparing four settings at one pointing. The
full sweep writes 528 rows covering 11 settings, two sources, four pointings,
two masses and three halo positions. The detector is always 19 × 22 pixels at
0.1 arcsec per pixel. All sky coordinates, including halo positions, are
translated into the detector frame for the centred native operator.

Each directory contains matched and mismatched YAML inputs and forecasts,
the sampled PSFs and a noisy injected observation with seed 19. For example,
use the short run's generated files to repeat the optical case on the command line.

```bash
case_dir=out/fine-demo/arc/p0/optical_power-f4-r8-w2.5
python -m hwoslaps simulate "$case_dir/matched.yaml" --noise-seed 19 -o out/fine
python -m hwoslaps forecast "$case_dir/mismatch.yaml" --masses 1e7 1e8 -o out/fine-forecast
```

The same inputs work through Python. This example compares the saved products
with another JAX forecast using two positions per chunk.

```python
from pathlib import Path
import numpy as np
from hwoslaps import Execution, forecast, load_forecast, load_observation, prepare_forecast

case = Path("out/fine-demo/arc/p0/optical_power-f4-r8-w2.5")
obs = load_observation("out/fine/observation.npz")
np.testing.assert_array_equal(obs.data_adu, load_observation(case / "observation.npz").data_adu)
print(obs.geometry.to_mapping())
with prepare_forecast(case / "mismatch.yaml", execution=Execution(engine="jax", batch_size=2)) as p:
    result = forecast(p, masses_msun=[1e7, 1e8])
reference = load_forecast("out/fine-forecast/forecast.npz")
np.testing.assert_allclose(result.q_mismatch, reference.q_mismatch, rtol=5e-6, atol=1e-8)
print(result.provenance["engine"])
```

## Read the convergence table

In `convergence.csv`, each row pairs the matched and mismatched results at one
mass and sky position. For each source and pointing the first calculation
provides a common smooth-scene noise map, with digest `sigma_sha256`. The script
uses all pixels and the same free lens and source parameters throughout each
comparison. It recomputes their derivatives for each response. A separate
least-squares calculation checks the package's own profiled information and
signed amplitudes before applying the common weights.

| Columns | Meaning |
|---|---|
| `stage`, `factor`, `rays`, `radius` | PSF representation, convolution cells and rays per detector pixel side, optical half-width in detector pixels |
| `phase_y`, `phase_x` | Detector centre in native pixels |
| `pixel_relative_l2`, `template_relative_l2` | Relative Euclidean errors of the smooth ADU image and injected truth template against the first calculation |
| `signal_norm`, `residual_norm` | Whitened model signal before projection and residual after fitting the amplitude and nuisances |
| `q`, `mismatch_q`, `delta_q` | Matched and mismatched profiled statistics with common weights, and mismatched minus matched |
| `mismatch_amplitude` | Signed fitted amplitude. A negative amplitude fails the positive-amplitude detection rule even with large $q$ |
| `forecast_q`, `mismatch_forecast_q` | Corresponding statistics with each run's own smooth noise map |
| `elapsed_s`, `peak_rss_mib` | Time for preparation and forecast of the whole configuration and cumulative process peak memory, where available |

The `mismatch_` columns report the corresponding quantities with the wider
model PSF. The full run uses 16 rays and 16 cells per pixel side with a 4.5 pixel
half-width as a numerical reference. The short run uses eight rays and cells.
Neither is an exact continuous solution.

## What changes in the sweep

The table gives the median absolute percentage difference in matched $q$ from
the full numerical reference, across 24 cases per source. All rows use the same
2.5 pixel half-width.

| Response | Rays per side | Cells per side | Compact arc | Image |
|---|---:|---:|---:|---:|
| Native stamp | 8 | 1 | 9.21% | 6.84% |
| Effective | 8 | 2 | 3.97% | 2.65% |
| Optical powers | 8 | 4 | 1.60% | 0.55% |
| Effective | 8 | 4 | 1.60% | 0.55% |
| Effective | 8 | 8 | 1.06% | 0.38% |
| Effective | 16 | 8 | 0.17% | 0.11% |

The optical and effective tables here integrate the same truncated Gaussian
with error functions. Their agreement at four cells checks the receiving-pixel
integral. At eight rays and eight cells, widening the half-width to 4.5 pixels
changed matched $q$ by less than 0.003% in every case. The compact arc still
benefited from more light rays. Check these three choices separately for a
new scene, especially when a weak signal changes sign under PSF mismatch.
