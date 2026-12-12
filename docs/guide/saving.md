# Saving and loading

HWO-SLAPS saves three kinds of product. Each file holds the arrays together with the
configuration and provenance that produced them, so a saved result can be read and
checked years later without the original scripts.

| Product | Save | Load | Format |
|---|---|---|---|
| Forecast | `save_forecast(result, path)` | `load_forecast(path)` | NumPy `.npz`, schema 3 |
| Observation | `save_observation(observation, path)` | `load_observation(path)` | NumPy `.npz`, native schema 1 or fine schema 2 |
| Nonlinear case | `save_case(case, path)` | `load_case(path)` | JSON, schema 2 or 3 |

```python
from hwoslaps import load_forecast, save_forecast

save_forecast(result, "out/run1/forecast.npz")
again = load_forecast("out/run1/forecast.npz")
```

The save functions never overwrite an existing file; choose a new path for each product.
The load functions check the file's structure and contents, and read no pickled
objects, so loading a file cannot run code.

Forecast loading and array reductions need only the core package. Loading products
that carry a physical halo also validates its lensing scales and needs the supported
lensing dependencies. Recomputed halo scales allow relative differences up to 1e-12
across hosts; physical inputs and file identities remain checked exactly.

## Fine observation archives

Native observations keep the existing schema. A fine observation stores the
full sampled optical powers or effective pixel fractions for each distinct
truth kernel. Its metadata includes the light-group binding, stage, centring,
orientation, sample spacing, detector pointing, padding and sampling factor.
The loader checks the kernel identities and response digest. It also verifies
that the light planes sum to the total rate and that the exposure and rate
reproduce the expected image and noise map. It needs no original PSF file.

```python
from hwoslaps import load_observation

obs = load_observation("out/fine/observation.npz")
print(obs.geometry.rendering.phase_yx)
for kernel in obs.psfs.kernels:
    print(kernel.stage, kernel.kernel_identity().to_mapping())
```

The kernel identity gives the **sample** spacing. The observation and PSF
provider expose the **detector** pixel scale. For fine kernels, read
`kernel.stage` to check whether the response includes the pixel integral
(`effective`) or still needs it (`optical`). The separate `kind: effective`
in `kernel.source` denotes a weighted combination of wavelengths at either stage.

A saved fine observation can be inspected and plotted. Both nonlinear
fitting entry points reject it.

## What a forecast file records

`result.config` is the complete configuration, with every default filled in.
`result.provenance` records how the forecast was made:

| Key | Contents |
|---|---|
| `config_digest`, `comparison_digest` | The configuration digests |
| `file_digests` | The SHA-256 of every file the configuration referenced |
| `truth_kernels`, `model_kernels`, `psf_relation` | The PSF kernels and how the model relates to the truth |
| `photometry`, `spectral` | How magnitudes became detected rates, and the chromatic weights |
| `nuisance_names`, `nuisance_rank`, `normalized_design_condition_number` | The profiled parameters and conditioning in normalized augmented coordinates |
| `nuisance_projection` | SVD method, normalized singular values, rank tolerance and refinement diagnostics |
| `mask`, `positions`, `noise_covariance` | The pixels and trial positions used |
| `halo_model`, `mass_definition`, `subhalo_redshift`, `cosmology` | The subhalo model |
| `sampling` | The pixel sampling diagnostic |
| `rendering` | Operator version, detector and padded shapes, and fine sampling and pointing when selected |
| `engine` | The engine, its device and its worker settings |
| `hwoslaps_version` | The package version |

A `nuisance_rank` smaller than the number of nuisance names means some nuisance
directions fell below the normalized singular-value cutoff. The projection
record also reports whether a tenfold smaller tolerance would change the rank.

Forecast schema 3 stores `template_status` beside the primary arrays and preserves
`projection_error_bound` when numerical precision was assessed. A
`zero_information` template has $q=0$ and an unidentified fitted amplitude.
`failed_numeric` retains an invalid or provisional row explicitly; detection
queries raise on these rows unless the caller chooses exclusion and reports the
excluded cohort. The loader accepts the current schema only.

Matched validation writes schema 2. Independent scene fits write schema 3,
which records the fitted scene and its nominal likelihoods.

Case schemas 2 and 3 store independent optimization and posterior/evidence quality, live
sampler stopping diagnostics, exact/scalar strategy records, and forecast compatibility
inputs. Finite provisional values survive saving; the quality labels and default
scientific exclusions survive loading. The backend PDF weight-usability heuristic
does not establish completion. Use the submitted tag to read historical products;
changing a schema number cannot convert their scientific conventions.

## Command-line runs

`hwoslaps forecast` and `hwoslaps simulate` write their product with three companions:

`effective_config.yaml`
: The complete configuration. Pass it back to `hwoslaps forecast` to repeat the run
  exactly.

`provenance.json`
: The command, the start time, the configuration digest, the Python and package
  versions, the git revision of the source and the thread settings.

`run.log`
: The full log, including debug messages.

## Image sources

An `Image` light component uses a pixelized galaxy image as the source. Prepare the
image once and save it as an asset file:

```python
from hwoslaps.artifacts import save_image_asset
from hwoslaps.scene import prepare_image_asset

asset = prepare_image_asset(galaxy_image, half_light_radius_arcsec=0.1)
save_image_asset(asset, "source_asset.npz")
```

`prepare_image_asset` subtracts the background measured at the image border, keeps the
galaxy's main footprint, centres it on its flux centroid, sets its angular scale and
normalizes it to unit integral. Row 0 of the input array is its bottom row.

The configuration then refers to the file:

```yaml
scene:
  source:
    light:
      galaxy: {type: Image, asset_path: source_asset.npz, centre: [0.0, 0.05],
               flux: {ab_mag: 25.0}, sed: {kind: flat_fnu}}
```

The image's position, brightness (`flux_scale`), size (`size_scale`) and rotation
(`rotation_deg`) are profiled as nuisance parameters; its pixel values are fixed.
