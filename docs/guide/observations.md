# Observations

`simulate` makes a detector image of a configuration, with or without a subhalo and
with or without noise. Simulations use the same scene, PSF and detector model as the
forecast, so they can be fitted, plotted or saved alongside it.

```python
from hwoslaps import load_config, prepare_forecast, simulate

config = load_config("configs/minimal.yaml")

with prepare_forecast(config) as prepared:
    subhalo = prepared.hypothesis(1e9, (0.0, 1.0))         # mass, (y, x)

    expected = simulate(prepared, subhalo=subhalo, noise_seed=None)
    noisy = simulate(prepared, subhalo=subhalo, noise_seed=11)
    control = simulate(prepared, subhalo=None, noise_seed=11)
```

`simulate` has two required keyword arguments:

`subhalo`
: The subhalo to add, as a `Halo`, or `None` for the smooth lens.

`noise_seed`
: An integer draws one noisy image with that seed. `None` returns the expected image,
  with no noise.

The scene's own random choices, such as a random subhalo position, use the
configuration's `seed`. Detector noise uses `noise_seed`. The two never share a
random stream, so you can redraw the noise without changing the scene.

## Subhalos

`prepared.hypothesis(mass_msun, (y, x))` returns a `Halo` of the type and concentration
set in `scene.subhalo`, at the lens redshift, or at `scene.subhalo.redshift` if that is set. It is the same subhalo the forecast
evaluates at that mass and position.

A configuration can also describe one injected subhalo in `scene.injection`:

```yaml
scene:
  injection:
    mass_msun: 1.0e8
    position: {kind: angle, angle_deg: 90.0}     # on the Einstein radius, straight up
```

The position can be `direct` (a fixed `(y, x)` centre), `angle` (a position angle on
a circle around the lens), or `random` (a random offset around a radius, drawn from
the configuration's `seed`).

## Smooth controls

To test for false detections, fit a smooth observation that contains noise:

```python
control = simulate(prepared, subhalo=None, noise_seed=11)
```

Use a noisy control, not the expected smooth image. A noise-free smooth image is fitted
perfectly by the smooth model, so it cannot show how often noise alone looks like a
subhalo.

## From the command line

`hwoslaps simulate` writes an observation file. Without `--smooth`, it uses the
subhalo in `scene.injection`:

```bash
hwoslaps simulate configs/minimal.yaml --noise-seed 11 -o out/injected
hwoslaps simulate configs/minimal.yaml --smooth --noise-seed 11 -o out/control
hwoslaps simulate configs/minimal.yaml --expected -o out/expected
```

Each command writes `observation.npz`, `effective_config.yaml`, `provenance.json` and
`run.log`.

## What an observation contains

| Attribute | Meaning |
|---|---|
| `kind` | `"expected"` or `"noisy"` |
| `data_adu` | The image, in ADU |
| `expected_adu` | The noise-free image, in ADU |
| `noise_map_adu` | The standard deviation of each pixel, from the expected image |
| `light_rate_e_per_s` | The convolved light of all planes, in detected electrons per second per pixel |
| `light_rate_by_plane_e_per_s` | The same, split into `"source"` and, with lens light, `"lens"` |
| `noise_seed`, `subhalo` | What was drawn and injected |
| `exposure`, `grid`, `psfs` | The exposure, pixel grid and PSF kernels used |
| `photometry` | How magnitudes became detected rates, when the configuration uses them |
| `sampling` | The pixel sampling diagnostic, described below |
| `geometry` | The fine rendering grid and pointing, or `None` for native observations |
| `config_digest` | The digest of the configuration |

An expected observation can draw noisy copies of itself:

```python
first = expected.draw(1)
second = expected.draw(2)
```

## Noise model

Each pixel's variance in electrons squared is

$$
\sigma^2 = \max(\text{light}, 0)\,t + \text{sky}\,t + \text{dark}\,t + N\,r^2,
$$

for total exposure time $t$ (summed over $N$ exposures) and read noise $r$ per exposure.
The image and noise map are converted to ADU with the detector gain. The bandpass
throughput is applied once, to light given as a magnitude, including a sky given in AB
mag per square arcsecond. Rates given in electrons per second are already detected rates
and are used as they are. The detector model has no
saturation, cosmic rays, interpixel capacitance or flat-field errors.

## Photometry

When light is given as an AB magnitude, `observation.photometry` records the
collecting area, the bandpass, the sky rate and each component's detected rate. For
the [HWO reference](../examples/hwo.md):

```python
print(prepared.observation.photometry.to_mapping())
```

## Pixel sampling

By default HWO-SLAPS averages the light rays in each detector pixel and convolves
those averages with a pixel-integrated PSF. This **native** approximation loses the
locations of the rays within a pixel. It remains the default for existing files.

### Convolve before integrating

For an undersampled image, select **fine** rendering and supply
[optical or finely tabulated PSFs](psfs.md#fine-psf-files). For example, the
following settings keep 0.025 arcsec cells through convolution on a detector
with 0.1 arcsec pixels.

```yaml
scene:
  grid: {shape: [19, 22], pixel_scale_arcsec: 0.1, over_sample_size: 8}
observation:
  rendering: {kind: fine, factor: 4, phase_yx: [0.25, 0.75]}
```

- `over_sample_size` counts light rays along each side of a **detector** pixel.
  It must be a multiple of `factor`. Here each of the 4 × 4 cells averages 2 × 2 rays.
- `factor` sets the number of convolution cells per pixel side, at least two.
  With one ray per cell the calculation keeps each ray through the optical response.
- `phase_yx` gives the sky position of the detector centre in detector pixels.
  It defaults to zero. This example moves the detector by +0.025 arcsec in *y*
  and +0.075 arcsec in *x*. Row zero has the largest *y*. The lens, source and halo
  coordinates stay fixed on the sky. Fractional offsets move the ray grid directly.

`observe()` inherits the prepared scene's pointing and rejects conflicting
geometry. Use `observation.pixel_centres_yx()` for the corresponding sky
coordinates in arcsec. Forecast masks and selection apertures use these same centres.

Both paths render real exterior light, convolve, and crop to the requested detector.
Forecasts and fine simulations pad each axis using the largest footprint across
truth, model and light groups. A standalone native simulation needs only the truth PSF.
The output arrays, gain, sky and read noise always refer to detector pixels.

Fine rendering supports simulations and reference or JAX forecasts with NFW and
TNFW halos, including ordinary isothermal main lenses. PointMass and SIS
perturbations require native adaptive integrals. Nonlinear fits require native
observations and models. The [worked example](../examples/fine_rendering.md)
compares both sampling choices on the same detector.

### Sampling diagnostic

`observation.sampling` reports the relative
variation of light within a pixel, for each light group (each light
component with its own spectrum, or all the light of a plane when no spectra are set):

```python
print(prepared.observation.sampling)     # {'source': 0.32274029790875214}
```

Each value is a finite non-negative number or `None` for an unassessed group. The
uniform-sample diagnostic is unassessed for adaptive pixel integration and for zero
detector-only sample power, including an exterior component whose PSF contributes
inside the detector. `None` survives noise draws and saved observations as JSON `null`.
The diagnostic does not assess exterior emitting pixels.

In the native calibration tests, values below 0.063 kept the error in subhalo signal
information below one percent. The diagnostic retains the same definition on a fine
grid. Its native calibration provides no accuracy bound for fine rendering. Check
convergence by varying ray sampling, convolution spacing and PSF support separately
at fixed detector geometry. The minimal example uses coarse pixels on purpose.
The HWO reference has a value of about 0.024.
