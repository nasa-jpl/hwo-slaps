# Conventions and limits

This page collects the units, coordinate conventions and approximations behind every
step, and the limits of what a forecast or fit can tell you.

## Units

| Quantity | Unit |
|---|---|
| Subhalo mass | Solar masses: total mass for `PointMass`; $M_{200c}$ for `SIS`, `NFW` and `TNFW` |
| Positions | Arcseconds, written `(y, x)`, measured from the centre of the image grid |
| Distances | Megaparsecs where a record names them |
| Pupil size, wavelength | Metres and nanometres, as named in each key |
| Wavefront coefficients | Nanometres of optical path difference |
| Light, sky and dark rates | Detected electrons per second; image rates are per detector pixel |
| Image data and noise | ADU; the gain is electrons per ADU |
| Exposure time | Total seconds over all exposures |
| Angles | Degrees, counter-clockwise from +x toward +y |
| *q*, significances, ratios | Dimensionless |

## Coordinates

- Positions are `(y, x)` in arcseconds, with the origin at the centre of the image grid.
- Component and halo positions are angular coordinates in their own redshift plane.
  `forecast.positions`, `scene.injection.position` and `trials.aperture_radius_arcsec`
  use the hypothesis halo's plane. A foreground perturber can deflect rays before they
  reach the main lens, so lens-plane coordinates need not coincide with image-plane
  positions either.
- In detector images, row 0 has the largest *y*, and columns increase in *x*. Image-source
  assets are the exception: their row 0 is the bottom row.
- In plots and trial-position grids, *y* increases upward and *x* to the right.
- Ellipticities use the PyAutoLens components $(e_1, e_2) = (f \sin 2\phi, f \cos 2\phi)$,
  with $f = (1-b/a)/(1+b/a)$ for axis ratio $b/a$ and major-axis angle $\phi$ from +x.

## Lens and source models

Lens mass profiles are `Isothermal`, `PowerLaw` and `ExternalShear`, with optional m = 3
and m = 4 multipoles on the first two. Light profiles are `Exponential`, `Sersic` and
`Image`. The `Image` profile uses a fixed pixelized galaxy whose position, brightness,
size and rotation are free; its pixel values are not. None of these models is a free-form
source reconstruction, so a forecast is conditional on the source being described by
the chosen profiles.

Multipole amplitudes must keep the total convergence positive. HWO-SLAPS checks a
sufficient condition at the configured values and, for nonlinear fits, at the corners of
each prior box. The check can reject some valid combinations. It does not change other
parameters to make a combination pass.

## Subhalos

| Type | Mass | Profile |
|---|---|---|
| `PointMass` | Total mass | A point mass |
| `SIS` | $M_{200c}$ | A singular isothermal sphere |
| `NFW` | $M_{200c}$ | An untruncated NFW profile, with a fixed, power-law or Moliné et al. (2017) concentration |
| `TNFW` | $M_{200c}$ of the parent NFW | An NFW profile with the Baltz, Marshall and Oguri (2009) *n* = 1 truncation; the total truncated mass is recorded |

The truncation multiplies the parent density by $r_t^2/(r^2+r_t^2)$, the
[*n* = 1 BMO family](https://arxiv.org/html/0705.0682v3#S2.E2). It falls as $r^{-5}$ at large radius.

The Moliné relation is applied at the lens redshift and only within its calibrated
range of $10^6$ to $10^{12}$ M☉. A subhalo off the lens plane is placed in the angular
coordinates of its own plane.

The named placement radii `einstein_radius` and `critical_curve` describe image-plane
features. HWO-SLAPS rejects these names for hypotheses behind the main lens. Use a
numeric radius or explicit position in the halo's own plane there. Foreground
hypotheses remain supported; the named radii do not account for ray deflections by
other foreground perturbers.

Line-of-sight halos, if configured, are drawn once from the configuration's `seed` and
held fixed in both the smooth and subhalo models. HWO-SLAPS applies no subhalo mass
function of its own.

## Cosmology

A named flat ΛCDM cosmology (such as `Planck15`) or custom flat ΛCDM parameters set the
distances. Halo scales use the critical density

$$
\rho_\mathrm{crit}(z) = \frac{3 H(z)^2}{8\pi G}, \qquad
H(z) = H_0 \sqrt{\Omega_m (1+z)^3 + 1 - \Omega_m},
$$

which leaves out radiation and massive neutrinos even when the distance calculation
includes them. The RASTI paper used the same convention.

## Photometry and detector

An AB magnitude is converted to a detected rate with the bandpass throughput, the
collecting area, the spectrum and the photon energy. Throughput is applied once, to
the light. Sky and dark rates given in electrons per second are already detected rates
and are not multiplied by the throughput.

Each pixel's variance in electrons squared is

$$
\sigma^2 = \max(L, 0)\,t + S\,t + D\,t + N r^2
$$

for light rate $L$, sky rate $S$, dark rate $D$, exposure time $t$, $N$ exposures and
read noise $r$. Images and noise maps are divided by the gain to give ADU. The detector
model has no saturation, cosmic rays, interpixel capacitance or flat-field errors.

## Rendering and pixel sampling

By default light is evaluated on a grid oversampled by `over_sample_size`, binned to native
pixels, and convolved with a PSF that is already integrated over a detector pixel.
This discrete approximation does not average the PSF over the area of each emitting
native pixel. Even light constant separately within each pixel can therefore have a
discretization error. Increasing light oversampling refines the bins but cannot recover
structure discarded before convolution.

With `observation.rendering.kind: fine`, let $f$ be the convolution factor and
$s$ the number of light rays per detector pixel side. For every light group,
average $(s/f)^2$ rays in each cell. The resulting $I_j$ is a brightness in
detected electrons per second per **native** pixel. The flux of cell $j$ is
$F_j=I_j/f^2$. For detector pixel $p$ the linear response is

$$
D_p = \sum_j F_j \int_p P(x - x_j)\,d^2x.
$$

An optical power kernel represents $P$ integrated over one fine receiving cell.
Convolve at spacing $1/f$ pixels and sum the $f^2$ receiving cells of each pixel.
An effective PSF already represents the pixel integral. For detector index $p$
and emitting cell index $j$ along either array axis, sample that table at offset
$(p+1/2)f-(j+1/2)$ cells. Each emitting phase conserves flux over the finite
support. A finite detector can still lose light beyond its edges.

The detector centre is offset from the sky origin by `phase_yx` in native pixels.
The ray grid and detector move together. No image interpolation is needed. The
same response applies to both lens and source planes, using each group's own
kernel. Signed derivative kernels keep their original scale.

The emitting grid extends beyond the requested detector by the largest kernel half-width
on each axis across the truth, model and light groups. Real lens and lensed-source light
is evaluated there, convolved, and cropped onto the unchanged detector footprint.

`Observation.sampling` measures the relative variation of the smooth scene's uniform
light samples within detector pixels, for each light group. It records `None` (JSON
`null`) when a group uses adaptive pixel integration or has zero detector-only sample
power. The latter can occur for exterior light that the padded PSF scatters onto the
detector. These unassessed values are retained through noise draws and observation
artifacts; physical rendering and integration failures still raise.

In the calibration tests, numerical values below
0.063 kept the error in the subhalo signal information below 1% compared with a finer
reference. The value is reported, not enforced. Some of the paper's test scenes exceed it, and
small values do not guarantee small errors for every subhalo position. For a new kind of
scene, check the response against a finer independent reference at fixed detector
geometry. The 0.063 calibration applies only to the tested native approximation.
For an assessed group at `over_sample_size: 1`, this diagnostic
is zero by construction and provides no constraint on unresolved within-pixel structure.

## Optics

HCIPy propagates optical PSFs from the pupil and wavefront. Each wavelength
must meet the focal-period and intensity sampling checks. Native kernels have odd
dimensions and detector pixel spacing. Fine optical powers use odd dimensions
and cell spacing. [Fine effective PSFs](guide/psfs.md#fine-psf-files) have the
same parity as the convolution factor on each axis.

HCIPy optical kernels retain the focal-array row order: row 0 has the most negative
focal *y*. When consumed as a detector kernel, whose row 0 has the largest detector
*y*, positive pupil/focal *y* maps to negative detector *y*. The *x* axes agree. This
orientation is part of the optical-kernel convention; external kernel files use
their supplied array orientation.

On finite support the unit sum applies to a native kernel, an optical power kernel,
or each emitting phase of an effective table. For HCIPy the recorded captured fraction
is the power before normalization divided by sampled pupil power.

For a chromatic PSF, each wavelength's kernel is normalized on its support before the
photon-weighted sum. If wavelength $k$ captures a fraction $f_k$ of its power, this
scales its contribution by $1/f_k$, moving power from the wings into the kernel by a
different amount at each wavelength. Check convergence in the number of wavelengths and
the kernel size, as the [chromatic example](examples/chromatic.md) does.

Spectral weights are stored as relative integrals of throughput × *f*ν × dlnλ with a
common scale factor. They set the relative weight of each wavelength, not absolute
counts; absolute rates come from the photometry.

## The linear forecast

The forecast linearizes the expected image around the smooth model and profiles a
Gaussian likelihood over the nuisance parameters ([How HWO-SLAPS works](concepts.md)).
Results depend on the parametric lens and source model, the pixel mask, the noise
model, the PSF kernels and the finite-difference steps.

`q_asimov` is the profiled information on the subhalo amplitude, equal to the
likelihood-ratio statistic for noise-free data containing the subhalo. With a
mismatched model PSF, `q_mismatch` fits a free amplitude $\hat a$ to data made with the truth
PSF, giving $q_\mathrm{mismatch} = \hat a^2 F$, and `q_spurious` fits an amplitude to the PSF
error alone. A large *q*
from a negative fitted amplitude is not a subhalo, so mismatch detections also require a
positive amplitude. *q* and $\sqrt{q}$ are local summaries for a subhalo of known mass
and position; they do not include the cost of searching many positions.

The nuisance fit uses an augmented least-squares design $[J;\sqrt{P}]$ in
whitened data and Gaussian-prior space. It normalizes each nonzero augmented
column before retaining singular values above $\max(10^{-12},p\,\epsilon)$
times the largest, where $p$ is the number of nuisance parameters. Changing a
nuisance's units leaves the result unchanged when its Gaussian precision is
transformed with it. Information is the squared orthogonal residual norm,
including the prior rows; fitted amplitudes use residual inner products.

Each result records the normalized singular values, retained rank, condition
number and rank at a tenfold smaller tolerance. The condition number refers to
the retained normalized augmented design. The rank-sensitivity flag identifies
fits whose retained span changes under this tolerance refinement. Each template
also records `projection_error_bound`, an absolute information-error bound from
SVD reconstruction, column-scaling perturbations, basis orthogonality and
residual arithmetic. The relative information-precision target is $10^{-6}$;
residual inner products use the same target in standardized units near zero.

Difficult small problems are refined using exact rational arithmetic on the
original binary floating-point design, prior precision and signal/data vectors.
The refinement computes residual vectors and prior penalties, preserving tiny
physical information even beside a very large absorbed signal. It is available
when $n_\mathrm{data}\max(1,p)^2\le32768$ and $p\le16$, and the exact augmented
rank agrees with the declared SVD rank. Larger or rank-inconsistent unresolved
problems receive `failed_numeric` status and unavailable statistics. The bound
and refinement policy are recorded in the provenance. There is no signal-scale
zero clipping: zero information requires an exactly zero resolved residual.
JAX normally streams scalar reductions; a refinable difficult batch alone sends
its bounded image vectors to the host for exact evaluation.

`template_status` distinguishes `valid`, `zero_information` and `failed_numeric`
trials. Zero information gives $q=0$ and an unidentified (`NaN`) fitted amplitude.
Numerical failures raise during evaluation; retained failed result rows remain
labelled and detection queries reject them by default. An explicit exclusion
policy must report the omitted cohort. Forecast NPZ schema 3 stores these status
labels; earlier schema versions are not accepted by the current loader.

Forecasts can use a dense noise covariance in ADU², with one row per full-image pixel
in flattened row order. The diagonal on selected pixels must match the squared noise
map within relative tolerance 10⁻⁶. Simulations draw independent pixel noise,
and nonlinear fits use independent pixels, so `validate_nonlinear` does not accept a
forecast prepared with a dense covariance.

## Areas and mass reach

On a grid, each position stands for a square cell of side equal to the grid spacing, so
a detected area is the number of detected positions times the spacing squared. If the
detected region touches the edge of the grid, the area could be larger on a wider grid,
and `boundary_detectable` says so. A subset of positions that drops edge nodes cannot
tell whether the edge was reached, and reports `None`.

Mass reach interpolates in log mass between the two evaluated masses on either side of
the target. It reports a bound when the target is outside the evaluated range, and no
value when the curve is not monotonic. It never extrapolates.

## PSF knowledge error

`knowledge_error_areas` requires the two forecasts to share their comparison digest,
positions, pixel mask, nuisance list and truth PSF. Only the model PSF may differ. Ratios
are `NaN` when the reference detects fewer positions than the chosen floor.

`knowledge_error_tolerance` applies its gates to one set of keys (for example the
directions of one lens at one mass) that must be present at every amplitude. Keys below
the floor can be listed as ineligible; eligible keys with missing or non-finite values
raise an error rather than changing the set.

Clopper-Pearson intervals are exact for independent trials with one success
probability. Directions of the same lens are not independent, so intervals pooled over
them are approximate. Population statements need one outcome per independently drawn
lens.

## Nonlinear fits

`fixed_template` fixes the subhalo at the trial mass and position with unit amplitude;
`local_search` frees its position; `freed` frees its position and mass within the given
support. These differ from the free-amplitude mismatch forecast. With the same pixels,
noise, PSF and free parameters, in the linear regime,

$$
q_\mathrm{fixed} = (2\hat a - 1) F, \qquad q_\mathrm{mismatch} - q_\mathrm{fixed} = (\hat a - 1)^2 F,
$$

so for matched noise-free data ($\hat a = 1$) a fixed-template fit approaches
`q_asimov`.

The smooth and subhalo models are not nested: a fixed subhalo is not a special case of
the smooth model, and a freed subhalo with a positive minimum mass is not either. So
$q_\mathrm{signed}$ can be negative, and no nested-model significance formula applies.

The default forecast also profiles a background offset that the fit does not include.
Comparisons with forecasts record this, along with any difference in pixel masks or
configuration.

Refinement accepts a role only when six checks pass: enough separated starts agree, a
tighter repeat agrees, the gradient at the best point is finite, the residual and scalar
likelihoods agree, a direct evaluation agrees, and the sampler's best point is
consistent. These checks establish a repeatable optimum. They do not require the
optimizer to report success or the gradient to be small, and they do not prove a global
maximum. `ClassificationRule.stationarity_tolerance` adds an optional bound on the
projected gradient.

## Gradients at special points

Refinement needs gradients of the likelihood. A few profiles have no well-defined
gradient at exact special values, and gradient evaluation raises an error there:

- an `Isothermal` lens whose free ellipticity is exactly zero;
- a circular `PowerLaw` lens with slope other than 2;
- an `Exponential` or `Sersic` (index ≥ 1) light profile with a grid point exactly at its
  centre.

When a gradient is refused, refinement evaluates the likelihood without gradients
and retains a finite incumbent if one is available. That start stops, and the role
remains `unresolved_optimization` unless another start satisfies the refinement
checks. Fixing a light-profile centre does not remove a cusp at a grid point.

## Nonlinear PSFs

Nonlinear fits use one model PSF kernel. A chromatic truth with several kernels can be
fitted with one common model kernel file, or a monochromatic model at one wavelength.
Fitted kernels must be at least 3 × 3 pixels.
