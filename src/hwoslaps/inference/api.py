"""Prepare and fit one nonlinear subhalo case, with the observation kind supplied by its data."""

from __future__ import annotations

import math
import os
import types
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..config.schema import ConfigSource, EngineConfig, resolve_config
from ..identity import array_digest, mapping_digest, validate_file_manifest, validate_loaded_file
from ..optics.kernels import DetectorPSF
from ..observation.normalization import resolve_observing
from ..observation.observation import Observation
from ..scene.builder import Scene, build_scene
from ..scene.cosmology import Cosmology
from ..scene.halos import Halo, make_halo
from ..scene.image_source import frozen_value, load_scene_image_assets
from ..scene.parameters import match_parameters, scene_parameters
from ..scene.perturbers import realize_perturbers
from ..scene.rendering import response_identity
from ..spectra.bandpass import build_bandpass
from .comparison import compare_forecast
from .data import FitData, build_fit_data, support_half_widths
from .fit_model import FitModel, autofit_model
from .hypotheses import RoleModels, build_role_models
from .objective import BoxObjective, guard_circular_mass_gradient, jax_objective
from .result import CaseResult, ForecastReference, ObservationRecord
from .settings import FitSpec, PixelMask, RefineSettings, SamplerSettings
from .statistics import likelihood_ratio

if TYPE_CHECKING:
    from ..fisher.api import PreparedForecast
    from .backend import BackendSession

__all__ = ["PreparedCase", "prepare_case", "validate_nonlinear", "fit_observation"]


@dataclass(frozen=True, eq=False)
class PreparedCase:
    hypothesis: Halo
    observation: Observation
    fit: FitSpec
    use_jax: bool
    data: FitData
    models: RoleModels
    autofit_models: Mapping[str, Any]
    analysis: Any
    record: Mapping[str, Any]
    _objectives: dict[str, BoxObjective] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "record", frozen_value(self.record))

    def model(self, role: str) -> FitModel:
        if role not in ("smooth", "subhalo"):
            raise ValueError(f"role must be smooth or subhalo, got {role!r}")
        return getattr(self.models, role)

    @property
    def independent_scene(self) -> bool:
        return "fit_scene" in self.record

    def reference_vector(self, role: str) -> np.ndarray:
        return self.model(role).truth

    def truth_vector(self, role: str) -> np.ndarray:
        if self.independent_scene:
            raise ValueError("an independent fit has a model reference vector")
        return self.reference_vector(role)

    def _instance(self, role: str, vector: Sequence[float]) -> Any:
        model = self.model(role)
        values = np.asarray(vector, dtype=float)
        if values.shape != model.truth.shape or not np.all(np.isfinite(values)):
            raise ValueError(f"{role} vector must contain {len(model.parameter_names)} finite parameters")
        return self.autofit_models[role].instance_from_vector(vector=values.tolist())

    def log_likelihood(self, role: str, vector: Sequence[float]) -> float:
        return float(self.analysis.log_likelihood_function(self._instance(role, vector)))

    def fit_at(self, role: str, vector: Sequence[float]) -> Any:
        return self.analysis.fit_from(instance=self._instance(role, vector))

    def chi_squared(self, role: str, vector: Sequence[float]) -> float:
        return float(self.fit_at(role, vector).chi_squared)

    def objective(self, role: str) -> BoxObjective:
        model = self.model(role)
        if not self.use_jax:
            raise ValueError("refinement requires a prepared JAX analysis")
        if role not in self._objectives:
            checked = any(component.profile_class in {"hwoslaps.inference.light_profiles:Exponential",
                                                       "hwoslaps.inference.light_profiles:Sersic",
                                                       "hwoslaps.inference.mass_profiles:PowerLaw"}
                          for galaxy in model.galaxies for _, component in galaxy.components)
            objective = jax_objective(self.analysis, self.autofit_models[role], model.lower, model.upper,
                                      check_gradient_domain=checked)
            from .halo_gradients import guard_halo_cusp_gradient
            grids = (self.data.imaging.grids.lp, self.data.imaging.grids.blurring)
            coordinates = np.concatenate([np.asarray(grid.over_sampled) for grid in grids if grid is not None])
            self._objectives[role] = guard_halo_cusp_gradient(
                guard_circular_mass_gradient(objective, model), model, coordinates)
        return self._objectives[role]


def _require_native(observation: Observation, config: EngineConfig) -> None:
    if observation.geometry is not None or config.observation.rendering.factor > 1:
        raise ValueError("nonlinear fitting does not support fine rendering or saved fine observations")


def _check_inputs(prepared: PreparedForecast, trial: Halo, observation: Observation, fit: FitSpec) -> Any:
    _require_native(observation, prepared._config)
    prepared.validate_identity()
    if observation.config_digest != prepared.record["config_digest"]:
        raise ValueError("simulate the observation from this PreparedForecast: configuration digests differ")
    if prepared.data_space.whitener.mode == "dense":
        raise ValueError("dense forecast noise covariance is unsupported by the diagonal nonlinear likelihood")
    truth = prepared.psfs.truth_kernels
    if set(observation.psfs.group_index) != set(truth.group_index) or any(
            observation.psfs.for_group(group).kernel_identity() != truth.for_group(group).kernel_identity()
            for group in truth.group_index):
        raise ValueError("the observation truth kernel binding differs from this PreparedForecast")
    if len(prepared.psfs.model_kernels.kernels) != 1:
        raise ValueError("nonlinear fitting needs one distinct model kernel; use a kernel or monochromatic model "
                         "PSF with a chromatic truth")
    kernel = prepared.psfs.model_kernels.single
    if kernel.shape == (1, 1):
        raise ValueError("a 1x1 model kernel leaves AutoArray an empty blurring grid; use a larger kernel")
    if observation.subhalo is not None and observation.subhalo != trial:
        raise ValueError("the observation injects another hypothesis")
    spec = prepared.scene.spec
    redshift = spec.lens.redshift if spec.subhalo_redshift is None else spec.subhalo_redshift
    if trial.redshift != redshift:
        raise ValueError(f"trial redshift {trial.redshift} differs from configured hypothesis redshift {redshift}")
    if trial.model != spec.subhalo:
        raise ValueError("trial halo model recipe differs from the configured hypothesis model")
    if trial.source_redshift != spec.source.redshift or trial.cosmology != prepared.scene.cosmology:
        raise ValueError("trial source redshift or cosmology differs from the prepared scene")
    support = support_half_widths(tuple(observation.grid.shape), observation.pixel_scale_arcsec, kernel.shape)
    if any(abs(value) > half for value, half in zip(trial.position_yx_arcsec, support, strict=True)):
        raise ValueError(f"trial position {trial.position_yx_arcsec} lies outside fit support {support}")
    if fit.h1 == "truth_anchor" and observation.kind != "expected":
        raise ValueError("a truth anchor requires an expected observation")
    return kernel


def prepare_case(prepared: PreparedForecast, trial: Halo, observation: Observation, *, fit: FitSpec,
                 use_jax: bool) -> PreparedCase:
    """Build the nonlinear data, models and analysis for one physical trial.

    Parameters
    ----------
    prepared : PreparedForecast
        Forecast preparation supplying the model PSF and scene parameters.
    trial : Halo
        Hypothesis to compare with the smooth model.
    observation : Observation
        Expected or noisy detector observation compatible with the preparation.
    fit : FitSpec
        Role models, parameter support, mask and H1 strategy.
    use_jax : bool
        Request the supported JAX fitness path and its x64 checks.

    Returns
    -------
    PreparedCase
        Fit data, smooth/subhalo models, analysis and comparison record.

    Notes
    -----
    Detector ADU data and noise are converted to e-/s for the nonlinear fit.
    This function prepares the comparison but does not run a sampler search.
    """
    kernel = _check_inputs(prepared, trial, observation, fit)
    free = tuple(parameter.name for parameter in prepared.nuisances.parameters if parameter.kind == "scene")
    return _assemble_case(prepared.scene, trial, observation, fit=fit, use_jax=use_jax,
                          kernel=kernel, forecast_mask=prepared.mask, free=free,
                          comparison_digest=prepared.record["comparison_digest"],
                          preparation={"prepared": dict(prepared.record)},
                          trial_recipe=prepared.config.to_mapping()["scene"]["subhalo"])


def _assemble_case(scene: Scene, trial: Halo, observation: Observation, *, fit: FitSpec, use_jax: bool,
                   kernel: DetectorPSF, forecast_mask: np.ndarray | None,
                   free: tuple[str, ...], comparison_digest: str,
                   preparation: Mapping[str, Any], trial_recipe: Mapping[str, Any]) -> PreparedCase:
    from .backend import ensure_jax_x64, make_analysis, require_jax_fitness_api

    if use_jax:
        ensure_jax_x64()
        require_jax_fitness_api()
    independent = "fit_scene" in preparation
    if isinstance(fit.mask, PixelMask):
        mask_name, base_mask = "custom_minus_psf_border", fit.mask.values
    elif fit.mask == "all_pixels_minus_psf_border":
        mask_name, base_mask = fit.mask, np.ones(observation.grid.shape, dtype=bool)
    else:
        if forecast_mask is None:
            raise ValueError("an independent fit requires all pixels or an explicit pixel mask")
        mask_name, base_mask = fit.mask, forecast_mask
    data = build_fit_data(observation, kernel, mask_name=mask_name, base_mask=base_mask,
                          over_sample_size=scene.spec.grid.over_sample_size, independent=independent)
    models = build_role_models(scene, trial, free, fit, use_jax=use_jax)
    spec = scene.spec
    constraints = {}
    for parameter in scene_parameters(spec):
        if parameter.name in free:
            bounds = fit.prior_widths.rule(parameter.name.split(".")[0], parameter.definition.kind).box(
                parameter.value, parameter.definition.domain)
            constraints[parameter.name] = {"kind": "uniform_box", "lower": bounds[0], "upper": bounds[1]}
    comparison_inputs = {
        "trial_model": {"model": trial_recipe,
                        "redshift": trial.redshift, "source_redshift": trial.source_redshift,
                        "cosmology": trial.cosmology.to_mapping()},
        "truth_psf": data.record["truth_kernels"],
        "fitted_psf": data.record["fitted_kernel"],
        "detector_geometry": {"shape": list(observation.grid.shape), "pixel_scale_arcsec": observation.pixel_scale_arcsec},
        "response": response_identity(scene, data.record["rendering"]),
        "noise": {"units": "e_per_s", "digest": data.record["noise_digest"], "covariance": None,
                  "fiducial": "smooth_scene" if observation.subhalo is None else "injected_observation"},
        "nuisance_constraints": constraints,
        "statistic": {"name": "nonlinear_role_log_likelihood_ratio", "amplitude": fit.mode,
                      "nuisances": "nonlinear_uniform_box", "q": "max(0,2*(logL1-logL0))",
                      "h1": fit.h1, "objective_version": data.record["objective_version"],
                      "parameter_bounds": {role: {"names": getattr(models, role).parameter_names,
                                                 "lower": list(getattr(models, role).lower),
                                                 "upper": list(getattr(models, role).upper)}
                                           for role in ("smooth", "subhalo")}},
    }
    data = replace(data, record=dict(data.record) | {"comparison_inputs": comparison_inputs}
                   | ({"fit_scene": preparation["fit_scene"]} if independent else {}))
    converted = {role: autofit_model(getattr(models, role)) for role in ("smooth", "subhalo")}
    singular = trial.model.type in ("PointMass", "SIS") or any(
        halo.model.type in ("PointMass", "SIS") for halo in scene.perturbers)
    analysis = make_analysis(data.imaging, cosmology=scene.cosmology.autogalaxy(), use_jax=use_jax,
                             integrate_singular=singular)
    record = {**preparation, "hypothesis": trial.to_mapping(),
              "observation": {"kind": observation.kind, "noise_seed": observation.noise_seed,
                              "config_digest": observation.config_digest, "data_digest": array_digest(observation.data_adu),
                              "subhalo": None if observation.subhalo is None else observation.subhalo.to_mapping()},
              "data": data.record, "models": {role: getattr(models, role).digest() for role in converted},
              "fit": fit.to_mapping(), "fitted_parameters": free,
              "comparison_digest": comparison_digest}
    return PreparedCase(trial, observation, fit, use_jax, data, models, types.MappingProxyType(converted),
                         analysis, types.MappingProxyType(record))


def _candidate(config: EngineConfig, mass_msun: float, position_yx: tuple[float, float]) -> Halo:
    scene = config.scene
    redshift = scene.lens.redshift if scene.subhalo_redshift is None else scene.subhalo_redshift
    return make_halo(scene.subhalo, mass_msun, position_yx, redshift=redshift,
                     source_redshift=scene.source.redshift, cosmology=Cosmology(config.cosmology))


def _prepare_independent_case(observation: Observation, config: EngineConfig, candidate: Halo, *,
                              fit: FitSpec, use_jax: bool) -> PreparedCase:
    from ..fisher.psf_pair import bind_psfs, truth_provider, validate_psf_pair_files

    _require_native(observation, config)
    if fit.h1 == "truth_anchor":
        raise ValueError("truth_anchor requires matched nonlinear validation")
    if config.scene.grid != observation.grid:
        raise ValueError("fit grid shape, pixel scale and sampling must match the observation")
    if config.scene.injection is not None:
        raise ValueError("the fit model uses scene.subhalo for its recipe and a separate candidate")
    if config.forecast is not None and config.forecast.noise_covariance is not None:
        raise ValueError("dense noise covariance is unsupported by the diagonal nonlinear likelihood")
    cosmology = Cosmology(config.cosmology)

    identity = config.capture_identity()
    manifest = identity["file_digests"]
    assets = load_scene_image_assets(config.scene)
    for path, asset in assets.items():
        validate_loaded_file(path, asset.digest, manifest)
    bandpass = None if config.instrument.bandpass is None else build_bandpass(config.instrument.bandpass)
    provider = truth_provider(config, bandpass=bandpass)
    setup = resolve_observing(config.scene, config.instrument, config.observation, truth=provider,
                              bandpass=bandpass, assets=assets, expected_file_digests=manifest)
    if setup.exposure != observation.exposure:
        raise ValueError("fit instrument and exposure calibration must match the observation")
    psfs = bind_psfs(config, setup.scene, setup.instrument, truth=provider, loaded_seds=setup.loaded_seds)
    kernel = psfs.model_kernels.single
    support = support_half_widths(tuple(observation.grid.shape), observation.pixel_scale_arcsec, kernel.shape)
    if any(abs(value) > half for value, half in zip(candidate.position_yx_arcsec, support, strict=True)):
        raise ValueError(f"candidate position {candidate.position_yx_arcsec} lies outside fit support {support}")
    perturbers = realize_perturbers(setup.scene, cosmology, seed=config.seed)
    scene = build_scene(setup.scene, cosmology, subhalo=None, perturbers=perturbers, assets=assets,
                        loaded_seds=setup.loaded_seds)
    names = tuple(parameter.name for parameter in scene_parameters(setup.scene))
    fixed = () if config.forecast is None else config.forecast.nuisances.fixed
    held = set(match_parameters(names, fixed, path="forecast.nuisances.fixed"))
    free = tuple(name for name in names if name not in held)
    validate_psf_pair_files(psfs, manifest)
    validate_file_manifest(manifest)
    fit_record = {"config_digest": identity["config_digest"], "file_digests": manifest,
                  "perturbers": [halo.to_mapping() for halo in perturbers]}
    return _assemble_case(scene, candidate, observation, fit=fit, use_jax=use_jax,
                          kernel=kernel, forecast_mask=None, free=free,
                          comparison_digest=identity["comparison_digest"],
                          preparation={"fit_scene": fit_record},
                          trial_recipe=config.to_mapping()["scene"]["subhalo"])


def fit_observation(observation: Observation, *, model: ConfigSource, mass_msun: float,
                    position_yx: tuple[float, float], fit: FitSpec, sampler: SamplerSettings,
                    sampler_seed: int, output_dir: str | os.PathLike[str],
                    refine: RefineSettings | None = None, session: BackendSession | None = None,
                    case_id: str | None = None) -> CaseResult:
    """Fit one candidate subhalo using an independent scene and a calibrated mock.

    The model configuration describes the fitted components, their nominal values
    and fitted PSF. Its grid and exposure must match the observation. The candidate
    has the given mass and (y, x) position in arcsec, with the halo recipe, planes
    and cosmology of the model configuration. An optional forecast section supplies
    the scene parameter patterns to hold fixed.
    """
    config = resolve_config(model)
    _require_native(observation, config)
    candidate = _candidate(config, mass_msun, position_yx)
    return _run_case(lambda: _prepare_independent_case(observation, config, candidate, fit=fit,
                                                       use_jax=sampler.use_jax),
                     candidate, observation, fit=fit, sampler=sampler, sampler_seed=sampler_seed,
                     output_dir=output_dir, refine=refine, session=session, forecast_reference=None,
                     case_id=case_id, comparison_policy="strict")


def validate_nonlinear(prepared: PreparedForecast, trial: Halo, observation: Observation, *, fit: FitSpec,
                       sampler: SamplerSettings, sampler_seed: int, output_dir: str | os.PathLike[str],
                       refine: RefineSettings | None = None, session: BackendSession | None = None,
                       forecast_reference: ForecastReference | None = None, case_id: str | None = None,
                       comparison_policy: str = "strict") -> CaseResult:
    """Compare smooth and subhalo roles through the configured nonlinear searches.

    Parameters
    ----------
    prepared : PreparedForecast
        Preparation compatible with the trial and observation.
    trial : Halo
        Physical subhalo hypothesis.
    observation : Observation
        Detector data in ADU, with their captured configuration identity.
    fit : FitSpec
        Fit mode, masks, parameter bounds and H1 search or truth-anchor strategy.
    sampler : SamplerSettings
        Search settings and requested likelihood path.
    sampler_seed : int
        Nonnegative sampler seed, separate from scene and observation noise seeds.
    output_dir : path-like
        Parent directory for this case's backend output.
    refine : RefineSettings or None
        Optional refinement; requires ``sampler.use_jax``.
    session : BackendSession or None
        Active caller-owned session, or None to create and close one for this call.
    forecast_reference : ForecastReference or None
        Optional forecast record at the same trial mass and position.
    comparison_policy : {'strict', 'diagnostic'}
        Strict rejects incompatible or unassessed forecast references before any
        search. Diagnostic retains intentional cross-arm inputs and their report.
    case_id : str or None
        Nonempty directory basename, or None for a deterministic generated name.
        Its directory under output_dir must be absent or empty.

    Returns
    -------
    CaseResult
        Role outcomes, available likelihood/evidence differences, recovery,
        forecast reference and execution provenance. Inspect role statuses;
        a returned record does not imply that both searches succeeded.

    Notes
    -----
    The caller keeps ownership of the forecast preparation and any supplied session.
    """
    _require_native(observation, prepared._config)
    return _run_case(lambda: prepare_case(prepared, trial, observation, fit=fit, use_jax=sampler.use_jax),
                     trial, observation, fit=fit, sampler=sampler, sampler_seed=sampler_seed,
                     output_dir=output_dir, refine=refine, session=session, forecast_reference=forecast_reference,
                     case_id=case_id, comparison_policy=comparison_policy)


def _run_case(prepare: Callable[[], PreparedCase], trial: Halo, observation: Observation, *,
              fit: FitSpec, sampler: SamplerSettings, sampler_seed: int, output_dir: str | os.PathLike[str],
              refine: RefineSettings | None, session: BackendSession | None,
              forecast_reference: ForecastReference | None, case_id: str | None,
              comparison_policy: str) -> CaseResult:
    if refine is not None and not sampler.use_jax:
        raise ValueError("refinement requires sampler.use_jax")
    if comparison_policy not in ("strict", "diagnostic"):
        raise ValueError("comparison_policy must be strict or diagnostic")
    if isinstance(sampler_seed, bool) or not isinstance(sampler_seed, (int, np.integer)) or sampler_seed < 0:
        raise ValueError("sampler_seed must be a nonnegative integer")
    if session is not None and not session.active:
        raise RuntimeError("a supplied BackendSession must be active before fitting a case")
    if forecast_reference is not None and (forecast_reference.mass_msun != trial.mass_msun
                                         or forecast_reference.position_yx_arcsec != trial.position_yx_arcsec):
        raise ValueError(f"forecast reference node {(forecast_reference.mass_msun, forecast_reference.position_yx_arcsec)} "
                         f"differs from trial node {(trial.mass_msun, trial.position_yx_arcsec)}")
    case = prepare()
    if forecast_reference is not None:
        comparison = compare_forecast(forecast_reference, hypothesis=trial, data=case.data.record,
                                      fitted_parameters=case.record["fitted_parameters"],
                                      comparison_digest=case.record["comparison_digest"])
        if comparison_policy == "strict" and not comparison.compatible:
            raise ValueError("incompatible forecast reference: differences=" + ", ".join(comparison.differences)
                             + "; not assessed=" + ", ".join(comparison.unassessed)
                             + ". Use comparison_policy='diagnostic' for an intentional comparison.")
        data = replace(case.data, record=dict(case.data.record) | {
            "forecast_comparison": comparison.to_mapping() | {"policy": comparison_policy}})
        case = replace(case, data=data, record=frozen_value(dict(case.record) | {"data": data.record}))
    reference_likelihoods = {role: case.log_likelihood(role, case.reference_vector(role))
                             for role in ("smooth", "subhalo")}
    reference_label = "reference" if case.independent_scene else "truth"
    for role, likelihood in reference_likelihoods.items():
        if not math.isfinite(likelihood):
            raise ValueError(f"{role} {reference_label} likelihood is non-finite before any search")
    if fit.h1 == "truth_anchor":
        chi2 = case.chi_squared("subhalo", case.truth_vector("subhalo"))
        if not chi2 <= fit.anchor_chi2_tolerance:
            raise ValueError(f"truth-anchor chi-square {chi2} exceeds tolerance {fit.anchor_chi2_tolerance}")
    if case_id is None:
        case_id = mapping_digest(dict(case.record) | {"sampler": sampler.to_mapping(), "sampler_seed": int(sampler_seed),
                                                     "refine": None if refine is None else refine.to_mapping()})[:16]
    if not isinstance(case_id, str) or not case_id or Path(case_id).name != case_id or case_id in (".", ".."):
        raise ValueError("case_id must be a nonempty directory name")
    case_dir = Path(output_dir).resolve() / case_id
    if case_dir.exists() and (not case_dir.is_dir() or any(case_dir.iterdir())):
        raise ValueError(f"case directory {case_dir} must be absent or empty")
    case_dir.mkdir(parents=True, exist_ok=True)
    from .backend import BackendSession
    from .recovery import extract_recovery
    from .roles import anchor_role, run_search_role

    scope = BackendSession() if session is None else nullcontext(session)
    with scope as active:
        smooth, smooth_outcome = run_search_role(case, "smooth", sampler=sampler, sampler_seed=int(sampler_seed),
                                                  refine=refine, session=active, case_dir=case_dir, case_id=case_id)
        if fit.h1 == "truth_anchor":
            subhalo, subhalo_outcome = anchor_role(case), None
        else:
            subhalo, subhalo_outcome = run_search_role(case, "subhalo", sampler=sampler, sampler_seed=int(sampler_seed),
                                                       refine=refine, session=active, case_dir=case_dir, case_id=case_id)
    recovery = None
    if fit.mode == "freed" and subhalo_outcome is not None and subhalo_outcome.result is not None:
        recovery = extract_recovery(subhalo_outcome.result, case.models.mass_mapping, case.model("subhalo"),
                                    subhalo.refinement, subhalo.sampler.diagnostics)
    q_signed = q_clipped = evidence_difference = None
    if smooth.log_likelihood is not None and subhalo.log_likelihood is not None:
        q_signed, q_clipped = likelihood_ratio(smooth.log_likelihood, subhalo.log_likelihood)
    if smooth.status == subhalo.status == "success":
        evidence0, evidence1 = smooth.log_evidence, subhalo.log_evidence
        if evidence0 is not None and evidence1 is not None and math.isfinite(evidence0) and math.isfinite(evidence1):
            evidence_difference = evidence1 - evidence0
    from ..provenance import capture_provenance

    return CaseResult(case_id, trial, ObservationRecord(observation.kind, observation.noise_seed,
                                                        observation.config_digest, array_digest(observation.data_adu),
                                                        observation.subhalo),
                       case.data.record, fit, sampler, int(sampler_seed), refine,
                       case.record["models"], smooth, subhalo, q_signed, q_clipped, evidence_difference,
                       recovery, forecast_reference, case.record["fitted_parameters"],
                       case.record["comparison_digest"], capture_provenance())
