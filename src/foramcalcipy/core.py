"""End-to-end calcification-depth estimation pipeline.

This module implements step 9-10 of ForamCalcipy's migration plan: given a requested
coordinate, an observed ``d18o_c``, and an equation, it chains
`foramcalcipy.data.get_environmental_profile`,
`foramcalcipy.equations.predict_d18o`, and a vertical-depth inversion into a
single row-level operation, `estimate_calcification_depth`. Batch/DataFrame
processing is implemented separately, in `foramcalcipy.batch`, which calls
this module's `estimate_calcification_depth` once per input row and builds
its output DataFrame from `CalcificationDepthResult.to_record`; no
equation, environmental-query, or interpolation logic is duplicated there.

Pipeline reproduced
------------------------------------------------------------------------
1. `get_environmental_profile` selects the nearest valid ocean cell and
   returns its ``t_an``/``d18o_VPDB`` profiles (see `foramcalcipy.data`).
2. `predict_d18o` evaluates the selected equation at every depth level,
   producing a predicted ``d18o_c`` profile (see `foramcalcipy.equations`).
3. The predicted profile is inverted with
   ``scipy.interpolate.interp1d(x=predicted_d18o_c, y=depth,
   bounds_error=False, fill_value="extrapolate")`` over the finite-valued
   points only, evaluated at the observed ``d18o_c`` -- this is exactly the
   legacy Cell 7 computation, reproduced verbatim, including its
   non-monotonicity behavior (``interp1d`` sorts its ``x`` internally,
   ``assume_sorted=False`` is its default; this module does not check or
   enforce monotonicity either) and its ``fill_value="extrapolate"``
   construction that is deliberately never trusted: whenever the observed
   value falls outside ``[min(predicted_valid), max(predicted_valid)]``,
   the result is discarded and replaced with ``NaN`` (see `_infer_depth`).
4. Fewer than two finite profile points, or an error raised while building
   or evaluating the interpolator, also resolve to ``NaN``, each with its
   own diagnostic message (structured as boolean flags here, unlike the
   legacy notebook).

Depth-ordered inversion (default; the v0.2.1 procedure above remains available
as ``inversion_method="legacy"``)
------------------------------------------------------------------------
Let ``z_1 < ... < z_n`` be the depth levels (always sorted by depth, so the
result never depends on the row order of the profile), ``p_i`` the predicted
``d18o_c`` and ``o`` the observed value; ``r_i = p_i - o``. Only ADJACENT depth
levels are ever joined, and only when both are finite (a missing level is never
bridged). Solutions of ``p(z) = o`` for the piecewise-linear profile are:

* transverse crossing: ``r_i * r_(i+1) < 0``; depth by linear interpolation
  ``z_i + (z_(i+1) - z_i) * (-r_i) / (r_(i+1) - r_i)``;
* a single level with ``r_i == 0`` and finite neighbours on both sides is a
  contact at ``z_i``, counted ONCE even though two segments meet there. It is a
  *transverse* crossing when ``r_(i-1) * r_(i+1) < 0`` and a *tangent* contact
  when both neighbours lie on the same side (``> 0``); tangent depths are kept
  as solutions and flagged by ``tangent_touch``;
* a single level with ``r_i == 0`` at the first/last level, or next to a missing
  level, has no two-sided neighbourhood: it is kept as a solution and reported
  through ``boundary_touch`` / ``boundary_depths``, and is NOT classified as
  tangent or transverse;
* a run of two or more adjacent levels with ``r == 0`` is a flat solution
  interval ``(z_top, z_bottom)`` reported in ``flat_intervals`` (never as a
  point, never as tangent). Equality is exact floating-point equality; no
  tolerance is used.

``crossings`` holds every isolated solution (transverse, tangent, boundary) in
depth order at full precision; ``n_crossings = len(crossings)``. No solution is
discarded for being deep, for being tangent, or by any depth threshold.
``solution_status`` is ``"unique"`` (exactly one isolated solution, no flat
interval), ``"flat_interval"`` (exactly one flat interval, no isolated
solution), ``"multiple"`` (any other combination of two or more solutions) or
``"none"``. ``estimated_depth`` is the (1-decimal rounded) depth for
``"unique"`` and NaN otherwise, unless ``depth_selection`` is ``"shallowest"`` or
``"deepest"``, which picks among the isolated solutions only (never intervals);
the full solution set is reported regardless. Observed values outside the finite
predicted range still set ``was_extrapolated`` (as in v0.2.1) and give status
``"none"``; fewer than two finite points still set ``insufficient_data``.

Reformulation, not a behavior change: mismatch profile
------------------------------------------------------------------------
The legacy loop never names an explicit "mismatch" variable; it inverts the
predicted-``d18o_c``-vs-depth curve directly. `PredictedProfile.mismatch`
(``predicted - observed`` at every depth level) is provided here only as a
diagnostic/plotting array -- finding the depth where ``mismatch`` crosses
zero via the same kind of linear interpolation is mathematically identical
to inverting the predicted profile directly (a constant additive shift of
the interpolant's x-axis, and of the evaluation target to match, does not
change piecewise-linear interpolation results), so exposing it changes
nothing about the estimated depth. `_infer_depth` still inverts the
predicted profile directly, exactly as legacy does, rather than solving the
reformulated version, to avoid depending on that equivalence for the actual
estimate.

Diagnostic ``surface_flag`` (no-solution profiles only)
------------------------------------------------------------------------
``surface_flag`` describes the shape of the predicted isotope profile when the
observation has no solution; it never creates one. It is ``True`` only when
``solution_status == "none"`` (no crossing, no contact, no flat interval; not
``insufficient_data``/``interpolation_error``) and ALL of the following hold, with
the levels in depth order and ``r_i = p_i - o``:

1. coverage: the first level of the profile's depth grid (0 m for the native and
   hybrid sources) is valid, and the first ``SURFACE_WINDOW_LEVELS`` (3: 0, 10,
   20 m) levels are consecutive valid levels; a gap at the top is not flagged;
2. sign: ``r_i > 0`` at every valid level, i.e. the observed d18O is lighter than
   the whole predicted profile;
3. minimum: ``|r|`` at the first level is smaller than at every other valid level
   by more than ``SURFACE_TIE_TOLERANCE`` (0.01 permil); a tie is not flagged;
4. not flat: the mean increase of ``|r|`` with depth across the window is at
   least ``SURFACE_MIN_GRADIENT`` (0.001 permil/m);
5. consistent trend: ``|r|`` does not decrease (beyond
   ``SURFACE_STEP_TOLERANCE``, the 4-decimal rounding of the prediction) at any
   step of the window, so ``r`` approaches zero toward the surface.

These are the reference parameters of the exploratory audit that produced 203
flagged cases among the 435 primary no-crossing observations of the manuscript's
global application (``audit_surface_flag/REPORT.md``, window K = 3). A flagged
observation is *compatible with a solution shallower than the first level*; its
``estimated_depth`` stays NaN, ``solution_status`` stays ``"none"`` and the
calcification depth remains undetermined. No depth (0 m or other) is assigned and
no habitat is implied. Sensitivity to a +/-0.1 permil shift of the observation is
a separate analysis, not part of the flag.

``d18o_corr``: an explicit, caller-supplied correction
------------------------------------------------------------------------
`estimate_calcification_depth` accepts an optional ``d18o_corr`` keyword
(default ``0.0``). When supplied, the value actually used for the vertical
inversion (and returned as ``CalcificationDepthResult.observed_d18o_c``) is
``d18o_c + d18o_corr``, applied once, here, before anything else touches
the observation. This reproduces the intent left as an unapplied inline
comment in the legacy notebook (``# need to apply d18o_corr, if exists.``,
``new_prototype.ipynb`` Cell 7) and the ``{d18o_corr=-0.2}``
``Calcipy_kwargs`` example rows in ``Example_calcipy.xlsx``. `CalcificationDepthResult` preserves both the
caller-supplied ``d18o_c_measured`` (unmodified) and the ``d18o_corr``
actually applied, alongside ``observed_d18o_c`` (the corrected/used value),
so no original input is overwritten. This is a single, explicit,
caller-controlled parameter, not an automatic correction -- both the
interactive and batch (`foramcalcipy.batch`) callers apply it the same way,
through this one parameter, so both modes share exactly the same behavior.

Not decided here
------------------------------------------------------------------------
The quadratic root-selection rule, bathymetric constraints, and the
depth/bathymetry sign convention are untouched here, exactly as in
`foramcalcipy.data` and `foramcalcipy.equations`.

``vpdb_corr`` (the equation-level factor of the catalog) IS applied here, once,
to the seawater d18O, and nowhere else. The catalog stores the positive
magnitude of the discount; following Gaskell & Hull (2023), Table 1, the factor
``k = -vpdb_corr`` is added algebraically to the VSMOW water before the
equation is evaluated (0.27 -> -0.27, 0.20 -> -0.20, 0 -> unchanged). It is
applied only when the profile's water is on the VSMOW scale
(``EnvironmentalProfile.d18o_w_scale``, the native source); a legacy hybrid
profile, already shifted by a fixed -0.27, is used as is. The factor applied is
reported in ``CalcificationDepthResult.water_correction`` (origin in
``water_correction_source``). The optional ``water_correction`` argument of
`estimate_calcification_depth` replaces the equation's value with an explicit
algebraic adjustment (``0.0`` disables it) and is refused for already adjusted
water. ``vpdb_corr`` is
unrelated to ``d18o_corr`` (a caller-supplied, per-observation value added to
the observed carbonate). Do not conflate the two.

Estimated temperature: no legacy behavior exists to reproduce. Neither
``new_prototype.ipynb`` (the migration source for this pipeline) nor any
executable legacy code associates a temperature with the interpolated
depth, and ``Calcipy_Prototyping.ipynb``'s confirmed-non-executable
``estimate_calcification_depth`` prototype, which does not do this either.
Because interpolation methods require explicit review before
implementation, this module does not invent one:
`CalcificationDepthResult.estimated_temperature` is always ``None``. This is
a known gap, not an oversight -- flag it for review before a value is added
in a future step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import numpy.typing as npt
import xarray as xr
from scipy.interpolate import interp1d

from foramcalcipy.data import D18O_W_SCALE_VSMOW, EnvironmentalProfile
from foramcalcipy.environment import EnvironmentSource, resolve_environment, validate_environment
from foramcalcipy.equations import EquationRecord, get_equation, predict_d18o

__all__ = [
    "INVERSION_METHODS",
    "DEPTH_SELECTIONS",
    "PredictedProfile",
    "CalcificationDepthResult",
    "estimate_calcification_depth",
    "validate_water_correction",
    "WATER_SOURCE_CATALOG",
    "WATER_SOURCE_USER",
    "WATER_SOURCE_PROFILE",
    "SURFACE_WINDOW_LEVELS",
    "SURFACE_TIE_TOLERANCE",
    "SURFACE_MIN_GRADIENT",
    "SURFACE_STEP_TOLERANCE",
]


INVERSION_METHODS = ("depth_ordered", "legacy")
DEPTH_SELECTIONS = ("none", "shallowest", "deepest")

# Reference parameters of the diagnostic surface flag (module docstring,
# "Diagnostic ``surface_flag``"). Changing them changes which observations are flagged.
SURFACE_WINDOW_LEVELS = 3        # consecutive valid levels from the top (0, 10, 20 m)
SURFACE_TIE_TOLERANCE = 0.01     # permil; |r| margin of the first level over every other level
SURFACE_MIN_GRADIENT = 0.001     # permil per m; mean increase of |r| with depth across the window
SURFACE_STEP_TOLERANCE = 1e-4    # permil; 4-decimal rounding of the predicted d18o_c


@dataclass(frozen=True)
class PredictedProfile:
    """Predicted ``d18o_c`` profile at the environmental profile's depths.

    Attributes
    ----------
    d18o_c_predicted:
        `predict_d18o` output evaluated at the used cell's ``t_an``/
        ``d18o_VPDB`` profile, one value per depth level (same depth grid
        as the paired `foramcalcipy.data.EnvironmentalProfile`; not
        repeated here -- see CalcificationDepthResult.environmental_profile
        .depth). NaN is preserved wherever temperature or ``d18o_w`` was
        NaN; never filled.
    mismatch:
        ``d18o_c_predicted - observed_d18o_c`` at each depth level, per mil.
        Diagnostic-only reformulation, not the quantity the depth inversion
        actually solves -- see module docstring.
    equation_warning:
        Warning string from `predict_d18o` (e.g. an out-of-validity-range
        temperature notice); ``""`` if none.
    d18o_w_used:
        Seawater d18O (per mil) actually fed to the equation: the profile's
        ``d18o_w`` plus the equation's factor (``CalcificationDepthResult.
        water_correction``). ``None`` only for objects built by older code.
    """

    d18o_c_predicted: npt.NDArray[np.float64]
    mismatch: npt.NDArray[np.float64]
    equation_warning: str
    d18o_w_used: "npt.NDArray[np.float64] | None" = None


@dataclass(frozen=True)
class CalcificationDepthResult:
    """Result of `estimate_calcification_depth`.

    Rich enough for interactive inspection (nested `EnvironmentalProfile`/
    `PredictedProfile`) while every non-array field is a scalar suitable
    for a batch DataFrame row via `to_record`.

    Attributes
    ----------
    requested_latitude, requested_longitude:
        Coordinates as supplied by the caller.
    used_latitude, used_longitude:
        Coordinates of the grid cell actually used (see
        `EnvironmentalProfile`).
    distance_nm:
        Distance, nautical miles, from requested to used coordinates.
    species:
        Caller-supplied species label, carried through as metadata only --
        no species-to-equation mapping is implemented.
        ``None`` if not supplied.
    equation:
        The `EquationRecord` actually evaluated.
    d18o_c_measured:
        Measured calcite ``d18o_c``, per mil, exactly as supplied by the
        caller -- never modified. On whatever isotope scale the caller's
        value and the dataset's ``d18o_VPDB``/equation catalog already
        share (not converted here).
    d18o_corr:
        The explicit, caller-supplied correction actually applied (per
        mil), default ``0.0``. See module docstring, "``d18o_corr``: an
        explicit, caller-supplied correction". Not ``vpdb_corr``.
    observed_d18o_c:
        The value actually used for the vertical inversion and mismatch
        calculation: ``d18o_c_measured + d18o_corr``. ``vpdb_corr`` is not
        applied to it (it acts on the seawater, see ``water_correction``).
    estimated_depth:
        Estimated calcification depth, meters, positive downward, rounded
        to 1 decimal place (matching legacy `round(depth_interp, 1)`).
        ``NaN`` when extrapolation was rejected, when fewer than two finite
        profile points were available, or when an interpolation error
        occurred (see `insufficient_data`/`was_extrapolated`/
        `interpolation_error`).
    estimated_temperature:
        Always ``None`` in this step -- see module docstring, "Estimated
        temperature".
    is_coastal:
        Carried through from `EnvironmentalProfile.is_coastal`.
    was_extrapolated:
        ``True`` when the observed ``d18o_c`` fell outside the predicted
        profile's finite range and the interpolated depth was discarded.
    insufficient_data:
        ``True`` when fewer than two finite (predicted, depth) pairs were
        available for interpolation.
    interpolation_error:
        ``True`` when constructing or evaluating the interpolator raised an
        exception.
    diagnostics:
        Human-readable messages, in generation order: first the
        `EnvironmentalProfile` diagnostics (nearest-cell distance, coastal
        caution, missing-data notices), then the equation validity-range
        warning (if any), then the depth-inference diagnostic (if any).
    environmental_profile:
        The full `EnvironmentalProfile` used.
    predicted_profile:
        The full `PredictedProfile` computed from it.
    crossings:
        Every isolated mathematical solution of ``predicted(z) = observed``
        found between adjacent valid depth levels (transverse crossings, tangent
        contacts and boundary contacts), meters, depth-ordered, full precision.
        Reported independently of ``depth_selection``. See module docstring,
        "Depth-ordered inversion". A mathematical solution is not necessarily a
        scientifically supported calcification depth.
    flat_intervals:
        Intervals ``(z_top, z_bottom)`` over which the predicted profile equals
        the observed value exactly (two or more adjacent levels).
    n_crossings:
        ``len(crossings)``.
    solution_status:
        ``"unique"``, ``"multiple"``, ``"none"`` or ``"flat_interval"``.
    tangent_touch:
        ``True`` when at least one tangent contact is among the solutions.
    boundary_touch:
        ``True`` when at least one exact contact lies at the first/last level or
        next to a missing level (not classified as tangent or transverse).
    tangent_depths, boundary_depths:
        The depths of those contacts (all also present in ``crossings``).
    inversion_method:
        ``"depth_ordered"`` (default) or ``"legacy"`` (v0.2.1 reproduction). In
        legacy mode the solution fields above are still computed with the
        depth-ordered analysis for information, but ``estimated_depth`` is the
        v0.2.1 value.
    estimated_depth_unrounded:
        ``estimated_depth`` before rounding to 1 decimal (full computational
        precision of the selected solution). ``estimated_depth`` keeps the
        1-decimal format for compatibility with v0.2.1 outputs.
    water_correction:
        The factor ``k`` (per mil) added once to the seawater d18O before the
        equation was evaluated: ``k = -equation.vpdb_corr`` for water on the VSMOW
        scale (``environmental_profile.d18o_w_scale == "VSMOW"``), ``0.0`` for a
        legacy pre-shifted profile (already shifted by a fixed -0.27 at build
        time; nothing is applied again), or the explicit user value. Distinct
        from ``d18o_corr``, which is added to the observed carbonate. The water
        actually used is ``predicted_profile.d18o_w_used``.
    water_correction_source:
        Where ``water_correction`` came from: ``"catalog"`` (``-vpdb_corr`` of
        the equation), ``"user"`` (explicit parameter; replaces the catalog
        value) or ``"profile_already_adjusted"`` (legacy profile; nothing applied
        here). Read together with ``environmental_profile.d18o_w_scale``: a zero
        with source ``"catalog"``/``"user"`` is a real zero adjustment of raw
        VSMOW water, whereas ``"profile_already_adjusted"`` means the water
        already carried its own shift.
    depth_selection:
        ``"none"``, or the explicit policy (``"shallowest"``/``"deepest"``)
        actually applied to isolated solutions to set ``estimated_depth``.
    surface_flag:
        Diagnostic, ``False`` by default. ``True`` only for a no-solution profile
        (``solution_status == "none"``) whose observed d18O is lighter than the
        whole predicted profile, with the smallest mismatch at the surface level
        and the shallow trend required by the reference criterion (module
        docstring, "Diagnostic ``surface_flag``"). It describes the isotope
        profile; it assigns no depth, leaves ``estimated_depth`` NaN and the
        calcification depth undetermined. Ambiguous profiles (ties, flat or
        inconsistent shallow trends, gaps at the top) are not flagged.
    """

    requested_latitude: float
    requested_longitude: float
    used_latitude: float
    used_longitude: float
    distance_nm: float
    species: "str | None"
    equation: EquationRecord
    d18o_c_measured: float
    d18o_corr: float
    observed_d18o_c: float
    estimated_depth: float
    estimated_temperature: "float | None"
    is_coastal: bool
    was_extrapolated: bool
    insufficient_data: bool
    interpolation_error: bool
    diagnostics: tuple[str, ...]
    environmental_profile: EnvironmentalProfile
    predicted_profile: PredictedProfile
    crossings: tuple[float, ...] = ()
    flat_intervals: tuple[tuple[float, float], ...] = ()
    n_crossings: int = 0
    solution_status: str = "none"
    tangent_touch: bool = False
    boundary_touch: bool = False
    tangent_depths: tuple[float, ...] = ()
    boundary_depths: tuple[float, ...] = ()
    inversion_method: str = "depth_ordered"
    depth_selection: str = "none"
    estimated_depth_unrounded: float = float("nan")
    water_correction: float = 0.0
    water_correction_source: str = "catalog"
    surface_flag: bool = False

    def to_record(self) -> dict:
        """Flatten scalar fields into a dict suitable for a DataFrame row.

        Arrays and nested objects (`environmental_profile`,
        `predicted_profile`) are omitted; `diagnostics` is joined into one
        ``"; "``-separated string, mirroring the legacy ``Calcipy MSGs``
        column.
        """
        return {
            "requested_latitude": self.requested_latitude,
            "requested_longitude": self.requested_longitude,
            "used_latitude": self.used_latitude,
            "used_longitude": self.used_longitude,
            "distance_nm": self.distance_nm,
            "species": self.species,
            "equation": self.equation.eq_name,
            "d18o_c_measured": self.d18o_c_measured,
            "d18o_corr": self.d18o_corr,
            "observed_d18o_c": self.observed_d18o_c,
            "estimated_depth_m": self.estimated_depth,
            "estimated_temperature_c": self.estimated_temperature,
            "is_coastal": self.is_coastal,
            "was_extrapolated": self.was_extrapolated,
            "insufficient_data": self.insufficient_data,
            "interpolation_error": self.interpolation_error,
            "diagnostics": "; ".join(self.diagnostics),
            "solution_status": self.solution_status,
            "n_crossings": self.n_crossings,
            "crossings": "; ".join(f"{z:.1f}" for z in self.crossings),
            "flat_intervals": "; ".join(f"{a:.1f}-{b:.1f}" for a, b in self.flat_intervals),
            "tangent_touch": self.tangent_touch,
            "boundary_touch": self.boundary_touch,
            "surface_flag": self.surface_flag,
            "inversion_method": self.inversion_method,
            "depth_selection": self.depth_selection,
            "estimated_depth_unrounded": self.estimated_depth_unrounded,
            "d18o_w_scale": self.environmental_profile.d18o_w_scale,
            "water_correction": self.water_correction,
            "water_correction_source": self.water_correction_source,
            **self._environment_record(),
        }

    def _environment_record(self) -> dict:
        """Environmental-source provenance (see `foramcalcipy.environment`).

        ``environment_status`` describes data availability, not the numerical
        ``solution_status`` and not the scientific validity of the estimate.
        """
        p = self.environmental_profile
        nan = float("nan")
        t, d = p.temperature_source, p.d18o_source
        return {
            "environment_source": p.environment_source,
            "environment_status": p.environment_status,
            "temperature_source_latitude": t.cell_latitude if t else nan,
            "temperature_source_longitude": t.cell_longitude if t else nan,
            "temperature_source_distance_nm": t.distance_nm if t else nan,
            "temperature_source_resolution_deg": t.resolution_deg if t else nan,
            "temperature_edge_cell": bool(t.edge_cell) if t else False,
            "d18o_source_latitude": d.cell_latitude if d else nan,
            "d18o_source_longitude": d.cell_longitude if d else nan,
            "d18o_source_distance_nm": d.distance_nm if d else nan,
            "d18o_source_resolution_deg": d.resolution_deg if d else nan,
            "d18o_edge_cell": bool(d.edge_cell) if d else False,
            "n_levels_total": p.n_levels_total,
            "n_levels_usable": p.n_levels_usable,
            "deepest_usable_depth_m": p.deepest_usable_depth,
            "n_levels_below_box_bathymetry": p.n_levels_below_box_bathymetry,
            "temperature_source_method": t.method if t else "",
            "temperature_n_candidate_cells": t.n_candidates if t else 0,
            "temperature_tie_resolution": t.tie_resolution if t else "none",
            "temperature_candidates": "; ".join(
                f"{c.cell_latitude:.3f},{c.cell_longitude:.3f}:usable={c.n_usable_levels}"
                f"/admissible={c.n_admissible_levels}{'/excluded' if c.excluded else ''}{'/selected' if c.selected else ''}"
                for c in t.candidates) if t else "",
            **self._bathymetry_record(),
        }

    def _bathymetry_record(self) -> dict:
        """Independent ETOPO diagnostics (native source only; diagnostic, never a constraint)."""
        p = self.environmental_profile
        b = p.bathymetry
        nan = float("nan")
        if b is None:
            return {
                "bathymetry_class": "not_assessed", "bottom_depth_m": nan, "bathymetry_elevation_m": nan,
                "bathymetry_ice_caution": False, "n_levels_admissible": None, "n_levels_below_local_bottom": None,
                "acd_below_local_bottom": None, "n_solutions_below_local_bottom": None,
            }
        ocean = b.classification == "ocean"
        est = self.estimated_depth
        return {
            "bathymetry_class": b.classification,
            "bottom_depth_m": b.bottom_depth_m,
            "bathymetry_elevation_m": b.elevation_m,
            "bathymetry_ice_caution": b.ice_caution,
            "n_levels_admissible": p.n_levels_admissible,
            "n_levels_below_local_bottom": p.n_levels_below_local_bottom,
            "acd_below_local_bottom": (bool(est > b.bottom_depth_m) if ocean and np.isfinite(est) else None),
            "n_solutions_below_local_bottom": (
                int(sum(1 for z in self.crossings if z > b.bottom_depth_m)) if ocean else None),
        }


def _infer_depth(
    predicted: npt.NDArray[np.float64],
    depth: npt.NDArray[np.float64],
    observed: float,
) -> tuple[float, list[str], dict[str, bool]]:
    """Invert the predicted ``d18o_c(depth)`` profile at ``observed``.

    Reproduces ``new_prototype.ipynb`` Cell 7 verbatim (see module
    docstring): builds ``interp1d(x=predicted, y=depth, bounds_error=False,
    fill_value="extrapolate")`` over the finite-valued points only,
    evaluates it at ``observed``, then discards the result (returns
    ``NaN``) whenever ``observed`` is outside
    ``[min(predicted_valid), max(predicted_valid)]`` -- i.e. whenever the
    interpolator would have had to extrapolate.
    """
    diagnostics: list[str] = []
    flags = {"was_extrapolated": False, "insufficient_data": False, "interpolation_error": False}

    finite_mask = np.isfinite(predicted) & np.isfinite(depth)
    n_valid = int(np.count_nonzero(finite_mask))
    if n_valid < 2:
        flags["insufficient_data"] = True
        diagnostics.append(
            f"Insufficient valid profile points for interpolation "
            f"(found {n_valid}, need at least 2)."
        )
        return float("nan"), diagnostics, flags

    x_valid = predicted[finite_mask]
    y_valid = depth[finite_mask]

    try:
        interpolator = interp1d(x_valid, y_valid, bounds_error=False, fill_value="extrapolate")
        depth_estimate = float(interpolator(observed))
    except (ValueError, TypeError) as exc:
        flags["interpolation_error"] = True
        diagnostics.append(f"Interpolation error: {exc}")
        return float("nan"), diagnostics, flags

    x_min = float(np.nanmin(x_valid))
    x_max = float(np.nanmax(x_valid))
    was_extrapolated = not (x_min <= observed <= x_max)
    if was_extrapolated:
        flags["was_extrapolated"] = True
        diagnostics.append(
            f"Extrapolation rejected: observed d18o_c {observed:.3f} is outside the "
            f"predicted profile range [{x_min:.3f}, {x_max:.3f}]."
        )
        return float("nan"), diagnostics, flags

    return round(depth_estimate, 1), diagnostics, flags


def _validate_inversion_options(inversion_method: str, depth_selection: str) -> None:
    if inversion_method not in INVERSION_METHODS:
        raise ValueError(
            f"inversion_method must be one of {INVERSION_METHODS}; got {inversion_method!r}."
        )
    if depth_selection not in DEPTH_SELECTIONS:
        raise ValueError(
            f"depth_selection must be one of {DEPTH_SELECTIONS}; got {depth_selection!r}."
        )


@dataclass(frozen=True)
class _Solutions:
    crossings: tuple[float, ...]
    flat_intervals: tuple[tuple[float, float], ...]
    tangent_depths: tuple[float, ...]
    boundary_depths: tuple[float, ...]


def _find_solutions(
    predicted: npt.NDArray[np.float64],
    depth: npt.NDArray[np.float64],
    observed: float,
) -> _Solutions:
    """Depth-ordered solutions of ``predicted(z) == observed`` (see module
    docstring, "Depth-ordered inversion"). Pure function; independent of the
    row order of the inputs."""
    predicted = np.asarray(predicted, dtype=float)
    depth = np.asarray(depth, dtype=float)
    order = np.argsort(depth, kind="stable")
    z = depth[order]
    r = predicted[order] - observed
    ok = np.isfinite(r) & np.isfinite(z)
    n = len(z)

    points: list[float] = []
    tangents: list[float] = []
    boundaries: list[float] = []
    intervals: list[tuple[float, float]] = []

    i = 0
    while i < n:
        if ok[i] and r[i] == 0.0:
            j = i
            while j + 1 < n and ok[j + 1] and r[j + 1] == 0.0:
                j += 1
            if j > i:
                intervals.append((float(z[i]), float(z[j])))
            else:
                two_sided = 0 < i < n - 1 and ok[i - 1] and ok[i + 1]
                points.append(float(z[i]))
                if not two_sided:
                    boundaries.append(float(z[i]))
                elif r[i - 1] * r[i + 1] > 0.0:
                    tangents.append(float(z[i]))
            i = j + 1
        else:
            i += 1
    for i in range(n - 1):
        if ok[i] and ok[i + 1] and r[i] * r[i + 1] < 0.0:
            points.append(float(z[i] + (z[i + 1] - z[i]) * (-r[i]) / (r[i + 1] - r[i])))
    return _Solutions(
        crossings=tuple(sorted(points)),
        flat_intervals=tuple(sorted(intervals)),
        tangent_depths=tuple(sorted(tangents)),
        boundary_depths=tuple(sorted(boundaries)),
    )


def _surface_assessment(
    predicted: npt.NDArray[np.float64],
    depth: npt.NDArray[np.float64],
    observed: float,
) -> tuple[bool, str]:
    """Reference surface criterion for a profile with NO solution (module docstring,
    "Diagnostic ``surface_flag``"). Pure function; independent of the row order of
    the inputs. Returns ``(flag, reason)``; ``reason`` is ``"surface"`` when flagged,
    otherwise why not: ``no_valid_levels``, ``top_gap``,
    ``insufficient_shallow_levels``, ``residual_not_positive``,
    ``min_below_first_level``, ``tie``, ``near_flat_shallow`` or
    ``inconsistent_shallow_trend``. The caller decides that there is no solution;
    this function only reads the profile shape.
    """
    predicted = np.asarray(predicted, dtype=float)
    depth = np.asarray(depth, dtype=float)
    order = np.argsort(depth, kind="stable")
    z = depth[order]
    r = predicted[order] - observed
    ok = np.isfinite(r) & np.isfinite(z)
    k = SURFACE_WINDOW_LEVELS
    if not ok.any():
        return False, "no_valid_levels"
    if not ok[0]:
        return False, "top_gap"
    n_consecutive = int(np.argmin(ok)) if not ok.all() else len(ok)
    if n_consecutive < k or ok.sum() < 2:
        return False, "insufficient_shallow_levels"
    if not (r[ok] > 0.0).all():
        return False, "residual_not_positive"
    abs_r = np.abs(r)
    r0 = abs_r[0]
    others = abs_r[1:][ok[1:]]
    if others.min() < r0 - SURFACE_TIE_TOLERANCE:
        return False, "min_below_first_level"
    if others.min() <= r0 + SURFACE_TIE_TOLERANCE:
        return False, "tie"
    mean_gradient = (abs_r[k - 1] - r0) / (z[k - 1] - z[0])
    if mean_gradient < SURFACE_MIN_GRADIENT:
        return False, "near_flat_shallow"
    if (np.diff(abs_r[:k]) < -SURFACE_STEP_TOLERANCE).any():
        return False, "inconsistent_shallow_trend"
    return True, "surface"


def _solution_status(sol: _Solutions) -> str:
    n_points, n_flat = len(sol.crossings), len(sol.flat_intervals)
    if n_points + n_flat == 0:
        return "none"
    if n_points == 1 and n_flat == 0:
        return "unique"
    if n_points == 0 and n_flat == 1:
        return "flat_interval"
    return "multiple"


WATER_SOURCE_CATALOG = "catalog"
WATER_SOURCE_USER = "user"
WATER_SOURCE_PROFILE = "profile_already_adjusted"


def validate_water_correction(value: object) -> "float | None":
    """Return ``None`` or the explicit user adjustment as a finite float, else raise ``ValueError``."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"water_correction must be None or a finite number (per mil); got {value!r}.")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"water_correction must be finite; got {value!r}.")
    return result


def _check_water_override(profile: EnvironmentalProfile, water_correction: "float | None") -> None:
    if water_correction is not None and profile.d18o_w_scale != D18O_W_SCALE_VSMOW:
        raise ValueError(
            "water_correction was given, but the environmental profile's seawater d18O is already "
            f"adjusted ({profile.d18o_w_scale!r}: raw VSMOW water is unavailable), so an additional "
            "adjustment is refused instead of being stacked on it. Use the native environment, or omit "
            "water_correction."
        )


def _resolve_water_correction(
    eq: EquationRecord, profile: EnvironmentalProfile, water_correction: "float | None"
) -> "tuple[float, str]":
    """The single rule: algebraic adjustment ``k`` (per mil) added to the seawater d18O, and its origin.

    * water on the VSMOW scale, ``water_correction`` omitted (``None``): ``k = -eq.vpdb_corr``. The catalog
      stores the POSITIVE magnitude of the discount; Gaskell & Hull (2023), Table 1, adds the factor to
      d18O_w (0.20 -> -0.20; 0 -> no change). Source ``"catalog"``.
    * water on the VSMOW scale, explicit ``water_correction``: ``k = water_correction`` replaces the
      equation's value (``0.0`` disables the adjustment; ``-0.20`` subtracts 0.20). Source ``"user"``.
    * legacy profile (hybrid ``d18o_VPDB``, already shifted by a fixed -0.27 at build time): used as is,
      ``k = 0.0``, source ``"profile_already_adjusted"``; an explicit value is refused.

    ``-0.0`` is normalised to ``0.0``.
    """
    _check_water_override(profile, water_correction)
    if profile.d18o_w_scale != D18O_W_SCALE_VSMOW:
        return 0.0, WATER_SOURCE_PROFILE
    if water_correction is None:
        return 0.0 - float(eq.vpdb_corr), WATER_SOURCE_CATALOG
    return 0.0 + float(water_correction), WATER_SOURCE_USER


def _result_from_profile(
    profile: EnvironmentalProfile,
    eq: EquationRecord,
    d18o_c: float,
    d18o_corr: float,
    *,
    species: "str | None" = None,
    inversion_method: str = "depth_ordered",
    depth_selection: str = "none",
    water_correction: "float | None" = None,
) -> CalcificationDepthResult:
    """Shared post-profile calculation (private).

    Everything `estimate_calcification_depth` does after the environmental
    profile and equation have been resolved: `predict_d18o`, ``d18o_corr``
    application, vertical inversion and result assembly. Used unchanged by
    `estimate_calcification_depth` and `foramcalcipy.compare.
    compare_equations`, so both follow one calculation procedure. ``d18o_c``
    and ``d18o_corr`` must already be validated as finite.
    """
    _validate_inversion_options(inversion_method, depth_selection)
    d18o_c_used = d18o_c + d18o_corr

    water_correction, water_source = _resolve_water_correction(eq, profile, water_correction)
    d18o_w_used = np.asarray(profile.d18o_w, dtype=float) + water_correction
    prediction = predict_d18o(eq, profile.temperature, d18o_w_used)
    predicted = np.atleast_1d(np.asarray(prediction.value, dtype=float))
    mismatch = predicted - d18o_c_used

    legacy_depth, depth_diagnostics, flags = _infer_depth(predicted, profile.depth, d18o_c_used)
    solutions = _find_solutions(predicted, profile.depth, d18o_c_used)
    status = _solution_status(solutions)

    selection_applied = "none"
    depth_unrounded = float("nan")
    if flags["insufficient_data"] or flags["interpolation_error"]:
        status = "none"
        solutions = _Solutions((), (), (), ())
    elif flags["was_extrapolated"]:
        status = "none"
    if inversion_method == "legacy":
        depth_estimate = legacy_depth
        depth_unrounded = legacy_depth  # v0.2.1 only ever produced the rounded value
    else:
        depth_estimate = float("nan")
        if status == "unique":
            depth_unrounded = solutions.crossings[0]
            depth_estimate = round(depth_unrounded, 1)
        elif status != "none" and solutions.crossings and depth_selection != "none":
            chosen = solutions.crossings[0 if depth_selection == "shallowest" else -1]
            depth_unrounded = chosen
            depth_estimate = round(chosen, 1)
            selection_applied = depth_selection
            depth_diagnostics = [
                *depth_diagnostics,
                f"Explicit depth_selection={depth_selection!r} applied to "
                f"{len(solutions.crossings)} isolated solution(s); all solutions are reported "
                "in 'crossings'."
                + (" Flat intervals were not considered by the selection." if solutions.flat_intervals else ""),
            ]
        elif status in ("multiple", "flat_interval"):
            depth_diagnostics = [
                *depth_diagnostics,
                f"No single depth reported: {len(solutions.crossings)} isolated solution(s) and "
                f"{len(solutions.flat_intervals)} flat interval(s) satisfy the observation "
                "(see 'crossings' / 'flat_intervals'; select explicitly with depth_selection).",
            ]
    if status != "none" and solutions.tangent_depths:
        depth_diagnostics = [
            *depth_diagnostics,
            "Tangent contact(s) at " + ", ".join(f"{z:.1f}" for z in solutions.tangent_depths) + " m.",
        ]
    if status != "none" and solutions.boundary_depths:
        depth_diagnostics = [
            *depth_diagnostics,
            "Boundary contact(s) (profile edge or next to a missing level) at "
            + ", ".join(f"{z:.1f}" for z in solutions.boundary_depths) + " m.",
        ]

    # Diagnostic only: read after the solution set is final; changes no depth, status or message.
    surface_flag = False
    if (status == "none" and not solutions.crossings and not solutions.flat_intervals
            and not flags["insufficient_data"] and not flags["interpolation_error"]):
        surface_flag, _ = _surface_assessment(predicted, profile.depth, d18o_c_used)

    diagnostics: list[str] = list(profile.diagnostics)
    if prediction.warning:
        diagnostics.append(prediction.warning)
    diagnostics.extend(depth_diagnostics)

    predicted_profile = PredictedProfile(
        d18o_c_predicted=predicted,
        mismatch=mismatch,
        equation_warning=prediction.warning,
        d18o_w_used=d18o_w_used,
    )

    return CalcificationDepthResult(
        requested_latitude=profile.requested_latitude,
        requested_longitude=profile.requested_longitude,
        used_latitude=profile.used_latitude,
        used_longitude=profile.used_longitude,
        distance_nm=profile.distance_nm,
        species=species,
        equation=eq,
        d18o_c_measured=d18o_c,
        d18o_corr=d18o_corr,
        observed_d18o_c=d18o_c_used,
        estimated_depth=depth_estimate,
        estimated_temperature=None,
        is_coastal=profile.is_coastal,
        was_extrapolated=flags["was_extrapolated"],
        insufficient_data=flags["insufficient_data"],
        interpolation_error=flags["interpolation_error"],
        diagnostics=tuple(diagnostics),
        environmental_profile=profile,
        predicted_profile=predicted_profile,
        crossings=solutions.crossings,
        flat_intervals=solutions.flat_intervals,
        n_crossings=len(solutions.crossings),
        solution_status=status,
        tangent_touch=bool(solutions.tangent_depths),
        boundary_touch=bool(solutions.boundary_depths),
        tangent_depths=solutions.tangent_depths,
        boundary_depths=solutions.boundary_depths,
        inversion_method=inversion_method,
        depth_selection=selection_applied,
        estimated_depth_unrounded=depth_unrounded,
        water_correction=water_correction,
        water_correction_source=water_source,
        surface_flag=bool(surface_flag),
    )


def estimate_calcification_depth(
    dataset: "xr.Dataset | EnvironmentSource | None",
    latitude: float,
    longitude: float,
    d18o_c: float,
    equation: "EquationRecord | str",
    *,
    species: "str | None" = None,
    catalog: "Sequence[EquationRecord] | None" = None,
    d18o_corr: float = 0.0,
    inversion_method: str = "depth_ordered",
    depth_selection: str = "none",
    environment: "str | EnvironmentSource | None" = None,
    water_correction: "float | None" = None,
) -> CalcificationDepthResult:
    """Estimate calcification depth for one observation.

    Reproduces the legacy per-row pipeline (see module docstring):
    `get_environmental_profile` -> `predict_d18o` -> vertical inversion with
    rejected extrapolation. This is the unit operation `foramcalcipy.batch.
    estimate_batch` calls once per row; nothing here depends on being
    called only once, and a future interactive frontend is expected to call
    it exactly the same way.

    Parameters
    ----------
    dataset:
        ``None`` for the default native environment (which reads the original
        GISS, WOA23 and ETOPO products and never opens a runtime dataset), the
        hybrid v0.2.1 runtime dataset from `foramcalcipy.load_runtime_dataset`
        (then ``environment="hybrid_v0.2.1"`` must be explicit; a dataset with
        ``environment=None`` raises ``ValueError``), or an already built
        `foramcalcipy.environment.EnvironmentSource`.
    latitude, longitude:
        Requested coordinates; validated by the environmental source.
    d18o_c:
        Measured calcite ``d18o_c``, per mil, exactly as supplied by the
        caller. Must be finite. Never converted; see
        `CalcificationDepthResult.d18o_c_measured`.
    equation:
        An `EquationRecord`, or an ``eq_name`` string resolved via
        `foramcalcipy.get_equation`.
    species:
        Optional species label, carried through as metadata only. No
        species-to-equation mapping is implemented.
    catalog:
        Optional pre-loaded equation catalog, forwarded to `get_equation`
        when ``equation`` is a string. Ignored when ``equation`` is already
        an `EquationRecord`.
    d18o_corr:
        Optional explicit correction (per mil), added once to ``d18o_c``
        before the vertical inversion: ``d18o_c_used = d18o_c + d18o_corr``.
        Defaults to ``0.0`` (no correction), reproducing prior behavior
        exactly. This is not ``vpdb_corr`` -- see module docstring,
        "``d18o_corr``: an explicit, caller-supplied correction".

    inversion_method:
        ``"depth_ordered"`` (default): all solutions between adjacent valid
        depth levels are found and reported (module docstring, "Depth-ordered
        inversion"). ``"legacy"``: reproduces the v0.2.1 ``interp1d`` inversion
        exactly, for reproducibility.
    depth_selection:
        ``"none"`` (default), ``"shallowest"`` or ``"deepest"``. With ``"none"``
        ``estimated_depth`` is NaN whenever there is more than one solution or a
        flat interval. The explicit policies choose among isolated solutions
        only (never flat intervals) and do not hide any solution in
        ``crossings``. Ignored by ``inversion_method="legacy"``.
    environment:
        Execution-level choice of environmental data source (not a
        ``Calcipy_kwargs`` key): ``"native_woa23_giss"`` (GISS 1 degree d18O +
        WOA23 0.25 degree temperature, each on its own grid; needs the
        environmental data, installed with ``foramcalcipy-data install``, see
        ``docs/environment_data.md``), ``"hybrid_v0.2.1"`` (the v0.2.1 hybrid
        dataset, with ``inversion_method="legacy"`` for exact historical
        reproduction), an `EnvironmentSource` instance, or ``None`` (the
        default since v0.3.0: ``"native_woa23_giss"``). The inversion never
        interpolates environmental data.
    water_correction:
        Optional algebraic adjustment (per mil) ADDED to the seawater d18O (VSMOW)
        before the equation is evaluated. ``None`` (default): the equation's own
        catalog value, ``-vpdb_corr``. ``0.0``: no adjustment. ``-0.20``: subtracts
        0.20 per mil. An explicit value replaces the equation's value for this
        call; it is never added to it. Water that already arrives adjusted (the
        legacy hybrid profile) is used as is and an explicit value is refused with
        ``ValueError`` (the raw water is unavailable). Independent of ``d18o_corr``.

    Returns
    -------
    CalcificationDepthResult

    Raises
    ------
    ValueError
        If ``d18o_c`` or ``d18o_corr`` is not finite, or ``inversion_method`` /
        ``depth_selection`` is not a supported value.
    foramcalcipy.CoordinateError
        If ``latitude``/``longitude`` is out of range.
    foramcalcipy.RuntimeDatasetError
        If ``dataset`` is structurally invalid or has no valid ocean cell.
    foramcalcipy.EquationNotFoundError
        If ``equation`` is a string not present in the catalog.
    ZeroDivisionError, ValueError
        Propagated from `predict_d18o` for a zero linear coefficient or a
        negative quadratic discriminant, respectively.
    """
    if not np.isfinite(d18o_c):
        raise ValueError(f"d18o_c must be a finite value; got {d18o_c!r}.")
    if not np.isfinite(d18o_corr):
        raise ValueError(f"d18o_corr must be a finite value; got {d18o_corr!r}.")
    water_correction = validate_water_correction(water_correction)

    validate_environment(environment)
    profile = resolve_environment(dataset, environment).profile(latitude, longitude)
    eq = equation if isinstance(equation, EquationRecord) else get_equation(equation, catalog)

    return _result_from_profile(
        profile, eq, float(d18o_c), float(d18o_corr), species=species,
        inversion_method=inversion_method, depth_selection=depth_selection,
        water_correction=water_correction,
    )
