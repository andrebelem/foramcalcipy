"""Multi-equation comparison for one observation.

`compare_equations` evaluates several equations against one location and one
observed ``d18o_c``. The environmental profile is retrieved **once** (via
`foramcalcipy.data.get_environmental_profile`) and reused for every equation;
each equation is then processed by the same private post-profile procedure
that `foramcalcipy.estimate_calcification_depth` uses, so a single-equation
comparison is numerically identical to the single-equation call. No new
scientific behavior is introduced here: no isotope-scale conversion,
interpolation, temperature estimation or depth criterion.

Errors are isolated per equation: an equation that cannot be evaluated (zero
linear coefficient, negative quadratic discriminant, unknown name) yields an
outcome with ``status="error"`` and the message; the others are unaffected.
Errors that concern the whole observation (invalid coordinates, non-finite
``d18o_c``/``d18o_corr``, invalid dataset) are raised, exactly as in
`estimate_calcification_depth`.

Isotope scales: ``d18o_c`` is per mil on the scale of the runtime dataset's
``d18o_VPDB``; ``d18o_corr`` (per mil) is added once to it. Each equation's
``vpdb_corr`` is applied once to the seawater d18O (``k = -vpdb_corr``, see
`foramcalcipy.core`), exactly as in `estimate_calcification_depth`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import xarray as xr

from foramcalcipy.core import (
    CalcificationDepthResult,
    _check_water_override,
    _result_from_profile,
    _validate_inversion_options,
    validate_water_correction,
)
from foramcalcipy.data import EnvironmentalProfile
from foramcalcipy.environment import EnvironmentSource, resolve_environment, validate_environment
from foramcalcipy.equations import EquationRecord, get_equation

__all__ = [
    "STATUS_OK",
    "STATUS_EXTRAPOLATION_REJECTED",
    "STATUS_INSUFFICIENT_DATA",
    "STATUS_INTERPOLATION_ERROR",
    "STATUS_MULTIPLE_SOLUTIONS",
    "STATUS_FLAT_INTERVAL",
    "STATUS_ENVIRONMENT_UNAVAILABLE",
    "STATUS_ERROR",
    "EquationOutcome",
    "ComparisonResult",
    "compare_equations",
]

STATUS_OK = "ok"
STATUS_EXTRAPOLATION_REJECTED = "extrapolation rejected"
STATUS_INSUFFICIENT_DATA = "insufficient data"
STATUS_INTERPOLATION_ERROR = "interpolation error"
STATUS_MULTIPLE_SOLUTIONS = "multiple solutions"
STATUS_FLAT_INTERVAL = "flat interval"
STATUS_ENVIRONMENT_UNAVAILABLE = "environmental data unavailable"
STATUS_ERROR = "error"


@dataclass(frozen=True)
class EquationOutcome:
    """Outcome of one equation within a comparison.

    Attributes
    ----------
    equation:
        The `EquationRecord` evaluated; ``None`` only if a name string could
        not be resolved (then ``status == "error"``).
    requested:
        The equation as requested by the caller (record or name string).
    status:
        One of the ``STATUS_*`` constants.
    message:
        ``""`` for a clean ``ok``; otherwise the exception text (``error``)
        or the joined diagnostics of the result.
    result:
        The full `CalcificationDepthResult` (sharing the comparison's single
        `EnvironmentalProfile`); ``None`` when ``status == "error"``.
    """

    equation: "EquationRecord | None"
    requested: "EquationRecord | str"
    status: str
    message: str
    result: "CalcificationDepthResult | None"


@dataclass(frozen=True)
class ComparisonResult:
    """Environmental profile (retrieved once) plus one outcome per equation,
    in the order requested."""

    profile: EnvironmentalProfile
    d18o_c_measured: float
    d18o_corr: float
    observed_d18o_c: float
    outcomes: tuple[EquationOutcome, ...]


def _status_of(result: CalcificationDepthResult) -> str:
    if result.environmental_profile.environment_status in ("no_d18o", "no_temperature"):
        return STATUS_ENVIRONMENT_UNAVAILABLE
    if result.interpolation_error:
        return STATUS_INTERPOLATION_ERROR
    if result.insufficient_data:
        return STATUS_INSUFFICIENT_DATA
    if result.was_extrapolated:
        return STATUS_EXTRAPOLATION_REJECTED
    if result.solution_status == "multiple" and result.estimated_depth != result.estimated_depth:
        return STATUS_MULTIPLE_SOLUTIONS
    if result.solution_status == "flat_interval":
        return STATUS_FLAT_INTERVAL
    return STATUS_OK


def compare_equations(
    dataset: "xr.Dataset | EnvironmentSource | None",
    latitude: float,
    longitude: float,
    d18o_c: float,
    equations: "Sequence[EquationRecord | str]",
    *,
    species: "str | None" = None,
    catalog: "Sequence[EquationRecord] | None" = None,
    d18o_corr: float = 0.0,
    inversion_method: str = "depth_ordered",
    depth_selection: str = "none",
    environment: "str | EnvironmentSource | None" = None,
    water_correction: "float | None" = None,
) -> ComparisonResult:
    """Evaluate several equations against one observation.

    Parameters mirror `estimate_calcification_depth`; ``equations`` is a
    sequence of `EquationRecord` (official or from `create_equation`) or
    ``eq_name`` strings resolved against ``catalog``. ``d18o_c`` is per mil
    (VPDB), ``d18o_corr`` per mil is added once to it; each equation's own
    ``vpdb_corr`` acts on the seawater d18O, once, inside the shared calculation. ``inversion_method`` / ``depth_selection``
    are the execution-level options of `estimate_calcification_depth`, applied
    identically to every equation. ``water_correction`` (per mil, added to the
    seawater d18O) defaults to ``None``: each equation then uses its OWN catalog
    value (``-vpdb_corr``); an explicit number (``0.0`` = no adjustment) replaces it
    for EVERY equation of the comparison, and is refused (``ValueError``) when the
    profile's water is already adjusted (legacy hybrid). ``environment`` selects the environmental
    source exactly as in `estimate_calcification_depth` (the profile is still
    retrieved once).

    Raises
    ------
    ValueError
        If ``d18o_c`` or ``d18o_corr`` is not finite.
    foramcalcipy.CoordinateError, foramcalcipy.RuntimeDatasetError
        As in `estimate_calcification_depth`.
    """
    if not np.isfinite(d18o_c):
        raise ValueError(f"d18o_c must be a finite value; got {d18o_c!r}.")
    if not np.isfinite(d18o_corr):
        raise ValueError(f"d18o_corr must be a finite value; got {d18o_corr!r}.")
    _validate_inversion_options(inversion_method, depth_selection)
    water_correction = validate_water_correction(water_correction)
    validate_environment(environment)

    profile = resolve_environment(dataset, environment).profile(latitude, longitude)
    _check_water_override(profile, water_correction)

    outcomes: list[EquationOutcome] = []
    for requested in equations:
        try:
            eq = (
                requested
                if isinstance(requested, EquationRecord)
                else get_equation(requested, catalog)
            )
        except KeyError as exc:
            outcomes.append(EquationOutcome(None, requested, STATUS_ERROR, exc.args[0], None))
            continue
        try:
            result = _result_from_profile(
                profile, eq, float(d18o_c), float(d18o_corr), species=species,
                inversion_method=inversion_method, depth_selection=depth_selection,
                water_correction=water_correction,
            )
        except (ValueError, ZeroDivisionError) as exc:
            outcomes.append(EquationOutcome(eq, requested, STATUS_ERROR, str(exc), None))
            continue
        status = _status_of(result)
        message = "; ".join(result.diagnostics)
        outcomes.append(EquationOutcome(eq, requested, status, message, result))

    return ComparisonResult(
        profile=profile,
        d18o_c_measured=float(d18o_c),
        d18o_corr=float(d18o_corr),
        observed_d18o_c=float(d18o_c) + float(d18o_corr),
        outcomes=tuple(outcomes),
    )
