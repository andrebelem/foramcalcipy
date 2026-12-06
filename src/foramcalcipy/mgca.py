"""Mg/Ca calibration catalog and thermometry (prototype scope).

This module is independent of the isotopic catalog (`foramcalcipy.equations`) and of
Streamlit. It reads ``catalog/foramcalcipy_mgca_equations.csv`` -- a catalog that is
**under scientific review** -- and implements, for the exponential form

    Mg/Ca = B * exp(A * T)        (Mg/Ca in mmol/mol, T in degC)

the temperature ``T = ln(Mg/Ca / B) / A`` and the search for the depths at which a
temperature profile ``T(z)`` equals that temperature.

Prototype scope (not a scientific approval of any calibration): a depth search is
enabled only for calibrations whose ``temperature_target`` is
``calcification_temperature_d18o``. For SST, culture and mixed-reference calibrations
the temperature and its target are reported and the depth is unavailable, because
comparing those temperatures with a water-column profile has a different meaning.

Depth search: every solution of ``T(z) == T_est`` is reported -- isolated crossings
(linear interpolation between adjacent *valid* levels, never across a gap), and
isothermal stretches equal to ``T_est`` (to ``ISOTHERMAL_TOLERANCE_C``) as intervals.
Nothing is averaged and no solution is chosen automatically: ``estimated_depth`` is set
only when the solution is a single crossing.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Sequence

import numpy as np
import numpy.typing as npt

from foramcalcipy.core import _find_solutions, _solution_status
from foramcalcipy.data import EnvironmentalProfile
from foramcalcipy.environment import resolve_environment, validate_environment

__all__ = [
    "MgCaCalibration",
    "MgCaDepthResult",
    "MgCaCatalogError",
    "MgCaCalibrationNotFoundError",
    "DEPTH_ENABLED_TARGET",
    "TEMPERATURE_TARGET_LABELS",
    "load_mgca_catalog",
    "get_mgca_calibration",
    "select_mgca_calibrations",
    "mgca_to_temperature",
    "find_temperature_solutions",
    "temperature_cell",
    "estimate_mgca_depth_from_profile",
    "estimate_mgca_depth",
]

_ENCODING = "utf-8-sig"
_RESOURCE = ("catalog", "foramcalcipy_mgca_equations.csv")
_REQUIRED_COLUMNS = (
    "calibration_id", "equation_type", "taxon_as_published", "size_min_um", "size_max_um",
    "coefficient_b", "coefficient_a", "fit_method", "mgca_unit", "temperature_unit",
    "temperature_target", "reference",
)

DEPTH_ENABLED_TARGET = "calcification_temperature_d18o"
TEMPERATURE_TARGET_LABELS = {
    "calcification_temperature_d18o": "calcification temperature (from d18O)",
    "sea_surface_temperature": "sea-surface temperature (SST)",
    "culture_temperature": "culture temperature",
    "mixed_temperature_reference": "mixed temperature reference",
}
# Numerical tolerance (degC) for "this level equals the estimated temperature".
ISOTHERMAL_TOLERANCE_C = 1e-9


class MgCaCatalogError(ValueError):
    """The Mg/Ca catalog CSV is structurally invalid."""


class MgCaCalibrationNotFoundError(KeyError):
    """A ``calibration_id`` is not present in the Mg/Ca catalog."""


@dataclass(frozen=True)
class MgCaCalibration:
    """One row of the Mg/Ca catalog (``Mg/Ca = B * exp(A * T)``)."""

    calibration_id: str
    taxon: str
    size_min_um: "float | None"
    size_max_um: "float | None"
    b: float
    a: float
    fit_method: str
    temperature_target: str
    reference: str
    temperature_min_c: "float | None"
    temperature_max_c: "float | None"
    source_role: str
    review_notes: str

    @property
    def size_label(self) -> str:
        if self.size_min_um is None or self.size_max_um is None:
            return "size fraction not specified"
        return f"{self.size_min_um:g}-{self.size_max_um:g} um"

    @property
    def target_label(self) -> str:
        return TEMPERATURE_TARGET_LABELS.get(self.temperature_target, self.temperature_target)

    @property
    def fit_variant(self) -> str:
        """Human-readable A treatment: fitted vs fixed exponent."""
        if self.fit_method == "fixed_exponent":
            return f"A fixed ({self.a:g})"
        if self.fit_method.startswith("geometric_mean"):
            return f"A fitted ({self.a:g})"
        return f"{self.fit_method.replace('_', ' ')} (A = {self.a:g})"

    @property
    def depth_enabled(self) -> bool:
        return self.temperature_target == DEPTH_ENABLED_TARGET

    @property
    def label(self) -> str:
        return (f"{self.taxon} | {self.size_label} | {self.reference} | "
                f"{self.target_label} | {self.fit_variant}")


@dataclass(frozen=True)
class MgCaDepthResult:
    """Result of one Mg/Ca calculation, independent of any d18O result.

    ``depth_enabled`` False means the depth search was not run (``depth_message`` says
    why); ``crossings``/``flat_intervals`` are then empty and ``solution_status`` is
    ``"depth_unavailable"``. Otherwise ``solution_status`` is ``none``, ``unique``,
    ``flat_interval`` or ``multiple`` (numerical statements, not validity statements).
    ``estimated_depth`` is NaN unless there is exactly one crossing.
    """

    calibration: MgCaCalibration
    mgca: float
    temperature_c: float
    temperature_target: str
    depth_enabled: bool
    depth_message: str
    solution_status: str
    crossings: "tuple[float, ...]"
    flat_intervals: "tuple[tuple[float, float], ...]"
    estimated_depth: float
    environmental_profile: "EnvironmentalProfile | None"
    out_of_calibration_range: bool
    warnings: "tuple[str, ...]"


def _opt_float(raw: str) -> "float | None":
    raw = (raw or "").strip()
    return float(raw) if raw else None


def load_mgca_catalog(csv_path: "str | Path | None" = None) -> "tuple[MgCaCalibration, ...]":
    """Load the Mg/Ca catalog (packaged resource by default). Duplicate IDs, a missing
    column, a non-exponential or non mmol/mol-degC row, or an invalid coefficient raise
    `MgCaCatalogError`."""
    if csv_path is None:
        res = resources.files("foramcalcipy")
        for part in _RESOURCE:
            res = res / part
        text = res.read_bytes().decode(_ENCODING)
    else:
        text = Path(csv_path).read_bytes().decode(_ENCODING)
    reader = csv.DictReader(text.splitlines())
    missing = [c for c in _REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise MgCaCatalogError(f"Mg/Ca catalog is missing columns: {missing}.")
    out: list[MgCaCalibration] = []
    seen: set[str] = set()
    for line_no, row in enumerate(reader, start=2):
        cid = (row["calibration_id"] or "").strip()
        if not cid:
            raise MgCaCatalogError(f"Row {line_no}: blank calibration_id.")
        if cid in seen:
            raise MgCaCatalogError(f"Row {line_no}: duplicate calibration_id {cid!r}.")
        seen.add(cid)
        if row["equation_type"].strip() != "exponential":
            raise MgCaCatalogError(f"{cid}: unsupported equation_type {row['equation_type']!r}.")
        if row["mgca_unit"].strip() != "mmol/mol" or row["temperature_unit"].strip() != "degC":
            raise MgCaCatalogError(f"{cid}: units must be mmol/mol and degC.")
        try:
            a, b = float(row["coefficient_a"]), float(row["coefficient_b"])
            size_min, size_max = _opt_float(row["size_min_um"]), _opt_float(row["size_max_um"])
            t_min, t_max = _opt_float(row["temperature_min_c"]), _opt_float(row["temperature_max_c"])
        except ValueError as exc:
            raise MgCaCatalogError(f"{cid}: non-numeric field ({exc}).") from None
        if not (math.isfinite(a) and a != 0.0 and math.isfinite(b) and b > 0.0):
            raise MgCaCatalogError(f"{cid}: need finite A != 0 and finite B > 0 (A={a}, B={b}).")
        out.append(MgCaCalibration(
            calibration_id=cid, taxon=row["taxon_as_published"].strip(),
            size_min_um=size_min, size_max_um=size_max, b=b, a=a,
            fit_method=row["fit_method"].strip(),
            temperature_target=row["temperature_target"].strip(),
            reference=row["reference"].strip(),
            temperature_min_c=t_min, temperature_max_c=t_max,
            source_role=(row.get("source_role") or "").strip(),
            review_notes=(row.get("review_notes") or "").strip(),
        ))
    if not out:
        raise MgCaCatalogError("Mg/Ca catalog has no rows.")
    return tuple(out)


def get_mgca_calibration(
    calibration_id: str, catalog: "Sequence[MgCaCalibration] | None" = None,
) -> MgCaCalibration:
    """Select one calibration by ``calibration_id`` (exact match)."""
    for cal in (load_mgca_catalog() if catalog is None else catalog):
        if cal.calibration_id == calibration_id:
            return cal
    raise MgCaCalibrationNotFoundError(calibration_id)


def select_mgca_calibrations(
    catalog: "Sequence[MgCaCalibration]",
    taxon: str,
    size_fraction: "tuple[float, float] | None" = None,
) -> "tuple[MgCaCalibration, ...]":
    """Calibrations for ``taxon`` (exact catalog label). With ``size_fraction`` (min, max in
    um) only calibrations of exactly that fraction are returned: calibrations without a
    size fraction are never substituted, so an empty result means "no match". With
    ``None`` (fraction unknown) every calibration of the taxon is returned."""
    rows = [c for c in catalog if c.taxon == taxon]
    if size_fraction is not None:
        rows = [c for c in rows if (c.size_min_um, c.size_max_um) == tuple(size_fraction)]
    return tuple(rows)


def mgca_to_temperature(mgca: float, calibration: MgCaCalibration) -> float:
    """``T = ln(Mg/Ca / B) / A`` in degC. ``mgca`` must be finite and > 0."""
    try:
        value = float(mgca)
    except (TypeError, ValueError):
        raise ValueError(f"Mg/Ca must be a number (mmol/mol); got {mgca!r}.") from None
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"Mg/Ca must be finite and > 0 mmol/mol; got {mgca!r}.")
    if not (math.isfinite(calibration.a) and calibration.a != 0.0
            and math.isfinite(calibration.b) and calibration.b > 0.0):
        raise ValueError(f"Invalid coefficients in {calibration.calibration_id}.")
    return math.log(value / calibration.b) / calibration.a


def find_temperature_solutions(
    temperature: npt.ArrayLike, depth: npt.ArrayLike, target_c: float,
) -> "tuple[tuple[float, ...], tuple[tuple[float, float], ...]]":
    """Depths (m) where ``temperature(depth) == target_c``: ``(crossings, flat_intervals)``.
    Reuses the depth-ordered search of `foramcalcipy.core`; levels with NaN temperature
    are gaps and are never interpolated across."""
    t = np.asarray(temperature, dtype=float).copy()
    t[np.abs(t - target_c) <= ISOTHERMAL_TOLERANCE_C] = target_c
    sol = _find_solutions(t, np.asarray(depth, dtype=float), float(target_c))
    return sol.crossings, sol.flat_intervals


def temperature_cell(profile: EnvironmentalProfile) -> "tuple[float, float, str]":
    """(latitude, longitude, description) of the cell whose temperature profile is used.
    Native source: the WOA23 box; hybrid source: the single used cell."""
    t = getattr(profile, "temperature_source", None)
    if t is not None:
        return (t.cell_latitude, t.cell_longitude,
                f"{t.product}, {t.resolution_deg:g} deg box, {t.method}")
    return (profile.used_latitude, profile.used_longitude, "hybrid runtime cell (selected by valid d18O)")


def estimate_mgca_depth_from_profile(
    profile: EnvironmentalProfile, mgca: float, calibration: MgCaCalibration,
) -> MgCaDepthResult:
    """Mg/Ca thermometry and (when enabled) depth search against ``profile``."""
    temp = mgca_to_temperature(mgca, calibration)
    warnings: list[str] = []
    out_of_range = False
    lo, hi = calibration.temperature_min_c, calibration.temperature_max_c
    if (lo is not None and temp < lo) or (hi is not None and temp > hi):
        out_of_range = True
        warnings.append(f"Estimated temperature {temp:.2f} degC is outside the calibration "
                        f"range [{lo}, {hi}] degC.")
    base = dict(
        calibration=calibration, mgca=float(mgca), temperature_c=temp,
        temperature_target=calibration.temperature_target,
        environmental_profile=profile, out_of_calibration_range=out_of_range,
    )
    if not calibration.depth_enabled:
        return MgCaDepthResult(
            **base, depth_enabled=False,
            depth_message=(f"Depth search unavailable: this calibration targets "
                           f"{calibration.target_label}, not a calcification temperature."),
            solution_status="depth_unavailable", crossings=(), flat_intervals=(),
            estimated_depth=float("nan"), warnings=tuple(warnings),
        )
    t_arr, z_arr = np.asarray(profile.temperature, float), np.asarray(profile.depth, float)
    if int((np.isfinite(t_arr) & np.isfinite(z_arr)).sum()) < 2:
        return MgCaDepthResult(
            **base, depth_enabled=True,
            depth_message="Temperature profile unavailable: fewer than 2 valid levels at the selected cell.",
            solution_status="no_temperature_profile", crossings=(), flat_intervals=(),
            estimated_depth=float("nan"), warnings=tuple(warnings),
        )
    crossings, flats = find_temperature_solutions(t_arr, z_arr, temp)
    status = _solution_status(_SolutionsView(crossings, flats))
    depth = crossings[0] if status == "unique" else float("nan")
    return MgCaDepthResult(
        **base, depth_enabled=True, depth_message="", solution_status=status,
        crossings=crossings, flat_intervals=flats, estimated_depth=float(depth),
        warnings=tuple(warnings),
    )


@dataclass(frozen=True)
class _SolutionsView:
    crossings: "tuple[float, ...]"
    flat_intervals: "tuple[tuple[float, float], ...]"


def estimate_mgca_depth(
    dataset, latitude: float, longitude: float, mgca: float, calibration: "MgCaCalibration | str",
    *, catalog: "Sequence[MgCaCalibration] | None" = None,
    environment: "str | None" = None,
) -> MgCaDepthResult:
    """Fetch the environmental profile (same source/cell selection as the d18O workflow)
    and run `estimate_mgca_depth_from_profile`. ``calibration`` may be a
    ``calibration_id``."""
    cal = (calibration if isinstance(calibration, MgCaCalibration)
           else get_mgca_calibration(calibration, catalog))
    validate_environment(environment)
    profile = resolve_environment(dataset, environment).profile(latitude, longitude)
    return estimate_mgca_depth_from_profile(profile, mgca, cal)
