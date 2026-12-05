"""Tabular batch processing: ``sample x equation`` rows over a DataFrame.

This module implements ForamCalcipy's second primary usage mode: given a table where each
row is one ``sample x equation`` combination, run the existing row-level
pipeline, `foramcalcipy.core.estimate_calcification_depth`, once per row and
return an enriched DataFrame. The future interactive web frontend is the
other primary mode; both call `estimate_calcification_depth` the same way,
so this module owns no scientific logic of its own -- no equation
evaluation, no environmental-profile lookup, no interpolation. It only:

1. reads/validates the expected input columns;
2. resolves the equation identifier and ``Calcipy_kwargs`` text per row;
3. calls `estimate_calcification_depth` once per row;
4. flattens each `foramcalcipy.core.CalcificationDepthResult` via
   `CalcificationDepthResult.to_record` into an output row;
5. keeps every row -- including ones that fail -- so one bad row never
   aborts the batch (see "Row-level error handling" below).

Input format
------------------------------------------------------------------------
The expected columns match the historical ``Example_calcipy.xlsx``
layout verbatim, and are centralized as the ``COLUMN_*`` constants below.
Columns are never silently renamed. `COLUMN_LATITUDE`, `COLUMN_LONGITUDE`,
`COLUMN_D18O_C`, and `COLUMN_EQUATION` are required; `COLUMN_ID` and
`COLUMN_SPECIES` are optional metadata (carried through, or passed to
`estimate_calcification_depth` as ``species``, but never used to look up an
equation -- see "Equation selection" below); `COLUMN_KWARGS` is optional
and may be absent, empty, or ``NaN``.

Equation selection
------------------------------------------------------------------------
The equation is selected *exclusively* from `COLUMN_EQUATION` (the
``Calcipy`` column), by exact ``eq_name`` (trimmed, case-insensitive
lookup, same as `foramcalcipy.get_equation`). There is no species-to
-equation mapping here or anywhere else in ForamCalcipy. Two rows for the same sample with
two different `COLUMN_EQUATION` values are two independent combinations,
each producing its own result row -- this is the only supported way to
compare multiple equations for one sample; there is no multi-equation
syntax within a single cell.

Passing a pre-built `foramcalcipy.equations.EquationRecord` catalog is
still fully supported via the ``catalog`` parameter (including catalogs
containing caller-defined records, not only the packaged default) --
`estimate_batch` does not restrict lookup to the packaged catalog.

``Calcipy_kwargs`` and ``d18o_corr``
------------------------------------------------------------------------
`parse_calcipy_kwargs` parses the historical ``Calcipy_kwargs`` free-text
column (e.g. ``"{d18o_corr=-0.2}"``) into a plain ``dict``, without
``eval()``: optional surrounding ``{...}``, comma-separated ``key=value``
pairs, numeric/boolean/simple-string values. It is deliberately small --
not a general expression language. A cell that
is empty, ``NaN``, or ``None`` parses to ``{}``; a cell that is already a
``dict`` (e.g. built programmatically rather than read from Excel) is
accepted as-is. Any key other than ``d18o_corr`` and ``water_correction`` is
unrecognized and produces a row-level diagnostic (see "Row-level error
handling") rather than being silently ignored.

``water_correction`` (per mil), when present, is the explicit algebraic
adjustment ADDED to that row's seawater d18O (``{water_correction=-0.20}``
subtracts 0.20; ``{water_correction=0}`` disables the adjustment). It replaces
the equation's own catalog value for that row, takes precedence over the
batch-level ``water_correction`` argument of `estimate_batch`, and on a legacy
(already adjusted) profile the row becomes an ``"error"`` row. Absent: the
batch-level value, and if that is ``None`` too, the equation's own value.

``d18o_corr``, when present, is extracted and passed as the ``d18o_corr``
keyword to `estimate_calcification_depth` (see `foramcalcipy.core`, module
docstring, "``d18o_corr``: an explicit, caller-supplied correction") --
never parsed or applied inside this module directly, so the interactive and
batch call paths apply it identically:
``d18o_c_used = d18o_c_measured + d18o_corr``. ``Calcipy_kwargs`` is never
forwarded to the scientific core as raw text; only the typed, extracted
``d18o_corr`` float crosses that boundary. ``vpdb_corr``
(a catalog/equation-level field) is a distinct concept: it is not read here;
`estimate_calcification_depth` applies it once to the seawater d18O (output
column ``water_correction``, per mil), independently of ``d18o_corr``.

Row-level error handling
------------------------------------------------------------------------
One row failing (unknown equation, invalid/missing coordinate, invalid
``d18o_c``, malformed or unrecognized ``Calcipy_kwargs``, or a known
equation-evaluation error such as a zero linear coefficient or negative
quadratic discriminant) never aborts the batch. That row's original input
columns are preserved unchanged, its computed columns are set to ``NaN``/
``None``, ``status`` is set to ``"error"``, and ``diagnostics`` records what
went wrong. Only a defined set of *expected* exception types is caught
(`_EXPECTED_ROW_ERRORS`); an unexpected exception -- a programming error --
is allowed to propagate and fail the batch loudly. A "known
data-insufficiency" case (fewer than two finite profile points, or an
observation outside the predicted profile's range) is *not* a row-level
error here: `estimate_calcification_depth` already handles it internally
and returns a normal, successful `CalcificationDepthResult` with
``estimated_depth = NaN`` and an explanatory diagnostic -- that row's
``status`` is ``"ok"`` with a ``NaN`` depth, exactly reproducing legacy
per-row behavior (see `foramcalcipy.core`).

Output format
------------------------------------------------------------------------
`estimate_batch` returns a new `pandas.DataFrame`: every original input
column is preserved unchanged (never overwritten), followed by the
computed columns listed in `_OUTPUT_COLUMNS_FROM_RECORD` (built from
`CalcificationDepthResult.to_record`, not recomputed here) plus ``status``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import xarray as xr

from foramcalcipy.core import (
    CalcificationDepthResult,
    _validate_inversion_options,
    estimate_calcification_depth,
    validate_water_correction,
)
from foramcalcipy.data import _validate_latitude, _validate_longitude
from foramcalcipy.environment import EnvironmentSource, resolve_environment, validate_environment
from foramcalcipy.equations import EquationRecord, load_equation_catalog

__all__ = [
    "COLUMN_ID",
    "COLUMN_LATITUDE",
    "COLUMN_LONGITUDE",
    "COLUMN_SPECIES",
    "COLUMN_D18O_C",
    "COLUMN_EQUATION",
    "COLUMN_KWARGS",
    "KwargsParseError",
    "RowIssue",
    "BatchValidationResult",
    "parse_calcipy_kwargs",
    "validate_batch_input",
    "estimate_batch",
    "read_input_excel",
    "write_output_excel",
]

# Historical Example_calcipy.xlsx column names (see module docstring,
# "Input format"). Centralized here, never silently renamed.
COLUMN_ID = "ID"
COLUMN_LATITUDE = "Latitude"
COLUMN_LONGITUDE = "Longitude"
COLUMN_SPECIES = "Spp"
COLUMN_D18O_C = "d18o_c (VPDB)"
COLUMN_EQUATION = "Calcipy"
COLUMN_KWARGS = "Calcipy_kwargs"

_REQUIRED_INPUT_COLUMNS = (COLUMN_LATITUDE, COLUMN_LONGITUDE, COLUMN_D18O_C, COLUMN_EQUATION)

# Only this Calcipy_kwargs key is currently recognized (see module
# docstring, "Calcipy_kwargs and d18o_corr").
_KNOWN_KWARGS_KEYS = frozenset({"d18o_corr", "water_correction"})
_KWARGS_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# CalcificationDepthResult.to_record() key -> output DataFrame column name.
# Deliberately reuses to_record() as the single source of truth for field
# values; this dict only renames a subset of its
# keys to the historical/user-facing labels requested for batch output.
# `requested_latitude`/`requested_longitude`/`species` are intentionally
# omitted here -- they duplicate the caller's own `COLUMN_LATITUDE`/
# `COLUMN_LONGITUDE`/`COLUMN_SPECIES` input columns, which are preserved
# unchanged alongside these.
_OUTPUT_COLUMNS_FROM_RECORD = {
    "estimated_depth_m": "Calcification Depth [m]",
    "estimated_temperature_c": "Calcification Temperature [degC]",
    "used_latitude": "used_latitude",
    "used_longitude": "used_longitude",
    "distance_nm": "distance_nm",
    "equation": "equation_used",
    "d18o_c_measured": "d18o_c_measured",
    "d18o_corr": "d18o_corr",
    "observed_d18o_c": "d18o_c_used",
    "is_coastal": "is_coastal",
    "was_extrapolated": "was_extrapolated",
    "insufficient_data": "insufficient_data",
    "interpolation_error": "interpolation_error",
    "diagnostics": "diagnostics",
    "solution_status": "solution_status",
    "n_crossings": "n_crossings",
    "crossings": "crossings",
    "flat_intervals": "flat_intervals",
    "tangent_touch": "tangent_touch",
    "boundary_touch": "boundary_touch",
    "surface_flag": "surface_flag",
    "inversion_method": "inversion_method",
    "depth_selection": "depth_selection",
    "d18o_w_scale": "d18o_w_scale",
    "water_correction": "water_correction",
    "water_correction_source": "water_correction_source",
    "environment_source": "environment_source",
    "environment_status": "environment_status",
    "temperature_source_latitude": "temperature_source_latitude",
    "temperature_source_longitude": "temperature_source_longitude",
    "temperature_source_distance_nm": "temperature_source_distance_nm",
    "temperature_source_resolution_deg": "temperature_source_resolution_deg",
    "temperature_edge_cell": "temperature_edge_cell",
    "d18o_source_latitude": "d18o_source_latitude",
    "d18o_source_longitude": "d18o_source_longitude",
    "d18o_source_distance_nm": "d18o_source_distance_nm",
    "d18o_source_resolution_deg": "d18o_source_resolution_deg",
    "d18o_edge_cell": "d18o_edge_cell",
    "n_levels_total": "n_levels_total",
    "n_levels_usable": "n_levels_usable",
    "deepest_usable_depth_m": "deepest_usable_depth_m",
    "n_levels_below_box_bathymetry": "n_levels_below_box_bathymetry",
    "temperature_source_method": "temperature_source_method",
    "temperature_n_candidate_cells": "temperature_n_candidate_cells",
    "temperature_tie_resolution": "temperature_tie_resolution",
    "temperature_candidates": "temperature_candidates",
    "bathymetry_class": "bathymetry_class",
    "bottom_depth_m": "bottom_depth_m",
    "bathymetry_elevation_m": "bathymetry_elevation_m",
    "bathymetry_ice_caution": "bathymetry_ice_caution",
    "n_levels_admissible": "n_levels_admissible",
    "n_levels_below_local_bottom": "n_levels_below_local_bottom",
    "acd_below_local_bottom": "acd_below_local_bottom",
    "n_solutions_below_local_bottom": "n_solutions_below_local_bottom",
}

# Exceptions expected from a single row's processing -- coordinate/catalog/
# input-validation errors (ValueError and subclasses: CoordinateError,
# RuntimeDatasetError, CatalogError, KwargsParseError), unknown equation
# name (EquationNotFoundError, a KeyError subclass), a non-numeric input
# cell (TypeError), and a zero linear coefficient (ZeroDivisionError). See
# module docstring, "Row-level error handling".
_EXPECTED_ROW_ERRORS = (ValueError, TypeError, KeyError, ZeroDivisionError)


class KwargsParseError(ValueError):
    """Raised when a ``Calcipy_kwargs`` cell cannot be parsed safely."""


def parse_calcipy_kwargs(raw: object) -> dict:
    """Parse one ``Calcipy_kwargs`` cell into a plain ``dict``.

    No ``eval()`` is used. Accepts:

    - ``None``, ``NaN``, or an empty/whitespace-only string -> ``{}``;
    - an already-built ``dict`` -> returned as a shallow copy, unchanged;
    - a string of comma-separated ``key=value`` pairs, optionally wrapped
      in ``{...}`` (e.g. ``"{d18o_corr=-0.2}"`` or ``"d18o_corr=-0.2"``).
      Each value is parsed as a float when possible, as a bool for the
      literals ``true``/``false`` (case-insensitive), otherwise kept as a
      trimmed string (with a single layer of matching quotes stripped, if
      present).

    This function does not check which keys are recognized -- see
    `estimate_batch`, which raises `KwargsParseError` for any key other
    than ``d18o_corr``.

    Raises
    ------
    KwargsParseError
        If ``raw`` is a type this parser does not support, if ``{``/``}``
        are mismatched, or if an entry is not a well-formed ``key=value``
        pair.
    """
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, float) and np.isnan(raw):
        return {}
    if not isinstance(raw, str):
        raise KwargsParseError(
            f"Unsupported Calcipy_kwargs type: {type(raw).__name__} ({raw!r})"
        )

    text = raw.strip()
    if text == "":
        return {}

    starts_brace = text.startswith("{")
    ends_brace = text.endswith("}")
    if starts_brace and ends_brace:
        text = text[1:-1].strip()
    elif starts_brace or ends_brace:
        raise KwargsParseError(f"Malformed Calcipy_kwargs braces: {raw!r}")

    if text == "":
        return {}

    parsed: dict[str, object] = {}
    for part in text.split(","):
        part = part.strip()
        if part == "":
            continue
        if "=" not in part:
            raise KwargsParseError(
                f"Malformed Calcipy_kwargs entry (expected 'key=value'): {part!r}"
            )
        key, _, value_str = part.partition("=")
        key = key.strip()
        value_str = value_str.strip()
        if not _KWARGS_KEY_PATTERN.match(key):
            raise KwargsParseError(f"Malformed Calcipy_kwargs key: {key!r}")
        if value_str == "":
            raise KwargsParseError(f"Malformed Calcipy_kwargs value for key {key!r}: empty.")
        parsed[key] = _parse_kwargs_value(value_str)
    return parsed


def _parse_kwargs_value(value_str: str) -> "float | bool | str":
    lowered = value_str.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return float(value_str)
    except ValueError:
        pass
    if len(value_str) >= 2 and value_str[0] == value_str[-1] and value_str[0] in ("'", '"'):
        return value_str[1:-1]
    return value_str


def _extract_d18o_corr(kwargs: dict) -> float:
    """Pop and validate ``d18o_corr`` from a parsed kwargs dict.

    Raises `KwargsParseError` for any leftover unrecognized key, or a
    non-numeric ``d18o_corr`` value (see module docstring, "Calcipy_kwargs
    and d18o_corr").
    """
    unknown = set(kwargs) - _KNOWN_KWARGS_KEYS
    if unknown:
        raise KwargsParseError(f"Unknown Calcipy_kwargs key(s): {sorted(unknown)}")

    if "d18o_corr" not in kwargs:
        return 0.0

    value = kwargs["d18o_corr"]
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise KwargsParseError(
            f"Calcipy_kwargs 'd18o_corr' must be numeric; got {value!r}"
        ) from exc
    if not np.isfinite(result):
        raise KwargsParseError(f"Calcipy_kwargs 'd18o_corr' must be finite; got {value!r}")
    return result


def _extract_water_correction(kwargs: dict) -> "float | None":
    """Validate the optional per-row ``water_correction`` (``None`` when absent)."""
    if "water_correction" not in kwargs:
        return None
    value = kwargs["water_correction"]
    if isinstance(value, bool):
        raise KwargsParseError(f"Calcipy_kwargs 'water_correction' must be numeric; got {value!r}")
    try:
        return validate_water_correction(float(value))
    except (TypeError, ValueError) as exc:
        raise KwargsParseError(
            f"Calcipy_kwargs 'water_correction' must be a finite number; got {value!r}"
        ) from exc


def _coerce_float(value: object, field_name: str) -> float:
    """Coerce one input cell to a finite float, or raise `ValueError`."""
    if value is None:
        raise ValueError(f"Missing value for '{field_name}'.")
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "":
            raise ValueError(f"Missing value for '{field_name}'.")
        value = stripped
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for '{field_name}': {value!r}") from exc
    if not np.isfinite(result):
        raise ValueError(f"Missing/non-finite value for '{field_name}': {value!r}")
    return result


def _coerce_equation_name(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        raise ValueError(f"Missing value for '{COLUMN_EQUATION}'.")
    text = str(value).strip()
    if text == "":
        raise ValueError(f"Missing value for '{COLUMN_EQUATION}'.")
    return text


def _coerce_optional_str(value: object) -> "str | None":
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    text = str(value).strip()
    return text or None


@dataclass(frozen=True)
class RowIssue:
    """One content problem found by `validate_batch_input` in a single row.

    Attributes
    ----------
    row_index:
        The input DataFrame's own index label for the offending row (not
        necessarily a 0-based position -- matches `pandas.DataFrame.iterrows`).
    message:
        Human-readable description of the problem, in the same style as
        `estimate_batch`'s own row-level ``diagnostics``/error text.
    """

    row_index: object
    message: str


@dataclass(frozen=True)
class BatchValidationResult:
    """Result of `validate_batch_input`.

    Only *content* problems are reported here -- a missing required value,
    an equation code absent from the catalog, a non-numeric/out-of-range
    coordinate, a non-numeric ``d18o_c``, or malformed ``Calcipy_kwargs``
    (see `validate_batch_input`). *Structural* problems (a missing required
    column, or an empty DataFrame) are never captured in a
    `BatchValidationResult` -- `validate_batch_input` raises `ValueError`
    for those before any row is inspected, and no result is returned.

    Attributes
    ----------
    n_rows:
        Number of rows inspected.
    row_issues:
        Zero or more `RowIssue` entries, in row order. Each corresponds to a
        row `estimate_batch` would itself mark ``status="error"`` for.
    """

    n_rows: int
    row_issues: "tuple[RowIssue, ...]"

    @property
    def is_valid(self) -> bool:
        """``True`` when no row-level content issue was found."""
        return len(self.row_issues) == 0


def validate_batch_input(
    dataframe: "pd.DataFrame",
    catalog: "Sequence[EquationRecord] | None" = None,
) -> BatchValidationResult:
    """Validate a batch input table before calling `estimate_batch`.

    Distinguishes two kinds of problems:

    - *Structural* errors -- a missing required column, or a DataFrame with
      no rows -- invalidate the whole table. They are raised as `ValueError`
      immediately, before any row is inspected, so a caller can decide not
      to run `estimate_batch` at all. (`estimate_batch` performs the same
      missing-column check itself; this function adds the empty-DataFrame
      check and lets it be run standalone.)
    - *Content* errors -- a missing required value, an equation code not
      present in ``catalog``, a non-numeric or out-of-range coordinate, a
      non-numeric ``d18o_c``, or malformed ``Calcipy_kwargs`` -- are per-row
      problems. They never invalidate the table: they are collected as
      `RowIssue` entries in the returned `BatchValidationResult` instead of
      being raised, matching exactly the rows `estimate_batch` itself would
      mark ``status="error"`` for (see module docstring, "Row-level error
      handling").

    This function performs no environmental-profile lookup and no equation
    evaluation -- it reuses the same coercion helpers `estimate_batch` uses
    internally (and `foramcalcipy.data`'s coordinate-range validation, to
    avoid duplicating that check), nothing more. A row reported here as
    having no issue can therefore still fail during `estimate_batch` for a
    reason this function does not check (e.g. no valid ocean grid cell for
    that coordinate in a particular dataset -- that requires the dataset
    itself, which this function does not take).

    Parameters
    ----------
    dataframe:
        Candidate batch input table.
    catalog:
        Optional pre-loaded equation catalog (e.g. a combined default +
        custom catalog, see `foramcalcipy.create_equation`) used to check
        ``Calcipy`` values. Loaded via `load_equation_catalog` when omitted.

    Returns
    -------
    BatchValidationResult

    Raises
    ------
    ValueError
        If a required column is missing, or `dataframe` has no rows.
    """
    missing_columns = [name for name in _REQUIRED_INPUT_COLUMNS if name not in dataframe.columns]
    if missing_columns:
        raise ValueError(
            f"Input dataframe is missing required column(s): {missing_columns}. "
            f"Required: {list(_REQUIRED_INPUT_COLUMNS)}."
        )
    if len(dataframe) == 0:
        raise ValueError("Input dataframe has no rows.")

    resolved_catalog = catalog if catalog is not None else load_equation_catalog()
    known_names = {record.eq_name.strip().lower() for record in resolved_catalog}

    issues: list[RowIssue] = []
    for row_index, row in dataframe.iterrows():
        try:
            latitude = _coerce_float(row.get(COLUMN_LATITUDE), COLUMN_LATITUDE)
            _validate_latitude(latitude)
        except ValueError as exc:
            issues.append(RowIssue(row_index=row_index, message=str(exc)))

        try:
            longitude = _coerce_float(row.get(COLUMN_LONGITUDE), COLUMN_LONGITUDE)
            _validate_longitude(longitude)
        except ValueError as exc:
            issues.append(RowIssue(row_index=row_index, message=str(exc)))

        try:
            _coerce_float(row.get(COLUMN_D18O_C), COLUMN_D18O_C)
        except ValueError as exc:
            issues.append(RowIssue(row_index=row_index, message=str(exc)))

        try:
            eq_name = _coerce_equation_name(row.get(COLUMN_EQUATION))
        except ValueError as exc:
            issues.append(RowIssue(row_index=row_index, message=str(exc)))
        else:
            if eq_name.strip().lower() not in known_names:
                issues.append(
                    RowIssue(
                        row_index=row_index,
                        message=f"Unknown equation code '{eq_name}' in '{COLUMN_EQUATION}'.",
                    )
                )

        try:
            kwargs = parse_calcipy_kwargs(row.get(COLUMN_KWARGS))
            _extract_d18o_corr(kwargs)
            _extract_water_correction(kwargs)
        except KwargsParseError as exc:
            issues.append(RowIssue(row_index=row_index, message=str(exc)))

    return BatchValidationResult(n_rows=len(dataframe), row_issues=tuple(issues))


def _process_row(
    row: "pd.Series",
    dataset: "xr.Dataset | EnvironmentSource | None",
    catalog: Sequence[EquationRecord],
    inversion_method: str = "depth_ordered",
    depth_selection: str = "none",
    water_correction: "float | None" = None,
) -> dict:
    """Run one input row through `estimate_calcification_depth`.

    Returns a flat ``dict`` combining the original row (unchanged) with
    the computed output columns -- either a successful result (``status``
    ``"ok"``) or a row-level error (``status`` ``"error"``, computed
    columns ``NaN``/``None``, ``diagnostics`` describing what failed). See
    module docstring, "Row-level error handling".
    """
    try:
        latitude = _coerce_float(row.get(COLUMN_LATITUDE), COLUMN_LATITUDE)
        longitude = _coerce_float(row.get(COLUMN_LONGITUDE), COLUMN_LONGITUDE)
        d18o_c_measured = _coerce_float(row.get(COLUMN_D18O_C), COLUMN_D18O_C)
        eq_name = _coerce_equation_name(row.get(COLUMN_EQUATION))
        species = _coerce_optional_str(row.get(COLUMN_SPECIES))

        kwargs = parse_calcipy_kwargs(row.get(COLUMN_KWARGS))
        d18o_corr = _extract_d18o_corr(kwargs)
        row_water = _extract_water_correction(kwargs)

        result = estimate_calcification_depth(
            dataset,
            latitude,
            longitude,
            d18o_c_measured,
            eq_name,
            species=species,
            catalog=catalog,
            d18o_corr=d18o_corr,
            inversion_method=inversion_method,
            depth_selection=depth_selection,
            water_correction=row_water if row_water is not None else water_correction,
        )
    except _EXPECTED_ROW_ERRORS as exc:
        return _build_output_row(row, status="error", message=f"{type(exc).__name__}: {exc}")

    return _build_output_row(row, status="ok", result=result)


def _build_output_row(
    row: "pd.Series",
    *,
    status: str,
    result: "CalcificationDepthResult | None" = None,
    message: "str | None" = None,
) -> dict:
    output = row.to_dict()
    if status == "ok":
        assert result is not None
        record = result.to_record()
        for record_key, output_column in _OUTPUT_COLUMNS_FROM_RECORD.items():
            output[output_column] = record[record_key]
    else:
        for output_column in _OUTPUT_COLUMNS_FROM_RECORD.values():
            output[output_column] = np.nan
        output["diagnostics"] = message
    output["status"] = status
    return output


def estimate_batch(
    dataframe: "pd.DataFrame",
    dataset: "xr.Dataset | EnvironmentSource | None",
    catalog: "Sequence[EquationRecord] | None" = None,
    *,
    inversion_method: str = "depth_ordered",
    depth_selection: str = "none",
    environment: "str | EnvironmentSource | None" = None,
    water_correction: "float | None" = None,
) -> "pd.DataFrame":
    """Run `estimate_calcification_depth` once per row of a batch table.

    Each input row is one ``sample x equation`` combination (see module
    docstring). The equation is selected exclusively from `COLUMN_EQUATION`
    -- there is no species-based lookup. One failing row (unknown equation,
    invalid coordinate/``d18o_c``, malformed ``Calcipy_kwargs``, etc.) is
    recorded with ``status="error"`` and does not abort the rest of the
    batch (see "Row-level error handling").

    Parameters
    ----------
    dataframe:
        Input table with at least `COLUMN_LATITUDE`, `COLUMN_LONGITUDE`,
        `COLUMN_D18O_C`, and `COLUMN_EQUATION`. `COLUMN_ID`,
        `COLUMN_SPECIES`, and `COLUMN_KWARGS` are optional.
    dataset:
        ``None`` (default native environment) or, for the historical hybrid
        source, `foramcalcipy.load_runtime_dataset` together with
        ``environment="hybrid_v0.2.1"``; forwarded unchanged to every row's
        `estimate_calcification_depth` call.
    catalog:
        Optional pre-loaded equation catalog (see `foramcalcipy.equations.
        load_equation_catalog`), including one containing caller-defined
        `EquationRecord`\\ s -- forwarded unchanged to every row. Loaded
        once, via the default packaged catalog, when omitted (not once per
        row).
    inversion_method, depth_selection:
        Execution-level options applied identically to every row (see
        `estimate_calcification_depth`). They are deliberately NOT
        ``Calcipy_kwargs`` keys, whose validation contract is unchanged
        (``d18o_corr`` and ``water_correction``). Validated before any row is processed, so an
        invalid value raises ``ValueError`` instead of marking every row as an
        error. Both are echoed in same-named output columns.
    environment:
        Execution-level environmental source (see `estimate_calcification_depth`
        for the accepted values), resolved ONCE before any row is processed
        (an invalid value or a missing native product raises instead of marking
        every row as an error). Not a ``Calcipy_kwargs`` key. The source id and
        per-variable provenance are written to every output row
        (``environment_source``, ``temperature_source_*``, ``d18o_source_*``,
        ``environment_status``, ...). ``environment_status`` is data
        availability, not a numerical or scientific validity statement.

    water_correction:
        Optional batch-wide algebraic adjustment (per mil) added to the seawater
        d18O of every row. ``None`` (default): each row uses its own equation's
        catalog value (``-vpdb_corr``). ``0.0`` disables the adjustment. A row's
        ``Calcipy_kwargs`` ``water_correction`` overrides it. Validated before any
        row is processed (invalid value: ``ValueError``). Output columns
        ``water_correction`` (applied, per mil), ``water_correction_source``
        (``catalog``/``user``/``profile_already_adjusted``) and ``d18o_w_scale``.

    Returns
    -------
    pandas.DataFrame
        One output row per input row, in the same order. Every original
        input column is preserved unchanged; the computed columns are
        listed in `_OUTPUT_COLUMNS_FROM_RECORD` plus ``status`` (see module
        docstring, "Output format").

    Raises
    ------
    ValueError
        If `dataframe` is missing a required column.
    """
    missing_columns = [name for name in _REQUIRED_INPUT_COLUMNS if name not in dataframe.columns]
    if missing_columns:
        raise ValueError(
            f"Input dataframe is missing required column(s): {missing_columns}. "
            f"Required: {list(_REQUIRED_INPUT_COLUMNS)}."
        )

    _validate_inversion_options(inversion_method, depth_selection)
    water_correction = validate_water_correction(water_correction)
    validate_environment(environment)
    source = resolve_environment(dataset, environment)
    resolved_catalog = catalog if catalog is not None else load_equation_catalog()

    rows = [row for _, row in dataframe.iterrows()]
    # A source may expose ``locality_key(lat, lon)`` (the native source: the ETOPO block holding the point).
    # Rows are then PROCESSED grouped by that key so each large bathymetry block is decoded once, and the
    # results are stored back in the original row order: an execution detail with no effect on any value.
    order = list(range(len(rows)))
    locality = getattr(source, "locality_key", None)
    if locality is not None and len(rows) > 1:
        def key(k: int):
            try:
                return (0, locality(float(rows[k][COLUMN_LATITUDE]), float(rows[k][COLUMN_LONGITUDE])))
            except Exception:  # invalid coordinates: handled (and reported) by the row itself
                return (1, (0, 0))
        order.sort(key=key)
    output_rows: list = [None] * len(rows)
    for k in order:
        output_rows[k] = _process_row(
            rows[k], source, resolved_catalog, inversion_method, depth_selection, water_correction
        )
    return pd.DataFrame.from_records(output_rows)


def read_input_excel(path: "str | Path", sheet_name: "int | str" = 0) -> "pd.DataFrame":
    """Read a batch input table from an Excel file.

    Pure tabular I/O -- no column validation or scientific logic here (see
    module docstring); `estimate_batch` validates required columns. Column
    names and cell values are returned exactly as `pandas.read_excel`
    parses them.
    """
    return pd.read_excel(Path(path), sheet_name=sheet_name)


def write_output_excel(
    dataframe: "pd.DataFrame", path: "str | Path", sheet_name: str = "Sheet1"
) -> None:
    """Write a batch result table (e.g. `estimate_batch`'s output) to an
    Excel file. Pure tabular I/O -- no scientific logic here."""
    dataframe.to_excel(Path(path), sheet_name=sheet_name, index=False)
