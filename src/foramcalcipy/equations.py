"""Equation catalog loading, lookup, and numerical evaluation.

This module implements steps 2-4 of ForamCalcipy's migration plan: loading the packaged equation catalog, looking up a record
by ``eq_name``, and evaluating the linear/quadratic isotopic equations.

Scientific scope and open questions
------------------------------------
The numerical form implemented in `predict_d18o` (including the smallest
-absolute-value root selection for quadratic equations) reproduces the
legacy ``calcipy_equations.predict_d18o`` behavior from the previous Calcipy
prototype (``new_prototype.ipynb``). It is a *behavioral* migration, not a
scientific re-derivation: the quadratic root-selection rule, the isotope
scale of ``d18o_w`` have not been reviewed.

``vpdb_corr`` is the catalog's positive magnitude of the VSMOW-to-VPDB discount
that each calibration expects on the seawater (Gaskell & Hull 2023, Table 1: the
factor ``k = -vpdb_corr`` is added algebraically to d18O_w). This module only loads
and exposes it; `predict_d18o` is a pure formula and never applies it.
`foramcalcipy.core` applies it, once, to the water before calling `predict_d18o`.

Isotope scale note: this module treats ``d18o_w`` exactly as the caller
supplies it, on whatever scale it is already on, and does not convert
between VPDB and VSMOW. Callers are responsible for supplying ``d18o_w`` on
the scale documented for the equation and dataset in use.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Sequence, Union

import numpy as np
import numpy.typing as npt

__all__ = [
    "EquationRecord",
    "EquationPrediction",
    "CatalogError",
    "EquationNotFoundError",
    "InvalidEquationError",
    "load_equation_catalog",
    "get_equation",
    "create_equation",
    "predict_d18o",
    "equations_to_json",
    "equations_from_json",
]

_CATALOG_PACKAGE = "foramcalcipy"
_CATALOG_RESOURCE = ("catalog", "foramcalcipy_equations.csv")
_DELIMITER = ";"
_ENCODING = "utf-8-sig"

# Columns that must exist in the catalog header (order not enforced).
_REQUIRED_COLUMNS = (
    "eq_id",
    "eq_name",
    "reference",
    "Source",
    "a",
    "b",
    "c",
    "vpdb_corr",
    "t_min",
    "t_max",
    "obs",
)
# Columns that must carry a value on every real (non-empty) row.
_REQUIRED_NONBLANK = ("eq_id", "eq_name", "reference", "Source", "a", "b", "vpdb_corr", "obs")

NumberOrArray = Union[float, int, npt.ArrayLike]


class CatalogError(ValueError):
    """Raised when the equation catalog CSV is structurally invalid."""


class EquationNotFoundError(KeyError):
    """Raised when an equation identifier is not present in the catalog."""


class InvalidEquationError(ValueError):
    """Raised by `create_equation` for a missing, blank, non-numeric, or
    otherwise inconsistent field (e.g. ``t_min > t_max``)."""


@dataclass(frozen=True)
class EquationRecord:
    """One row of the ForamCalcipy equation catalog.

    Field names and values mirror the catalog columns verbatim; equation and
    species identifiers are never corrected or normalized. ``c`` is ``None`` for a linear equation and a
    coefficient for a quadratic one -- see `predict_d18o` for the exact
    forms. ``vpdb_corr`` (positive magnitude of the discount; ``k = -vpdb_corr``
    is added to the VSMOW water by `foramcalcipy.core`), ``t_min``, ``t_max``, and
    ``obs`` are preserved as catalog fields; this module does not apply ``vpdb_corr``.
    """

    eq_id: int
    eq_name: str
    reference: str
    source: str
    a: float
    b: float
    c: float | None
    vpdb_corr: float
    t_min: float | None
    t_max: float | None
    obs: str


@dataclass(frozen=True)
class EquationPrediction:
    """Result of `predict_d18o`.

    Attributes
    ----------
    value:
        Predicted d18o_c, per mil, on whatever isotope scale ``d18o_w`` was
        supplied on (not converted). Scalar float for scalar input, or a
        NumPy array matching the broadcast shape of the inputs. Rounded to 4
        decimal places (legacy behavior).
    warning:
        ``""``, or a message noting that some input temperature fell outside
        the equation's documented ``[t_min, t_max]`` validity range. This is
        a warning, not an error: legacy behavior does not reject
        out-of-range temperatures, and no warning is produced when the
        equation has no documented range.
    """

    value: "float | npt.NDArray[np.float64]"
    warning: str


def _to_float(raw: str) -> float:
    """Parse a decimal-comma numeric string (e.g. ``'16,10'``) as a float."""
    return float(raw.replace(",", "."))


def _to_optional_float(raw: str) -> float | None:
    return None if raw == "" else _to_float(raw)


def load_equation_catalog(csv_path: str | Path | None = None) -> tuple[EquationRecord, ...]:
    """Load and validate the ForamCalcipy equation catalog.

    Parameters
    ----------
    csv_path:
        Optional path to an alternate catalog CSV, parsed with the same
        rules as the packaged catalog. When omitted, the catalog packaged at
        ``foramcalcipy/catalog/foramcalcipy_equations.csv`` is loaded via
        `importlib.resources`, independent of the current working
        directory.

    Returns
    -------
    tuple[EquationRecord, ...]
        One record per structurally non-empty catalog row, in file order.
        The source CSV is never modified.

    Raises
    ------
    CatalogError
        If a required column is missing, a required field is blank, a
        numeric field cannot be parsed, or ``eq_id``/``eq_name`` is
        duplicated.
    """
    if csv_path is not None:
        text = Path(csv_path).read_text(encoding=_ENCODING)
    else:
        text = (
            resources.files(_CATALOG_PACKAGE)
            .joinpath(*_CATALOG_RESOURCE)
            .read_text(encoding=_ENCODING)
        )

    all_rows = list(csv.reader(text.splitlines(), delimiter=_DELIMITER))
    if not all_rows:
        raise CatalogError("Equation catalog is empty.")

    raw_header, *raw_data_rows = all_rows
    header = [name.strip() for name in raw_header]
    data_rows = [row for row in raw_data_rows if any(cell.strip() for cell in row)]

    # Drop columns that are blank in the header and blank on every data row
    # (trailing empty columns from the spreadsheet export).
    def _column_is_empty(col_index: int) -> bool:
        if header[col_index] != "":
            return False
        return all(col_index >= len(row) or row[col_index].strip() == "" for row in data_rows)

    keep_columns = [i for i in range(len(header)) if not _column_is_empty(i)]
    header = [header[i] for i in keep_columns]

    missing_columns = [name for name in _REQUIRED_COLUMNS if name not in header]
    if missing_columns:
        raise CatalogError(f"Equation catalog is missing required column(s): {missing_columns}")

    column_index = {name: header.index(name) for name in header}

    def cell(row: list[str], name: str) -> str:
        index = column_index[name]
        raw = row[index] if index < len(row) else ""
        return raw.strip()

    records: list[EquationRecord] = []
    seen_ids: set[int] = set()
    seen_names: set[str] = set()

    for line_number, raw_row in enumerate(data_rows, start=2):  # header is line 1
        row = [raw_row[i] if i < len(raw_row) else "" for i in keep_columns]

        blank_fields = [name for name in _REQUIRED_NONBLANK if cell(row, name) == ""]
        if blank_fields:
            raise CatalogError(
                f"Catalog row {line_number} is missing required value(s): {blank_fields}"
            )

        eq_name = cell(row, "eq_name")
        try:
            eq_id = int(cell(row, "eq_id"))
        except ValueError as exc:
            raise CatalogError(
                f"Catalog row {line_number} has a non-integer eq_id: {cell(row, 'eq_id')!r}"
            ) from exc

        try:
            a = _to_float(cell(row, "a"))
            b = _to_float(cell(row, "b"))
            c = _to_optional_float(cell(row, "c"))
            vpdb_corr = _to_float(cell(row, "vpdb_corr"))
            t_min = _to_optional_float(cell(row, "t_min"))
            t_max = _to_optional_float(cell(row, "t_max"))
        except ValueError as exc:
            raise CatalogError(
                f"Catalog row {line_number} ('{eq_name}') has an unparsable numeric field."
            ) from exc

        if eq_id in seen_ids:
            raise CatalogError(f"Duplicate eq_id {eq_id} at catalog row {line_number}.")
        if eq_name.lower() in seen_names:
            raise CatalogError(f"Duplicate eq_name '{eq_name}' at catalog row {line_number}.")
        seen_ids.add(eq_id)
        seen_names.add(eq_name.lower())

        records.append(
            EquationRecord(
                eq_id=eq_id,
                eq_name=eq_name,
                reference=cell(row, "reference"),
                source=cell(row, "Source"),
                a=a,
                b=b,
                c=c,
                vpdb_corr=vpdb_corr,
                t_min=t_min,
                t_max=t_max,
                obs=cell(row, "obs"),
            )
        )

    return tuple(records)


def get_equation(
    eq_name: str,
    catalog: Sequence[EquationRecord] | None = None,
) -> EquationRecord:
    """Look up an equation record by ``eq_name``.

    Matching is trimmed and case-insensitive, following the legacy
    ``CalcipySession.get_equation_by_name`` lookup. Species-to-equation
    mapping is not implemented here; the caller supplies the
    exact catalog ``eq_name``.

    Parameters
    ----------
    eq_name:
        Equation identifier to look up, e.g. ``"Mulitza2003_G_ruber_w"``.
    catalog:
        Optional pre-loaded catalog. When omitted, the default packaged
        catalog is loaded via `load_equation_catalog`.

    Returns
    -------
    EquationRecord

    Raises
    ------
    EquationNotFoundError
        If no record matches ``eq_name``.
    """
    records = catalog if catalog is not None else load_equation_catalog()
    target = eq_name.strip().lower()
    for record in records:
        if record.eq_name.strip().lower() == target:
            return record
    available = ", ".join(sorted(record.eq_name for record in records))
    raise EquationNotFoundError(
        f"No equation found with name '{eq_name}'. Available equations: {available}"
    )


def _require_finite_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidEquationError(
            f"'{field_name}' must be a number; got {type(value).__name__} ({value!r})."
        )
    result = float(value)
    if not np.isfinite(result):
        raise InvalidEquationError(f"'{field_name}' must be finite; got {value!r}.")
    return result


def _optional_finite_number(value: object, field_name: str) -> "float | None":
    if value is None:
        return None
    return _require_finite_number(value, field_name)


def _require_nonblank_str(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise InvalidEquationError(
            f"'{field_name}' must be a string; got {type(value).__name__}."
        )
    text = value.strip()
    if text == "":
        raise InvalidEquationError(f"'{field_name}' must not be empty.")
    return text


def _coerce_metadata_str(value: object, field_name: str) -> str:
    """Coerce an optional free-text metadata field, allowing it to be blank
    (unlike `_require_nonblank_str`)."""
    if not isinstance(value, str):
        raise InvalidEquationError(
            f"'{field_name}' must be a string; got {type(value).__name__}."
        )
    return value.strip()


def create_equation(
    eq_name: str,
    a: float,
    b: float,
    c: "float | None" = None,
    *,
    t_min: "float | None" = None,
    t_max: "float | None" = None,
    vpdb_corr: float = 0.0,
    reference: str = "",
    source: str = "",
    obs: str = "",
    eq_id: "int | None" = None,
) -> EquationRecord:
    """Build a caller-defined `EquationRecord`, validated the same way the
    packaged catalog is, for use outside the default catalog.

    This is the officially supported way to bring a custom isotopic equation
    into ForamCalcipy.
    It builds exactly the same `EquationRecord` structure a packaged catalog
    row produces -- linear when ``c`` is omitted, quadratic when it is given
    -- and does not introduce any new evaluation code path: the record is
    evaluated by the very same `predict_d18o` used for every catalog
    equation. There is no expression parser and nothing here uses ``eval``/
    ``exec``.

    The returned record works identically to a packaged one:

    - with `foramcalcipy.estimate_calcification_depth`, pass it directly as
      ``equation=...`` (no special branch exists in `foramcalcipy.core` for
      a non-catalog record);
    - with `foramcalcipy.estimate_batch`, add it to a ``catalog`` sequence
      alongside `load_equation_catalog`'s result, e.g.
      ``catalog=load_equation_catalog() + (my_equation,)``.

    Parameters
    ----------
    eq_name:
        Identifier used to look it up later (e.g. from a batch table's
        ``Calcipy`` column, via `get_equation`'s trimmed/case-insensitive
        match). Must be non-empty. Not checked here for collisions against
        any other catalog -- if you merge this record into a sequence that
        already has a record with the same (trimmed, case-insensitive)
        name, whichever appears first is the one `get_equation` returns;
        choose a distinct name to avoid ambiguity.
    a, b:
        Required equation coefficients, in the same form `predict_d18o`
        already uses for catalog records. Must be finite numbers. ``b`` is
        not rejected here for being ``0`` -- exactly like a catalog record,
        that is only ever surfaced as a `ZeroDivisionError` when the linear
        equation is actually evaluated.
    c:
        Optional quadratic coefficient. Omit (or pass ``None``, the
        default) for a linear equation; pass a finite number for a
        quadratic one -- exactly the ``c is None`` switch `predict_d18o`
        already uses.
    t_min, t_max:
        Optional validity range (degrees Celsius), used only to produce a
        non-fatal `predict_d18o` warning, exactly like a catalog record.
        Leaving both as ``None`` (default) means no range is checked,
        matching several packaged records (e.g. ``Spero2003_G_menardii``).
        If both are given, ``t_min`` must not exceed ``t_max``.
    vpdb_corr:
        Positive magnitude of the discount, default ``0.0`` (no correction),
        exactly like a catalog record's ``vpdb_corr``: ``estimate_calcification_depth``
        adds ``k = -vpdb_corr`` to the VSMOW seawater d18O once, before the
        equation. `predict_d18o` itself never applies it.
    reference, source, obs:
        Optional free-text metadata, default ``""``.
    eq_id:
        Optional integer identifier. Defaults to ``-1``, marking the record
        as not sourced from the packaged catalog (`load_equation_catalog`
        never produces a negative ``eq_id``). Supply your own only if you
        need a specific value, e.g. to keep IDs unique across a combined
        catalog you build yourself.

    Returns
    -------
    EquationRecord

    Raises
    ------
    InvalidEquationError
        If a required field is missing/blank, a numeric field is not a
        finite number, or ``t_min > t_max``.
    """
    name = _require_nonblank_str(eq_name, "eq_name")
    a_value = _require_finite_number(a, "a")
    b_value = _require_finite_number(b, "b")
    c_value = _optional_finite_number(c, "c")
    vpdb_corr_value = _require_finite_number(vpdb_corr, "vpdb_corr")
    t_min_value = _optional_finite_number(t_min, "t_min")
    t_max_value = _optional_finite_number(t_max, "t_max")

    if t_min_value is not None and t_max_value is not None and t_min_value > t_max_value:
        raise InvalidEquationError(
            f"'t_min' ({t_min_value}) must not exceed 't_max' ({t_max_value})."
        )

    if eq_id is None:
        eq_id_value = -1
    elif isinstance(eq_id, bool) or not isinstance(eq_id, int):
        raise InvalidEquationError(f"'eq_id' must be an int; got {type(eq_id).__name__}.")
    else:
        eq_id_value = eq_id

    return EquationRecord(
        eq_id=eq_id_value,
        eq_name=name,
        reference=_coerce_metadata_str(reference, "reference"),
        source=_coerce_metadata_str(source, "source"),
        a=a_value,
        b=b_value,
        c=c_value,
        vpdb_corr=vpdb_corr_value,
        t_min=t_min_value,
        t_max=t_max_value,
        obs=_coerce_metadata_str(obs, "obs"),
    )


def predict_d18o(
    equation: EquationRecord | str,
    temperature: NumberOrArray,
    d18o_w: NumberOrArray = 0.0,
) -> EquationPrediction:
    """Predict d18o_c from temperature and seawater d18o_w.

    Reproduces the legacy ``calcipy_equations.predict_d18o`` numerical
    behavior without modification:

    - Linear form (``equation.c is None``): ``d18o_c = d18o_w + (T - a) / b``.
    - Quadratic form (``equation.c`` is a coefficient): solves
      ``c * X**2 + b * X + (a - T) = 0`` for ``X`` and returns
      ``d18o_w + X``, selecting whichever root has the smaller absolute
      value. This root-selection rule is preserved as a behavioral baseline
      only; it has not been scientifically justified.
    - The result is rounded to 4 decimal places.
    - A temperature outside ``[t_min, t_max]`` produces a non-fatal warning
      string rather than an exception; no check is performed when the
      equation has no documented range.

    Parameters
    ----------
    equation:
        An `EquationRecord`, or an ``eq_name`` string resolved via
        `get_equation` against the default packaged catalog.
    temperature:
        Seawater temperature in degrees Celsius; scalar or array-like.
    d18o_w:
        Seawater d18O, per mil, on whatever scale the caller already has it
        (not converted here); scalar or array-like broadcastable against
        ``temperature``. Defaults to ``0.0``, matching legacy behavior.

    Returns
    -------
    EquationPrediction

    Raises
    ------
    ZeroDivisionError
        If the equation is linear and ``b == 0``.
    ValueError
        If the equation is quadratic and the discriminant is negative for
        any input value.
    """
    eq = equation if isinstance(equation, EquationRecord) else get_equation(equation)

    t = np.asarray(temperature, dtype=float)
    w = np.asarray(d18o_w, dtype=float)

    warning = ""
    if eq.t_min is not None and eq.t_max is not None:
        if np.any((t < eq.t_min) | (t > eq.t_max)):
            warning = f"Temperature outside valid range [{eq.t_min}, {eq.t_max}]"

    if eq.c is None:
        if eq.b == 0:
            raise ZeroDivisionError(f"Coefficient 'b' is zero in equation '{eq.eq_name}'.")
        result = w + (t - eq.a) / eq.b
    else:
        coeff_a, coeff_b, coeff_c = eq.c, eq.b, eq.a - t
        discriminant = coeff_b**2 - 4 * coeff_a * coeff_c
        if np.any(discriminant < 0):
            raise ValueError(
                f"Negative discriminant for some values in T for equation '{eq.eq_name}'."
            )
        sqrt_disc = np.sqrt(discriminant)
        root_1 = (-coeff_b + sqrt_disc) / (2 * coeff_a)
        root_2 = (-coeff_b - sqrt_disc) / (2 * coeff_a)
        result = w + np.where(np.abs(root_2) < np.abs(root_1), root_2, root_1)

    result = np.round(result, 4)
    value = result.item() if result.ndim == 0 else result
    return EquationPrediction(value=value, warning=warning)


CUSTOM_EQUATIONS_SCHEMA = "foramcalcipy.custom_equations"
CUSTOM_EQUATIONS_SCHEMA_VERSION = 1
_EQUATION_JSON_FIELDS = (
    "eq_name", "a", "b", "c", "t_min", "t_max", "vpdb_corr", "reference", "source", "obs",
)


def equations_to_json(equations: Sequence[EquationRecord]) -> str:
    """Serialize caller-defined equations to a versioned JSON document.

    Only the coefficient/metadata fields are written (``eq_id`` is not
    exported). ``vpdb_corr`` is preserved with the record (the core applies it
    to the water when the equation is evaluated).
    """
    payload = {
        "schema": CUSTOM_EQUATIONS_SCHEMA,
        "schema_version": CUSTOM_EQUATIONS_SCHEMA_VERSION,
        "equations": [
            {name: getattr(eq, name) for name in _EQUATION_JSON_FIELDS}
            for eq in equations
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def equations_from_json(text: "str | bytes") -> tuple[EquationRecord, ...]:
    """Parse and validate a document written by `equations_to_json`.

    Every entry goes through `create_equation`, so it gets exactly the same
    validation as any caller-defined equation. The import is atomic: any
    problem (bad JSON, wrong schema/version, unknown or missing keys,
    invalid values, duplicate names -- trimmed, case-insensitive) raises
    `InvalidEquationError` and nothing is returned. No expression is
    evaluated.
    """
    try:
        data = json.loads(text)
    except (ValueError, UnicodeDecodeError) as exc:
        raise InvalidEquationError(f"Not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise InvalidEquationError("JSON root must be an object.")
    if data.get("schema") != CUSTOM_EQUATIONS_SCHEMA:
        raise InvalidEquationError(f"Unexpected 'schema'; expected '{CUSTOM_EQUATIONS_SCHEMA}'.")
    if data.get("schema_version") != CUSTOM_EQUATIONS_SCHEMA_VERSION:
        raise InvalidEquationError(
            f"Unsupported 'schema_version' {data.get('schema_version')!r}; "
            f"supported: {CUSTOM_EQUATIONS_SCHEMA_VERSION}."
        )
    unknown_top = set(data) - {"schema", "schema_version", "equations"}
    if unknown_top:
        raise InvalidEquationError(f"Unknown top-level key(s): {sorted(unknown_top)}.")
    entries = data.get("equations")
    if not isinstance(entries, list):
        raise InvalidEquationError("'equations' must be a list.")

    records: list[EquationRecord] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        where = f"equations[{index}]"
        if not isinstance(entry, dict):
            raise InvalidEquationError(f"{where} must be an object.")
        unknown = set(entry) - set(_EQUATION_JSON_FIELDS)
        if unknown:
            raise InvalidEquationError(f"{where}: unknown key(s) {sorted(unknown)}.")
        for required in ("eq_name", "a", "b"):
            if required not in entry:
                raise InvalidEquationError(f"{where}: missing required key '{required}'.")
        try:
            record = create_equation(
                entry["eq_name"], entry["a"], entry["b"], entry.get("c"),
                t_min=entry.get("t_min"), t_max=entry.get("t_max"),
                vpdb_corr=entry.get("vpdb_corr", 0.0),
                reference=entry.get("reference", ""),
                source=entry.get("source", ""),
                obs=entry.get("obs", ""),
            )
        except InvalidEquationError as exc:
            raise InvalidEquationError(f"{where}: {exc}") from exc
        key = record.eq_name.lower()
        if key in seen:
            raise InvalidEquationError(f"{where}: duplicate equation name '{record.eq_name}'.")
        seen.add(key)
        records.append(record)
    return tuple(records)
