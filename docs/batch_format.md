# Batch Input

ForamCalcipy's batch mode processes a table where **each row is one
`sample x equation` combination**. This describes the contract implemented
in `src/foramcalcipy/batch.py` (`estimate_batch`,
`validate_batch_input`) — it does not add or change any behavior.

## Required and optional columns

| Column (constant) | Header | Required | Meaning |
|---|---|---|---|
| `COLUMN_ID` | `ID` | optional | Metadata only, carried through unchanged. |
| `COLUMN_LATITUDE` | `Latitude` | **required** | Degrees north, `[-90, 90]`. |
| `COLUMN_LONGITUDE` | `Longitude` | **required** | Degrees east, `[-180, 180]` (not auto-converted from a 0–360 convention). |
| `COLUMN_SPECIES` | `Spp` | optional | Metadata only — **never** used to select an equation. |
| `COLUMN_D18O_C` | `d18o_c (VPDB)` | **required** | Measured calcite δ18O, per mil. |
| `COLUMN_EQUATION` | `Calcipy` | **required** | Exact `eq_name` from the catalog (trimmed, case-insensitive). This is the *only* way an equation is selected. |
| `COLUMN_KWARGS` | `Calcipy_kwargs` | optional | Free-text `{key=value, ...}`; `d18o_corr` and `water_correction` are recognized. |

A ready-to-copy example is at `docs/foramcalcipy_input_template.xlsx`
.

## Environmental source

`estimate_batch(..., environment=...)` selects the environmental data source for the whole batch (`"native_woa23_giss"`, `"hybrid_v0.2.1"` or `None`, which means `"native_woa23_giss"`; see [environment.md](environment.md)). It is an execution-level option, **not** a `Calcipy_kwargs` key, and an invalid value or a missing native product raises before any row runs. Appended output columns: `environment_source`, `environment_status`, `temperature_source_*`, `d18o_source_*`, `temperature_edge_cell`, `d18o_edge_cell`, `n_levels_total`, `n_levels_usable`, `deepest_usable_depth_m`, `n_levels_below_box_bathymetry` (hybrid only), `temperature_source_method`, `temperature_n_candidate_cells`, `temperature_tie_resolution`, `temperature_candidates`, `bathymetry_class`, `bottom_depth_m`, `bathymetry_elevation_m`, `bathymetry_ice_caution`, `n_levels_admissible`, `n_levels_below_local_bottom`, `acd_below_local_bottom`, `n_solutions_below_local_bottom` (ETOPO diagnostics; never a constraint). `environment_status` is data availability only (a row with no environmental data still has `status="ok"` and a `NaN` depth).

## Comparing equations for one sample

There is no multi-equation syntax within a single cell. To compare two
equations for the same physical sample, add two rows with the same
coordinates/`d18o_c` and a different `Calcipy` value each — each row is
an independent estimate.

## `Calcipy_kwargs` and `d18o_corr`

`Calcipy_kwargs` is a small, deliberately non-general text format —
**not** `eval()`-based. Supported forms, all equivalent:

```
{d18o_corr=-0.2}
d18o_corr=-0.2
```

Two keys are recognized: `d18o_corr` and `water_correction`. When `d18o_corr` is present, it is
extracted and passed to `foramcalcipy.estimate_calcification_depth` as its
`d18o_corr` keyword — applied once, as
`d18o_c_used = d18o_c_measured + d18o_corr`, identically to the
interactive frontend's own "Advanced: d18o_corr" field. Any other key
produces a row-level error rather than being silently ignored — see
[diagnostics.md](diagnostics.md).

`d18o_corr` is **not** the catalog's `vpdb_corr` field: it corrects the
measured carbonate, whereas `vpdb_corr` adjusts the seawater (below).

### `water_correction`: the seawater adjustment

By default every row adjusts the VSMOW seawater δ¹⁸O by **its equation's own**
catalog value, `k = −vpdb_corr` (added to the water, once). Two ways to change it:

* `estimate_batch(df, ..., water_correction=-0.20)` — one value for every row;
* `{water_correction=-0.20}` in a row's `Calcipy_kwargs` — that row only (it wins
  over the batch-wide value). `{water_correction=0}` disables the adjustment.

An explicit value **replaces** the equation's value (it is not added to it) and is
independent of `d18o_corr`, e.g. `{d18o_corr=-0.2, water_correction=-0.1}`. A
non-numeric value is a row-level `KwargsParseError`; on already-adjusted (legacy
hybrid) water an explicit value makes the row `status="error"`. Output columns:
`water_correction` (the `k` applied), `water_correction_source`
(`catalog` / `user` / `profile_already_adjusted`) and `d18o_w_scale`. Full details
and examples: [seawater_adjustment.md](seawater_adjustment.md).

## Validating before running

```python
import foramcalcipy as fc

df = fc.read_input_excel("my_samples.xlsx")
validation = fc.validate_batch_input(df)   # raises ValueError on structural problems
print(validation.n_rows, "rows,", len(validation.row_issues), "row-level issue(s)")
```

`validate_batch_input` distinguishes two kinds of problems:

- **Structural** (a missing required column, or an empty table) — raised
  immediately as `ValueError`, before any row is inspected.
- **Content** (a missing value, an unknown equation code, an
  out-of-range coordinate, malformed `Calcipy_kwargs`, ...) — collected
  per row as `RowIssue(row_index, message)` in the returned
  `BatchValidationResult`, and never raised. These are exactly the rows
  `estimate_batch` itself would mark `status="error"` for.

## Running the batch

```python
result_df = fc.estimate_batch(df, None)   # default: native environment + depth-ordered inversion
# historical hybrid configuration: fc.estimate_batch(df, fc.load_runtime_dataset(),
#                          environment="hybrid_v0.2.1", inversion_method="legacy")
fc.write_output_excel(result_df, "my_results.xlsx")
```

One failing row never aborts the batch — see
[diagnostics.md](diagnostics.md) for what `status="ok"` vs.
`status="error"` means, and for the full list of output columns.
