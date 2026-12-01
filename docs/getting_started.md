# Getting Started

This page shows the minimum needed to use ForamCalcipy directly as a
Python library. It documents the current public API only — see
`src/foramcalcipy/__init__.py` for the authoritative list of exported
names.

## Installation

From the repository root, in a virtual environment:

```bash
pip install -e .
```

Running the test suite needs the `dev` extra (pytest):

```bash
pip install -e ".[dev]"
```

The Streamlit app needs the `app` extra — see the Streamlit app's own
section in [../README.md](../README.md).

## Importing the package

```python
import foramcalcipy as fc
```

Importing the package performs no scientific I/O — no NetCDF file is opened and no CSV is parsed until
you explicitly call a loading function.

## Loading the equation catalog

```python
catalog = fc.load_equation_catalog()
print(len(catalog), "equations available")
for record in catalog[:5]:
    print(record.eq_id, record.eq_name, record.source)
```

Look up a single equation by name (trimmed, case-insensitive):

```python
eq = fc.get_equation("KimONeil1997_Inorganic")
```

See [equations.md](equations.md) for what every field on an
`EquationRecord` means, and for the full, generated list of equations
currently in the catalog.

## Environmental data

Install the environmental data once (about 545 MB, checksum-verified; see
[environment_data.md](environment_data.md)):

```bash
foramcalcipy-data install
```

The calls below then use the native GISS/WOA23/ETOPO environment and the
depth-ordered inversion by default; pass `None` where a dataset is expected.

## Loading the (historical) runtime dataset

Only needed for the historical hybrid configuration (`environment="hybrid_v0.2.1"`,
`inversion_method="legacy"`), and only if you have a hybrid NetCDF, which is not distributed:

```python
dataset = fc.load_runtime_dataset()
```

By default this resolves the packaged dataset under `data/runtime/`,
independent of your current working directory. An explicit path, or the
`FORAMCALCIPY_RUNTIME_DATASET` environment variable, can override it (see
`foramcalcipy.load_runtime_dataset` docstring). Loading it does not read
the whole file into memory.

## A single calcification-depth estimate

```python
result = fc.estimate_calcification_depth(
    None,
    latitude=17.575,
    longitude=-65.37,
    d18o_c=1.86,
    equation="KimONeil1997_Inorganic",
)

print(result.estimated_depth)   # meters, positive downward, or NaN
print(result.diagnostics)       # tuple of human-readable messages
```

`result` is a `CalcificationDepthResult` — see
[diagnostics.md](diagnostics.md) for the full meaning of every field,
including the validity flags (`is_coastal`, `was_extrapolated`,
`insufficient_data`, `interpolation_error`).

## Comparing several equations

`compare_equations` evaluates several equations for one observation. The
environmental profile is retrieved once and shared; each equation is then
processed by the same procedure as `estimate_calcification_depth`, so a
single-equation comparison gives identical numbers. A failing equation
(e.g. a zero linear coefficient, a negative quadratic discriminant) gets
`status="error"` and its message without affecting the others.

```python
import foramcalcipy as fc

mine = fc.create_equation("my_calibration", 16.1, -4.64, t_min=0, t_max=30)
cmp = fc.compare_equations(
    None, 17.575, -65.37, 1.86, ["KimONeil1997_Inorganic", mine],
    catalog=fc.load_equation_catalog(),
)
for o in cmp.outcomes:
    print(o.equation.eq_name, o.status, o.result and o.result.estimated_depth)
```

Custom equations can be saved/loaded with `fc.equations_to_json` /
`fc.equations_from_json` (versioned schema; validation via `create_equation`;
atomic - any invalid entry rejects the whole document).

**Advanced mode in the Streamlit app.** In the Interactive tab, switch
*Mode* to *Advanced* to pick any number of catalog equations (searchable;
default pre-selection uses a trimmed, case-insensitive match of the entered
species against each equation's `source` field, for filtering and labelling
only - it is not a species-to-equation mapping) and optional session-only
custom equations. Each equation's `vpdb_corr` is applied once to the seawater δ¹⁸O (k = −`vpdb_corr`, VSMOW water; an explicit `water_correction` replaces it — see [seawater_adjustment.md](seawater_adjustment.md)). The results table
reports "Not currently calculated" for temperature at the estimated depth,
as in Standard mode; the figure and table can be downloaded (PNG 300 dpi,
PDF, SVG; CSV).

## Next steps

- [equations.md](equations.md) — every available equation, and the exact
  math ForamCalcipy evaluates.
- [batch_format.md](batch_format.md) — running many observations at once
  from a table.
- [diagnostics.md](diagnostics.md) — interpreting every returned field.
