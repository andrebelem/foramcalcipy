# ForamCalcipy Documentation

This is the documentation hub for **ForamCalcipy**, a scientific Python
library for estimating planktonic foraminiferal calcification depth from
measured calcite δ18O, ocean temperature/seawater-δ18O profiles, and
species-specific isotopic equations.

This directory is kept in plain Markdown so it can be reused as-is by
GitHub, or later published through MkDocs, ReadTheDocs, or an equivalent
static-site generator (see "Roadmap" below) — no tooling decision has been
made yet, and none is required to read these files today.

The same content is also rendered inside the Streamlit app, under its
**Documentation** tab (`app/documentation.py`) — that page reads these
files directly, so there is a single source of truth.

## Contents

| Section | File | Status |
|---|---|---|
| Overview | this file | Complete |
| Getting Started | [getting_started.md](getting_started.md) | Complete |
| Scientific Method | this file, "Scientific Method" below | Complete (describes what is implemented today) |
| Equations & References | [equations.md](equations.md) | Complete, generated from the catalog |
| Batch Input | [batch_format.md](batch_format.md) | Complete |
| Environmental Data | [environment.md](environment.md) | Complete |
| Environmental data installation & attribution | [environment_data.md](environment_data.md) | Complete |
| Diagnostics | [diagnostics.md](diagnostics.md) | Complete |
| About | this file, "About" below | Complete |

## Overview

ForamCalcipy supports two primary usage modes today:

1. **Direct library use** — call `foramcalcipy.estimate_calcification_depth`
   (one observation) or `foramcalcipy.estimate_batch` (a table of
   `sample x equation` rows) from your own Python code. See
   [Getting Started](getting_started.md).
2. **The Streamlit app** (`app/foramcalcipy_app.py`) — an interactive form
   for a single observation, and a batch-Excel workflow, both calling the
   exact same public library functions listed above. The app implements no
   scientific logic of its own.

Both modes are already implemented and exercised by the test suite
(`tests/`). What is **not** implemented yet: a species-to-equation
mapping (the equation is always chosen explicitly), bathymetric
constraints on the estimate, and an estimated calcification *temperature*
(always `None` today — see [diagnostics.md](diagnostics.md)).

## Scientific Method

The intended high-level workflow is:

1. Receive latitude, longitude, measured δ18Oc, species, equation, and an
   optional correction.
2. Obtain vertical profiles of temperature and seawater δ18O at that
   position.
3. Apply the selected species-specific isotopic equation to every depth
   level.
4. Produce a predicted δ18Oc profile as a function of depth.
5. Compare the predicted profile against the observed δ18Oc.
6. Identify the best-fit calcification depth.
7. Apply validity/interpolation/bathymetric constraints.
8. Return the estimate, diagnostics, and (optionally) the full profile.

**What is implemented today** (`foramcalcipy.estimate_calcification_depth`,
in `src/foramcalcipy/core.py`) covers steps 1–6 and part of 7:

- Step 2 is `foramcalcipy.get_environmental_profile`: nearest-*valid*-cell
  search (a cell must have at least one finite `d18o_VPDB` value), then
  extraction of its `t_an`/`d18o_VPDB` profiles — no horizontal
  interpolation is performed, the nearest valid cell's own values are
  returned unmodified.
- Step 3–4 is `foramcalcipy.predict_d18o`, evaluated once per depth level
  of the profile from step 2.
- Steps 5–6 invert the predicted-δ18Oc-vs-depth curve at the observed
  value via `scipy.interpolate.interp1d`, and explicitly **reject**
  (return `NaN` for) any case that would require extrapolation beyond the
  predicted profile's own range.
- Seawater adjustment (`vpdb_corr` applied once per equation, optional
  `water_correction`): see [seawater_adjustment.md](seawater_adjustment.md).
- Step 7 (partial): an explicit, caller-supplied `d18o_corr` may be added
  to the measured `d18o_c` before inversion. **Bathymetric constraints are
  not implemented** — the depth/bathymetry sign convention is still an
  open question.
- Step 8: the full `CalcificationDepthResult`, including the environmental
  and predicted profiles, diagnostics, and validity flags, is always
  returned.

See [equations.md](equations.md) for the exact mathematical forms used in
step 3–4, and [diagnostics.md](diagnostics.md) for the full meaning of
every diagnostic/validity field returned in step 8.

This description distinguishes intended architecture from implemented
functionality — it does not claim anything
beyond what the current code in `src/foramcalcipy/` actually does.

## About

- **Project**: ForamCalcipy (package `foramcalcipy`), previously known
  during development as "Calcipy".
- **Purpose**: estimate planktonic foraminiferal calcification depth from
  calcite δ18O measurements, using published species-specific isotopic
  equations and gridded ocean temperature/seawater-δ18O data.
- **License**: MIT (see `pyproject.toml`).
- **Architecture**: a library-first design — the scientific core
  (`src/foramcalcipy/`) has no dependency on Streamlit; the
  Streamlit app is a thin client of the same public API (`import foramcalcipy`).
- **Data sources**: NASA GISS seawater δ18O, NOAA World Ocean Atlas
  temperature, NOAA ETOPO bathymetry, combined into one runtime NetCDF
  dataset.
- **Authors**:
  - [Andre L. Belem](https://observatoriooceanografico.org/people/andre-belem/)
  - Igor M. Venancio
  - Development support (software, interface and documentation): [F.R.I.D.A.Y.](https://observatoriooceanografico.org/people/friday-bot/)
    ([GitHub](https://github.com/FRIDAY-o2))
  - Andre L. Belem and Igor M. Venancio conceived the scientific idea
    underlying ForamCalcipy; the software architecture, implementation,
    frontend, and current documentation were developed primarily by
    Andre L. Belem, with development support from F.R.I.D.A.Y.

## TODO / Roadmap

This section is intentionally kept visible (not hidden in an issue
tracker) so it travels with the documentation itself:

- **Bibliographic references**: every equation's full citation
  (DOI / journal / volume / pages) is currently marked "To be completed"
  in [equations.md](equations.md) — only the catalog's short
  author/year `reference` string exists today. Do not fill these in
  without checking the original literature.
- **Documentation platform**: this Markdown tree is written to be reused
  as-is by MkDocs, ReadTheDocs, or a similar static-site generator later;
  no such migration has happened yet.
- **Unresolved scientific questions**:
  bathymetric constraints and the depth/bathymetry sign convention. The
  `vpdb_corr` field is now applied (see [seawater_adjustment.md](seawater_adjustment.md));
  five catalog values (the four Spero calibrations and von Langen) are not
  confirmed against the reference table.
