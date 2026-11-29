# Legacy regression oracle

**This is a legacy regression oracle, not a scientifically validated
reference.** It freezes the observable behavior of the previous Calcipy
implementation (the adjacent `calcipy` repository, commit-local working
tree) so that migration into `src/foramcalcipy/` can be checked against
"did the behavior change" rather than "is the behavior correct". None of
the open scientific ambiguities (isotope-scale
corrections, `Calcipy_kwargs`/`d18o_corr`, quadratic root selection,
extrapolation policy, bathymetric signs, thermal uncertainty) are resolved
or endorsed by these files.

## How it was generated

`scripts/generate_legacy_oracle.py` (run from this repository) loads
`../calcipy/notebooks/new_prototype.ipynb` read-only, executes it with
`nbclient` from its own directory (so its relative asset paths resolve
exactly as before), and serializes the results. The legacy notebook file
itself is never modified.

**One minimal, non-scientific patch is applied to the in-memory copy before
execution**: a single `from scipy.interpolate import interp1d` cell is
inserted before the batch loop, because the committed notebook calls
`interp1d` without ever importing it. Without this patch, every row raises
a swallowed `NameError` inside a bare `except Exception`, and — because the
notebook's `DEBUG` flag is `False` — the except branch never builds its own
message and silently re-appends whatever diagnostic string was already in
scope, so all 24 rows come out `NaN` with no "Interpolation error" text at
all. This patch was verified to reproduce, digit for digit, the
`Calcification Depth [m]` values and `Calcipy MSGs` text that were already
cached inside `new_prototype.ipynb` from an earlier, undocumented run. See the script's module docstring
for the exact wording of the inserted cell. No formula, coefficient,
isotope-scale handling, interpolation method, root-selection rule, or
bathymetric field is touched.

Regenerate with:

```bash
python scripts/generate_legacy_oracle.py
```

Requires the legacy `calcipy` repository, which is not distributed with
ForamCalcipy (sibling of this one by default; override with `--legacy-repo`),
and `nbformat`, `nbclient` and `ipykernel` (not part of the `dev` extra:
`pip install nbformat nbclient ipykernel`; the registered `python3` Jupyter
kernel is the one that executes the legacy notebook), plus pandas, numpy,
xarray, scipy and openpyxl (installed with ForamCalcipy). See the script's
module docstring for details. The committed files below, and the tests that
read them, need none of this.

## Files

- `example_calcipy_legacy_oracle.csv` — the legacy `df_output` table for
  all 24 rows of `backend/assets/Example_calcipy.xlsx`, verbatim, plus four
  boolean columns (`has_extrapolation_warning`, `has_coastal_warning`,
  `has_interpolation_error`, `has_insufficient_data`) that only *parse* the
  existing `Calcipy MSGs` text — no new value is computed.
- `representative_cases_index.csv` — for 6 representative rows: requested
  vs. actually-used latitude/longitude, distance to the selected grid cell
  (nautical miles), equation, `Calcipy_kwargs`, measured `d18o_c`, the
  frozen depth, and the frozen message text.
- `profiles/case_<NN>_profile.csv` — for the same 6 rows: the vertical
  profile actually used (`depth`, `t_an`, `t_sdo`, `d18o_VPDB`,
  `d18o_c_predicted`), including the dataset's trailing `NaN` levels
  exactly as returned (no gap-filling applied here).

## Representative cases and why they were picked

| row_index | ID | Why |
| --- | --- | --- |
| 0 | M35018-1 | Baseline case: nearest-valid-cell path, coastal caution message, valid interpolated depth. |
| 1 | M35018-1 C | Same location/equation as row 0 but with `Calcipy_kwargs={d18o_corr=-0.2}` present. Produces the *identical* depth (622.3 m) as row 0 — confirms the legacy pipeline never applies `d18o_corr`, it only carries the text through unused. |
| 2 | M35018-1 B | Same location as row 0, different equation (`KimONeil1997`, a quadratic form with `c` present) — exercises the smallest-absolute-root selection. |
| 8 | GeoB1116-1 | Extrapolation case: measured `d18o_c` falls outside the predicted profile's range, so the legacy code overwrites the interpolated value with `NaN` and appends an extrapolation warning. |
| 10 | GeoB1116-1 B | Same location as row 8, different equation (`Mulitza2003_G_ruber`, linear) — same nearest cell, but a valid (non-extrapolated) depth. |
| 16 | GeoB4304-1 | A location where the nearest valid cell does **not** trigger the "Near coast" caution — contrasts with the coastal cases above. |

## What is guaranteed and what is not

- Determinism was verified: two independent regenerations produced
  byte-identical files.
- No case in this 24-row example set exercises the "Interpolation error"
  or "Not enough valid data points" messages, or the `t_sd` (vs. `t_sdo`)
  divergence explored in `Calcipy_Prototyping.ipynb`. That notebook's final
  function cells are independently confirmed non-executable (undefined
  `session.equation`/`eq_ruber`/`dataset=` call) and are not part of this
  oracle.
- Species-to-equation expansion and the `d18o_corr=-0.2` text originate
  from `notebooks/create_Calcipy_Example.ipynb` (data-prep only, not part
  of the library) and are preserved here only as recorded input columns.
