# Diagnostics

Every estimate ForamCalcipy produces carries diagnostic information
alongside the numeric result, so a `NaN` depth (or an unexpected one) can
be understood rather than silently trusted or silently dropped. This page
documents the fields actually returned by
`foramcalcipy.EnvironmentalProfile` and
`foramcalcipy.CalcificationDepthResult` (`src/foramcalcipy/data.py`,
`src/foramcalcipy/core.py`) — nothing here is aspirational.

## `EnvironmentalProfile` diagnostics

> The fields below describe the **hybrid** source (nearest valid cell). The native
> GISS 1° + WOA23 0.25° source (containing boxes, independent per-variable provenance,
> `environment_status`, usable-level diagnostics) is documented in
> [environment.md](environment.md); `environment_status` is data availability, not the
> numerical `solution_status`.

Produced by `foramcalcipy.get_environmental_profile` when it selects the
nearest **valid** ocean grid cell (a cell needs at least one finite
`d18o_VPDB` value across depth — no other variable is checked):

| Field | Meaning |
|---|---|
| `distance_nm` | Planar-approximation distance (nautical miles) from the requested coordinate to the cell actually used. This is a different computation from the nearest-cell *search* metric itself (squared Euclidean distance in raw degrees) — see the `data.py` module docstring. |
| `is_coastal` | `True` when the used cell's `depth_min` exceeds the legacy "near coast" threshold of `-100` (in the dataset's negative-elevation convention). A caution, not a rejection. |
| `diagnostics` | Ordered, human-readable messages: the distance to the used cell, a coastal caution (if any), and a count of missing (`NaN`) `d18o_VPDB`/temperature depth levels (if any). |

The requested coordinate is **never** horizontally interpolated between
grid cells — the nearest valid cell's own profile is returned unmodified.

## `CalcificationDepthResult` fields

| Field | Meaning |
|---|---|
| `d18o_c_measured` | Exactly what the caller supplied — never modified. |
| `d18o_corr` | The explicit, caller-supplied correction to the measured carbonate actually applied (default `0.0`). Not `vpdb_corr` — see [seawater_adjustment.md](seawater_adjustment.md). |
| `water_correction` | The algebraic adjustment `k` (‰) added once to the seawater δ¹⁸O before the equation: `−vpdb_corr` of the equation by default, or the explicit `water_correction` argument (`0.0` = none). `0.0` with source `profile_already_adjusted` is a legacy profile that already carried its own shift, not a zero adjustment. |
| `water_correction_source` | `"catalog"`, `"user"` or `"profile_already_adjusted"`. |
| `environmental_profile.d18o_w_scale` (batch column `d18o_w_scale`) | `"VSMOW"` (raw GISS water) or `"legacy_vpdb_fixed_offset"` (hybrid/pre-shifted water, used as is). |
| `observed_d18o_c` | `d18o_c_measured + d18o_corr`; the value actually used for the depth inversion. |
| `estimated_depth` | Meters, positive downward, rounded to 1 decimal place. `NaN` when `insufficient_data`, `was_extrapolated`, or `interpolation_error` is `True`, and (default depth-ordered inversion) when there is no single isolated solution: `solution_status` is `"multiple"`, `"flat_interval"` or `"none"`. See [Depth-ordered inversion](#depth-ordered-inversion). |
| `estimated_temperature` | **Always `None`** today — no legacy behavior exists to derive a calcification temperature yet (see `core.py` module docstring, "Estimated temperature"). This is a known gap, not a bug. |
| `is_coastal` | Carried through from `EnvironmentalProfile.is_coastal`. |
| `was_extrapolated` | `True` when the observed `d18o_c` fell outside the predicted profile's finite range; the interpolated depth is then **discarded** and replaced with `NaN` rather than trusted as an extrapolation. |
| `insufficient_data` | `True` when fewer than two finite `(predicted_d18o_c, depth)` pairs were available to interpolate. |
| `interpolation_error` | `True` when building or evaluating the interpolator raised an exception. |
| `diagnostics` | All messages in generation order: `EnvironmentalProfile` diagnostics, then the equation's validity-range warning (if the queried temperature fell outside `[t_min, t_max]`), then the depth-inference diagnostic (if any). |
| `environmental_profile` / `predicted_profile` | The full nested profiles, for plotting/inspection (see `PredictedProfile.mismatch`: `predicted - observed` at every depth, diagnostic-only). |

## Depth-ordered inversion

The default inversion (`inversion_method="depth_ordered"`) keeps the profile in depth order and finds every depth where the predicted `d18o_c` profile equals `observed_d18o_c`, joining **adjacent valid depth levels only** (a missing level is never bridged). The original `interp1d` inversion is available unchanged as `inversion_method="legacy"` for reproducibility; its sorting by isotope value can return depths that are not solutions and silently hides other solutions.

Mathematics (per mil, depth in m, positive down): with levels `z_1 < … < z_n`, predicted `p_i` and observed `o`, `r_i = p_i − o`.

- **Transverse crossing**: `r_i · r_(i+1) < 0`, depth `z_i + (z_(i+1) − z_i)·(−r_i)/(r_(i+1) − r_i)`.
- **Contact at a level** (`r_i == 0`, exact equality, no tolerance), counted once even though two segments meet there: *tangent* if both neighbours are on the same side (profile touches without crossing); transverse if on opposite sides; *boundary* if the level is first/last or next to a missing level (not classified as tangent or transverse).
- **Flat interval**: two or more adjacent levels with `r == 0` give `(z_top, z_bottom)`.

| Field | Meaning |
|---|---|
| `crossings` | All isolated solutions (transverse, tangent, boundary), depth-ordered, full precision. Always reported, independent of `depth_selection`. |
| `flat_intervals` | `(z_top, z_bottom)` pairs where the profile equals the observation exactly. |
| `n_crossings` | `len(crossings)`. |
| `solution_status` | `"unique"` (one isolated solution, no interval), `"flat_interval"` (one interval, no isolated solution), `"multiple"` (any other combination of ≥ 2 solutions), `"none"`. |
| `tangent_touch` / `tangent_depths` | A tangent contact is among the solutions (never discarded). |
| `boundary_touch` / `boundary_depths` | An exact contact at a profile edge or next to a missing level. |
| `inversion_method`, `depth_selection` | `"depth_ordered"`/`"legacy"`; `"none"`, `"shallowest"` or `"deepest"` (the policy actually applied). |

`estimated_depth` is the rounded solution for `"unique"` and `NaN` otherwise. `depth_selection="shallowest"` or `"deepest"` (explicit, opt-in) picks among the isolated solutions only — never a flat interval — and does not hide any solution. No solution is discarded for being deep or by any depth threshold. A lone boundary contact is `"unique"` with a finite depth and `boundary_touch=True`; two or more flat intervals are `"multiple"`.

**`solution_status` is purely numerical.** It says how many places the predicted profile equals the observation, nothing about whether a depth is biologically plausible, inside the calibration's validity range, or a scientifically supported calcification depth; `"unique"` is not a validity statement and `"multiple"` is not an error. Deciding between solutions is an interpretation step left to the user.

**Execution-level options.** `inversion_method` and `depth_selection` are keyword arguments of `estimate_calcification_depth`, `compare_equations` and `estimate_batch` (and selectboxes in the Streamlit app). They are not `Calcipy_kwargs` keys, whose contract (only `d18o_corr`) is unchanged; invalid values raise `ValueError` before any row is processed. In batch output the columns `solution_status`, `n_crossings`, `crossings`, `flat_intervals`, `tangent_touch`, `boundary_touch`, `surface_flag`, `inversion_method` and `depth_selection` are appended.

**Precision.** `crossings` and `estimated_depth_unrounded` keep full precision; `estimated_depth` is rounded to 1 decimal.

## Diagnostic `surface_flag`

`surface_flag` (result field and batch column) describes the shape of the predicted δ¹⁸O<sub>c</sub> profile when the observation has **no solution**. It is `False` by default and for every result with a solution. It is `True` only when `solution_status == "none"` (no crossing, contact or flat interval, and neither `insufficient_data` nor `interpolation_error`) and all of the following hold, with the levels in depth order and the residual `r(z) = δ¹⁸O_c,pred(z) − δ¹⁸O_c,obs` (depth positive downward):

1. **Coverage.** The first level of the profile's depth grid (0 m for the native and hybrid sources) is valid, and the first three levels (0, 10 and 20 m) are consecutive valid levels. A profile with a gap at the top is not flagged.
2. **Sign.** `r > 0` at every valid level: the observed δ¹⁸O is lighter than the whole predicted profile.
3. **Minimum at the surface.** `|r|` at the first level is smaller than at every other valid level by more than 0.01 ‰. A tie is not flagged.
4. **Not flat.** The mean increase of `|r|` with depth across the three levels is at least 0.001 ‰/m.
5. **Consistent shallow trend.** `|r|` does not decrease at any step of the window (tolerance 0.0001 ‰, the rounding of the prediction), so the residual approaches zero toward the surface.

| Parameter (`foramcalcipy.core`) | Value |
|---|---|
| `SURFACE_WINDOW_LEVELS` | 3 levels |
| `SURFACE_TIE_TOLERANCE` | 0.01 ‰ |
| `SURFACE_MIN_GRADIENT` | 0.001 ‰/m |
| `SURFACE_STEP_TOLERANCE` | 0.0001 ‰ |

These are the reference parameters of the exploratory audit of the manuscript's global application, which flagged 203 of the 435 primary observations without a crossing.

**What the flag means.** A flagged observation is *compatible with a solution shallower than the first level of the profile*. The flag describes the isotope profile, not the organism:

- it assigns no depth (neither 0 m nor any other);
- `estimated_depth` stays `NaN` and `solution_status` stays `"none"`, so the calcification depth remains undetermined;
- it does not imply a habitat. A residual that is positive at the surface is equally compatible with conditions warmer or isotopically lighter than the annual-mean profile, for example seasonality, or with a calibration or seawater δ¹⁸O offset.

Ambiguous profiles stay unflagged. The ±0.1 ‰ perturbation of the observation used in the audit is a separate sensitivity analysis and is not part of the flag.

## Batch-mode `status`

`foramcalcipy.estimate_batch` adds one more field per row, `status`:

- **`"ok"`** — `estimate_calcification_depth` ran to completion for that
  row. This includes the case where the estimated depth is `NaN` with an
  explanatory diagnostic (e.g. extrapolation was rejected) — that is
  normal, successful behavior, not a row-level error.
- **`"error"`** — the row itself could not be processed: an unknown
  equation code, an invalid/missing coordinate or `d18o_c`, or malformed
  `Calcipy_kwargs`. The row's original input columns are preserved, its
  computed columns are `NaN`/`None`, and `diagnostics` records the cause.
  One bad row never aborts the rest of the batch.

An *unexpected* exception (a programming error, not one of the cases
above) is **not** caught — it propagates and fails the batch loudly,
deliberately (no broad `except Exception` blocks are used).

## Comparison-mode `status`

`compare_equations` (and Advanced mode in the app) classify each equation:

| status | meaning |
| --- | --- |
| `ok` | a depth was estimated |
| `extrapolation rejected` | observed `d18o_c` outside the predicted profile range |
| `insufficient data` | fewer than two finite profile points |
| `interpolation error` | the interpolation raised |
| `multiple solutions` / `flat interval` | numerical solution sets; see Depth-ordered inversion |
| `environmental data unavailable` | the selected environmental box has no temperature or d18O_w (see [environment.md](environment.md)) |
| `error` | the equation could not be evaluated (message preserved) |

The message column holds the joined diagnostics (or the error text), including
temperature-outside-validity-range warnings.

## Where to look next

- [equations.md](equations.md) — the per-equation validity range that can
  trigger the equation warning above.
- [seawater_adjustment.md](seawater_adjustment.md) — `vpdb_corr`, the explicit
  `water_correction`, sign, default, examples and the verified catalog values.
- [batch_format.md](batch_format.md) — `Calcipy_kwargs`/`d18o_corr`/`water_correction`, and
  `validate_batch_input`'s row-level pre-flight checks (the same content
  errors listed under batch `status="error"` above).
