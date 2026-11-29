# v0.2.1 baseline fixtures

`cases_v0_2_1.json` pins what ForamCalcipy v0.2.1 (commit 5dd0999, tag
`v0.2.1`) returns for two real manuscript cases and fingerprints the shipped
runtime NetCDF. It is a **characterization baseline of a known-defective
state**, kept so that the effect of the planned corrections (branch
`fix/environmental-data-and-acd-inversion`) can be measured against it.

Do not edit values to make a test pass. A change of baseline requires an
explicit, reviewed decision. Test layout:

- `tests/test_inversion_legacy_baseline.py` -- passing tests: current behaviour.
- `tests/test_inversion_expected_behaviour.py` -- reference-crossing checks
  (passing) and `xfail(strict=True)` tests for the defects and the approved
  future API. strict means they fail the suite when the defect is fixed, to
  force removal of the marker.
- `tests/test_dataset_invariants.py` -- dataset fingerprint (passing) and
  invariants (xfail for the repeated-temperature tails).

## Repeated-temperature column counts (2,646 vs 3,743)

Both measure the nearest-value vertical fill artefact in `t_an`; they differ by
definition and are both reproduced in `tests/test_dataset_invariants.py`:

| count | definition | status |
|---|---|---|
| 3,743 | run of identical float32 values ending at the deepest valid level, length >= 5 levels (>= 4 equal pairs) | pinned by the Phase A tests |
| 2,645 | same, length >= 6 levels (>= 5 equal pairs), exact equality; also the number found anywhere in the column | |
| 2,646 | >= 5 equal consecutive pairs (>= 6 levels) anywhere in the column after rounding to 3 decimals; the figure quoted in the audit report | one column more than the exact count, due to rounding |

41,336 wet columns in total. A 5-level cutoff is a test diagnostic only and is
not used by the library.

## M35003-4 isotope-input provenance (UNRESOLVED, three distinct records)

M35003-4 appears with three different `d18o_c` values, kept as three separate
source records in `cases_v0_2_1.json` (none is assumed equal to another):

| record | d18o_c | lat, lon | source |
|---|---|---|---|
| A | -2.17 | 12.09, -61.243 | manuscript audit table `global_deep_acd_audit.csv` (Mulitza compilation); reproduces the audit's ACDs |
| B | -2.15 | 12.09, -61.2433 | manuscript `data/raw_Malevich2019_coretops.csv` (Waelbroeck et al 2005 row) |
| C | -2.1293333 | 12.09, -61.2433 | same raw file, second row for the core; origin of the value not established |

All fall in cell (12.5, -61.5) and give different results (e.g. Farmer2007_G_ruber_p:
1077.3 / 1788.6 / 1493.5 m under v0.2.1). Which is the intended input is for the
manuscript authors to decide.

## Why the v0.2.1 depth sometimes is not a crossing

`interp1d(x=predicted, y=depth)` sorts by predicted value, so it interpolates
between the two profile levels that are nearest to the observation IN ISOTOPE
VALUE, which can be hundreds of metres apart. Examples (source record A):
Farmer2007_G_ruber_w interpolates between -2.2206 at 0 m and -2.1531 at 800 m
and returns 599.7 m, while the profile equals -2.17 only at 6.3 m;
Malevich2019_G_ruber interpolates between -2.1877 at 400 m and -2.0666 at 50 m
and returns 348.8 m (the real crossings are 37.6 and 388.3 m).
`tests/test_inversion_consistency.py` verifies that every crossing of the
depth-ordered method reproduces the observation by interpolation between
adjacent depth levels of the very same predicted profile.

## Tangent solutions

Tests distinguish tangent contacts (profile touches the observed value without
crossing) from transverse crossings, and count a solution where two adjacent
segments meet at the observed value once. Classification at the first/last
level or next to a NaN level is undefined (reported as transverse) and is an
open question; no real case depends on it.
