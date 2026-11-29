"""Phase A -- diagnostics and invariants of the shipped runtime NetCDF (v0.2.1).

READ-ONLY checks: the dataset is opened, never written or regenerated.

* Fingerprint tests (PASS) pin the measured state of the v0.2.1 dataset so any
  accidental or deliberate change to it is visible. Values and provenance:
  ``tests/baseline_v0_2_1/cases_v0_2_1.json``.
* Invariant tests (PASS) state properties that already hold and must keep
  holding in any rebuilt dataset (consistent T / d18O masks).
* ``xfail(strict=True)`` tests state a property the dataset SHOULD have but does
  not: no repeated-temperature tails produced by nearest-value gap filling.

The "5 identical trailing values" criterion is a diagnostic to detect the
fill artefact (identical float32 values over >= 5 successive levels, which
real measured profiles essentially never produce); it is not a scientific
depth or value threshold and is not used by the library.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import foramcalcipy
from foramcalcipy.data import default_runtime_dataset_path

FINGERPRINT = json.loads(
    (Path(__file__).parent / "baseline_v0_2_1" / "cases_v0_2_1.json").read_text(encoding="utf-8")
)["dataset_fingerprint"]
MIN_IDENTICAL_TAIL = 5


@pytest.fixture(scope="module")
def arrays():
    if not default_runtime_dataset_path().exists():
        pytest.skip("runtime dataset not available")
    ds = foramcalcipy.load_runtime_dataset()
    return ds, ds["t_an"].values, ds["d18o_VPDB"].values


def _trailing_identical_run(t):
    """Per column: length of the run of identical finite values ending at the
    deepest finite level (0 for fully-NaN columns)."""
    finite = np.isfinite(t)
    nz, ny, nx = t.shape
    out = np.zeros((ny, nx), dtype=int)
    last = np.where(finite.any(0), nz - 1 - np.argmax(finite[::-1], axis=0), -1)
    for i in range(ny):
        for j in range(nx):
            k = last[i, j]
            if k < 0:
                continue
            v = t[:, i, j]
            r = 1
            while k - r >= 0 and finite[k - r, i, j] and v[k - r] == v[k]:
                r += 1
            out[i, j] = r
    return out


@pytest.fixture(scope="module")
def tail_runs(arrays):
    return _trailing_identical_run(arrays[1])


# ---------------------------------------------------------------------------
# Characterization of v0.2.1 (passing)
# ---------------------------------------------------------------------------


def test_grenada_cell_has_constant_temperature_from_75_to_3000_m(arrays):
    ds, _, _ = arrays
    g = FINGERPRINT["grenada_cell"]
    col = ds["t_an"].sel(lat=g["lat"], lon=g["lon"])
    tail = col.sel(depth=slice(g["first_repeated_depth_m"], g["last_repeated_depth_m"])).values
    assert len(tail) == g["n_repeated_levels"]
    assert np.all(tail == tail[0])
    assert float(tail[0]) == pytest.approx(g["repeated_t_an_value"], abs=1e-4)


def test_v0_2_1_wet_column_count(arrays):
    assert int(np.isfinite(arrays[1]).any(axis=0).sum()) == FINGERPRINT["n_wet_columns"]


def test_v0_2_1_count_of_columns_with_repeated_temperature_tail(tail_runs):
    assert int((tail_runs >= MIN_IDENTICAL_TAIL).sum()) == FINGERPRINT[
        "n_columns_with_ge5_trailing_identical_t_an"
    ]


# ---------------------------------------------------------------------------
# Invariants that hold today and must persist (passing)
# ---------------------------------------------------------------------------


def test_temperature_and_d18o_masks_are_identical(arrays):
    """Every level is either valid in both variables or missing in both."""
    _, t, d = arrays
    assert int((np.isnan(t) != np.isnan(d)).sum()) == FINGERPRINT["n_columns_t_and_d18o_mask_mismatch"]


def test_depth_axis_is_strictly_increasing(arrays):
    depth = arrays[0]["depth"].values
    assert np.all(np.diff(depth) > 0)


def test_no_missing_levels_inside_valid_columns(arrays):
    """Valid levels form a contiguous block starting at the surface (no interior NaN gaps)."""
    _, t, _ = arrays
    finite = np.isfinite(t)
    n_valid = finite.sum(axis=0)
    # first n_valid levels all finite <=> cumulative count equals index+1 wherever finite
    idx = np.arange(t.shape[0])[:, None, None]
    interior_gap = (finite & (idx >= n_valid[None])).any(axis=0)
    assert not interior_gap.any()


# ---------------------------------------------------------------------------
# Known defect (xfail strict)
# ---------------------------------------------------------------------------


@pytest.mark.xfail(strict=True, reason="known v0.2.1 defect: nearest-value fill freezes T below the last real level; expected fixed in Phase C/D")
def test_no_repeated_temperature_tails(tail_runs):
    assert int((tail_runs >= MIN_IDENTICAL_TAIL).sum()) == 0


@pytest.mark.xfail(strict=True, reason="known v0.2.1 defect (Grenada 12.5N 61.5W); expected fixed in Phase C/D")
def test_grenada_temperature_is_not_constant_below_75_m(arrays):
    ds, _, _ = arrays
    col = ds["t_an"].sel(lat=12.5, lon=-61.5).sel(depth=slice(75, 3000)).values
    assert len(np.unique(col)) > 1


# ---------------------------------------------------------------------------
# Definitions behind the two repeated-temperature counts (passing)
# ---------------------------------------------------------------------------


def _max_equal_pair_run(t, decimals=None):
    """Per column: longest run of consecutive level pairs with equal temperature
    (both finite). ``decimals`` rounds first."""
    a = t if decimals is None else np.round(t, decimals)
    eq = np.diff(a, axis=0) == 0  # NaN comparisons are False
    out = np.zeros(t.shape[1:], dtype=int)
    cur = np.zeros_like(out)
    for k in range(eq.shape[0]):
        cur = np.where(eq[k], cur + 1, 0)
        out = np.maximum(out, cur)
    return out


def test_count_definitions_3743_vs_2646_vs_2645(arrays, tail_runs):
    """Why the audit quoted 2,646 and these tests pin 3,743.

    * 3,743: columns whose run of IDENTICAL float32 values ending at the deepest
      valid level has >= 5 levels (>= 4 equal pairs). Exact equality; trailing
      run only.
    * 2,646: the earlier diagnostic required >= 5 equal consecutive PAIRS (i.e. a
      run of >= 6 levels) anywhere in the column, with temperatures rounded to 3
      decimals. Exactly: unrounded this is 2,645; rounding to 3 decimals adds one
      column that is not an exact repeat.
    The two counts therefore differ by definition (>=5 levels vs >=6 levels),
    not because they measure different artefacts.
    """
    _, t, _ = arrays
    assert int((tail_runs >= 5).sum()) == 3743
    assert int((tail_runs >= 6).sum()) == 2645
    assert int((_max_equal_pair_run(t) >= 5).sum()) == 2645
    assert int((_max_equal_pair_run(t, 3) >= 5).sum()) == 2646
