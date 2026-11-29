"""Phase A -- characterization of the v0.2.1 vertical inversion.

These tests PASS and document what v0.2.1 (commit 5dd0999) currently does,
including behaviour that is scientifically defective. They exist so that the
planned corrections can be compared against the baseline, and so that
``inversion_method="legacy"`` can later be verified to reproduce it. A passing
test here is NOT a statement that the value is correct.

The expected (correct) behaviour is documented separately in
``test_inversion_expected_behaviour.py``. Real-case values and provenance are in
``tests/baseline_v0_2_1/cases_v0_2_1.json``.

Since Phase B the depth-ordered inversion is the default; the public-API
tests below therefore select ``inversion_method="legacy"`` explicitly, and the
synthetic ones call the private ``_infer_depth``, which is the unchanged v0.2.1
code.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import foramcalcipy
from _reference_inversion import (
    P_FLAT,
    P_FLATMIX,
    P_MIXED,
    P_MONO,
    P_NONMONO,
    P_TAIL,
    Z12,
    identity_equation,
    make_profile_dataset,
)
from foramcalcipy.core import _infer_depth
from foramcalcipy.data import default_runtime_dataset_path

BASELINE = json.loads(
    (Path(__file__).parent / "baseline_v0_2_1" / "cases_v0_2_1.json").read_text(encoding="utf-8")
)
Z = np.array(Z12)


def legacy(pred, obs, depth=Z):
    return _infer_depth(np.array(pred, dtype=float), np.array(depth, dtype=float), obs)


# ---------------------------------------------------------------------------
# Synthetic profiles
# ---------------------------------------------------------------------------


def test_legacy_single_crossing_is_linear_interpolation():
    """Strictly monotonic profile, one crossing: v0.2.1 is correct here."""
    depth, diag, flags = legacy(P_MONO, 0.55)
    assert depth == pytest.approx(87.5)
    assert not any(flags.values())


def test_legacy_absent_crossing_is_nan_with_extrapolation_flag():
    """Observed outside the predicted range -> NaN + was_extrapolated."""
    depth, diag, flags = legacy(P_NONMONO, -0.5)
    assert np.isnan(depth)
    assert flags["was_extrapolated"]


def test_legacy_returns_single_value_for_two_crossings():
    """obs=0.3 crosses at 15 m and 225 m; v0.2.1 silently returns 15.0 only."""
    depth, _, _ = legacy(P_NONMONO, 0.3)
    assert depth == pytest.approx(15.0)


def test_legacy_returns_a_depth_that_is_no_crossing():
    """obs=1.0: true crossings are 58.3 m and 141.7 m, v0.2.1 returns 125.0 m.

    The interpolator sorts by predicted value, so it interpolates between
    neighbours in isotope space (1.2 at 125 m and 0.9 at 150 m or 50 m), not
    between depth neighbours. DEFECT, pinned as current behaviour.
    """
    depth, _, _ = legacy(P_NONMONO, 1.0)
    assert depth == pytest.approx(125.0)


def test_legacy_nonmonotonic_picks_one_branch_arbitrarily():
    """obs=1.3: crossings 87.5 m (rising) and 112.5 m (falling); v0.2.1 gives 112.5."""
    depth, _, _ = legacy(P_NONMONO, 1.3)
    assert depth == pytest.approx(112.5)


def test_legacy_flat_segment_returns_one_arbitrary_point():
    """obs=0.5 equals the profile on a flat segment 10-75 m; v0.2.1 returns 10.0."""
    depth, _, _ = legacy(P_FLAT, 0.5)
    assert depth == pytest.approx(10.0)


def test_legacy_constant_tail_returns_top_of_tail():
    """obs=1.0 equals a constant deep tail 75-300 m; v0.2.1 returns 75.0."""
    depth, _, _ = legacy(P_TAIL, 1.0)
    assert depth == pytest.approx(75.0)


def test_legacy_result_depends_on_input_order():
    """Same (depth, value) pairs, different row order -> different answers.

    Reversal of the non-monotonic profile at obs=1.3 changes 112.5 -> 87.5;
    DEFECT, pinned as current behaviour.
    """
    fwd, _, _ = legacy(P_NONMONO, 1.3)
    rev, _, _ = legacy(np.array(P_NONMONO)[::-1], 1.3, depth=Z[::-1])
    assert fwd == pytest.approx(112.5)
    assert rev == pytest.approx(87.5)


def test_legacy_permutations_do_not_all_agree():
    """Across seeded permutations the legacy answer is not invariant (obs=1.0)."""
    answers = set()
    for seed in range(20):
        idx = np.random.default_rng(seed).permutation(len(Z))
        d, _, _ = legacy(np.array(P_NONMONO)[idx], 1.0, depth=Z[idx])
        answers.add(round(d, 1))
    assert len(answers) > 1


def test_legacy_tangent_contact_is_returned_as_a_plain_depth():
    """obs=1.4 only touches the profile maximum at 100 m (tangent). v0.2.1 returns
    100.0 with no indication that the solution is a tangency."""
    depth, _, flags = legacy(P_NONMONO, 1.4)
    assert depth == pytest.approx(100.0)
    assert not any(flags.values())


def test_legacy_mixed_tangent_and_transverse_returns_one_value():
    """P_MIXED obs=1.0: solutions 20 (tangent), 50, 150 (transverse); v0.2.1 gives 20.0."""
    depth, _, _ = legacy(P_MIXED, 1.0)
    assert depth == pytest.approx(20.0)


def test_legacy_flat_interval_plus_crossing_returns_one_value():
    """P_FLATMIX obs=0.5: flat interval 10-30 m plus a crossing at 100 m; v0.2.1 gives 10.0."""
    depth, _, _ = legacy(P_FLATMIX, 0.5)
    assert depth == pytest.approx(10.0)


def test_legacy_public_api_matches_private_inversion_on_synthetic_profile():
    """The public pipeline returns the same value as ``_infer_depth``."""
    ds = make_profile_dataset(Z12, P_NONMONO)
    res = foramcalcipy.estimate_calcification_depth(
        ds, 0.0, 0.0, 1.3, identity_equation(), inversion_method="legacy", environment="hybrid_v0.2.1"
    )
    assert res.estimated_depth == pytest.approx(112.5)


# ---------------------------------------------------------------------------
# Real manuscript cases (runtime dataset v0.2.1)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def runtime_dataset():
    path = default_runtime_dataset_path()
    if not path.exists():
        pytest.skip("runtime dataset not available")
    return foramcalcipy.load_runtime_dataset()


def _case_params():
    for case in BASELINE["cases"]:
        for eq, expected in case["equations"].items():
            yield pytest.param(case, eq, expected, id=f"{case['sample_id']}-{eq}")


@pytest.mark.parametrize("case,equation,expected", list(_case_params()))
def test_v0_2_1_real_case_acd_is_pinned(runtime_dataset, case, equation, expected):
    res = foramcalcipy.estimate_calcification_depth(
        runtime_dataset, case["latitude"], case["longitude"], case["d18o_c"], equation,
        inversion_method="legacy", environment="hybrid_v0.2.1"
    )
    assert (res.used_latitude, res.used_longitude) == tuple(case["used_cell"])
    assert res.estimated_depth == pytest.approx(expected["v0_2_1_acd"], abs=0.05)
