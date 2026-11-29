"""Phase A -- expected (scientifically correct) behaviour of the inversion.

Counterpart of ``test_inversion_legacy_baseline.py``. Two kinds of test:

* ordinary tests (PASS) that validate the test-only reference crossing finder
  against hand-computed values and against the manuscript audit's crossings
  for the real cases -- these state the mathematics, independent of the library;
* ordinary tests of what the library should do, per the PI decisions of the
  correction plan. They were ``xfail(strict=True)`` in Phase A and became
  passing tests when Phase B implemented the depth-ordered inversion.

Implemented API (Phase B):
  * every genuine depth-ordered crossing reported in ``crossings`` /
    ``n_crossings`` / ``solution_status``, independent of any selection policy;
  * ``estimated_depth`` is NaN by default when there are several crossings;
  * ``depth_selection`` in {"none" (default), "shallowest", "deepest"};
  * ``inversion_method="legacy"`` reproduces v0.2.1;
  * flat solution intervals are stored apart in ``flat_intervals`` as
    ``(z_top, z_bottom)`` pairs; scalar depth selection never applies to them;
  * isolated crossings plus flat intervals -> ``solution_status="multiple"``;
  * tangent contacts (profile touches the observation without crossing) are
    valid solutions kept in ``crossings`` and flagged by ``tangent_touch=True``;
    a solution where two adjacent segments meet is counted once;
  * flat-interval detection uses exact equality (no tolerance);
  * deep solutions are never rejected for being deep; no depth thresholds.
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
    point_depths,
    reference_solutions,
    tangent_depths,
)
from foramcalcipy.data import default_runtime_dataset_path

BASELINE = json.loads(
    (Path(__file__).parent / "baseline_v0_2_1" / "cases_v0_2_1.json").read_text(encoding="utf-8")
)


def run(depth, pred, obs, **kw):
    ds = make_profile_dataset(depth, pred)
    return foramcalcipy.estimate_calcification_depth(ds, 0.0, 0.0, obs, identity_equation(), environment="hybrid_v0.2.1", **kw)


# ---------------------------------------------------------------------------
# Reference finder -- sanity (passing)
# ---------------------------------------------------------------------------


def test_reference_single_crossing():
    assert point_depths(reference_solutions(P_MONO, Z12, 0.55)) == pytest.approx([87.5])


def test_reference_two_crossings_depth_ordered():
    assert point_depths(reference_solutions(P_NONMONO, Z12, 0.3)) == pytest.approx([15.0, 225.0])
    assert point_depths(reference_solutions(P_NONMONO, Z12, 1.0)) == pytest.approx(
        [58.33333, 141.66667], abs=1e-4
    )


def test_reference_no_crossing():
    assert reference_solutions(P_NONMONO, Z12, -0.5) == []


def test_reference_flat_segment_is_an_interval_not_a_point():
    assert reference_solutions(P_FLAT, Z12, 0.5) == [("interval", 10.0, 75.0)]
    assert reference_solutions(P_TAIL, Z12, 1.0) == [("interval", 75.0, 300.0)]


def test_reference_is_input_order_invariant():
    idx = np.random.default_rng(3).permutation(len(Z12))
    shuffled = reference_solutions(np.array(P_NONMONO)[idx], np.array(Z12)[idx], 1.0)
    assert shuffled == reference_solutions(P_NONMONO, Z12, 1.0)


def test_reference_tangent_is_distinguished_from_transverse_node():
    sols = reference_solutions(P_NONMONO, Z12, 1.4)
    assert sols == [("tangent", 100.0)]
    # obs=0.4 hits a node (20 m) transversally: classified "point", counted once
    sols = reference_solutions(P_NONMONO, Z12, 0.4)
    assert [s[0] for s in sols] == ["point", "point"]
    assert point_depths(sols) == pytest.approx([20.0, 212.5])


def test_reference_mixed_tangent_and_transverse_nodes_counted_once_each():
    sols = reference_solutions(P_MIXED, Z12, 1.0)
    assert sols == [("tangent", 20.0), ("point", 50.0), ("point", 150.0)]
    assert tangent_depths(sols) == [20.0]


def test_reference_flat_interval_and_crossing_are_separate_solutions():
    assert reference_solutions(P_FLATMIX, Z12, 0.5) == [("interval", 10.0, 30.0), ("point", 100.0)]


def test_reference_does_not_bridge_nan_levels():
    pred = [0.0, 0.2, np.nan, 0.6, 0.8]
    assert reference_solutions(pred, [0, 10, 20, 30, 40], 0.4) == []


# ---------------------------------------------------------------------------
# Real cases: mathematical solutions (passing)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def runtime_dataset():
    if not default_runtime_dataset_path().exists():
        pytest.skip("runtime dataset not available")
    return foramcalcipy.load_runtime_dataset()


def _case_params():
    for case in BASELINE["cases"]:
        for eq, expected in case["equations"].items():
            yield pytest.param(case, eq, expected, id=f"{case['sample_id']}-{eq}")


def _estimate(ds, case, eq, **kw):
    return foramcalcipy.estimate_calcification_depth(
        ds, case["latitude"], case["longitude"], case["d18o_c"], eq, environment="hybrid_v0.2.1", **kw
    )


@pytest.mark.parametrize("case,equation,expected", list(_case_params()))
def test_reference_crossings_match_manuscript_audit(runtime_dataset, case, equation, expected):
    """The depth-ordered mathematical solutions on the v0.2.1 (still defective)
    profile equal the crossings listed by the manuscript audit. This says
    nothing about whether those depths are scientifically supported ACDs."""
    res = _estimate(runtime_dataset, case, equation)
    sols = reference_solutions(
        res.predicted_profile.d18o_c_predicted, res.environmental_profile.depth, res.observed_d18o_c
    )
    assert point_depths(sols) == pytest.approx(expected["crossings"], abs=0.06)


@pytest.mark.parametrize("case,equation,expected", list(_case_params()))
def test_legacy_depth_vs_crossings_on_real_cases(runtime_dataset, case, equation, expected):
    """Characterization (``inversion_method="legacy"``): for four of five real cases v0.2.1 returned an actual
    crossing (the deepest, or the only one), which hides the defect. For
    M35003-4 / Malevich2019_G_ruber it returned 348.8 m, which is NOT a
    crossing of the profile (crossings: 37.6 and 388.3 m): a spurious depth."""
    res = _estimate(runtime_dataset, case, equation, inversion_method="legacy")
    is_crossing = any(abs(res.estimated_depth - c) < 0.06 for c in expected["crossings"])
    assert is_crossing == expected["v0_2_1_acd_is_a_crossing"]


# ---------------------------------------------------------------------------
# v0.2.1 defects, now corrected by the default depth-ordered inversion
# ---------------------------------------------------------------------------


def test_returned_depth_is_a_genuine_crossing():
    """obs=1.0: v0.2.1 returns 125.0 m, which is not a crossing (58.3 / 141.7)."""
    res = run(Z12, P_NONMONO, 1.0)
    crossings = point_depths(reference_solutions(P_NONMONO, Z12, 1.0))
    assert np.isnan(res.estimated_depth) or any(abs(res.estimated_depth - c) < 0.06 for c in crossings)


def _real_case_params_flagging_spurious():
    for case in BASELINE["cases"]:
        for eq, expected in case["equations"].items():
            yield pytest.param(case, eq, expected, id=f"{case['sample_id']}-{eq}")


@pytest.mark.parametrize("case,equation,expected", list(_real_case_params_flagging_spurious()))
def test_real_case_returned_depth_is_a_crossing_or_nan(runtime_dataset, case, equation, expected):
    """A returned depth must be a genuine crossing (or NaN). v0.2.1 failed this only
    for M35003-4 / Malevich2019_G_ruber (348.8 m); the default now satisfies it."""
    res = _estimate(runtime_dataset, case, equation)
    assert np.isnan(res.estimated_depth) or any(
        abs(res.estimated_depth - c) < 0.06 for c in expected["crossings"]
    )


def test_result_is_invariant_to_row_order_of_the_profile():
    """Same profile with shuffled or reversed depth rows must give the same result (obs=1.3)."""
    idx = [3, 1, 7, 0, 5, 11, 2, 9, 4, 10, 6, 8]
    a = run(Z12, P_NONMONO, 1.3).estimated_depth
    b = run(np.array(Z12)[idx], np.array(P_NONMONO)[idx], 1.3).estimated_depth
    c = run(Z12[::-1], P_NONMONO[::-1], 1.3).estimated_depth
    for other in (b, c):
        assert (np.isnan(a) and np.isnan(other)) or a == pytest.approx(other)


def test_multiple_crossings_are_not_silently_reduced_to_one_value():
    """obs=0.3 has crossings at 15 and 225 m: a single finite scalar hides one."""
    assert np.isnan(run(Z12, P_NONMONO, 0.3).estimated_depth)


# ---------------------------------------------------------------------------
# Implemented API
# ---------------------------------------------------------------------------


def test_multiple_status_and_all_crossings_reported():
    res = run(Z12, P_NONMONO, 0.3)
    assert res.solution_status == "multiple"
    assert res.n_crossings == 2
    assert list(res.crossings) == pytest.approx([15.0, 225.0])
    assert np.isnan(res.estimated_depth)


def test_unique_status():
    res = run(Z12, P_MONO, 0.55)
    assert res.solution_status == "unique"
    assert res.n_crossings == 1
    assert res.estimated_depth == pytest.approx(87.5)


def test_none_status():
    res = run(Z12, P_NONMONO, -0.5)
    assert res.solution_status == "none"
    assert res.n_crossings == 0
    assert len(res.crossings) == 0
    assert np.isnan(res.estimated_depth)


def test_flat_segment_is_reported_as_an_interval_status():
    """Representation of the interval is a PI/API decision; only the status is pinned."""
    assert run(Z12, P_FLAT, 0.5).solution_status == "flat_interval"
    assert run(Z12, P_TAIL, 1.0).solution_status == "flat_interval"


def test_depth_selection_policies_are_explicit_and_do_not_hide_crossings():
    default = run(Z12, P_NONMONO, 0.3)
    shallow = run(Z12, P_NONMONO, 0.3, depth_selection="shallowest")
    deep = run(Z12, P_NONMONO, 0.3, depth_selection="deepest")
    assert np.isnan(default.estimated_depth)  # "none" is the default
    assert shallow.estimated_depth == pytest.approx(15.0)
    assert deep.estimated_depth == pytest.approx(225.0)
    for r in (default, shallow, deep):
        assert list(r.crossings) == pytest.approx([15.0, 225.0])


def test_depth_selection_all_is_not_a_scalar_policy():
    with pytest.raises(ValueError):
        run(Z12, P_NONMONO, 0.3, depth_selection="all")


def test_legacy_method_reproduces_v0_2_1():
    res = run(Z12, P_NONMONO, 1.0, inversion_method="legacy")
    assert res.estimated_depth == pytest.approx(125.0)


@pytest.mark.parametrize("case,equation,expected", list(_case_params()))
def test_real_cases_report_all_crossings_without_depth_filtering(
    runtime_dataset, case, equation, expected
):
    """Deep crossings (e.g. 1077.3 m) are kept; no threshold, no auto-shallowest."""
    res = _estimate(runtime_dataset, case, equation)
    assert list(res.crossings) == pytest.approx(expected["crossings"], abs=0.06)
    assert res.n_crossings == len(expected["crossings"])
    if len(expected["crossings"]) > 1:
        assert res.solution_status == "multiple"
        assert np.isnan(res.estimated_depth)
    else:
        assert res.solution_status == "unique"
        assert res.estimated_depth == pytest.approx(expected["crossings"][0], abs=0.06)


def test_tangent_contact_is_kept_and_flagged():
    """A lone tangent solution is a valid unique solution, flagged, not discarded."""
    res = run(Z12, P_NONMONO, 1.4)
    assert res.tangent_touch is True
    assert res.solution_status == "unique"
    assert list(res.crossings) == pytest.approx([100.0])
    assert res.estimated_depth == pytest.approx(100.0)


def test_transverse_crossings_do_not_set_tangent_touch():
    for obs in (0.3, 0.4, 1.0):  # 0.4 hits a node transversally
        assert run(Z12, P_NONMONO, obs).tangent_touch is False


def test_mixed_tangent_and_transverse_solutions_each_counted_once():
    res = run(Z12, P_MIXED, 1.0)
    assert res.solution_status == "multiple"
    assert res.n_crossings == 3
    assert list(res.crossings) == pytest.approx([20.0, 50.0, 150.0])
    assert res.tangent_touch is True
    assert np.isnan(res.estimated_depth)


def test_flat_interval_and_crossing_report_multiple_with_separate_fields():
    res = run(Z12, P_FLATMIX, 0.5)
    assert res.solution_status == "multiple"
    assert list(res.crossings) == pytest.approx([100.0])
    assert [tuple(i) for i in res.flat_intervals] == [(10.0, 30.0)]
    assert np.isnan(res.estimated_depth)


def test_flat_interval_alone_has_nan_depth_and_ignores_selection_policy():
    for policy in ("none", "shallowest", "deepest"):
        res = run(Z12, P_FLAT, 0.5, depth_selection=policy)
        assert res.solution_status == "flat_interval"
        assert [tuple(i) for i in res.flat_intervals] == [(10.0, 75.0)]
        assert len(res.crossings) == 0
        assert np.isnan(res.estimated_depth)
