"""Phase B -- additional tests of the depth-ordered inversion (edge cases,
validation, consumers). The main behaviour contract is in
``test_inversion_expected_behaviour.py``; v0.2.1 characterization is in
``test_inversion_legacy_baseline.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import foramcalcipy
from _reference_inversion import (
    P_FLATMIX,
    P_MIXED,
    P_MONO,
    P_NONMONO,
    Z12,
    identity_equation,
    make_profile_dataset,
)
from foramcalcipy.compare import STATUS_FLAT_INTERVAL, STATUS_MULTIPLE_SOLUTIONS, STATUS_OK, compare_equations
from foramcalcipy.core import _find_solutions, _solution_status


def run(depth, pred, obs, **kw):
    ds = make_profile_dataset(depth, pred)
    return foramcalcipy.estimate_calcification_depth(ds, 0.0, 0.0, obs, identity_equation(), environment="hybrid_v0.2.1", **kw)


# --- boundary contacts -------------------------------------------------------


def test_contact_at_first_level_is_boundary_not_tangent_or_transverse():
    res = run(Z12, P_MONO, 0.0)  # profile starts exactly at the observation
    assert res.crossings == (0.0,)
    assert res.boundary_touch is True and res.boundary_depths == (0.0,)
    assert res.tangent_touch is False
    assert res.solution_status == "unique"


def test_contact_at_last_level_is_boundary():
    res = run(Z12, P_MONO, 1.1)
    assert res.boundary_depths == (300.0,)
    assert res.tangent_touch is False


def test_contact_next_to_a_missing_level_is_boundary():
    pred = np.array(P_NONMONO)
    pred[6] = np.nan  # level at 100 m missing, level at 75 m has value 1.2
    res = run(Z12, pred, 1.2)
    assert 75.0 in res.boundary_depths  # neighbour 100 m is missing
    assert 125.0 in res.boundary_depths  # neighbour 100 m is missing
    assert res.tangent_touch is False
    assert res.n_crossings == 2 and res.solution_status == "multiple"


def test_missing_level_is_never_bridged():
    pred = np.array(P_MONO, dtype=float)
    pred[5] = np.nan
    res = run(Z12, pred, 0.55)  # would be bracketed only across the missing level
    assert res.n_crossings == 0 and res.solution_status == "none"
    assert np.isnan(res.estimated_depth)


# --- depth_selection ---------------------------------------------------------


def test_selection_applies_to_isolated_points_only_and_leaves_intervals_reported():
    res = run(Z12, P_FLATMIX, 0.5, depth_selection="shallowest")
    assert res.estimated_depth == pytest.approx(100.0)
    assert res.depth_selection == "shallowest"
    assert [tuple(i) for i in res.flat_intervals] == [(10.0, 30.0)]
    assert res.solution_status == "multiple"
    assert any("Flat intervals were not considered" in m for m in res.diagnostics)


def test_selection_does_not_discard_tangent_solutions():
    res = run(Z12, P_MIXED, 1.0, depth_selection="shallowest")
    assert res.estimated_depth == pytest.approx(20.0)  # the tangent contact
    assert res.tangent_touch is True and list(res.crossings) == pytest.approx([20.0, 50.0, 150.0])
    assert run(Z12, P_MIXED, 1.0, depth_selection="deepest").estimated_depth == pytest.approx(150.0)


def test_default_selection_is_none_and_unique_ignores_policy():
    assert run(Z12, P_NONMONO, 0.3).depth_selection == "none"
    res = run(Z12, P_MONO, 0.55, depth_selection="deepest")
    assert res.estimated_depth == pytest.approx(87.5) and res.depth_selection == "none"


@pytest.mark.parametrize("bad", ["all", "", "Shallowest", None])
def test_invalid_depth_selection_raises(bad):
    with pytest.raises(ValueError):
        run(Z12, P_NONMONO, 0.3, depth_selection=bad)


def test_invalid_inversion_method_raises():
    with pytest.raises(ValueError):
        run(Z12, P_NONMONO, 0.3, inversion_method="interp1d")


# --- no filtering, ordering, legacy information ----------------------------------


def test_deep_solutions_are_not_rejected():
    z = [0.0, 100.0, 500.0, 1000.0, 3000.0]
    res = run(z, [1.0, 0.8, 0.5, 0.0, -1.0], -0.5)
    assert res.solution_status == "unique"
    assert res.estimated_depth == pytest.approx(2000.0)


def test_solver_is_row_order_invariant():
    base = _find_solutions(np.array(P_MIXED), np.array(Z12), 1.0)
    for seed in range(10):
        idx = np.random.default_rng(seed).permutation(len(Z12))
        assert _find_solutions(np.array(P_MIXED)[idx], np.array(Z12)[idx], 1.0) == base


def test_legacy_mode_still_reports_the_solution_set():
    res = run(Z12, P_NONMONO, 1.0, inversion_method="legacy")
    assert res.estimated_depth == pytest.approx(125.0)  # v0.2.1 value (not a solution)
    assert res.inversion_method == "legacy"
    assert list(res.crossings) == pytest.approx([58.33333, 141.66667], abs=1e-4)


def test_out_of_range_observation_keeps_extrapolation_flag_and_status_none():
    res = run(Z12, P_NONMONO, -0.5)
    assert res.was_extrapolated is True and res.solution_status == "none"
    assert np.isnan(res.estimated_depth)


def test_solution_status_values():
    f = lambda p, o: _solution_status(_find_solutions(np.array(p), np.array(Z12), o))
    assert f(P_MONO, 0.55) == "unique"
    assert f(P_NONMONO, 0.3) == "multiple"
    assert f(P_NONMONO, -0.5) == "none"
    assert f(P_FLATMIX[:1] + [0.5] * 11, 0.5) == "flat_interval"


# --- consumers ---------------------------------------------------------------


def test_to_record_contains_solution_fields():
    rec = run(Z12, P_NONMONO, 0.3).to_record()
    assert rec["solution_status"] == "multiple"
    assert rec["n_crossings"] == 2
    assert rec["crossings"] == "15.0; 225.0"
    assert rec["flat_intervals"] == ""
    assert rec["tangent_touch"] is False and rec["boundary_touch"] is False


def test_compare_equations_reports_multiple_solutions_status():
    ds = make_profile_dataset(Z12, P_NONMONO)
    eq = identity_equation()
    multi = compare_equations(ds, 0.0, 0.0, 0.3, [eq], environment="hybrid_v0.2.1")
    assert multi.outcomes[0].status == STATUS_MULTIPLE_SOLUTIONS
    single = compare_equations(ds, 0.0, 0.0, 0.5 + 0.0, [eq], environment="hybrid_v0.2.1")
    assert single.outcomes[0].status in (STATUS_OK, STATUS_MULTIPLE_SOLUTIONS)
    flat = compare_equations(make_profile_dataset(Z12, [0.0] + [0.5] * 11), 0.0, 0.0, 0.5, [eq], environment="hybrid_v0.2.1")
    assert flat.outcomes[0].status == STATUS_FLAT_INTERVAL


def test_batch_output_has_solution_columns():
    from foramcalcipy.batch import estimate_batch

    ds = make_profile_dataset(Z12, P_NONMONO)
    df = pd.DataFrame(
        {
            "ID": ["s1"],
            "Latitude": [0.0],
            "Longitude": [0.0],
            "Spp": ["x"],
            "d18o_c (VPDB)": [0.3],
            "Calcipy": ["identity_for_tests"],
        }
    )
    out = estimate_batch(df, ds, catalog=[identity_equation()], environment="hybrid_v0.2.1")
    row = out.iloc[0]
    assert row["status"] == "ok"
    assert np.isnan(row["Calcification Depth [m]"])
    assert row["solution_status"] == "multiple"
    assert row["n_crossings"] == 2
    assert row["crossings"] == "15.0; 225.0"
    for col in ("flat_intervals", "tangent_touch", "boundary_touch"):
        assert col in out.columns
