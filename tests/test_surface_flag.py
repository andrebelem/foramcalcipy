"""Diagnostic ``surface_flag`` (no-solution profiles), through the normal interface.

The flag reads the shape of a profile without a solution; it must never create a
solution, change ``estimated_depth``/``solution_status`` or flag ambiguous shapes.
See ``docs/diagnostics.md``, "Diagnostic `surface_flag`".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import foramcalcipy
from _reference_inversion import Z12, identity_equation, make_profile_dataset
from foramcalcipy.core import (
    SURFACE_MIN_GRADIENT,
    SURFACE_STEP_TOLERANCE,
    SURFACE_TIE_TOLERANCE,
    SURFACE_WINDOW_LEVELS,
    _surface_assessment,
)

# predicted d18O_c increasing with depth (colder water); the observation is lighter
P_CANDIDATE = [0.5, 0.6, 0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0]
OBS_LIGHT = 0.3


def run(pred, obs, depth=Z12, **kw):
    ds = make_profile_dataset(depth, pred)
    return foramcalcipy.estimate_calcification_depth(
        ds, 0.0, 0.0, obs, identity_equation(), environment="hybrid_v0.2.1", **kw)


def reason(pred, obs, depth=Z12):
    return _surface_assessment(np.asarray(pred, float), np.asarray(depth, float), obs)[1]


def test_reference_parameters_are_the_audited_ones():
    assert SURFACE_WINDOW_LEVELS == 3
    assert SURFACE_TIE_TOLERANCE == 0.01
    assert SURFACE_MIN_GRADIENT == 0.001
    assert SURFACE_STEP_TOLERANCE == 1e-4


def test_candidate_is_flagged_and_depth_stays_undetermined():
    res = run(P_CANDIDATE, OBS_LIGHT)
    assert res.surface_flag is True
    assert reason(P_CANDIDATE, OBS_LIGHT) == "surface"
    assert res.solution_status == "none"
    assert res.n_crossings == 0 and res.crossings == () and res.flat_intervals == ()
    assert np.isnan(res.estimated_depth) and np.isnan(res.estimated_depth_unrounded)
    assert res.was_extrapolated is True
    assert not any("surface" in m.lower() for m in res.diagnostics)  # messages unchanged


def test_flag_does_not_depend_on_row_order():
    order = np.argsort(-np.asarray(Z12))
    res = run(np.asarray(P_CANDIDATE)[order], OBS_LIGHT, depth=np.asarray(Z12)[order])
    assert res.surface_flag is True


def test_tie_at_the_surface_is_not_flagged():
    pred = list(P_CANDIDATE)
    pred[1] = pred[0] + 0.005  # |r(10 m)| within 0.01 permil of |r(0 m)|
    res = run(pred, OBS_LIGHT)
    assert res.surface_flag is False
    assert reason(pred, OBS_LIGHT) == "tie"
    assert res.solution_status == "none" and np.isnan(res.estimated_depth)


def test_gap_at_the_top_is_not_flagged():
    pred = list(P_CANDIDATE)
    pred[0] = np.nan  # first level of the grid (0 m) missing
    res = run(pred, OBS_LIGHT)
    assert res.surface_flag is False
    assert reason(pred, OBS_LIGHT) == "top_gap"
    assert res.solution_status == "none"


def test_profile_with_a_crossing_is_not_flagged():
    res = run(P_CANDIDATE, 0.7)  # crosses between 10 and 20 m
    assert res.solution_status == "unique"
    assert res.estimated_depth == pytest.approx(15.0)
    assert res.surface_flag is False


def test_observation_heavier_than_the_whole_profile_is_not_flagged():
    pred = [2.0 - p for p in P_CANDIDATE]  # minimum mismatch at the surface, but r < 0
    res = run(pred, 2.0)
    assert res.solution_status == "none"
    assert res.surface_flag is False
    assert reason(pred, 2.0) == "residual_not_positive"


def test_minimum_below_the_first_level_is_not_flagged():
    pred = list(P_CANDIDATE)
    pred[0] = 0.7  # |r| smallest at 10 m
    assert run(pred, OBS_LIGHT).surface_flag is False
    assert reason(pred, OBS_LIGHT) == "min_below_first_level"


def test_near_flat_shallow_profile_is_not_flagged():
    pred = list(P_CANDIDATE)
    pred[1], pred[2] = 0.515, 0.518  # mean gradient 0.0009 permil/m over 0-20 m
    assert run(pred, OBS_LIGHT).surface_flag is False
    assert reason(pred, OBS_LIGHT) == "near_flat_shallow"


def test_inconsistent_shallow_trend_is_not_flagged():
    pred = list(P_CANDIDATE)
    pred[1], pred[2] = 0.6, 0.55  # |r| rises then falls inside the window
    assert run(pred, OBS_LIGHT).surface_flag is False
    assert reason(pred, OBS_LIGHT) == "inconsistent_shallow_trend"


def test_too_few_consecutive_shallow_levels_is_not_flagged():
    pred = list(P_CANDIDATE)
    pred[2] = np.nan  # 20 m missing: only two consecutive levels from the top
    assert run(pred, OBS_LIGHT).surface_flag is False
    assert reason(pred, OBS_LIGHT) == "insufficient_shallow_levels"


def test_insufficient_data_is_not_flagged():
    pred = [np.nan] * len(Z12)
    pred[0] = 0.5
    res = run(pred, OBS_LIGHT)
    assert res.insufficient_data is True and res.surface_flag is False


def test_record_and_batch_expose_the_flag():
    res = run(P_CANDIDATE, OBS_LIGHT)
    assert res.to_record()["surface_flag"] is True
    ds = make_profile_dataset(Z12, P_CANDIDATE)
    df = pd.DataFrame({"Latitude": [0.0, 0.0], "Longitude": [0.0, 0.0],
                       "d18o_c (VPDB)": [OBS_LIGHT, 0.7], "Calcipy": ["identity_for_tests"] * 2})
    out = foramcalcipy.estimate_batch(df, ds, catalog=[identity_equation()], environment="hybrid_v0.2.1")
    assert list(out["surface_flag"]) == [True, False]
    assert list(out["solution_status"]) == ["none", "unique"]
