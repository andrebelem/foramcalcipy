"""Phase B final checks: solution validity, order invariance, and consistency of
the scalar, batch and Streamlit paths for the depth-ordered inversion.

These tests establish that a reported crossing is a numerical solution of the
SAME predicted profile that the legacy method used; they make no statement
about biological or calibration validity of a depth.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import foramcalcipy
from _reference_inversion import (
    P_FLAT,
    P_MIXED,
    P_MONO,
    P_NONMONO,
    Z12,
    identity_equation,
    make_profile_dataset,
)
from foramcalcipy.batch import (
    COLUMN_D18O_C,
    COLUMN_EQUATION,
    COLUMN_ID,
    COLUMN_LATITUDE,
    COLUMN_LONGITUDE,
    COLUMN_SPECIES,
)
from foramcalcipy.core import _find_solutions
from foramcalcipy.data import default_runtime_dataset_path

BASELINE = json.loads(
    (Path(__file__).parent / "baseline_v0_2_1" / "cases_v0_2_1.json").read_text(encoding="utf-8")
)
APP_PATH = Path(__file__).resolve().parents[1] / "app" / "foramcalcipy_app.py"


@pytest.fixture(scope="module")
def dataset():
    if not default_runtime_dataset_path().exists():
        pytest.skip("runtime dataset not available")
    return foramcalcipy.load_runtime_dataset()


def _params():
    for case in BASELINE["cases"]:
        for eq, expected in case["equations"].items():
            yield pytest.param(case, eq, expected, id=f"{case['sample_id']}-{eq}")


def _est(ds, case, eq, **kw):
    return foramcalcipy.estimate_calcification_depth(
        ds, case["latitude"], case["longitude"], case["d18o_c"], eq, environment="hybrid_v0.2.1", **kw
    )


# 1. every crossing is an actual solution on the same inputs as legacy -------------


@pytest.mark.parametrize("case,equation,expected", list(_params()))
def test_legacy_and_default_share_exactly_the_same_inputs(dataset, case, equation, expected):
    new = _est(dataset, case, equation)
    old = _est(dataset, case, equation, inversion_method="legacy")
    assert new.observed_d18o_c == old.observed_d18o_c
    assert new.equation == old.equation
    assert (new.used_latitude, new.used_longitude) == (old.used_latitude, old.used_longitude)
    np.testing.assert_array_equal(new.environmental_profile.depth, old.environmental_profile.depth)
    np.testing.assert_array_equal(new.environmental_profile.temperature, old.environmental_profile.temperature)
    np.testing.assert_array_equal(new.environmental_profile.d18o_w, old.environmental_profile.d18o_w)
    np.testing.assert_array_equal(
        new.predicted_profile.d18o_c_predicted, old.predicted_profile.d18o_c_predicted
    )
    assert new.crossings == old.crossings  # the solution set does not depend on the method


@pytest.mark.parametrize("case,equation,expected", list(_params()))
def test_every_crossing_reproduces_the_observation_on_the_predicted_profile(
    dataset, case, equation, expected
):
    res = _est(dataset, case, equation)
    z = np.asarray(res.environmental_profile.depth, dtype=float)
    p = res.predicted_profile.d18o_c_predicted
    ok = np.isfinite(p)
    order = np.argsort(z[ok])
    assert res.n_crossings == len(res.crossings) >= 1
    for c in res.crossings:
        # linear interpolation between ADJACENT depth levels reproduces the observation
        assert np.interp(c, z[ok][order], p[ok][order]) == pytest.approx(res.observed_d18o_c, abs=1e-9)
        below = z[ok][order][z[ok][order] <= c][-1]
        above = z[ok][order][z[ok][order] >= c][0]
        idx = {float(v): k for k, v in enumerate(z)}
        assert abs(idx[float(above)] - idx[float(below)]) <= 1  # adjacent levels in the profile


@pytest.mark.parametrize("case,equation,expected", list(_params()))
def test_reported_crossings_match_pinned_baseline_solution_sets(dataset, case, equation, expected):
    res = _est(dataset, case, equation)
    assert list(res.crossings) == pytest.approx(expected["crossings"], abs=0.06)


# 3. order invariance on real profiles ----------------------------------------------


@pytest.mark.parametrize("case,equation,expected", list(_params()))
def test_solver_order_invariance_on_real_profiles(dataset, case, equation, expected):
    res = _est(dataset, case, equation)
    z = np.asarray(res.environmental_profile.depth, dtype=float)
    p = res.predicted_profile.d18o_c_predicted
    base = _find_solutions(p, z, res.observed_d18o_c)
    for seed in range(5):
        idx = np.random.default_rng(seed).permutation(len(z))
        assert _find_solutions(p[idx], z[idx], res.observed_d18o_c) == base
    assert _find_solutions(p[::-1], z[::-1], res.observed_d18o_c) == base


# decisions: lone boundary, flat intervals --------------------------------------------


def test_lone_boundary_contact_is_unique_with_finite_depth_and_flag():
    res = foramcalcipy.estimate_calcification_depth(
        make_profile_dataset(Z12, P_MONO), 0.0, 0.0, 1.1, identity_equation(), environment="hybrid_v0.2.1"
    )
    assert res.solution_status == "unique"
    assert res.estimated_depth == pytest.approx(300.0)
    assert res.boundary_touch is True


def test_two_flat_intervals_are_multiple_and_one_is_flat_interval():
    two = [0.0, 0.5, 0.5, 0.2, 0.5, 0.5, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
    res = foramcalcipy.estimate_calcification_depth(
        make_profile_dataset(Z12, two), 0.0, 0.0, 0.5, identity_equation(), environment="hybrid_v0.2.1"
    )
    assert res.solution_status == "multiple"
    assert [tuple(i) for i in res.flat_intervals] == [(10.0, 20.0), (50.0, 75.0)]
    assert np.isnan(res.estimated_depth)
    one = foramcalcipy.estimate_calcification_depth(
        make_profile_dataset(Z12, P_FLAT), 0.0, 0.0, 0.5, identity_equation(), environment="hybrid_v0.2.1"
    )
    assert one.solution_status == "flat_interval"


# precision -----------------------------------------------------------------------


def test_crossings_keep_full_precision_and_depth_is_rounded_for_compatibility():
    res = foramcalcipy.estimate_calcification_depth(
        make_profile_dataset(Z12, P_NONMONO), 0.0, 0.0, 1.0, identity_equation(),
        depth_selection="shallowest", environment="hybrid_v0.2.1"
    )
    assert res.crossings[0] == pytest.approx(58.333333333, abs=1e-8)
    assert res.estimated_depth == 58.3
    assert res.estimated_depth_unrounded == pytest.approx(58.333333333, abs=1e-8)


# 4. scalar / batch / Streamlit -----------------------------------------------------------


def _batch_df(case, eq):
    return pd.DataFrame(
        [
            {
                COLUMN_ID: "s",
                COLUMN_LATITUDE: case["latitude"],
                COLUMN_LONGITUDE: case["longitude"],
                COLUMN_SPECIES: "x",
                COLUMN_D18O_C: case["d18o_c"],
                COLUMN_EQUATION: eq,
            }
        ]
    )


@pytest.mark.parametrize("case,equation,expected", list(_params()))
@pytest.mark.parametrize("selection", ["none", "shallowest", "deepest"])
def test_batch_matches_scalar_for_every_selection(dataset, case, equation, expected, selection):
    scalar = _est(dataset, case, equation, depth_selection=selection)
    row = foramcalcipy.estimate_batch(_batch_df(case, equation), dataset, depth_selection=selection, environment="hybrid_v0.2.1").iloc[0]
    rec = scalar.to_record()
    assert row["status"] == "ok"
    np.testing.assert_equal(row["Calcification Depth [m]"], scalar.estimated_depth)
    for col in ("solution_status", "n_crossings", "crossings", "flat_intervals", "depth_selection"):
        assert row[col] == rec[col]
    assert bool(row["tangent_touch"]) is scalar.tangent_touch
    assert bool(row["boundary_touch"]) is scalar.boundary_touch
    assert row["inversion_method"] == "depth_ordered"


def test_batch_legacy_matches_scalar_legacy(dataset):
    case = BASELINE["cases"][0]
    scalar = _est(dataset, case, "Farmer2007_G_ruber_p", inversion_method="legacy")
    row = foramcalcipy.estimate_batch(
        _batch_df(case, "Farmer2007_G_ruber_p"), dataset, inversion_method="legacy", environment="hybrid_v0.2.1"
    ).iloc[0]
    assert row["Calcification Depth [m]"] == scalar.estimated_depth == pytest.approx(1077.3)


def test_batch_rejects_invalid_execution_options_instead_of_failing_every_row(dataset):
    df = _batch_df(BASELINE["cases"][0], "Farmer2007_G_ruber_p")
    with pytest.raises(ValueError):
        foramcalcipy.estimate_batch(df, dataset, depth_selection="all", environment="hybrid_v0.2.1")
    with pytest.raises(ValueError):
        foramcalcipy.estimate_batch(df, dataset, inversion_method="nope", environment="hybrid_v0.2.1")


def test_calcipy_kwargs_contract_is_unchanged(dataset):
    df = _batch_df(BASELINE["cases"][0], "Farmer2007_G_ruber_p")
    df["Calcipy_kwargs"] = "{depth_selection=shallowest}"
    row = foramcalcipy.estimate_batch(df, dataset, environment="hybrid_v0.2.1").iloc[0]
    assert row["status"] == "error"  # unknown kwargs are still rejected, not silently ignored


def test_compare_equations_accepts_execution_options(dataset):
    case = BASELINE["cases"][0]
    cmp_ = foramcalcipy.compare_equations(
        dataset, case["latitude"], case["longitude"], case["d18o_c"],
        ["Farmer2007_G_ruber_p"], depth_selection="deepest", environment="hybrid_v0.2.1"
    )
    res = cmp_.outcomes[0].result
    assert res.estimated_depth == pytest.approx(1077.3, abs=0.06)
    with pytest.raises(ValueError):
        foramcalcipy.compare_equations(
            dataset, case["latitude"], case["longitude"], case["d18o_c"],
            ["Farmer2007_G_ruber_p"], depth_selection="all", environment="hybrid_v0.2.1"
        )


class TestStreamlitConsistency:
    CASE = BASELINE["cases"][0]  # M35003-4, source record A
    EQ = "Farmer2007_G_ruber_p"

    def _run(self, method="depth_ordered", selection="none"):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(APP_PATH), default_timeout=120)
        at.run()
        t = at.tabs[0]
        t.number_input[0].set_value(self.CASE["latitude"])
        t.number_input[1].set_value(self.CASE["longitude"])
        t.number_input[2].set_value(self.CASE["d18o_c"])
        t.selectbox[0].set_value(self.EQ)
        at.selectbox(key="interactive_environment").set_value(foramcalcipy.ENV_HYBRID)  # explicit historical source
        at.selectbox(key="interactive_inv_method").set_value(method)
        at.selectbox(key="interactive_inv_selection").set_value(selection)
        t.button[0].click().run()
        assert not at.exception, f"App raised: {at.exception}"
        return at

    def test_multiple_solutions_are_shown_not_hidden(self, dataset):
        direct = _est(dataset, self.CASE, self.EQ)
        at = self._run()
        metrics = {m.label: m.value for m in at.tabs[0].metric}
        assert metrics["Calcification Depth [m]"] == "Multiple solutions"
        table = at.tabs[0].table[0].value
        status_row = [i for i in table.index if i.startswith("Solution status")][0]
        assert "not a validity statement" in status_row
        assert table.loc[status_row, "Value"] == direct.solution_status == "multiple"
        assert table.loc["Crossings [m]", "Value"] == "24.8; 536.8; 1077.3"

    @pytest.mark.parametrize("selection", ["shallowest", "deepest"])
    def test_explicit_selection_matches_direct_call(self, dataset, selection):
        direct = _est(dataset, self.CASE, self.EQ, depth_selection=selection)
        metrics = {m.label: m.value for m in self._run(selection=selection).tabs[0].metric}
        assert metrics["Calcification Depth [m]"] == f"{direct.estimated_depth:.1f} m"

    def test_legacy_matches_direct_call(self, dataset):
        direct = _est(dataset, self.CASE, self.EQ, inversion_method="legacy")
        metrics = {m.label: m.value for m in self._run(method="legacy").tabs[0].metric}
        assert metrics["Calcification Depth [m]"] == f"{direct.estimated_depth:.1f} m"

    def test_batch_tab_matches_direct_batch_with_options(self, dataset):
        df = _batch_df(self.CASE, self.EQ)
        direct = foramcalcipy.estimate_batch(df, dataset, depth_selection="shallowest", environment="hybrid_v0.2.1")
        buf = io.BytesIO()
        df.to_excel(buf, index=False)

        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(APP_PATH), default_timeout=180)
        at.run()
        at.tabs[1].file_uploader[0].upload(
            "b.xlsx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        ).run()
        at.selectbox(key="batch_environment").set_value(foramcalcipy.ENV_HYBRID)  # explicit historical source
        at.selectbox(key="batch_inv_selection").set_value("shallowest")
        at.tabs[1].button[0].click().run()
        assert not at.exception, f"App raised: {at.exception}"
        rendered = at.tabs[1].dataframe[-1].value
        assert float(rendered["Calcification Depth [m]"].iloc[0]) == pytest.approx(
            direct["Calcification Depth [m]"].iloc[0]
        )
        assert rendered["solution_status"].iloc[0] == direct["solution_status"].iloc[0]
        assert rendered["depth_selection"].iloc[0] == "shallowest"
