"""Streamlit single-calculation screen: d18O, Mg/Ca and both proxies (AppTest, real app).

Needs the native environmental data (see docs/environment_data.md); skipped otherwise.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

import foramcalcipy as fc

_APP_FILE = Path(__file__).resolve().parents[1] / "app" / "foramcalcipy_app.py"

pytestmark = pytest.mark.skipif(
    not fc.native_product_available(), reason="native environmental data not installed")


def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(_APP_FILE), default_timeout=180).run()


def _calc(at):
    at.button[0].click().run()
    return at


def test_default_is_d18o_only():
    at = _app()
    assert at.checkbox(key="in_use_d18o").value is True
    assert at.checkbox(key="in_use_mgca").value is False
    assert not any(k == "in_mgca" for k in [n.key for n in at.number_input])


def test_d18o_only_mode_has_no_mgca_result():
    at = _calc(_app())
    assert not at.exception and not at.error
    assert "interactive_result" in at.session_state
    assert "interactive_mgca_result" not in at.session_state


def test_no_proxy_selected_is_rejected():
    at = _app()
    at.checkbox(key="in_use_d18o").set_value(False).run()
    _calc(at)
    assert not at.exception
    assert any("at least one proxy" in e.value for e in at.error)


def test_mgca_only_mode():
    at = _app()
    at.checkbox(key="in_use_d18o").set_value(False)
    at.checkbox(key="in_use_mgca").set_value(True).run()
    _calc(at)
    assert not at.exception
    assert "interactive_result" not in at.session_state
    res = at.session_state["interactive_mgca_result"]["result"]
    assert math.isfinite(res.temperature_c)
    assert res.calibration.depth_enabled


def test_both_modes_share_the_profile_and_are_independent():
    at = _app()
    at.checkbox(key="in_use_mgca").set_value(True).run()
    _calc(at)
    assert not at.exception
    d = at.session_state["interactive_result"]["result"]
    m = at.session_state["interactive_mgca_result"]["result"]
    assert m.environmental_profile is d.environmental_profile  # same profile object
    # d18O result is identical to a d18O-only run
    solo = _calc(_app()).session_state["interactive_result"]["result"]
    assert solo.estimated_depth == d.estimated_depth or (
        math.isnan(solo.estimated_depth) and math.isnan(d.estimated_depth))
    assert solo.crossings == d.crossings


def test_no_mgca_match_does_not_hide_d18o_result():
    at = _app()
    at.checkbox(key="in_use_mgca").set_value(True).run()
    at.selectbox(key="in_mgca_taxon").set_value("G. bulloides").run()
    at.selectbox(key="in_mgca_fraction").set_value("350-500 um").run()
    assert any("No Mg/Ca calibration" in e.value for e in at.error)
    _calc(at)
    assert not at.exception
    assert "interactive_result" in at.session_state
    assert "error" in at.session_state["interactive_mgca_result"]


def test_sst_calibration_reports_temperature_but_no_depth():
    at = _app()
    at.checkbox(key="in_use_d18o").set_value(False)
    at.checkbox(key="in_use_mgca").set_value(True).run()
    at.selectbox(key="in_mgca_taxon").set_value("G. ruber white").run()
    at.selectbox(key="in_mgca_fraction").set_value("250-350 um").run()
    cal_box = next(s for s in at.selectbox if s.key.startswith("in_mgca_cal_"))
    sst = next(i for i in cal_box.options if "sea-surface" in i)
    cal_box.select(sst).run()
    _calc(at)
    res = at.session_state["interactive_mgca_result"]["result"]
    assert not res.depth_enabled and res.solution_status == "depth_unavailable"
    assert res.temperature_target == "sea_surface_temperature"


# Real native-data cell: WOA23 temperature valid (29 levels), GISS d18O absent.
_NO_D18O_CELL = (-35.875, 117.125)


def _set_cell(at):
    at.number_input(key="in_latitude").set_value(_NO_D18O_CELL[0])
    at.number_input(key="in_longitude").set_value(_NO_D18O_CELL[1])


def test_mgca_only_works_where_d18o_is_absent():
    at = _app()
    _set_cell(at)
    at.checkbox(key="in_use_d18o").set_value(False)
    at.checkbox(key="in_use_mgca").set_value(True).run()
    _calc(at)
    assert not at.exception
    res = at.session_state["interactive_mgca_result"]["result"]
    p = res.environmental_profile
    assert p.environment_status == "no_d18o"
    assert res.solution_status != "no_temperature_profile"
    assert fc.mgca.temperature_cell(p)[:2] == (p.temperature_source.cell_latitude, p.temperature_source.cell_longitude)


def test_both_modes_where_d18o_is_absent_keep_isotopic_selection_and_shared_profile():
    at = _app()
    _set_cell(at)
    at.checkbox(key="in_use_mgca").set_value(True).run()
    _calc(at)
    assert not at.exception
    d = at.session_state["interactive_result"]["result"]
    m = at.session_state["interactive_mgca_result"]["result"]
    assert d.environmental_profile.environment_status == "no_d18o"
    assert m.environmental_profile is d.environmental_profile
    assert any("Shared temperature cell" in c.value for c in at.caption)


# ---- depth-axis orientation: 0 m at the top, depth increasing downward -----

def _assert_depth_up_is_zero(ax, zmax=None):
    bottom, top = ax.get_ylim()
    assert bottom > top  # inverted axis: depth increases downward
    if zmax is not None:  # shared scale: exactly [zmax (bottom), 0 (top)]
        assert top == 0 and bottom == pytest.approx(zmax)
    else:  # autoscale: 0 m lies inside the range, nearer the top
        assert top <= 0 < bottom


def _app_module():
    from test_app_helpers import _load_app_module

    return _load_app_module()


def test_mgca_plot_orientation_with_and_without_shared_limits():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    app = _app_module()
    res = fc.mgca.estimate_mgca_depth(None, 17.575, -65.37, 3.5,
                                      "Anand2003_g_ruber_white_250_350_geometric_mean")
    prof = res.environmental_profile
    limits = app._shared_depth_limits(prof, res.crossings)
    assert limits[1] == 0.0 and limits[0] > 0
    for lim in (None, limits):
        fig = app._plot_mgca(res, lim)
        try:
            _assert_depth_up_is_zero(fig.axes[0], None if lim is None else lim[0])
        finally:
            plt.close(fig)


def test_d18o_plot_orientation_with_and_without_shared_limits():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    app = _app_module()
    d = fc.estimate_calcification_depth(None, 17.575, -65.37, 1.86, "KimONeil1997_Inorganic")
    assert d.estimated_depth == pytest.approx(728.6)
    limits = app._shared_depth_limits(d.environmental_profile, d.crossings)
    for lim in (None, limits):
        fig = app._plot_profiles(d, lim)
        try:
            for ax in fig.axes:  # both panels share the y axis
                _assert_depth_up_is_zero(ax, None if lim is None else lim[0])
        finally:
            plt.close(fig)


def test_both_modes_use_identical_limits_and_orientation_and_unchanged_results():
    at = _app()
    at.checkbox(key="in_use_mgca").set_value(True).run()
    _calc(at)
    d = at.session_state["interactive_result"]["result"]
    m = at.session_state["interactive_mgca_result"]["result"]
    assert d.estimated_depth == pytest.approx(728.6)
    assert m.estimated_depth == pytest.approx(151.7, abs=0.05)
    app = _app_module()
    lim = app._shared_depth_limits(m.environmental_profile, m.crossings, d.crossings)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f1, f2 = app._plot_profiles(d, lim), app._plot_mgca(m, lim)
    try:
        assert f1.axes[0].get_ylim() == f1.axes[1].get_ylim() == f2.axes[0].get_ylim()
        _assert_depth_up_is_zero(f2.axes[0], lim[0])
    finally:
        plt.close(f1); plt.close(f2)
