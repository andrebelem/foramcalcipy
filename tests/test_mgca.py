"""Mg/Ca catalog, thermometry and depth search (foramcalcipy.mgca)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from foramcalcipy import mgca as m


@pytest.fixture(scope="module")
def catalog():
    return m.load_mgca_catalog()


def _cal(catalog, cid):
    return m.get_mgca_calibration(cid, catalog)


def _profile(temperature, depth):
    return SimpleNamespace(temperature=np.asarray(temperature, float), depth=np.asarray(depth, float))


def _mgca_at(cal, t):
    return cal.b * math.exp(cal.a * t)


def test_catalog_loads_36_unique_ids(catalog):
    assert len(catalog) == 36
    assert len({c.calibration_id for c in catalog}) == 36


def test_conversion_roundtrip(catalog):
    cal = _cal(catalog, "Anand2003_g_ruber_white_250_350_geometric_mean")
    assert m.mgca_to_temperature(_mgca_at(cal, 22.5), cal) == pytest.approx(22.5)
    # B = 0.34, A = 0.102 -> Mg/Ca equal to B gives 0 degC
    assert m.mgca_to_temperature(0.34, cal) == pytest.approx(0.0)


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), "abc", None])
def test_invalid_mgca_rejected(catalog, bad):
    with pytest.raises(ValueError):
        m.mgca_to_temperature(bad, catalog[0])


def test_unknown_calibration_id(catalog):
    with pytest.raises(m.MgCaCalibrationNotFoundError):
        m.get_mgca_calibration("nope", catalog)


def test_selection_by_taxon_and_fraction(catalog):
    rows = m.select_mgca_calibrations(catalog, "G. ruber white")
    assert len(rows) >= 4
    exact = m.select_mgca_calibrations(catalog, "G. ruber white", (250.0, 350.0))
    assert exact and all((c.size_min_um, c.size_max_um) == (250.0, 350.0) for c in exact)
    # no silent substitution: a fraction with no match returns nothing
    assert m.select_mgca_calibrations(catalog, "G. ruber white", (500.0, 600.0)) == ()
    # calibrations without a fraction are not returned for a known fraction
    assert m.select_mgca_calibrations(catalog, "G. bulloides", (350.0, 500.0)) == ()


def test_fixed_vs_fitted_variants_are_distinguished(catalog):
    labels = {c.fit_variant.split(" (")[0] for c in m.select_mgca_calibrations(catalog, "G. ruber white", (250.0, 350.0))}
    assert {"A fixed", "A fitted"} <= labels


def test_unique_crossing(catalog):
    cal = _cal(catalog, "Anand2003_g_ruber_white_250_350_geometric_mean")
    prof = _profile([28, 26, 24, 20, 15], [0, 10, 20, 50, 100])
    res = m.estimate_mgca_depth_from_profile(prof, _mgca_at(cal, 22.0), cal)
    assert res.solution_status == "unique"
    assert res.estimated_depth == pytest.approx(35.0 * 0 + 20 + 30 * (24 - 22) / (24 - 20))
    assert res.flat_intervals == ()


def test_multiple_crossings_none_chosen(catalog):
    cal = _cal(catalog, "Anand2003_g_ruber_white_250_350_geometric_mean")
    prof = _profile([20, 25, 20, 15], [0, 10, 20, 30])  # inversion: crosses 22 twice (and none other)
    res = m.estimate_mgca_depth_from_profile(prof, _mgca_at(cal, 22.0), cal)
    assert res.solution_status == "multiple"
    assert len(res.crossings) == 2
    assert math.isnan(res.estimated_depth)


def test_no_crossing(catalog):
    cal = _cal(catalog, "Anand2003_g_ruber_white_250_350_geometric_mean")
    prof = _profile([28, 26, 24], [0, 10, 20])
    res = m.estimate_mgca_depth_from_profile(prof, _mgca_at(cal, 10.0), cal)
    assert res.solution_status == "none"
    assert res.crossings == () and res.flat_intervals == ()


def test_isothermal_stretch_is_an_interval(catalog):
    cal = _cal(catalog, "Anand2003_g_ruber_white_250_350_geometric_mean")
    prof = _profile([28, 22, 22, 22, 15], [0, 10, 20, 30, 40])
    res = m.estimate_mgca_depth_from_profile(prof, _mgca_at(cal, 22.0), cal)
    assert res.solution_status == "flat_interval"
    assert res.flat_intervals == ((10.0, 30.0),)
    assert math.isnan(res.estimated_depth)


def test_no_interpolation_across_gap(catalog):
    cal = _cal(catalog, "Anand2003_g_ruber_white_250_350_geometric_mean")
    prof = _profile([28, np.nan, 16], [0, 10, 20])  # 22 would be bracketed only across the gap
    res = m.estimate_mgca_depth_from_profile(prof, _mgca_at(cal, 22.0), cal)
    assert res.solution_status == "none"


@pytest.mark.parametrize("cid,target", [
    ("Lea2000_g_ruber_white_250_350_geometric_mean_recalculation", "sea_surface_temperature"),
    ("Lea1999_o_universa_geometric_mean_recalculation", "culture_temperature"),
    ("Mashiotta1999_g_bulloides_geometric_mean_recalculation", "mixed_temperature_reference"),
])
def test_depth_blocked_for_non_calcification_targets(catalog, cid, target):
    cal = _cal(catalog, cid)
    assert cal.temperature_target == target and not cal.depth_enabled
    prof = _profile([28, 26, 24, 20], [0, 10, 20, 50])  # a profile that WOULD cross
    res = m.estimate_mgca_depth_from_profile(prof, _mgca_at(cal, 22.0), cal)
    assert res.temperature_c == pytest.approx(22.0)
    assert res.temperature_target == target
    assert not res.depth_enabled
    assert res.solution_status == "depth_unavailable"
    assert res.crossings == () and math.isnan(res.estimated_depth)
    assert res.depth_message


def test_bad_catalog_rejected(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("calibration_id,foo\nx,1\n", encoding="utf-8")
    with pytest.raises(m.MgCaCatalogError):
        m.load_mgca_catalog(p)


def test_valid_temperature_with_absent_d18o_is_irrelevant():
    n = 6
    prof = SimpleNamespace(
        temperature=np.array([28, 26, 24, 20, 15, 10], float), depth=np.arange(n) * 20.0,
        d18o_w=np.full(n, np.nan), environment_status="no_d18o",
        used_latitude=1.0, used_longitude=2.0, temperature_source=None,
    )
    cal = m.get_mgca_calibration("Anand2003_g_ruber_white_250_350_geometric_mean")
    res = m.estimate_mgca_depth_from_profile(prof, cal.b * math.exp(cal.a * 22.0), cal)
    assert res.solution_status == "unique" and res.temperature_c == pytest.approx(22.0)
    assert m.temperature_cell(prof)[:2] == (1.0, 2.0)


def test_profile_without_valid_temperature_is_reported_not_as_no_crossing():
    prof = _profile([np.nan] * 4, [0, 10, 20, 30])
    cal = m.get_mgca_calibration("Anand2003_g_ruber_white_250_350_geometric_mean")
    res = m.estimate_mgca_depth_from_profile(prof, 1.0, cal)
    assert res.solution_status == "no_temperature_profile" and res.crossings == ()
