"""The calibration factor ``vpdb_corr`` is applied once, to the seawater d18O, per equation.

Convention (Gaskell & Hull 2023, Table 1): the catalog stores the POSITIVE magnitude of the
discount; the factor ``k = -vpdb_corr`` is added algebraically to the VSMOW water before the
equation is evaluated. 0.27 -> -0.27, 0.20 -> -0.20, 0.22 -> -0.22, the four Malevich et al.
(2019) equations -> no change. ``d18o_corr`` is a separate parameter added to the observed
carbonate. Hermetic: synthetic in-memory grids, no real data needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import foramcalcipy as fc
from foramcalcipy.data import D18O_W_SCALE_LEGACY, D18O_W_SCALE_VSMOW
from foramcalcipy.environment import ENV_NATIVE, NativeGridSource

LEVELS = np.array([0.0, 10.0, 20.0, 30.0, 50.0])
GLAT = np.array([-0.5, 0.5])
GLON = np.array([-0.5, 0.5])
W_VSMOW = np.array([0.50, 0.55, 0.60, 0.65, 0.70])  # seawater d18O, per mil VSMOW
TEMP = np.array([26.0, 24.0, 21.0, 17.0, 12.0])


def _t_dataset():
    tl = np.arange(-1 + 0.125, 1, 0.25)
    t = np.broadcast_to(TEMP[:, None, None], (LEVELS.size, tl.size, tl.size)).copy()
    return xr.Dataset(
        {"t_an": (("depth", "lat", "lon"), t)},
        coords={"depth": LEVELS, "lat": tl.astype("float32"), "lon": tl.astype("float32")},
    )


def _vsmow_source() -> NativeGridSource:
    w = np.broadcast_to(W_VSMOW[:, None, None], (LEVELS.size, 2, 2)).astype("float32")
    ds = xr.Dataset(
        {"d18o": (("depth", "lat", "lon"), w, {"units": "permil (VSMOW)"})},
        coords={"depth": LEVELS, "lat": GLAT, "lon": GLON},
    )
    return NativeGridSource(ds, _t_dataset(), bathymetry=False)


def _legacy_source() -> NativeGridSource:
    w = np.broadcast_to((W_VSMOW - 0.27)[:, None, None], (LEVELS.size, 2, 2))
    ds = xr.Dataset(
        {"d18o_VPDB": (("depth", "lat", "lon"), w)},
        coords={"depth": LEVELS, "lat": GLAT, "lon": GLON},
    )
    return NativeGridSource(ds, _t_dataset(), bathymetry=False)


def _eq(name="lin", a=16.5, b=-4.8, c=None, vpdb=0.27):
    return fc.create_equation(name, a, b, c, vpdb_corr=vpdb)


def _run(eq, src=None, obs=-1.0, **kw):
    return fc.estimate_calcification_depth(src or _vsmow_source(), 0.1, 0.1, obs, eq, **kw)


# --- sign and magnitude -----------------------------------------------------------------------------


@pytest.mark.parametrize("vpdb, k", [(0.27, -0.27), (0.20, -0.20), (0.22, -0.22), (0.0, 0.0)])
def test_factor_is_added_algebraically_as_minus_vpdb_corr(vpdb, k):
    r = _run(_eq(vpdb=vpdb))
    assert r.water_correction == k
    np.testing.assert_allclose(r.predicted_profile.d18o_w_used, W_VSMOW + k, atol=1e-6)


def test_zero_factor_returns_no_negative_zero():
    assert str(_run(_eq(vpdb=0.0)).water_correction) == "0.0"


@pytest.mark.parametrize("vpdb", [0.27, 0.20, 0.22, 0.0])
def test_predicted_profile_equals_the_formula_on_shifted_water(vpdb):
    eq = _eq(vpdb=vpdb)
    r = _run(eq)
    expected = np.round(W_VSMOW - vpdb + (TEMP - eq.a) / eq.b, 4)  # linear form of predict_d18o
    np.testing.assert_allclose(r.predicted_profile.d18o_c_predicted, expected, atol=2e-4)


def test_quadratic_equation_receives_the_same_shifted_water():
    eq = _eq("quad", 16.1, -4.64, 0.09, vpdb=0.27)
    r = _run(eq)
    direct = fc.predict_d18o(eq, TEMP, W_VSMOW - 0.27).value
    np.testing.assert_allclose(r.predicted_profile.d18o_c_predicted, direct, atol=2e-4)


def test_different_equations_on_one_profile_get_their_own_factor():
    src = _vsmow_source()
    a, b, c = _run(_eq("a", vpdb=0.27), src), _run(_eq("b", vpdb=0.20), src), _run(_eq("c", vpdb=0.0), src)
    pa, pb, pc = (x.predicted_profile.d18o_c_predicted for x in (a, b, c))
    np.testing.assert_allclose(pb - pa, 0.07, atol=3e-4)  # 0.27 vs 0.20
    np.testing.assert_allclose(pc - pa, 0.27, atol=3e-4)  # 0.27 vs 0
    # the shared profile object is never modified
    np.testing.assert_allclose(a.environmental_profile.d18o_w, W_VSMOW, atol=1e-6)
    assert a.environmental_profile is not None and a.environmental_profile.d18o_w_scale == D18O_W_SCALE_VSMOW


# --- applied exactly once ----------------------------------------------------------------------------


def test_profile_returned_by_the_source_is_unshifted_vsmow():
    p = _vsmow_source().profile(0.1, 0.1)
    assert p.d18o_w_scale == D18O_W_SCALE_VSMOW
    np.testing.assert_allclose(p.d18o_w, W_VSMOW, atol=1e-6)


def test_repeated_evaluation_does_not_accumulate():
    src, eq = _vsmow_source(), _eq(vpdb=0.27)
    first, second = _run(eq, src), _run(eq, src)
    np.testing.assert_array_equal(first.predicted_profile.d18o_c_predicted, second.predicted_profile.d18o_c_predicted)
    assert first.water_correction == second.water_correction == -0.27


def test_legacy_pre_shifted_profile_is_not_shifted_again():
    r = _run(_eq(vpdb=0.20), _legacy_source())
    assert r.environmental_profile.d18o_w_scale == D18O_W_SCALE_LEGACY
    assert r.water_correction == 0.0
    np.testing.assert_allclose(r.predicted_profile.d18o_w_used, W_VSMOW - 0.27, atol=1e-6)


def test_for_0p27_the_new_flow_equals_the_old_fixed_discount():
    """Equations whose factor is 0.27 are unchanged by the correction (same water, same result)."""
    new = _run(_eq(vpdb=0.27), _vsmow_source(), obs=-1.0)
    old = _run(_eq(vpdb=0.27), _legacy_source(), obs=-1.0)
    np.testing.assert_allclose(new.predicted_profile.d18o_c_predicted, old.predicted_profile.d18o_c_predicted, atol=2e-4)
    assert new.estimated_depth == old.estimated_depth and new.solution_status == old.solution_status


def test_zero_factor_changes_the_result_relative_to_the_old_fixed_discount():
    """The point of the correction: a calibration that expects no discount no longer gets one."""
    new = _run(_eq(vpdb=0.0), _vsmow_source())
    old = _run(_eq(vpdb=0.0), _legacy_source())
    shift = new.predicted_profile.d18o_c_predicted - old.predicted_profile.d18o_c_predicted
    np.testing.assert_allclose(shift, 0.27, atol=3e-4)


# --- d18o_corr is a separate parameter ---------------------------------------------------------------


def test_d18o_corr_shifts_the_observation_and_not_the_water():
    eq = _eq(vpdb=0.20)
    base, shifted = _run(eq, d18o_corr=0.0), _run(eq, d18o_corr=-0.2)
    assert shifted.observed_d18o_c == pytest.approx(base.observed_d18o_c - 0.2)
    assert shifted.d18o_c_measured == base.d18o_c_measured
    assert shifted.water_correction == base.water_correction == -0.20
    np.testing.assert_array_equal(shifted.predicted_profile.d18o_w_used, base.predicted_profile.d18o_w_used)


# --- catalog and every public path --------------------------------------------------------------------


def test_every_catalog_equation_gets_minus_its_own_vpdb_corr():
    cat = fc.load_equation_catalog()
    assert len(cat) == 38
    src = _vsmow_source()
    for eq in cat:
        r = fc.estimate_calcification_depth(src, 0.1, 0.1, -1.0, eq)
        assert r.water_correction == 0.0 - eq.vpdb_corr, eq.eq_name
        np.testing.assert_allclose(r.predicted_profile.d18o_w_used, W_VSMOW - eq.vpdb_corr, atol=1e-6)


def test_catalog_values_follow_gaskell_and_hull_table_1():
    f = {e.eq_name: e.vpdb_corr for e in fc.load_equation_catalog()}
    assert {n: v for n, v in f.items() if n.startswith("Malevich2019")} == {
        "Malevich2019_MixedPlanktonic": 0.0, "Malevich2019_G_ruber": 0.0,
        "Malevich2019_T_sacculifer": 0.0, "Malevich2019_G_bulloides": 0.0}
    assert f["ErezLuz1983_T_sacculifer"] == 0.22
    for n in ("Shackleton1974_Uvigerina", "McCrea1950_Inorganic", "ONeil_Inorganic", "Bouvier1985_O_universa_cult",
              "Bouvier1985_O_universa_tow", "Bouvier1985_G_menardii", "Bouvier1985_N_dutertrei"):
        assert f[n] == 0.20, n
    for n in ("KimONeil1997_Inorganic", "Epstein1953_MixedCarbonates", "Mulitza2003_G_ruber_w", "Farmer2007_G_ruber_w",
              "Bemis1998_O_universa_low"):
        assert f[n] == 0.27, n


def test_compare_batch_and_scalar_agree_and_report_the_factor():
    src = _vsmow_source()
    cat = fc.load_equation_catalog()
    names = ["Farmer2007_G_ruber_p", "Malevich2019_G_ruber", "Shackleton1974_Uvigerina"]
    cmp_ = fc.compare_equations(src, 0.1, 0.1, -1.0, names, catalog=cat)
    df = pd.DataFrame({"Latitude": [0.1] * 3, "Longitude": [0.1] * 3, "d18o_c (VPDB)": [-1.0] * 3, "Calcipy": names})
    out = fc.estimate_batch(df, src, catalog=cat, environment=src)
    for o, name, (_, row) in zip(cmp_.outcomes, names, out.iterrows()):
        r = fc.estimate_calcification_depth(src, 0.1, 0.1, -1.0, name, catalog=cat)
        assert o.result.water_correction == r.water_correction == row["water_correction"]
        assert row["d18o_w_scale"] == D18O_W_SCALE_VSMOW
        a, b, c = o.result.estimated_depth, r.estimated_depth, row["Calcification Depth [m]"]
        assert (np.isnan(a) and np.isnan(b) and np.isnan(c)) or a == b == c
    assert list(out["water_correction"]) == [-0.27, 0.0, -0.20]


def test_to_record_exposes_scale_and_factor():
    rec = _run(_eq(vpdb=0.22)).to_record()
    assert rec["water_correction"] == -0.22 and rec["d18o_w_scale"] == "VSMOW"


def test_environment_id_is_unchanged():
    assert _run(_eq()).environmental_profile.environment_source == ENV_NATIVE


# =====================================================================================================
# Optional explicit user adjustment ``water_correction`` (replaces the equation's value; None = catalog)
# =====================================================================================================

from foramcalcipy.core import WATER_SOURCE_CATALOG, WATER_SOURCE_PROFILE, WATER_SOURCE_USER  # noqa: E402

QUAD = dict(a=16.1, b=-4.64, c=0.09)


@pytest.mark.parametrize("vpdb", [0.27, 0.22, 0.20, 0.0])
@pytest.mark.parametrize("form", ["linear", "quadratic"])
def test_tabulated_discounts_for_linear_and_quadratic_forms(vpdb, form):
    eq = _eq("q", QUAD["a"], QUAD["b"], QUAD["c"], vpdb) if form == "quadratic" else _eq("l", vpdb=vpdb)
    r = _run(eq)
    assert (r.water_correction, r.water_correction_source) == (0.0 - vpdb, WATER_SOURCE_CATALOG)
    direct = fc.predict_d18o(eq, TEMP, W_VSMOW - vpdb).value
    np.testing.assert_allclose(r.predicted_profile.d18o_c_predicted, direct, atol=2e-4)


@pytest.mark.parametrize("form", ["linear", "quadratic"])
def test_explicit_zero_disables_the_adjustment(form):
    eq = _eq("q", QUAD["a"], QUAD["b"], QUAD["c"], 0.27) if form == "quadratic" else _eq(vpdb=0.27)
    r = _run(eq, water_correction=0.0)
    assert r.water_correction == 0.0 and str(r.water_correction) == "0.0"
    assert r.water_correction_source == WATER_SOURCE_USER and r.environmental_profile.d18o_w_scale == "VSMOW"
    np.testing.assert_allclose(r.predicted_profile.d18o_w_used, W_VSMOW, atol=1e-6)
    np.testing.assert_allclose(r.predicted_profile.d18o_c_predicted, fc.predict_d18o(eq, TEMP, W_VSMOW).value, atol=2e-4)


@pytest.mark.parametrize("form", ["linear", "quadratic"])
def test_explicit_negative_adjustment_replaces_the_equation_value_and_never_stacks(form):
    eq = _eq("q", QUAD["a"], QUAD["b"], QUAD["c"], 0.27) if form == "quadratic" else _eq(vpdb=0.27)
    r = _run(eq, water_correction=-0.20)
    assert r.water_correction == -0.20 and r.water_correction_source == WATER_SOURCE_USER
    np.testing.assert_allclose(r.predicted_profile.d18o_w_used, W_VSMOW - 0.20, atol=1e-6)  # not -0.47
    np.testing.assert_allclose(r.predicted_profile.d18o_c_predicted, fc.predict_d18o(eq, TEMP, W_VSMOW - 0.20).value, atol=2e-4)


def test_explicit_positive_adjustment_is_added_algebraically():
    r = _run(_eq(vpdb=0.27), water_correction=0.10)
    np.testing.assert_allclose(r.predicted_profile.d18o_w_used, W_VSMOW + 0.10, atol=1e-6)


def test_explicit_value_equal_to_the_catalog_value_gives_the_same_numbers():
    eq = _eq(vpdb=0.22)
    a, b = _run(eq), _run(eq, water_correction=-0.22)
    np.testing.assert_array_equal(a.predicted_profile.d18o_c_predicted, b.predicted_profile.d18o_c_predicted)
    assert (a.water_correction_source, b.water_correction_source) == (WATER_SOURCE_CATALOG, WATER_SOURCE_USER)


def test_numpy_scalars_are_accepted():
    r = _run(_eq(), water_correction=np.float32(-0.5))
    assert r.water_correction == pytest.approx(-0.5)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), True, "0.1", [0.1]])
def test_invalid_explicit_values_are_rejected(bad):
    with pytest.raises(ValueError, match="water_correction"):
        _run(_eq(), water_correction=bad)


def test_d18o_corr_is_independent_of_the_explicit_adjustment():
    eq = _eq(vpdb=0.27)
    a = _run(eq, water_correction=-0.2, d18o_corr=0.0)
    b = _run(eq, water_correction=-0.2, d18o_corr=-0.3)
    assert b.observed_d18o_c == pytest.approx(a.observed_d18o_c - 0.3)
    np.testing.assert_array_equal(a.predicted_profile.d18o_w_used, b.predicted_profile.d18o_w_used)


# --- already adjusted (legacy) water -----------------------------------------------------------------


@pytest.mark.parametrize("value", [-0.2, 0.0, 0.1])
def test_explicit_value_on_already_adjusted_water_is_refused(value):
    with pytest.raises(ValueError, match="already adjusted"):
        _run(_eq(), _legacy_source(), water_correction=value)


def test_legacy_default_keeps_the_existing_behaviour_and_is_distinguishable_from_a_zero_adjustment():
    legacy = _run(_eq(vpdb=0.27), _legacy_source())
    zero = _run(_eq(vpdb=0.0), _vsmow_source())
    assert legacy.water_correction == zero.water_correction == 0.0
    assert legacy.water_correction_source == WATER_SOURCE_PROFILE and zero.water_correction_source == WATER_SOURCE_CATALOG
    assert legacy.environmental_profile.d18o_w_scale == D18O_W_SCALE_LEGACY
    assert zero.environmental_profile.d18o_w_scale == D18O_W_SCALE_VSMOW
    assert legacy.to_record()["water_correction_source"] == "profile_already_adjusted"


# --- comparison --------------------------------------------------------------------------------------


def test_compare_uses_each_equations_own_value_by_default_and_the_explicit_one_for_all():
    src = _vsmow_source()
    eqs = [_eq("a", vpdb=0.27), _eq("b", vpdb=0.22), _eq("c", vpdb=0.20), _eq("d", vpdb=0.0)]
    default = fc.compare_equations(src, 0.1, 0.1, -1.0, eqs)
    assert [o.result.water_correction for o in default.outcomes] == [-0.27, -0.22, -0.20, 0.0]
    assert {o.result.water_correction_source for o in default.outcomes} == {WATER_SOURCE_CATALOG}
    forced = fc.compare_equations(src, 0.1, 0.1, -1.0, eqs, water_correction=-0.10)
    assert [o.result.water_correction for o in forced.outcomes] == [-0.10] * 4
    assert {o.result.water_correction_source for o in forced.outcomes} == {WATER_SOURCE_USER}
    for o, e in zip(forced.outcomes, eqs):
        single = fc.estimate_calcification_depth(src, 0.1, 0.1, -1.0, e, water_correction=-0.10)
        np.testing.assert_array_equal(o.result.predicted_profile.d18o_c_predicted, single.predicted_profile.d18o_c_predicted)


def test_compare_refuses_an_explicit_value_for_already_adjusted_water_and_invalid_values():
    with pytest.raises(ValueError, match="already adjusted"):
        fc.compare_equations(_legacy_source(), 0.1, 0.1, -1.0, [_eq()], water_correction=0.0)
    with pytest.raises(ValueError, match="water_correction"):
        fc.compare_equations(_vsmow_source(), 0.1, 0.1, -1.0, [_eq()], water_correction=float("nan"))
    ok = fc.compare_equations(_legacy_source(), 0.1, 0.1, -1.0, [_eq()])
    assert ok.outcomes[0].result.water_correction_source == WATER_SOURCE_PROFILE


# --- batch ---------------------------------------------------------------------------------------------


def _batch_df(kwargs=None):
    names = ["Farmer2007_G_ruber_p", "Malevich2019_G_ruber", "Shackleton1974_Uvigerina"]
    d = {"Latitude": [0.1] * 3, "Longitude": [0.1] * 3, "d18o_c (VPDB)": [-1.0] * 3, "Calcipy": names}
    if kwargs is not None:
        d["Calcipy_kwargs"] = kwargs
    return pd.DataFrame(d)


def test_batch_level_parameter_matches_the_scalar_call_and_records_the_source():
    src, cat = _vsmow_source(), fc.load_equation_catalog()
    out = fc.estimate_batch(_batch_df(), src, catalog=cat, environment=src, water_correction=-0.20)
    assert list(out["water_correction"]) == [-0.20] * 3 and set(out["water_correction_source"]) == {"user"}
    for (_, row), name in zip(out.iterrows(), _batch_df()["Calcipy"]):
        r = fc.estimate_calcification_depth(src, 0.1, 0.1, -1.0, name, catalog=cat, water_correction=-0.20)
        a, b = r.estimated_depth, row["Calcification Depth [m]"]
        assert (np.isnan(a) and np.isnan(b)) or a == b


def test_batch_row_kwargs_override_the_batch_level_value_and_none_uses_the_catalog():
    src, cat = _vsmow_source(), fc.load_equation_catalog()
    df = _batch_df(["{water_correction=0}", "{water_correction=-0.10}", None])
    out = fc.estimate_batch(df, src, catalog=cat, environment=src, water_correction=-0.50)
    assert list(out["water_correction"]) == [0.0, -0.10, -0.50]
    assert list(out["water_correction_source"]) == ["user"] * 3
    out2 = fc.estimate_batch(df, src, catalog=cat, environment=src)
    assert list(out2["water_correction"]) == [0.0, -0.10, -0.20]
    assert list(out2["water_correction_source"]) == ["user", "user", "catalog"]


def test_batch_independence_of_d18o_corr_and_validation_of_the_key():
    src, cat = _vsmow_source(), fc.load_equation_catalog()
    df = _batch_df(["{d18o_corr=-0.2, water_correction=-0.1}", "{d18o_corr=-0.2}", "{water_correction=abc}"])
    out = fc.estimate_batch(df, src, catalog=cat, environment=src)
    assert out.loc[0, "d18o_corr"] == -0.2 and out.loc[0, "water_correction"] == -0.1
    assert out.loc[1, "d18o_corr"] == -0.2 and out.loc[1, "water_correction"] == 0.0  # Malevich: catalog 0
    assert out.loc[2, "status"] == "error" and "water_correction" in out.loc[2, "diagnostics"]
    issues = fc.validate_batch_input(df, cat).row_issues
    assert [i.row_index for i in issues] == [2]


def test_batch_rejects_invalid_batch_level_value_up_front_and_marks_legacy_rows_as_errors():
    with pytest.raises(ValueError, match="water_correction"):
        fc.estimate_batch(_batch_df(), _vsmow_source(), environment=_vsmow_source(), water_correction=float("inf"))
    legacy = _legacy_source()
    out = fc.estimate_batch(_batch_df(["{water_correction=0}", None, None]), legacy, environment=legacy)
    assert out.loc[0, "status"] == "error" and "already adjusted" in out.loc[0, "diagnostics"]
    assert (out.loc[1:, "status"] == "ok").all()
    assert list(out.loc[1:, "water_correction_source"]) == ["profile_already_adjusted"] * 2
    assert set(out.loc[1:, "d18o_w_scale"]) == {D18O_W_SCALE_LEGACY}


# --- direct predict_d18o and custom equations ----------------------------------------------------------


def test_predict_d18o_is_a_pure_formula_and_never_applies_vpdb_corr():
    w = np.array([0.3, 0.4])
    t = np.array([20.0, 15.0])
    lo, hi = _eq("x", vpdb=0.0), _eq("y", vpdb=0.27)
    np.testing.assert_array_equal(fc.predict_d18o(lo, t, w).value, fc.predict_d18o(hi, t, w).value)


def test_custom_equation_follows_the_same_rule_with_default_zero():
    assert fc.create_equation("dflt", 16.5, -4.8).vpdb_corr == 0.0
    assert _run(fc.create_equation("dflt", 16.5, -4.8)).water_correction == 0.0
    assert _run(fc.create_equation("c27", 16.5, -4.8, vpdb_corr=0.27)).water_correction == -0.27


# --- verification of the catalog factors against the reference table --------------------------------------------

def test_catalog_factors_were_checked_against_gaskell_and_hull_table_1():
    """tests/data/gaskell_hull_2023_table1_check.csv records, per catalog equation, the Table 1 row matched by
    coefficients (Malevich et al. compared at the catalog's 2-decimal rounding) and its VSMOW factor k.
    Verified rows: k == -vpdb_corr. Not found in Table 1 (so NOT confirmed): the four Spero calibrations and
    von Langen N. pachyderma; their 0.27 stays as catalogued and is documented as unconfirmed."""
    from pathlib import Path

    check = pd.read_csv(Path(__file__).parent / "data" / "gaskell_hull_2023_table1_check.csv")
    cat = {e.eq_id: e for e in fc.load_equation_catalog()}
    assert set(check.eq_id) == set(cat)
    for _, row in check.iterrows():
        assert row.catalog_vpdb_corr == cat[row.eq_id].vpdb_corr, row.eq_name  # the check is not stale
        if row.status == "verified":
            assert row.table1_factor_k == pytest.approx(-row.catalog_vpdb_corr), row.eq_name
    assert not (check.status == "MISMATCH").any()
    assert sorted(check.loc[check.status == "not_in_table_1", "eq_name"]) == sorted([
        "Spero2000_G_bulloides", "Spero2000_O_universa", "Spero2003_G_menardii", "Spero2003_T_sacculifer",
        "vonLangen_N_pachyderma"])
    assert int((check.status == "verified").sum()) == 33
