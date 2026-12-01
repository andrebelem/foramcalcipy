"""Phase C -- native-grid environmental source on the REAL data.

Tests that use only the native products (GISS, the prepared WOA23 product and
ETOPO) are skipped automatically when those files are not installed
(``foramcalcipy-data install``). Tests that compare against the historical hybrid
NetCDF (the ``dataset`` fixture) are skipped individually when it is absent.
Reference values
for the named cases were first obtained with an isolated exploratory prototype
(not distributed) and are pinned here, together with the exact boxes used.

Nothing here is a statement that a solution is a validated calcification depth:
status fields are numerical / data-availability fields only.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import foramcalcipy as fc
from foramcalcipy.environment import (
    ENV_HYBRID,
    ENV_NATIVE,
    NativeGridSource,
    default_giss_path,
    default_temperature_product_path,
)

REPO = Path(__file__).resolve().parents[1]
APP_PATH = REPO / "app" / "foramcalcipy_app.py"
BASELINE = REPO / "tests" / "baseline_v0_2_1" / "cases_v0_2_1.json"
RAW_WOA = REPO / "data" / "raw" / "woa23_decav_t00_04.nc"

pytestmark = pytest.mark.skipif(
    not fc.native_product_available(),
    reason="native environmental products (GISS, WOA23 product, ETOPO) not installed",
)


@pytest.fixture(scope="module")
def dataset():
    """The historical hybrid NetCDF; tests that request it are skipped when it is absent."""
    if not fc.data.default_runtime_dataset_path().exists():
        pytest.skip("hybrid runtime dataset not installed (not distributed with v1.0.0)")
    return fc.load_runtime_dataset()


@pytest.fixture(scope="module")
def native():
    # independent default: original GISS file + prepared WOA23 product; the hybrid NetCDF is not used
    src = NativeGridSource()
    yield src
    src.close()


@pytest.fixture(scope="module")
def catalog():
    return fc.load_equation_catalog()


def depth_of(env, lat, lon, obs, eq, catalog):
    return fc.estimate_calcification_depth(env, lat, lon, obs, eq, catalog=catalog)


# --- product integrity ---------------------------------------------------------------------------


def test_product_checksum_and_manifest(native):
    assert native.verify_checksum()
    manifest = json.loads((default_temperature_product_path().with_name("MANIFEST.json")).read_text("utf8"))
    entry = manifest["products"][default_temperature_product_path().name]
    assert entry["values_identical_to_source"] is True and entry["n_levels"] == 33
    assert entry["source_file"] == "woa23_decav_t00_04.nc"
    assert len(entry["sha256"]) == 64 and len(entry["source_sha256"]) == 64


def test_product_levels_are_exactly_the_giss_levels(native):
    import xarray as xr

    with xr.open_dataset(default_giss_path(), decode_times=False) as giss:
        np.testing.assert_array_equal(native._depth, giss["depth"].values.astype(float))
    assert native.n_reference_levels_in_product == 33


@pytest.mark.skipif(not RAW_WOA.exists(), reason="original WOA23 0.25deg file not available")
def test_product_values_are_bit_identical_to_the_original_woa23(native):
    import xarray as xr

    raw = xr.open_dataset(RAW_WOA, decode_times=False)["t_an"].isel(time=0)
    rng = np.random.default_rng(20261021)
    for _ in range(40):
        i, j = int(rng.integers(0, 720)), int(rng.integers(0, 1440))
        want = raw.sel(depth=native._depth).isel(lat=i, lon=j).values.astype("float32")
        got = native._tv.isel(lat=i, lon=j).values.astype("float32")
        np.testing.assert_array_equal(got, want)  # NaN pattern included


# --- named reference cases -------------------------------------------------------------------------

# (label, lat, lon, expected T box, edge flag on T, usable levels, deepest usable m)
NAMED = [
    ("Grenada", 12.5, -61.5, (12.375, -61.625), True, 19, 1000.0),  # four-way tie, coverage rule (was NE box with 6 levels)
    ("M35003-4", 12.09, -61.243, (12.125, -61.125), False, 23, 1400.0),
    ("MD99-2203", 34.97, -75.2, (34.875, -75.125), False, 24, 1500.0),
]


@pytest.mark.parametrize("label, lat, lon, tbox, edge, n_usable, deepest", NAMED, ids=[n[0] for n in NAMED])
def test_named_cases_boxes_and_levels(native, label, lat, lon, tbox, edge, n_usable, deepest):
    p = native.profile(lat, lon)
    assert (p.temperature_source.cell_latitude, p.temperature_source.cell_longitude) == tbox
    assert p.temperature_source.edge_cell is edge
    assert p.environment_status == "ok"
    assert p.n_levels_usable == n_usable and p.deepest_usable_depth == deepest
    assert p.d18o_source.resolution_deg == 1.0 and p.temperature_source.resolution_deg == 0.25
    # temperature is never present where WOA23 has none: no filled tail
    t = p.temperature[np.isfinite(p.temperature)]
    assert np.sum(t == t[-1]) < 5


def test_grenada_edge_point_is_a_four_way_tie_resolved_deterministically(native):
    a = native.profile(12.5, -61.5)
    b = native.profile(12.5, -61.5)
    assert a.temperature_source == b.temperature_source and a.temperature_source.edge_cell is True
    # the four boxes differ strongly in coverage (6, 6, 19, 27 levels): the tie record matters
    assert sorted(c.n_usable_levels for c in a.temperature_source.candidates) == [6, 6, 19, 27]
    s = native.profile(12.4, -61.6)  # a point inside one sub-box
    assert s.temperature_source.method == "containing_cell"


# Phase B depth-ordered inversion on the native profiles (1-decimal depths, as reported)
NATIVE_ACD = [
    ("Grenada", 12.5, -61.5, -2.17, "Farmer2007_G_ruber_p", 25.6),
    ("M35003-4 A", 12.09, -61.243, -2.17, "Farmer2007_G_ruber_p", 20.7),
    ("M35003-4 C", 12.09, -61.2433, -2.1293333333333337, "Malevich2019_G_ruber", 1.6),  # k = 0: was 35.7 with the fixed -0.27
    ("MD99-2203", 34.97, -75.2, -1.42, "Mulitza2003_G_ruber_w", 63.8),
]

# The same observations with the Malevich equations, whose factor is 0 (Gaskell & Hull 2023, Table 1).
# Before vpdb_corr was applied they received the fixed -0.27 and returned 38.0, 31.6, 33.6 and 52.1 m;
# with the water left on VSMOW the observed value lies outside the predicted range: no solution.
NATIVE_MALEVICH_NO_SOLUTION = [
    ("Grenada", 12.5, -61.5, -2.17),
    ("M35003-4 A", 12.09, -61.243, -2.17),
    ("M35003-4 B", 12.09, -61.2433, -2.15),
    ("MD99-2203", 34.97, -75.2, -1.42),
]


@pytest.mark.parametrize("label, lat, lon, obs", NATIVE_MALEVICH_NO_SOLUTION,
                         ids=[r[0] for r in NATIVE_MALEVICH_NO_SOLUTION])
def test_malevich_equations_without_the_fixed_offset_have_no_solution_at_these_sites(native, catalog, label, lat, lon, obs):
    r = depth_of(native, lat, lon, obs, "Malevich2019_G_ruber", catalog)
    assert r.water_correction == 0.0 and r.solution_status == "none" and np.isnan(r.estimated_depth)
    assert r.environmental_profile.environment_status == "ok"  # numerical outcome, not a data failure


@pytest.mark.parametrize("label, lat, lon, obs, eq, expected", NATIVE_ACD, ids=[f"{r[0]}-{r[4]}" for r in NATIVE_ACD])
def test_named_native_depths_are_unique_shallow_solutions(native, catalog, label, lat, lon, obs, eq, expected):
    r = depth_of(native, lat, lon, obs, eq, catalog)
    assert r.solution_status == "unique" and r.n_crossings == 1
    assert r.estimated_depth == pytest.approx(expected, abs=0.051)
    assert r.environmental_profile.environment_status == "ok"


def test_md99_farmer_w_has_no_solution_in_the_local_native_column(native, catalog):
    """The observation lies outside the predicted range of the local 0.25deg column: a numerical
    'no solution' (extrapolation rejected), NOT an environmental-data failure."""
    r = depth_of(native, 34.97, -75.2, -1.42, "Farmer2007_G_ruber_w", catalog)
    assert r.was_extrapolated and r.solution_status == "none" and np.isnan(r.estimated_depth)
    assert r.environmental_profile.environment_status == "ok"


def test_hybrid_multiple_crossings_disappear_when_the_artificial_tail_is_absent(dataset, native, catalog):
    for lat, lon, obs, eq in [(12.09, -61.243, -2.17, "Farmer2007_G_ruber_p"),
                              (12.09, -61.243, -2.17, "Malevich2019_G_ruber"),
                              (34.97, -75.2, -1.42, "Malevich2019_G_ruber")]:
        old = fc.estimate_calcification_depth(dataset, lat, lon, obs, eq, catalog=catalog, environment=ENV_HYBRID)
        new = depth_of(native, lat, lon, obs, eq, catalog)
        assert old.solution_status == "multiple" and old.n_crossings >= 2
        assert new.solution_status == "unique"
        assert min(old.crossings) < max(old.crossings)


# --- hybrid reproducibility ----------------------------------------------------------------------------


def test_hybrid_plus_legacy_reproduces_the_pinned_v0_2_1_depths(dataset, catalog):
    cases = json.loads(BASELINE.read_text("utf8"))["cases"]
    n = 0
    for case in cases:
        for eq, info in case["equations"].items():
            r = fc.estimate_calcification_depth(
                dataset, case["latitude"], case["longitude"], case["d18o_c"], eq, catalog=catalog,
                environment="hybrid_v0.2.1", inversion_method="legacy",
            )
            assert r.estimated_depth == info["v0_2_1_acd"], (case["sample_id"], eq)
            assert r.environmental_profile.environment_source == ENV_HYBRID
            n += 1
    assert n == 9  # every (record, equation) pair of the pinned baseline


def test_none_environment_is_native_and_a_hybrid_dataset_must_be_explicit(dataset, catalog):
    a = fc.estimate_calcification_depth(None, 12.09, -61.243, -2.17, "Malevich2019_G_ruber", catalog=catalog)
    b = fc.estimate_calcification_depth(None, 12.09, -61.243, -2.17, "Malevich2019_G_ruber", catalog=catalog,
                                        environment=ENV_NATIVE)
    assert a.crossings == b.crossings and a.environmental_profile.environment_source == ENV_NATIVE
    assert a.inversion_method == "depth_ordered"
    with pytest.raises(ValueError, match="hybrid_v0.2.1"):  # no silent use, no silent drop of the dataset
        fc.estimate_calcification_depth(dataset, 12.09, -61.243, -2.17, "Malevich2019_G_ruber", catalog=catalog)


# --- seeded samples ------------------------------------------------------------------------------------


def _wet_columns(dataset):
    wet = np.isfinite(dataset["d18o_VPDB"].values).any(0)
    return np.argwhere(wet)


def _positions(dataset, n, seed):
    rng = np.random.default_rng(seed)
    cols = _wet_columns(dataset)
    lat, lon = dataset["lat"].values, dataset["lon"].values
    pick = cols[rng.choice(len(cols), n, replace=False)]
    return [(float(np.clip(lat[i] + rng.uniform(-0.49, 0.49), -89.9, 89.9)),
             float(np.clip(lon[j] + rng.uniform(-0.49, 0.49), -179.9, 179.9)), int(i), int(j)) for i, j in pick]


def test_native_profiles_contain_no_artificial_repeated_temperature_tail(dataset, native):
    for lat, lon, _, _ in _positions(dataset, 400, 20261021):
        p = native.profile(lat, lon)
        t = p.temperature[np.isfinite(p.temperature)]
        if t.size >= 5:
            assert np.sum(t[-5:] == t[-1]) < 5, (lat, lon)


def test_hybrid_frozen_tail_columns_have_no_tail_natively(dataset, native):
    """Columns that v0.2.1 filled with a repeated deep value (>=5 identical trailing levels)."""
    T = dataset["t_an"].values.astype("float32")
    D = np.isfinite(dataset["d18o_VPDB"].values)
    last = np.where(D.any(0), D.shape[0] - 1 - np.argmax(D[::-1], axis=0), -1)
    tails = []
    for i, j in _wet_columns(dataset):
        l = last[i, j]
        if l >= 4 and np.all(T[l - 4: l + 1, i, j] == T[l, i, j]):
            tails.append((int(i), int(j)))
    assert len(tails) == 3743  # the v0.2.1 inventory used throughout Phase A-C
    rng = np.random.default_rng(1)
    for k in rng.choice(len(tails), 300, replace=False):
        i, j = tails[k]
        lat, lon = float(dataset["lat"].values[i]) + 0.1, float(dataset["lon"].values[j]) + 0.1  # inside the box
        p = native.profile(lat, lon)
        t = p.temperature[np.isfinite(p.temperature)]
        assert t.size < 5 or np.sum(t[-5:] == t[-1]) < 5


def test_open_ocean_native_agrees_with_hybrid_in_d18o_and_closely_in_temperature(dataset, native):
    d18o = dataset["d18o_VPDB"].values
    nlev = np.isfinite(d18o).sum(0)
    coastal = dataset["depth_min"].values > -100
    cols = np.argwhere((nlev >= 30) & ~coastal & (np.abs(dataset["lat"].values)[:, None] < 60))
    rng = np.random.default_rng(7)
    diffs = []
    for i, j in cols[rng.choice(len(cols), 25, replace=False)]:
        lat, lon = float(dataset["lat"].values[i]) + 0.13, float(dataset["lon"].values[j]) - 0.11
        h = HybridProfile(dataset, lat, lon)
        n = native.profile(lat, lon)
        np.testing.assert_array_equal(n.d18o_w, h.d18o_w)  # same GISS box, same values
        both = np.isfinite(n.temperature)
        diffs.append(np.abs(n.temperature[both] - h.temperature[both]).mean())
    assert np.mean(diffs) < 0.3  # degC; native boxes vs v0.2.1 cell-centre mean (Phase C prototype: ~0.06)


def HybridProfile(dataset, lat, lon):
    return fc.HybridRuntimeSource(dataset).profile(lat, lon)


def test_coastal_and_shelf_native_never_has_more_levels_than_the_hybrid_and_never_fills(dataset, native):
    nlev = np.isfinite(dataset["d18o_VPDB"].values).sum(0)
    coastal = dataset["depth_min"].values > -100
    cols = np.argwhere(coastal | (nlev <= 14))
    rng = np.random.default_rng(11)
    for i, j in cols[rng.choice(len(cols), 60, replace=False)]:
        lat, lon = float(dataset["lat"].values[i]) + 0.07, float(dataset["lon"].values[j]) + 0.21
        n = native.profile(lat, lon)
        h = HybridProfile(dataset, lat, lon)
        assert n.n_levels_usable <= h.n_levels_usable
        # every finite native temperature is the value of its own 0.25 box at that level (nothing filled)
        ti = int(np.argmin(abs(native._t_grid.lat - n.temperature_source.cell_latitude)))
        tj = int(np.argmin(abs(native._t_grid.lon - n.temperature_source.cell_longitude)))
        col = native._tv.isel(lat=ti, lon=tj).values.astype(float)
        np.testing.assert_array_equal(n.temperature, col[native._t_level_idx])


def test_single_level_giss_column_over_an_ice_shelf_has_no_temperature(native, catalog):
    """-84.5, -153.5: GISS has only the surface level, WOA23 has no ocean box: data unavailable,
    and no temperature is borrowed from the nearest wet box (377 nm away)."""
    p = native.profile(-84.5, -153.5)
    assert p.environment_status == "no_temperature" and p.d18o_source.n_valid_levels == 1
    assert p.temperature_source.distance_nm < 11 and not p.temperature_source.fallback_used
    r = depth_of(native, -84.5, -153.5, -1.0, "Malevich2019_G_ruber", catalog)
    assert np.isnan(r.estimated_depth) and r.solution_status == "none"
    assert r.to_record()["environment_status"] == "no_temperature"


def test_fallback_is_opt_in_and_reports_the_distance():
    src = NativeGridSource(nearest_wet_fallback=True)
    p = src.profile(-84.5, -153.5)
    assert p.temperature_source.fallback_used and p.temperature_source.distance_nm > 300
    src.close()


# --- scalar / batch / comparison / Streamlit consistency --------------------------------------------------


CASES = [(12.09, -61.243, -2.17, "Farmer2007_G_ruber_p"), (34.97, -75.2, -1.42, "Malevich2019_G_ruber"),
         (0.0, -30.0, -1.0, "Mulitza2003_G_ruber_w"), (-84.5, -153.5, -1.0, "Malevich2019_G_ruber"),
         (20.0, -100.0, -1.0, "Malevich2019_G_ruber")]


def _df():
    return pd.DataFrame({"ID": [f"s{k}" for k in range(len(CASES))], "Latitude": [c[0] for c in CASES],
                         "Longitude": [c[1] for c in CASES], "Spp": ["G. ruber"] * len(CASES),
                         "d18o_c (VPDB)": [c[2] for c in CASES], "Calcipy": [c[3] for c in CASES]})


def test_batch_matches_scalar_with_environment_option(catalog):
    out = fc.estimate_batch(_df(), None, catalog=catalog, environment=ENV_NATIVE)
    assert (out["environment_source"] == ENV_NATIVE).all()
    for (lat, lon, obs, eq), (_, row) in zip(CASES, out.iterrows()):
        r = fc.estimate_calcification_depth(None, lat, lon, obs, eq, catalog=catalog, environment=ENV_NATIVE)
        a, b = r.estimated_depth, row["Calcification Depth [m]"]
        assert (np.isnan(a) and np.isnan(b)) or a == b
        assert row["environment_status"] == r.environmental_profile.environment_status
        assert row["solution_status"] == r.solution_status
        assert row["n_levels_usable"] == r.environmental_profile.n_levels_usable
    assert list(out["environment_status"]) == ["ok", "ok", "ok", "no_temperature", "no_d18o"]


def test_compare_matches_scalar_and_reuses_one_profile(catalog):
    names = ["Farmer2007_G_ruber_p", "Malevich2019_G_ruber"]
    cmp_ = fc.compare_equations(None, 12.09, -61.243, -2.17, names, catalog=catalog, environment=ENV_NATIVE)
    for o, name in zip(cmp_.outcomes, names):
        r = fc.estimate_calcification_depth(None, 12.09, -61.243, -2.17, name, catalog=catalog,
                                            environment=ENV_NATIVE)
        a, b = o.result.estimated_depth, r.estimated_depth
        assert (np.isnan(a) and np.isnan(b)) or a == b
        assert o.result.water_correction == r.water_correction
        assert o.result.environmental_profile is cmp_.profile


def test_streamlit_interactive_native_matches_library(catalog):
    from streamlit.testing.v1 import AppTest

    lat, lon, obs, eq = 12.09, -61.243, -2.17, "Farmer2007_G_ruber_p"
    direct = fc.estimate_calcification_depth(None, lat, lon, obs, eq, catalog=catalog, environment=ENV_NATIVE)
    at = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at.run()
    t = at.tabs[0]
    t.number_input[0].set_value(lat)
    t.number_input[1].set_value(lon)
    t.number_input[2].set_value(obs)
    t.selectbox[0].set_value(eq)
    at.selectbox(key="interactive_environment").set_value(ENV_NATIVE)
    t.button[0].click().run()
    assert not at.exception
    shown = [m.value for m in at.tabs[0].metric if m.label == "Calcification Depth [m]"][0]
    assert shown == f"{direct.estimated_depth:.1f} m"
    table = "\n".join(str(x.value) for x in at.table)
    assert ENV_NATIVE in table and "Environmental data status" in table and "Temperature source box" in table


def test_streamlit_batch_native_matches_library(catalog):
    from streamlit.testing.v1 import AppTest

    df = _df()
    direct = fc.estimate_batch(df, None, environment=ENV_NATIVE)
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    at = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at.run()
    at.tabs[1].file_uploader[0].upload(
        "b.xlsx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet").run()
    at.selectbox(key="batch_environment").set_value(ENV_NATIVE)
    at.tabs[1].button[0].click().run()
    assert not at.exception
    shown = at.session_state["batch_result_df"]
    pd.testing.assert_frame_equal(shown.reset_index(drop=True), direct.reset_index(drop=True), check_dtype=False)
    assert (shown["environment_source"] == ENV_NATIVE).all()


def test_default_environment_is_native_regardless_of_installation_or_environment(monkeypatch):
    monkeypatch.setenv("FORAMCALCIPY_ENVIRONMENT", ENV_HYBRID)  # the removed switch must have no effect
    monkeypatch.setenv("FORAMCALCIPY_DATA_DIR", "/nonexistent")  # nothing installed: still no fallback
    assert fc.default_environment() == ENV_NATIVE == fc.DEFAULT_ENVIRONMENT


# --- v1.0.0 regression: an explicit -0.27 reproduces the previous (fixed-discount) flow ------------------------

V100_FIXED_DISCOUNT_ACD = [
    ("Grenada", 12.5, -61.5, -2.17, "Malevich2019_G_ruber", 38.0),
    ("M35003-4 A", 12.09, -61.243, -2.17, "Malevich2019_G_ruber", 31.6),
    ("M35003-4 B", 12.09, -61.2433, -2.15, "Malevich2019_G_ruber", 33.6),
    ("M35003-4 C", 12.09, -61.2433, -2.1293333333333337, "Malevich2019_G_ruber", 35.7),
    ("MD99-2203", 34.97, -75.2, -1.42, "Malevich2019_G_ruber", 52.1),
]


@pytest.mark.parametrize("label, lat, lon, obs, eq, v100", V100_FIXED_DISCOUNT_ACD,
                         ids=[r[0] for r in V100_FIXED_DISCOUNT_ACD])
def test_explicit_minus_0p27_reproduces_the_v1_0_0_depths_of_the_malevich_cases(native, catalog, label, lat, lon, obs, eq, v100):
    r = fc.estimate_calcification_depth(native, lat, lon, obs, eq, catalog=catalog, water_correction=-0.27)
    assert r.solution_status == "unique" and r.estimated_depth == pytest.approx(v100, abs=0.051)
    assert r.water_correction == -0.27 and r.water_correction_source == "user"


def test_catalog_0p27_equations_reproduce_v1_0_0_without_any_explicit_value(native, catalog):
    for lat, lon, obs, eq, v100 in ((12.5, -61.5, -2.17, "Farmer2007_G_ruber_p", 25.6),
                                    (12.09, -61.243, -2.17, "Farmer2007_G_ruber_p", 20.7),
                                    (34.97, -75.2, -1.42, "Mulitza2003_G_ruber_w", 63.8)):
        r = depth_of(native, lat, lon, obs, eq, catalog)
        assert r.water_correction == -0.27 and r.water_correction_source == "catalog"
        assert r.estimated_depth == pytest.approx(v100, abs=0.051)


def test_streamlit_manual_adjustment_matches_the_library_and_the_batch(catalog):
    from streamlit.testing.v1 import AppTest

    lat, lon, obs, eq = 12.09, -61.243, -2.17, "Malevich2019_G_ruber"
    direct = fc.estimate_calcification_depth(None, lat, lon, obs, eq, catalog=catalog, environment=ENV_NATIVE,
                                             water_correction=-0.27)
    assert direct.estimated_depth == pytest.approx(31.6, abs=0.051)
    at = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at.run()
    t = at.tabs[0]
    t.number_input[0].set_value(lat)
    t.number_input[1].set_value(lon)
    t.number_input[2].set_value(obs)
    t.selectbox[0].set_value(eq)
    at.selectbox(key="interactive_environment").set_value(ENV_NATIVE)
    at.checkbox(key="interactive_water_manual").set_value(True).run()
    at.number_input(key="interactive_water_value").set_value(-0.27)
    at.tabs[0].button[0].click().run()
    assert not at.exception
    shown = [m.value for m in at.tabs[0].metric if m.label == "Calcification Depth [m]"][0]
    assert shown == f"{direct.estimated_depth:.1f} m"
    table = "\n".join(str(x.value) for x in at.table)
    assert "Seawater adjustment k added to the water" in table and "-0.2700 (user)" in table
    # without the manual value the same equation (catalog factor 0) has no solution at this site
    at2 = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at2.run()
    t2 = at2.tabs[0]
    t2.number_input[0].set_value(lat)
    t2.number_input[1].set_value(lon)
    t2.number_input[2].set_value(obs)
    t2.selectbox[0].set_value(eq)
    at2.selectbox(key="interactive_environment").set_value(ENV_NATIVE)
    t2.button[0].click().run()
    assert not at2.exception
    assert "+0.0000 (catalog)" in "\n".join(str(x.value) for x in at2.table)


def test_streamlit_batch_manual_adjustment_matches_the_library():
    from streamlit.testing.v1 import AppTest

    df = _df()
    direct = fc.estimate_batch(df, None, environment=ENV_NATIVE, water_correction=-0.27)
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    at = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at.run()
    at.tabs[1].file_uploader[0].upload(
        "b.xlsx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet").run()
    at.selectbox(key="batch_environment").set_value(ENV_NATIVE)
    at.checkbox(key="batch_water_manual").set_value(True).run()
    at.number_input(key="batch_water_value").set_value(-0.27)
    at.tabs[1].button[0].click().run()
    assert not at.exception
    shown = at.session_state["batch_result_df"]
    pd.testing.assert_frame_equal(shown.reset_index(drop=True), direct.reset_index(drop=True), check_dtype=False)
    assert set(shown["water_correction_source"].dropna()) == {"user"}
