"""Phase C refinement on the REAL data: WOA23 boundary-tie selection and ETOPO 2022 bathymetry.

Skipped when the native inputs (original GISS file, prepared WOA23 product, original ETOPO 2022 file)
are not installed. Pinned values were obtained with this implementation and cross-checked against
the original files; they document behaviour, they do not validate a calcification depth.
Bathymetry is a diagnostic: it never changes an inversion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import foramcalcipy as fc
from foramcalcipy.environment import (
    ENV_NATIVE,
    ETOPO_2022_SHA256,
    EtopoBathymetry,
    NativeGridSource,
    default_etopo_path,
)

pytestmark = pytest.mark.skipif(not fc.native_product_available(),
                                reason="native inputs (GISS, WOA23 product, ETOPO 2022) not installed")


@pytest.fixture(scope="module")
def native():
    s = NativeGridSource()
    yield s
    s.close()


@pytest.fixture(scope="module")
def northeast():
    s = NativeGridSource(tie_rule="northeast", bathymetry=False)
    yield s
    s.close()


@pytest.fixture(scope="module")
def catalog():
    return fc.load_equation_catalog()


def cand_table(p):
    return {(c.cell_latitude, c.cell_longitude): (c.n_usable_levels, c.n_admissible_levels, c.selected, c.excluded)
            for c in p.temperature_source.candidates}


def acd(src, lat, lon, obs, eq, cat):
    return fc.estimate_calcification_depth(src, lat, lon, obs, eq, catalog=cat)


# --- ETOPO file ----------------------------------------------------------------------------------------


def test_etopo_original_file_is_the_pinned_one(native):
    assert native.bathymetry.verify_checksum()
    assert len(ETOPO_2022_SHA256) == 64 and native.bathymetry.path == default_etopo_path()


def test_etopo_sample_is_independent_of_the_hybrid_depth_variables(native):
    p = native.profile(12.09, -61.243)
    assert p.depth_min is None and p.depth_max is None and p.n_levels_below_box_bathymetry == 0
    b = p.bathymetry
    assert b.classification == "ocean" and b.sampling == "containing_pixel" and b.n_samples == 1
    assert b.bottom_depth_m == pytest.approx(1290.15, abs=0.01) and b.elevation_m == pytest.approx(-1290.15, abs=0.01)
    assert b.resolution_arcmin == pytest.approx(1.0) and "EGM2008" in b.vertical_datum


def test_etopo_land_and_ocean_classification_on_real_points(native):
    e = native.bathymetry
    assert e.sample(0.0, 15.0).classification == "land"          # central Africa
    assert e.sample(40.0, -40.0).classification == "ocean"       # North Atlantic
    assert e.sample(78.5, 5.5).ice_caution is True and e.sample(10.0, -40.0).ice_caution is False


# --- Grenada: four-way tie at the GISS cell centre ---------------------------------------------------------


def test_grenada_tie_candidates_ranking_and_audit(native):
    p = native.profile(12.5, -61.5)
    t = p.temperature_source
    assert t.edge_cell and t.n_candidates == 4 and len(t.candidates) == 4
    assert cand_table(p) == {  # (usable, admissible, selected, excluded)
        (12.375, -61.625): (19, 5, True, False), (12.375, -61.375): (6, 5, False, False),
        (12.625, -61.625): (27, 5, False, False), (12.625, -61.375): (6, 5, False, False),
    }
    # ETOPO: the shallowest of the tied pixels (71 m) limits the admissible levels of all four boxes equally,
    # so the remaining tie is resolved by the reported deterministic rule (lowest lat index, then lon index)
    assert p.bathymetry.n_samples >= 2 and p.bathymetry.bottom_depth_m == pytest.approx(71.24, abs=0.01)
    assert t.tie_resolution == "deterministic_tiebreak" and t.method == "tied_cell_deterministic_tiebreak"
    assert (t.cell_latitude, t.cell_longitude) == (12.375, -61.625)
    assert p.n_levels_usable == 19 and p.n_levels_admissible == 5 and p.n_levels_below_local_bottom == 14
    assert any("deterministic rule" in m for m in p.diagnostics)
    # the selected profile is exactly that box's column: no averaging of neighbours
    i = int(np.argmin(abs(native._t_grid.lat - 12.375)))
    j = int(np.argmin(abs(native._t_grid.lon + 61.625)))
    np.testing.assert_array_equal(p.temperature, native._temperature_column(i, j))


def test_grenada_points_displaced_to_each_side_use_their_own_containing_box(native):
    expected = {(-1, -1): (12.375, -61.625, 19), (-1, 1): (12.375, -61.375, 6),
                (1, -1): (12.625, -61.625, 27), (1, 1): (12.625, -61.375, 6)}
    for (dy, dx), (la, lo, n) in expected.items():
        p = native.profile(12.5 + dy * 1e-6, -61.5 + dx * 1e-6)
        t = p.temperature_source
        assert (t.cell_latitude, t.cell_longitude) == (la, lo) and t.method == "containing_cell"
        assert t.n_candidates == 1 and not t.edge_cell and p.n_levels_usable == n


def test_grenada_acd_under_the_coverage_rule_and_the_interim_rule(native, northeast, catalog):
    # (the Malevich equation, factor 0, has no solution here once the fixed -0.27 is gone)
    for eq, new, old in (("Farmer2007_G_ruber_p", 25.6, 24.6),):
        a = acd(native, 12.5, -61.5, -2.17, eq, catalog)
        b = acd(northeast, 12.5, -61.5, -2.17, eq, catalog)
        assert a.solution_status == b.solution_status == "unique"
        assert a.estimated_depth == pytest.approx(new, abs=0.051) and b.estimated_depth == pytest.approx(old, abs=0.051)
        # the ACD (< 50 m) lies above the 71 m ETOPO seabed
        rec = a.to_record()
        assert rec["acd_below_local_bottom"] is False and rec["n_solutions_below_local_bottom"] == 0
        assert rec["n_levels_below_local_bottom"] == 14  # usable deeper levels exist but are not removed


# --- M35003-4, MD99-2203 (not ties) -------------------------------------------------------------------------------


def test_m35003_unchanged_containing_box_and_bathymetry_diagnostics(native, catalog):
    p = native.profile(12.09, -61.243)
    t = p.temperature_source
    assert t.method == "containing_cell" and (t.cell_latitude, t.cell_longitude) == (12.125, -61.125)
    assert p.n_levels_usable == 23 and p.n_levels_admissible == 21 and p.n_levels_below_local_bottom == 2
    r = acd(native, 12.09, -61.243, -2.17, "Farmer2007_G_ruber_p", catalog)
    assert r.solution_status == "unique" and r.estimated_depth == pytest.approx(20.7, abs=0.051)
    assert r.to_record()["acd_below_local_bottom"] is False


def test_md99_2203_bathymetry_diagnostics_and_unchanged_acd(native, catalog):
    p = native.profile(34.97, -75.2)
    assert p.temperature_source.method == "containing_cell" and p.n_levels_usable == 24
    assert p.bathymetry.bottom_depth_m == pytest.approx(577.87, abs=0.01)
    assert p.n_levels_admissible == 14 and p.n_levels_below_local_bottom == 10  # 0.25-degree box is deeper than the point
    for eq, want in (("Mulitza2003_G_ruber_w", 63.8),):
        r = acd(native, 34.97, -75.2, -1.42, eq, catalog)
        assert r.estimated_depth == pytest.approx(want, abs=0.051) and r.solution_status == "unique"
        assert r.to_record()["acd_below_local_bottom"] is False


def test_md99_giss_centre_tie_is_decided_by_admissible_levels(native):
    p = native.profile(34.5, -75.5)
    assert cand_table(p) == {
        (34.375, -75.625): (20, 20, False, False), (34.375, -75.375): (27, 25, True, False),
        (34.625, -75.625): (8, 8, False, False), (34.625, -75.375): (24, 24, False, False),
    }
    assert p.temperature_source.tie_resolution == "most_admissible_levels"
    assert p.temperature_source.method == "tied_cell_most_admissible_levels"


# --- open ocean, shelf, slope, polar ------------------------------------------------------------------------------------


def test_open_ocean_gis_centre_all_candidates_equal_then_deterministic_rule(native):
    p = native.profile(0.5, -30.5)
    assert {v[:2] for v in cand_table(p).values()} == {(29, 29)}
    assert p.temperature_source.tie_resolution == "deterministic_tiebreak"
    temps = []
    for dy, dx in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        temps.append(native.profile(0.5 + dy * 1e-6, -30.5 + dx * 1e-6).temperature)
    spread = np.nanmax(temps, axis=0) - np.nanmin(temps, axis=0)
    assert np.nanmax(spread) < 0.5  # neighbouring open-ocean boxes differ little (degC)


def test_shelf_candidates_have_different_coverage_and_a_shallow_seabed(native):
    p = native.profile(28.5, -90.5)  # Gulf of Mexico shelf
    assert p.bathymetry.bottom_depth_m == pytest.approx(37.81, abs=0.01)
    assert cand_table(p) == {
        (28.375, -90.625): (4, 4, True, False), (28.375, -90.375): (5, 4, False, False),
        (28.625, -90.625): (3, 3, False, False), (28.625, -90.375): (3, 3, False, False),
    }
    assert p.n_levels_usable == 4 and p.n_levels_below_local_bottom == 0


def test_steep_slope_candidates_differ_in_coverage_and_pixels_differ_in_depth(native):
    p = native.profile(-57.5, -66.5)
    assert p.bathymetry.n_samples >= 2 and max(p.bathymetry.sample_elevations) - min(p.bathymetry.sample_elevations) > 150
    assert p.bathymetry.bottom_depth_m == pytest.approx(2766.33, abs=0.01)  # shallowest of the tied pixels
    usable = sorted(v[0] for v in cand_table(p).values())
    assert usable == [25, 28, 28, 29] and p.n_levels_usable == 28 and p.n_levels_admissible == 27


def test_ice_shelf_gives_no_temperature_not_a_neighbouring_box(native):
    p = native.profile(-78.5, -178.5)  # Ross Ice Shelf area
    assert p.environment_status == "no_temperature" and np.isnan(p.temperature).all()
    assert all(c.excluded for c in p.temperature_source.candidates) and p.temperature_source.n_candidates == 4
    assert p.bathymetry.classification == "ocean" and p.bathymetry.ice_caution is True
    assert any("ice shelves" in m for m in p.diagnostics)  # bed elevation does not establish open ocean


def test_arctic_cell_keeps_the_ice_caution_flag_without_changing_the_data(native):
    p = native.profile(78.5, 5.5)
    assert p.bathymetry.ice_caution and p.environment_status == "ok" and p.n_levels_usable == 25


# --- properties over many cell centres ---------------------------------------------------------------------------------------


def test_selection_invariants_on_a_seeded_sample_of_giss_cell_centres(native):
    rng = np.random.default_rng(20261022)
    wet_i, wet_j = np.nonzero(native._d_wet)
    for k in rng.choice(wet_i.size, 150, replace=False):
        la, lo = float(native._d_grid.lat[wet_i[k]]), float(native._d_grid.lon[wet_j[k]])
        p = native.profile(la, lo)
        t = p.temperature_source
        assert t.n_candidates == 4 and len(t.candidates) == 4 and sum(c.selected for c in t.candidates) == 1
        sel = [c for c in t.candidates if c.selected][0]
        live = [c for c in t.candidates if not c.excluded]
        if live:
            assert not sel.excluded
            key = (lambda c: c.n_admissible_levels) if p.n_levels_admissible is not None else (lambda c: c.n_usable_levels)
            assert key(sel) == max(key(c) for c in live)
        else:
            assert p.environment_status in ("no_temperature", "no_d18o")
        assert (sel.cell_latitude, sel.cell_longitude) == (t.cell_latitude, t.cell_longitude)
        # nothing is averaged: usable levels are those of the single selected column
        assert p.n_levels_usable == sel.n_usable_levels


def test_changing_the_tied_box_can_change_coverage_geometry_and_acd(native, catalog):
    """Documented sensitivity: at the Grenada centre the same observation gives different usable levels,
    different profile geometry (reversals of the predicted curve) and a different ACD per tied box."""
    out = {}
    for dy, dx in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        la, lo = 12.5 + dy * 1e-6, -61.5 + dx * 1e-6
        r = acd(native, la, lo, -2.17, "Farmer2007_G_ruber_p", catalog)
        pred = r.predicted_profile.d18o_c_predicted
        q = pred[np.isfinite(pred)]
        out[(dy, dx)] = (r.environmental_profile.n_levels_usable, r.solution_status, r.estimated_depth, q.size)
    assert {v[0] for v in out.values()} == {6, 19, 27}
    assert len({round(v[2], 1) for v in out.values() if np.isfinite(v[2])}) > 1  # the ACD moves with the box


# --- columns exported by the public interfaces ---------------------------------------------------------------------------------


def test_batch_and_scalar_agree_on_the_tie_and_bathymetry_columns(native, catalog):
    df = pd.DataFrame({"Latitude": [12.5, 12.09, 34.5], "Longitude": [-61.5, -61.243, -75.5],
                       "d18o_c (VPDB)": [-2.17, -2.17, -1.42], "Calcipy": ["Malevich2019_G_ruber"] * 3})
    out = fc.estimate_batch(df, None, environment=ENV_NATIVE)
    for k, (la, lo, obs) in enumerate(zip(df.Latitude, df.Longitude, df["d18o_c (VPDB)"])):
        rec = acd(native, la, lo, obs, "Malevich2019_G_ruber", catalog).to_record()
        for col in ("temperature_source_method", "temperature_n_candidate_cells", "temperature_tie_resolution",
                    "temperature_candidates", "bathymetry_class", "bottom_depth_m", "n_levels_admissible",
                    "n_levels_below_local_bottom", "acd_below_local_bottom", "n_solutions_below_local_bottom",
                    "temperature_source_latitude", "temperature_source_longitude"):
            a, b = out[col].iloc[k], rec[col]
            assert (a == b) or (pd.isna(a) and pd.isna(b)), (col, a, b)
    assert out["temperature_n_candidate_cells"].tolist() == [4, 1, 4]
    assert "usable=19/admissible=5/selected" in out["temperature_candidates"].iloc[0]


@pytest.mark.skipif(not fc.data.default_runtime_dataset_path().exists(),
                    reason="legacy v0.2.1 hybrid runtime dataset not installed (not distributed with v1.0.0)")
def test_hybrid_records_report_bathymetry_as_not_assessed():
    ds = fc.load_runtime_dataset()
    rec = fc.estimate_calcification_depth(ds, 12.09, -61.243, -2.17, "Malevich2019_G_ruber",
                                          environment="hybrid_v0.2.1", inversion_method="legacy").to_record()
    assert rec["bathymetry_class"] == "not_assessed" and rec["acd_below_local_bottom"] is None
    assert rec["estimated_depth_m"] == pytest.approx(348.8, abs=0.051)  # exact v0.2.1 value (pinned baseline)


def test_batch_locality_ordering_keeps_row_order_values_and_error_isolation(native, catalog):
    """Rows are processed grouped by ETOPO block but returned in the input order, unchanged by that grouping."""
    pts = [(34.97, -75.2), (12.09, -61.243), (-57.5, -66.5), (999.0, 0.0), (0.5, -30.5), (34.97, -75.2), (-78.5, -178.5)]
    df = pd.DataFrame({"Latitude": [a for a, _ in pts], "Longitude": [b for _, b in pts],
                       "d18o_c (VPDB)": [-1.4] * len(pts), "Calcipy": ["Malevich2019_G_ruber"] * len(pts),
                       "ID": list(range(len(pts)))})
    out = fc.estimate_batch(df, None, environment=ENV_NATIVE)
    assert out["ID"].tolist() == list(range(len(pts)))
    assert out["status"].tolist()[3] != "ok" and all(s == "ok" for k, s in enumerate(out["status"]) if k != 3)
    for k, (la, lo) in enumerate(pts):
        if k == 3:
            continue
        r = acd(native, la, lo, -1.4, "Malevich2019_G_ruber", catalog)
        a, b = out["Calcification Depth [m]"].iloc[k], r.estimated_depth
        assert (a == b) or (pd.isna(a) and pd.isna(b))
        assert out["temperature_source_latitude"].iloc[k] == r.to_record()["temperature_source_latitude"]
