"""Phase C refinement -- WOA23 boundary-tie selection and independent ETOPO bathymetry (hermetic).

Synthetic grids only. A point strictly inside a 0.25 degree box keeps the containing-box rule.
A point exactly on a shared edge/corner has several equally near candidate boxes: boxes without
a usable temperature profile are excluded, the box with the most usable levels that are not
below the local ETOPO seabed is chosen (no north/east preference), a remaining tie is resolved
deterministically and reported, every candidate is kept for audit, nothing is averaged.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import foramcalcipy as fc
from _reference_inversion import identity_equation  # noqa: F401  (shared helper module on the test path)
from foramcalcipy.environment import EtopoBathymetry, NativeGridSource
from test_environment_native import GLAT, GLON, LEVELS, giss_dataset, temperature_dataset


def etopo_dataset(fn=None, lat0=-2.0, lon0=-2.0, n=240):
    """1 arc-minute pixels covering ``n`` pixels from (lat0, lon0); z = -3000 m unless ``fn(z, lat, lon)`` edits it."""
    lat = lat0 + (np.arange(n) + 0.5) / 60.0
    lon = lon0 + (np.arange(n) + 0.5) / 60.0
    z = np.full((n, n), -3000.0, dtype="float32")
    if fn is not None:
        fn(z, lat, lon)
    return xr.Dataset({"z": (("lat", "lon"), z)}, coords={"lat": lat, "lon": lon})


def tfield(per_box):
    """Temperature dataset where ``per_box(lat_c, lon_c) -> (n_levels_valid)``; T = 20 - depth/10 else NaN."""
    ds = temperature_dataset()
    t = ds["t_an"].values.copy()
    for i, la in enumerate(ds.lat.values):
        for j, lo in enumerate(ds.lon.values):
            nvalid = per_box(float(la), float(lo))
            if nvalid is not None:
                t[nvalid:, i, j] = np.nan
    ds["t_an"] = (("depth", "lat", "lon"), t)
    return ds


def src(tds=None, z=None, **kw):
    return NativeGridSource(giss_dataset(), tds if tds is not None else temperature_dataset(),
                            bathymetry=False if z is False else (z if z is not None else etopo_dataset()), **kw)


# --- unambiguous points keep the containing box ------------------------------------------------------


def test_interior_point_is_the_containing_box_with_no_tie_bookkeeping():
    p = src().profile(0.30, -0.80)
    t = p.temperature_source
    assert (t.cell_latitude, t.cell_longitude) == (0.375, -0.875)
    assert t.method == "containing_cell" and t.n_candidates == 1 and t.tie_resolution == "none" and t.candidates == ()
    assert t.edge_cell is False


@pytest.mark.parametrize("dlat, dlon, expected", [
    (-1e-6, -1e-6, (0.375, 0.375)), (+1e-6, -1e-6, (0.625, 0.375)),
    (-1e-6, +1e-6, (0.375, 0.625)), (+1e-6, +1e-6, (0.625, 0.625)),
])
def test_points_slightly_displaced_from_a_corner_use_their_containing_box(dlat, dlon, expected):
    t = src().profile(0.5 + dlat, 0.5 + dlon).temperature_source
    assert (t.cell_latitude, t.cell_longitude) == expected
    assert t.method == "containing_cell" and t.edge_cell is False


# --- ties: candidates, exclusion, ranking ----------------------------------------------------------------


def test_edge_tie_lists_two_candidates_and_a_corner_four():
    e = src().profile(0.25, 0.3).temperature_source  # lat edge only
    c = src().profile(0.5, 0.5).temperature_source  # corner
    assert e.n_candidates == 2 and len(e.candidates) == 2 and e.edge_cell
    assert c.n_candidates == 4 and len(c.candidates) == 4 and c.edge_cell
    for rec in (e, c):
        assert sum(x.selected for x in rec.candidates) == 1
        assert all(np.isfinite(x.distance_nm) for x in rec.candidates)


def test_most_complete_candidate_wins_whichever_side_it_is_on():
    """No north/east preference: the richer box is chosen in both orientations."""
    for rich_is_north in (True, False):
        def per_box(la, lo, rich_is_north=rich_is_north):
            north = la > 0.25
            return None if (north == rich_is_north) else 3  # the poorer box keeps only 3 levels
        p = src(tfield(per_box)).profile(0.25, 0.3)
        sel = p.temperature_source
        assert (sel.cell_latitude > 0.25) is rich_is_north
        assert sel.tie_resolution == "most_admissible_levels"
        assert p.n_levels_usable == 6
        poorer = [c for c in sel.candidates if not c.selected][0]
        assert poorer.n_usable_levels == 3


def test_candidate_without_temperature_is_excluded():
    def per_box(la, lo):
        return 0 if (la > 0.25 and lo < 0.25) else None  # the NW candidate of a corner is dry
    p = src(tfield(per_box)).profile(0.25, 0.25)
    cands = p.temperature_source.candidates
    dry = [c for c in cands if c.excluded]
    assert len(cands) == 4 and len(dry) == 1 and dry[0].reason == "no temperature" and not dry[0].selected
    assert p.environment_status == "ok"


def test_all_candidates_dry_gives_no_temperature_status_not_a_neighbour():
    p = src(tfield(lambda la, lo: 0)).profile(0.5, 0.5)
    assert p.environment_status == "no_temperature" and p.n_levels_usable == 0
    assert all(c.excluded for c in p.temperature_source.candidates)
    assert np.isnan(p.temperature).all()


def test_selected_temperature_is_exactly_one_candidate_column_no_averaging():
    ds = temperature_dataset()
    p = NativeGridSource(giss_dataset(), ds, bathymetry=False).profile(0.5, 0.5)
    t = p.temperature_source
    i = int(np.argmin(abs(ds.lat.values - t.cell_latitude)))
    j = int(np.argmin(abs(ds.lon.values - t.cell_longitude)))
    np.testing.assert_array_equal(p.temperature, ds["t_an"].values[:, i, j])


def test_identical_candidates_use_the_reported_deterministic_rule():
    p = src(z=False).profile(0.25, 0.3)  # both boxes complete (T differs only in value)
    t = p.temperature_source
    assert t.tie_resolution == "deterministic_tiebreak" and t.method == "tied_cell_deterministic_tiebreak"
    assert (t.cell_latitude, t.cell_longitude) == (0.125, 0.375)  # lowest latitude index, then longitude index
    assert any("deterministic rule" in m for m in p.diagnostics)
    again = src(z=False).profile(0.25, 0.3)
    assert again.temperature_source == t


def test_outer_boundary_has_a_single_candidate():
    t = src().profile(2.0, 2.0).temperature_source
    assert t.n_candidates == 1 and t.edge_cell and (t.cell_latitude, t.cell_longitude) == (1.875, 1.875)


def test_interim_northeast_rule_is_available_for_sensitivity_studies_only():
    p = src(z=False, tie_rule="northeast").profile(0.5, 0.5)
    t = p.temperature_source
    assert (t.cell_latitude, t.cell_longitude) == (0.625, 0.625) and t.method == "tied_cell_northeast"
    with pytest.raises(ValueError):
        NativeGridSource(giss_dataset(), temperature_dataset(), bathymetry=False, tie_rule="nope")


# --- bathymetry enters the ranking: usable vs physically admissible levels ---------------------------------------


def _shallow_point(z, lat, lon):
    z[:, :] = -35.0  # 35 m seabed everywhere (levels 0, 10, 20, 30 are admissible; 50 and 75 are not)


def test_levels_below_the_local_seabed_do_not_count_when_ranking_candidates():
    def per_box(la, lo):
        return 4 if la < 0.25 else None  # southern candidate: 4 levels; northern: all 6
    tds = tfield(per_box)
    without = src(tds, z=False).profile(0.25, 0.3)
    assert without.temperature_source.cell_latitude > 0.25  # by usable levels the 6-level box wins
    with_bathy = src(tds, z=etopo_dataset(_shallow_point)).profile(0.25, 0.3)
    t = with_bathy.temperature_source
    cs = {c.cell_latitude: c for c in t.candidates}
    assert cs[0.125].n_usable_levels == 4 and cs[0.375].n_usable_levels == 6
    assert cs[0.125].n_admissible_levels == cs[0.375].n_admissible_levels == 4  # the extra levels are below the seabed
    assert t.tie_resolution == "deterministic_tiebreak" and t.cell_latitude == 0.125
    # diagnostic only: the selected profile keeps ALL its usable levels
    assert with_bathy.n_levels_usable == 4
    assert with_bathy.n_levels_admissible == 4 and with_bathy.n_levels_below_local_bottom == 0


def test_bathymetry_is_diagnostic_and_does_not_change_the_inversion():
    cat = fc.load_equation_catalog()
    kwargs = dict(catalog=cat)
    a = fc.estimate_calcification_depth(src(z=False), 0.3, -0.8, -2.0, "Malevich2019_G_ruber", **kwargs)
    b = fc.estimate_calcification_depth(src(z=etopo_dataset(_shallow_point)), 0.3, -0.8, -2.0,
                                        "Malevich2019_G_ruber", **kwargs)
    np.testing.assert_array_equal(a.environmental_profile.temperature, b.environmental_profile.temperature)
    assert (a.estimated_depth == b.estimated_depth) or (np.isnan(a.estimated_depth) and np.isnan(b.estimated_depth))
    assert a.solution_status == b.solution_status and a.n_crossings == b.n_crossings
    rec = b.to_record()
    assert rec["bathymetry_class"] == "ocean" and rec["bottom_depth_m"] == 35.0
    assert rec["n_levels_below_local_bottom"] == 2  # 50 m and 75 m are usable but below the seabed
    assert a.to_record()["bathymetry_class"] == "not_assessed"


def test_estimated_depth_and_solutions_below_the_seabed_are_reported_not_removed():
    cat = fc.load_equation_catalog()
    # a deep observation so that the solution lies below a 35 m seabed
    r = fc.estimate_calcification_depth(src(z=etopo_dataset(_shallow_point)), 0.3, -0.8, -2.0,
                                        "Malevich2019_G_ruber", catalog=cat)
    rec = r.to_record()
    if np.isfinite(r.estimated_depth):
        assert rec["acd_below_local_bottom"] is bool(r.estimated_depth > 35.0)
    assert rec["n_solutions_below_local_bottom"] == sum(1 for z in r.crossings if z > 35.0)


# --- ETOPO sampler ------------------------------------------------------------------------------------------------


def test_etopo_samples_the_containing_pixel_without_interpolation():
    def fn(z, lat, lon):
        z[:] = np.add.outer(np.arange(z.shape[0]), np.arange(z.shape[1]) / 1000.0).astype("float32") * -1.0 - 10.0
    e = EtopoBathymetry(etopo_dataset(fn))
    r = e.sample(0.0083, 0.0083)  # inside pixel (row 120, col 120) -- not on an edge
    assert r.n_samples == 1 and r.sampling == "containing_pixel" and r.edge_cell is False
    assert r.elevation_m == pytest.approx(-(120 + 0.120) - 10.0, abs=1e-3)
    assert r.classification == "ocean" and r.bottom_depth_m == pytest.approx(130.12, abs=1e-3)
    assert r.resolution_arcmin == pytest.approx(1.0)


def test_etopo_pixel_edge_uses_all_pixels_and_the_shallowest_seabed():
    def fn(z, lat, lon):
        z[119:121, 119:121] = np.array([[-100.0, -400.0], [-250.0, -900.0]], dtype="float32")
    r = EtopoBathymetry(etopo_dataset(fn)).sample(0.0, 0.0)  # corner of four pixels
    assert r.edge_cell and r.n_samples == 4 and sorted(r.sample_elevations) == [-900.0, -400.0, -250.0, -100.0]
    assert r.classification == "ocean" and r.bottom_depth_m == 100.0 and r.sampling == "tied_pixels_shallowest_seabed"


def test_etopo_distinguishes_ocean_land_and_unavailable():
    def fn(z, lat, lon):
        z[:, :120] = 25.0   # land west of 0 E
        z[:60, :] = np.nan  # no data south of -1 N
    e = EtopoBathymetry(etopo_dataset(fn))
    assert e.sample(0.5, 1.0).classification == "ocean"
    land = e.sample(0.5, -1.0)
    assert land.classification == "land" and land.elevation_m == 25.0 and np.isnan(land.bottom_depth_m)
    na = e.sample(-1.5, 1.0)
    assert na.classification == "unavailable" and np.isnan(na.elevation_m) and np.isnan(na.bottom_depth_m)
    zero = EtopoBathymetry(etopo_dataset(lambda z, la, lo: z.fill(0.0))).sample(0.3, 0.3)
    assert zero.classification == "land"  # z == 0 is not ocean


def test_etopo_mixed_edge_uses_the_ocean_pixels_only():
    def fn(z, lat, lon):
        z[119:121, 119:121] = np.array([[40.0, -80.0], [-60.0, 10.0]], dtype="float32")
    r = EtopoBathymetry(etopo_dataset(fn)).sample(0.0, 0.0)
    assert r.classification == "ocean" and r.bottom_depth_m == 60.0 and r.n_samples == 4


def test_land_point_gives_no_admissibility_but_ranks_by_usable_levels():
    p = src(z=etopo_dataset(lambda z, la, lo: z.fill(15.0))).profile(0.25, 0.3)
    assert p.bathymetry.classification == "land"
    assert p.n_levels_admissible is None and p.n_levels_below_local_bottom is None
    assert p.temperature_source.tie_resolution in ("most_usable_levels", "deterministic_tiebreak")
    assert any("land" in m for m in p.diagnostics)


def test_ice_caution_is_a_flag_at_polar_latitudes_only():
    polar = etopo_dataset(lat0=68.0, lon0=0.0)
    mid = etopo_dataset()
    assert EtopoBathymetry(polar).sample(70.0, 2.0).ice_caution is True
    assert EtopoBathymetry(mid).sample(0.3, 0.3).ice_caution is False


def test_etopo_missing_file_is_an_explicit_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="ETOPO"):
        EtopoBathymetry(tmp_path / "absent.nc")
    with pytest.raises(FileNotFoundError, match="ETOPO"):
        NativeGridSource(giss_dataset(), temperature_dataset(), bathymetry=tmp_path / "absent.nc")


def test_etopo_block_cache_returns_identical_values():
    ds = etopo_dataset(lambda z, la, lo: z.__setitem__((slice(None), slice(None)), np.random.default_rng(0).normal(-500, 100, z.shape).astype("float32")))
    small = EtopoBathymetry(ds, max_cached_blocks=1)
    big = EtopoBathymetry(ds, max_cached_blocks=8)
    for la, lo in [(0.3, 0.3), (-1.7, 1.2), (0.3, 0.3), (1.9, -1.9)]:
        assert small.sample(la, lo) == big.sample(la, lo)
