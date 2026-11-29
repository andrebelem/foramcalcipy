"""Phase C -- native-grid environmental source: hermetic tests on small synthetic grids.

No real data file is needed here. A tiny GISS-like 1 degree grid and a 0.25 degree
temperature grid are built in memory so that every selection/mask rule of
`foramcalcipy.environment.NativeGridSource` can be checked exactly:

* the grid box CONTAINING the point (half-open boxes, higher-index box on an edge,
  edge flag), no averaging of adjacent boxes;
* no automatic substitution of a dry box (status instead), opt-in fallback only;
* a level is usable only where BOTH variables are finite; nothing is filled,
  extrapolated or interpolated across missing levels;
* provenance of each variable is independent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import foramcalcipy as fc
from _reference_inversion import identity_equation
from foramcalcipy.environment import (
    ENV_HYBRID,
    ENV_NATIVE,
    HybridRuntimeSource,
    NativeGridSource,
    resolve_environment,
    validate_environment,
)

LEVELS = np.array([0.0, 10.0, 20.0, 30.0, 50.0, 75.0])
GLAT = np.array([-1.5, -0.5, 0.5, 1.5])  # GISS 1 degree box centres: edges -2,-1,0,1,2
GLON = np.array([-1.5, -0.5, 0.5, 1.5])


def _tgrid():
    # 0.25 degree boxes covering -2..2: centres -1.875 ... 1.875
    return np.arange(-2 + 0.125, 2, 0.25)


def giss_dataset(d18o=None):
    """GISS-like runtime dataset; d18O = -0.5 everywhere unless given. Its t_an is deliberately
    absurd (999) to prove the native source never reads it."""
    shp = (len(LEVELS), len(GLAT), len(GLON))
    d = np.full(shp, -0.5) if d18o is None else d18o
    return xr.Dataset(
        {
            "d18o_VPDB": (("depth", "lat", "lon"), d),
            "t_an": (("depth", "lat", "lon"), np.full(shp, 999.0)),
            "depth_min": (("lat", "lon"), np.full((4, 4), -50.0)),
            "depth_max": (("lat", "lon"), np.full((4, 4), -6000.0)),
        },
        coords={"depth": LEVELS, "lat": GLAT.astype("float32"), "lon": GLON.astype("float32")},
    )


def temperature_dataset(fn=None, levels=LEVELS):
    """0.25 degree T on its own grid. Default: T = 20 - depth/10 + 0.01*i + 0.001*j (distinct per box)."""
    tl = _tgrid()
    ii, jj = np.meshgrid(np.arange(tl.size), np.arange(tl.size), indexing="ij")
    out = np.empty((len(levels), tl.size, tl.size))
    for k, z in enumerate(levels):
        out[k] = 20.0 - z / 10.0 + 0.01 * ii + 0.001 * jj
    if fn is not None:
        fn(out)
    return xr.Dataset(
        {"t_an": (("depth", "lat", "lon"), out)},
        coords={"depth": np.asarray(levels, dtype=float), "lat": tl.astype("float32"), "lon": tl.astype("float32")},
    )


def source(d18o=None, tfn=None, **kw):
    kw.setdefault("bathymetry", False)  # hermetic: no ETOPO file needed
    return NativeGridSource(giss_dataset(d18o), temperature_dataset(tfn), **kw)


# --- containing box, independent grids, no averaging -----------------------------------------


def test_each_variable_uses_its_own_containing_box():
    p = source().profile(0.30, -0.80)
    assert (p.d18o_source.cell_latitude, p.d18o_source.cell_longitude) == (0.5, -0.5)
    # 0.25 degree boxes: lat 0.25..0.5 -> centre 0.375 ; lon -1.0..-0.75 -> centre -0.875
    assert (p.temperature_source.cell_latitude, p.temperature_source.cell_longitude) == (0.375, -0.875)
    assert p.d18o_source.resolution_deg == 1.0 and p.temperature_source.resolution_deg == 0.25
    assert p.d18o_source.method == p.temperature_source.method == "containing_cell"


def test_temperature_is_the_box_value_not_an_average_of_neighbours():
    ds = temperature_dataset()
    p = NativeGridSource(giss_dataset(), ds, bathymetry=False).profile(0.30, -0.80)
    i = int(np.argmin(abs(ds.lat.values - 0.375)))
    j = int(np.argmin(abs(ds.lon.values - (-0.875))))
    np.testing.assert_array_equal(p.temperature, ds["t_an"].values[:, i, j])


def test_hybrid_temperature_variable_is_never_read():
    p = source().profile(0.3, 0.3)
    assert np.all(p.temperature < 100)  # the giss_dataset t_an is 999


def test_legacy_fields_describe_the_giss_box():
    p = source().profile(0.30, -0.80)
    assert (p.used_latitude, p.used_longitude) == (0.5, -0.5)
    assert p.distance_nm == pytest.approx(60.0 * np.hypot(0.2, 0.3 * np.cos(np.radians(0.4))), rel=1e-12)
    assert p.environment_source == ENV_NATIVE


# --- boundary selection ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "lat, lon, d_box, t_box, d_edge, t_edge",
    [
        (0.0, 0.3, (0.5, 0.5), (0.125, 0.375), True, True),   # on the 0 N edge of both grids -> northern box
        (0.25, 0.3, (0.5, 0.5), (0.375, 0.375), False, True), # on a 0.25 edge only (temperature)
        (0.5, 0.5, (0.5, 0.5), (0.625, 0.625), False, True),  # GISS box centre, 0.25 grid corner
        (-0.3, 0.3, (-0.5, 0.5), (-0.375, 0.375), False, False),
        (0.499999, 0.3, (0.5, 0.5), (0.375, 0.375), False, False),          # clearly inside
        (0.4999999999999, 0.3, (0.5, 0.5), (0.625, 0.375), False, True),   # float noise (<1e-9 box) snaps to the edge, flagged
    ],
)
def test_northeast_rule_edge_goes_to_higher_index_and_is_flagged(lat, lon, d_box, t_box, d_edge, t_edge):
    """The interim north-east rule (kept for sensitivity studies; the default rule is tested in test_environment_ties_bathymetry)."""
    p = source(tie_rule="northeast").profile(lat, lon)
    assert (p.d18o_source.cell_latitude, p.d18o_source.cell_longitude) == d_box
    assert (p.temperature_source.cell_latitude, p.temperature_source.cell_longitude) == t_box
    assert p.d18o_source.edge_cell is d_edge
    assert p.temperature_source.edge_cell is t_edge


def test_grid_outer_boundary_is_clipped_and_flagged():
    p = source().profile(2.0, 2.0)  # exactly the outer N/E edge of both grids
    assert (p.d18o_source.cell_latitude, p.d18o_source.cell_longitude) == (1.5, 1.5)
    assert p.d18o_source.edge_cell and p.temperature_source.edge_cell
    p = source().profile(-2.0, -2.0)
    assert (p.d18o_source.cell_latitude, p.d18o_source.cell_longitude) == (-1.5, -1.5)


def test_selection_is_deterministic_and_row_order_free():
    a = source().profile(0.0, 0.0)
    b = source().profile(0.0, 0.0)
    np.testing.assert_array_equal(a.temperature, b.temperature)
    assert a.temperature_source == b.temperature_source


def test_out_of_range_coordinates_still_rejected():
    with pytest.raises(fc.CoordinateError):
        source().profile(91.0, 0.0)
    with pytest.raises(fc.CoordinateError):
        source().profile(0.0, 270.0)


# --- availability statuses, no silent substitution -----------------------------------------------


def dry_temperature_box(out):
    # the 0.25 box containing (0.3, 0.3): lat 0.25..0.5 (index 9), lon 0.25..0.5 (index 9)
    out[:, 9, 9] = np.nan


def test_dry_temperature_box_gives_status_not_a_neighbour():
    p = source(tfn=dry_temperature_box).profile(0.3, 0.3)
    assert p.environment_status == "no_temperature"
    assert np.all(np.isnan(p.temperature))
    assert (p.temperature_source.cell_latitude, p.temperature_source.cell_longitude) == (0.375, 0.375)
    assert p.temperature_source.available is False and p.temperature_source.fallback_used is False
    assert any("no substitute box" in m for m in p.diagnostics)


def test_dry_giss_box_gives_status_not_a_neighbour():
    d = np.full((len(LEVELS), 4, 4), -0.5)
    d[:, 2, 2] = np.nan  # GISS box (0.5, 0.5)
    p = source(d18o=d).profile(0.3, 0.3)
    assert p.environment_status == "no_d18o"
    assert np.all(np.isnan(p.d18o_w))
    assert (p.d18o_source.cell_latitude, p.d18o_source.cell_longitude) == (0.5, 0.5)


def test_unavailable_environment_flows_through_the_inversion_without_error():
    res = fc.estimate_calcification_depth(
        source(tfn=dry_temperature_box), 0.3, 0.3, -1.0, identity_equation()
    )
    assert np.isnan(res.estimated_depth) and res.solution_status == "none"
    assert res.insufficient_data is True
    assert res.environmental_profile.environment_status == "no_temperature"
    rec = res.to_record()
    assert rec["environment_status"] == "no_temperature" and rec["environment_source"] == ENV_NATIVE
    assert rec["solution_status"] == "none"  # numerical status, kept separate


def test_opt_in_nearest_wet_fallback_is_recorded_and_off_by_default():
    p = source(tfn=dry_temperature_box, nearest_wet_fallback=True).profile(0.3, 0.3)
    assert p.environment_status == "ok"
    assert p.temperature_source.fallback_used is True
    assert p.temperature_source.method == "nearest_wet_cell"
    assert p.temperature_source.distance_nm > 0
    assert source(tfn=dry_temperature_box).profile(0.3, 0.3).temperature_source.fallback_used is False


def test_single_level_giss_column_is_insufficient_levels():
    d = np.full((len(LEVELS), 4, 4), np.nan)
    d[0, 2, 2] = -0.5  # surface only, as in Antarctic shelf columns
    p = source(d18o=d).profile(0.3, 0.3)
    assert p.environment_status == "insufficient_levels"
    assert p.n_levels_usable == 1 and p.d18o_source.n_valid_levels == 1
    res = fc.estimate_calcification_depth(source(d18o=d), 0.3, 0.3, -1.0, identity_equation())
    assert np.isnan(res.estimated_depth) and res.insufficient_data is True


# --- vertical rules: both masks apply, nothing filled ------------------------------------------


def test_usable_levels_are_the_intersection_of_both_masks():
    d = np.full((len(LEVELS), 4, 4), -0.5)
    d[1, 2, 2] = np.nan  # 10 m missing in d18O

    def tfn(out):
        out[4:, 9, 9] = np.nan  # 50 m and deeper missing in T for the box of (0.3,0.3)

    p = source(d18o=d, tfn=tfn).profile(0.3, 0.3)
    usable = np.isfinite(p.temperature) & np.isfinite(p.d18o_w)
    np.testing.assert_array_equal(usable, [True, False, True, True, False, False])
    assert p.n_levels_usable == 3 and p.deepest_usable_depth == 30.0
    assert p.temperature_missing_depths == (50.0, 75.0) and p.d18o_missing_depths == (10.0,)
    assert p.environment_status == "ok"


def test_temperature_is_never_extrapolated_downward():
    def tfn(out):
        out[3:, 9, 9] = np.nan

    p = source(tfn=tfn).profile(0.3, 0.3)
    assert np.all(np.isnan(p.temperature[3:]))
    assert len(np.unique(p.temperature[np.isfinite(p.temperature)])) == 3  # no repeated tail


def test_missing_level_is_not_interpolated_or_bridged():
    def tfn(out):
        out[2, 9, 9] = np.nan  # 20 m missing inside the profile

    s = source(tfn=tfn)
    p = s.profile(0.3, 0.3)
    assert np.isnan(p.temperature[2])
    # observation that the identity equation reaches only between 10 m and 30 m (across the gap)
    T = p.temperature
    obs = float(np.mean([T[1], T[3]]) - 0.5)  # predicted = T + d18O(-0.5)
    res = fc.estimate_calcification_depth(s, 0.3, 0.3, obs, identity_equation())
    assert res.solution_status == "none" and np.isnan(res.estimated_depth)


def test_reference_level_missing_from_the_temperature_product_is_nan_not_interpolated():
    levels = np.array([0.0, 10.0, 20.0, 50.0, 75.0])  # 30 m absent from the product
    p = NativeGridSource(giss_dataset(), temperature_dataset(levels=levels), bathymetry=False).profile(0.3, 0.3)
    assert np.isnan(p.temperature[3]) and np.isfinite(p.temperature[[0, 1, 2, 4, 5]]).all()


def test_native_source_does_not_use_hybrid_bathymetry_variables():
    p = source().profile(0.3, 0.3)  # giss_dataset carries depth_min/depth_max, which must be ignored
    assert p.depth_min is None and p.depth_max is None and p.is_coastal is False
    assert p.n_levels_below_box_bathymetry == 0 and p.bathymetry is None and p.n_levels_admissible is None


# --- option resolution and public integration ----------------------------------------------------


def test_environment_validation_and_resolution():
    for bad in ("native", "", "Hybrid_v0.2.1", 3):
        with pytest.raises(ValueError):
            validate_environment(bad)
    ds = giss_dataset()
    with pytest.raises(ValueError, match="hybrid_v0.2.1"):
        resolve_environment(ds, None)  # a dataset is never silently ignored
    assert isinstance(resolve_environment(ds, ENV_HYBRID), HybridRuntimeSource)
    src = source()
    assert resolve_environment(src, None) is src and resolve_environment(src, ENV_NATIVE) is src
    with pytest.raises(ValueError):
        resolve_environment(src, ENV_HYBRID)  # conflicting
    assert resolve_environment(ds, src) is src


def test_native_environment_without_product_raises_filenotfound(tmp_path, monkeypatch):
    monkeypatch.setenv("FORAMCALCIPY_WOA_TEMPERATURE", str(tmp_path / "missing.nc"))
    with pytest.raises(FileNotFoundError, match="foramcalcipy-data install"):
        resolve_environment(giss_dataset(), ENV_NATIVE)


def test_scalar_batch_compare_agree_for_native_source():
    s = source()
    eq = identity_equation()
    scalar = fc.estimate_calcification_depth(s, 0.3, -0.8, -0.3, eq, environment=None)
    df = pd.DataFrame({"ID": ["a"], "Latitude": [0.3], "Longitude": [-0.8], "Spp": ["x"],
                       "d18o_c (VPDB)": [-0.3], "Calcipy": [eq.eq_name]})
    out = fc.estimate_batch(df, s, catalog=[eq]).iloc[0]
    cmp_ = fc.compare_equations(s, 0.3, -0.8, -0.3, [eq]).outcomes[0].result
    for a, b in ((scalar.estimated_depth, out["Calcification Depth [m]"]), (scalar.estimated_depth, cmp_.estimated_depth)):
        assert (np.isnan(a) and np.isnan(b)) or a == b
    for col in ("environment_source", "environment_status", "temperature_source_latitude",
                "temperature_source_longitude", "temperature_source_distance_nm", "d18o_source_latitude",
                "d18o_source_longitude", "d18o_source_distance_nm", "n_levels_usable",
                "deepest_usable_depth_m", "temperature_edge_cell", "d18o_edge_cell"):
        assert col in out.index
    rec = scalar.to_record()
    for col in ("environment_source", "temperature_source_latitude", "d18o_source_longitude", "n_levels_usable"):
        assert out[col] == rec[col]


def test_batch_environment_is_execution_level_not_a_kwarg():
    s = source()
    eq = identity_equation()
    df = pd.DataFrame({"Latitude": [0.3], "Longitude": [0.3], "d18o_c (VPDB)": [-0.3], "Calcipy": [eq.eq_name],
                       "Calcipy_kwargs": ["{environment=hybrid_v0.2.1}"]})
    row = fc.estimate_batch(df, s, catalog=[eq]).iloc[0]
    assert row["status"] == "error" and "environment" in row["diagnostics"]
    with pytest.raises(ValueError):
        fc.estimate_batch(df.drop(columns="Calcipy_kwargs"), s, catalog=[eq], environment="bogus")
    assert fc.validate_batch_input(df).row_issues  # validator contract unchanged: unknown key flagged


def test_compare_reports_environment_unavailable_status():
    from foramcalcipy.compare import STATUS_ENVIRONMENT_UNAVAILABLE

    out = fc.compare_equations(source(tfn=dry_temperature_box), 0.3, 0.3, -1.0, [identity_equation()])
    assert out.outcomes[0].status == STATUS_ENVIRONMENT_UNAVAILABLE


def test_hybrid_source_is_bit_identical_to_the_legacy_profile_query():
    ds = giss_dataset()
    legacy = fc.get_environmental_profile(ds, 0.3, 0.3)
    via = HybridRuntimeSource(ds).profile(0.3, 0.3)
    for f in ("used_latitude", "used_longitude", "distance_nm", "depth_min", "depth_max", "is_coastal", "diagnostics"):
        assert getattr(via, f) == getattr(legacy, f)
    for f in ("depth", "temperature", "d18o_w"):
        np.testing.assert_array_equal(getattr(via, f), getattr(legacy, f))
    assert via.environment_source == ENV_HYBRID and via.temperature_source.method == "nearest_valid_cell"
    r1 = fc.estimate_calcification_depth(ds, 0.3, 0.3, 5.0, identity_equation(), environment=ENV_HYBRID,
                                         inversion_method="legacy")
    r2 = fc.estimate_calcification_depth(ds, 0.3, 0.3, 5.0, identity_equation(), environment=ENV_HYBRID,
                                         inversion_method="legacy")
    a, b = r1.to_record(), r2.to_record()
    assert a.keys() == b.keys()
    for k in a:
        assert a[k] == b[k] or (a[k] != a[k] and b[k] != b[k]), k  # NaN-aware equality
