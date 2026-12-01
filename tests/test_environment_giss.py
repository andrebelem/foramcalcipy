"""Phase C -- independent GISS loading for the native-grid source.

The native source reads the ORIGINAL NASA GISS v1.1 file and keeps the seawater
d18O on the VSMOW scale (no fixed offset; each equation's own factor is added once in
the core, see test_vpdb_corr.py); the legacy hybrid NetCDF is neither opened nor consulted. The first block is hermetic
(synthetic files); the second needs the real GISS file, the prepared WOA23
product and (for the comparison with the historical values only) the hybrid
runtime dataset.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import foramcalcipy as fc
from foramcalcipy.data import RuntimeDatasetError
from foramcalcipy.environment import (
    ENV_NATIVE,
    GISS_V11_SHA256,
    NativeGridSource,
    VSMOW_TO_VPDB_OFFSET,
    default_giss_path,
    default_temperature_product_path,
    resolve_environment,
)

REPO = Path(__file__).resolve().parents[1]
LEVELS = np.array([0.0, 10.0, 20.0, 30.0])
GLAT = np.array([-0.5, 0.5])
GLON = np.array([-0.5, 0.5])


def _raw_giss(path, values=None, units="permil (VSMOW)"):
    d = np.full((4, 2, 2), 0.37, dtype="float32") if values is None else values.astype("float32")
    ds = xr.Dataset(
        {"d18o": (("depth", "lat", "lon"), d, {"units": units})},
        coords={"depth": LEVELS, "lat": GLAT.astype("float32"), "lon": GLON.astype("float32")},
    )
    ds["d18o"].encoding["missing_value"] = np.float32(-1e30)
    ds.to_netcdf(path)
    return path


def _t_dataset():
    tl = np.arange(-1 + 0.125, 1, 0.25)
    t = np.broadcast_to(15.0 - LEVELS[:, None, None] / 10.0, (4, tl.size, tl.size)).copy()
    return xr.Dataset(
        {"t_an": (("depth", "lat", "lon"), t)},
        coords={"depth": LEVELS, "lat": tl.astype("float32"), "lon": tl.astype("float32")},
    )


# --- hermetic: conversion applied explicitly, once ------------------------------------------------


def test_offset_constant_is_the_documented_value():
    assert VSMOW_TO_VPDB_OFFSET == 0.27


def test_raw_file_stays_on_vsmow_with_no_fixed_offset(tmp_path):
    """The source no longer subtracts 0.27: the equation's own factor is added in the core."""
    f = _raw_giss(tmp_path / "giss.nc")
    p = NativeGridSource(f, _t_dataset()).profile(0.1, 0.1)
    np.testing.assert_array_equal(p.d18o_w, np.full(4, float(np.float32(0.37))))
    assert p.d18o_w_scale == "VSMOW"
    assert p.d18o_source.product == "GISS d18O v1.1 (VSMOW)"


def test_in_memory_vpdb_variable_is_not_converted_again():
    ds = xr.Dataset(
        {"d18o_VPDB": (("depth", "lat", "lon"), np.full((4, 2, 2), 0.10))},
        coords={"depth": LEVELS, "lat": GLAT, "lon": GLON},
    )
    p = NativeGridSource(ds, _t_dataset()).profile(0.1, 0.1)
    np.testing.assert_allclose(p.d18o_w, 0.10, atol=1e-7)
    assert p.d18o_w_scale == "legacy_vpdb_fixed_offset"  # pre-shifted: vpdb_corr must not act on it


def test_in_memory_vsmow_variable_stays_on_vsmow():
    ds = xr.Dataset(
        {"d18o": (("depth", "lat", "lon"), np.full((4, 2, 2), 0.37, dtype="float32"), {"units": "permil (VSMOW)"})},
        coords={"depth": LEVELS, "lat": GLAT, "lon": GLON},
    )
    p = NativeGridSource(ds, _t_dataset()).profile(0.1, 0.1)
    np.testing.assert_allclose(p.d18o_w, 0.37, atol=1e-6)
    assert p.d18o_w_scale == "VSMOW"


def test_variable_that_is_not_labelled_vsmow_is_refused(tmp_path):
    f = _raw_giss(tmp_path / "giss.nc", units="permil (VPDB)")
    with pytest.raises(RuntimeDatasetError, match="VSMOW"):
        NativeGridSource(f, _t_dataset())


def test_giss_missing_value_stays_missing_and_masks_the_level(tmp_path):
    d = np.full((4, 2, 2), 0.37, dtype="float32")
    d[3, 1, 1] = -1e30  # GISS missing_value
    f = _raw_giss(tmp_path / "giss.nc", d)
    src = NativeGridSource(f, _t_dataset())
    p = src.profile(0.1, 0.1)  # GISS box (0.5, 0.5)
    assert np.isnan(p.d18o_w[3]) and np.isfinite(p.d18o_w[:3]).all()
    assert np.isfinite(p.temperature).all()
    assert p.n_levels_usable == 3 and p.d18o_missing_depths == (30.0,)
    # mask is the file's mask: the other GISS boxes are untouched
    assert np.isfinite(src.profile(-0.1, -0.1).d18o_w).all()


def test_giss_file_is_not_modified_and_handle_is_released(tmp_path):
    f = _raw_giss(tmp_path / "giss.nc")
    before = f.read_bytes()
    NativeGridSource(f, _t_dataset()).profile(0.1, 0.1)
    assert f.read_bytes() == before
    f.unlink()  # would fail on Windows if the file stayed open


def test_missing_giss_file_raises_with_instructions_and_does_not_fall_back(tmp_path, monkeypatch):
    monkeypatch.setenv("FORAMCALCIPY_GISS_D18O", str(tmp_path / "absent.nc"))
    assert default_giss_path() == tmp_path / "absent.nc"
    with pytest.raises(FileNotFoundError, match="calculated_d18O_v1_1.nc"):
        NativeGridSource(temperature=_t_dataset())
    with pytest.raises(FileNotFoundError, match="GISS"):
        resolve_environment(None, ENV_NATIVE)
    assert not fc.native_product_available()


def test_hybrid_source_still_needs_a_dataset():
    with pytest.raises(ValueError, match="runtime dataset"):
        resolve_environment(None, "hybrid_v0.2.1")


# --- real files ------------------------------------------------------------------------------------

REAL = fc.native_product_available()  # GISS file, WOA23 product and ETOPO 2022 file
needs_real = pytest.mark.skipif(not REAL, reason="original GISS file and/or prepared WOA23 product not installed")
HYBRID_PATH = fc.data.default_runtime_dataset_path()


@pytest.fixture(scope="module")
def native():
    src = NativeGridSource()
    yield src
    src.close()


@needs_real
def test_giss_file_is_the_confirmed_original(native):
    assert native.giss_path == default_giss_path()
    assert native.verify_giss_checksum()
    assert GISS_V11_SHA256 == "b368b3bc01d135b5c82a8d0be4f36f731396a56c6c04eb259f80014566aee865"


@needs_real
def test_native_d18o_equals_raw_giss_with_the_giss_mask_and_no_offset(native):
    raw_ds = xr.open_dataset(default_giss_path())
    try:
        raw = raw_ds["d18o"].transpose("depth", "lat", "lon").values  # float32, NaN where missing
        np.testing.assert_array_equal(native._depth, raw_ds["depth"].values.astype("float64"))
        np.testing.assert_array_equal(native._d_grid.lat, raw_ds["lat"].values.astype("float64"))
        np.testing.assert_array_equal(native._d_grid.lon, raw_ds["lon"].values.astype("float64"))
    finally:
        raw_ds.close()
    expected = raw.astype("float64")  # VSMOW, untouched
    np.testing.assert_array_equal(native._d18o, expected)  # NaN positions included
    assert np.array_equal(np.isfinite(native._d18o), np.isfinite(raw))


@needs_real
@pytest.mark.skipif(not HYBRID_PATH.exists(), reason="hybrid runtime dataset not installed")
def test_native_vsmow_minus_the_legacy_offset_is_bit_identical_to_the_historical_hybrid(native):
    h = xr.open_dataset(HYBRID_PATH)
    try:
        hv = h["d18o_VPDB"].transpose("depth", "lat", "lon").values.astype("float64")
    finally:
        h.close()
    shifted = (native._d18o.astype("float32") - np.float32(0.27)).astype("float64")  # the legacy build step
    np.testing.assert_array_equal(shifted, hv)
    both = np.isfinite(shifted) & np.isfinite(hv)
    assert both.sum() == np.isfinite(hv).sum() == np.isfinite(shifted).sum()
    assert float(np.max(np.abs(shifted[both] - hv[both]))) == 0.0


@needs_real
def test_native_mode_never_opens_the_hybrid_dataset(monkeypatch):
    opened = []
    real_open = xr.open_dataset

    def spy(path, *a, **k):
        opened.append(Path(str(path)).resolve())
        return real_open(path, *a, **k)

    def forbidden(*a, **k):
        raise AssertionError("native mode must not load the hybrid runtime dataset")

    monkeypatch.setattr(xr, "open_dataset", spy)
    monkeypatch.setattr(fc, "load_runtime_dataset", forbidden)
    monkeypatch.setattr(fc.data, "load_runtime_dataset", forbidden)
    from foramcalcipy import environment as envmod
    monkeypatch.setattr(envmod, "_NATIVE_CACHE", [])  # force a fresh construction

    cat = fc.load_equation_catalog()
    res = fc.estimate_calcification_depth(None, 12.09, -61.243, -2.17, "Malevich2019_G_ruber",
                                          catalog=cat, environment=ENV_NATIVE)
    assert res.environmental_profile.environment_source == ENV_NATIVE
    df = pd.DataFrame({"Latitude": [12.09], "Longitude": [-61.243], "d18o_c (VPDB)": [-2.17], "Calcipy": ["Malevich2019_G_ruber"]})
    out = fc.estimate_batch(df, None, environment=ENV_NATIVE)
    assert out["environment_source"].iloc[0] == ENV_NATIVE
    cmp_ = fc.compare_equations(None, 12.09, -61.243, -2.17, ["Malevich2019_G_ruber"], catalog=cat, environment=ENV_NATIVE)
    assert cmp_.profile.environment_source == ENV_NATIVE

    assert not any("runtime" in str(p).lower() or "hybrid" in p.name.lower() for p in opened), opened
    from foramcalcipy.environment import default_etopo_path
    assert {default_giss_path().resolve(), default_temperature_product_path().resolve(),
            default_etopo_path().resolve()} <= set(opened)


@needs_real
def test_provenance_of_the_two_variables_is_independent(native):
    p = native.profile(34.9, -75.1)  # MD99-2203 area
    d, t = p.d18o_source, p.temperature_source
    assert d.resolution_deg == 1.0 and t.resolution_deg == 0.25
    assert "GISS" in d.product and "WOA23" in t.product
    assert d.method == t.method == "containing_cell"
    assert (d.cell_latitude, d.cell_longitude) == (34.5, -75.5)
    assert abs(t.cell_latitude - 34.875) < 1e-9 and abs(t.cell_longitude + 75.125) < 1e-9
    assert (p.used_latitude, p.used_longitude) == (d.cell_latitude, d.cell_longitude)


@needs_real
def test_native_bathymetry_comes_from_etopo_not_from_the_hybrid_file(native):
    p = native.profile(12.09, -61.243)
    assert p.depth_min is None and p.depth_max is None and p.is_coastal is False
    assert p.bathymetry.classification == "ocean" and "ETOPO" in p.bathymetry.source


@needs_real
def test_streamlit_native_modes_do_not_load_the_hybrid_dataset(monkeypatch):
    from streamlit.testing.v1 import AppTest

    cat = fc.load_equation_catalog()
    direct = fc.estimate_calcification_depth(None, 12.09, -61.243, -2.17, "Farmer2007_G_ruber_p",
                                             catalog=cat, environment=ENV_NATIVE)

    def forbidden(*a, **k):
        raise AssertionError("native mode must not load the hybrid runtime dataset")

    monkeypatch.setattr(fc, "load_runtime_dataset", forbidden)
    at = AppTest.from_file(str(REPO / "app" / "foramcalcipy_app.py"), default_timeout=180)
    at.run()
    t = at.tabs[0]
    t.number_input[0].set_value(12.09)
    t.number_input[1].set_value(-61.243)
    t.number_input[2].set_value(-2.17)
    t.selectbox[0].set_value("Farmer2007_G_ruber_p")
    at.selectbox(key="interactive_environment").set_value(ENV_NATIVE)
    t.button[0].click().run()
    assert not at.exception
    shown = [m.value for m in at.tabs[0].metric if m.label == "Calcification Depth [m]"][0]
    assert shown == f"{direct.estimated_depth:.1f} m"


@needs_real
@pytest.mark.skipif(not HYBRID_PATH.exists(), reason="hybrid runtime dataset not installed")
@pytest.mark.skipif(not (REPO / "scripts" / "compare_environments_full_grid.py").exists(),
                    reason="full-grid comparison script is not part of this distribution")
@pytest.mark.skipif(os.environ.get("FORAMCALCIPY_RUN_FULL_GRID") != "1",
                    reason="~2 min: set FORAMCALCIPY_RUN_FULL_GRID=1 to run the full-grid comparison")
def test_full_grid_comparison_script_invariants(tmp_path, monkeypatch):
    """The read-only full-grid comparison reproduces the pinned v0.2.1 inventory and the key native invariants."""
    import json
    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", ["compare_environments_full_grid.py", "--out", str(tmp_path)])
    runpy.run_path(str(REPO / "scripts" / "compare_environments_full_grid.py"), run_name="__main__")
    S = json.loads((tmp_path / "summary.json").read_text("utf8"))
    assert S["grid"]["wet_columns"] == 41336
    lv = S["levels"]
    assert lv["giss_valid_pairs"] == lv["hybrid_usable_pairs"] == 1_154_166
    assert lv["hybrid_pairs_with_filled_T"] == 66_781
    assert lv["pairs_native_only"] == 0  # native never has a level the hybrid lacks
    assert lv["native_usable_pairs"] + lv["pairs_hybrid_only"] == lv["hybrid_usable_pairs"]
    assert lv["hybrid_reconstruction_from_four_boxes_max_abs_err"] < 1e-5  # hybrid == mean of four boxes
    tails = S["repeated_temperature_tails"]
    assert tails["hybrid_columns"] == 3743 and tails["hybrid_tail_levels"] == 31_926
    assert tails["hybrid_tail_levels_filled_at_build_time_(any_of_the_four_boxes_dry)"] == 28_229
    assert tails["native_columns_with_tail"] == 0
    assert S["missing_level_patterns"]["native"]["interior_gap"] == 0  # missing levels are only ever trailing
    sel = S["selection_rule_effect"]
    assert sel["n_candidates_counts"] == {"4": 41336}  # every cell centre is a four-way tie
    assert S["bathymetric_consistency"]["columns_ocean_pixels"] + S["bathymetric_consistency"]["columns_land_pixels"] == 41336
    assert (tmp_path / "cells_for_review.csv").exists() and (tmp_path / "full_grid_comparison.png").exists()
