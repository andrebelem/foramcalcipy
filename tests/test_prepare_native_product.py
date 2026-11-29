"""scripts/prepare_woa23_native.py on a tiny synthetic WOA23-like file (hermetic)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_woa23_native", REPO / "scripts" / "prepare_woa23_native.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)

WOA_DEPTH = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 50.0, 75.0])
GISS_DEPTH = np.array([0, 10, 20, 30, 50, 75], dtype="int32")


def make_inputs(tmp_path, giss_depth=GISS_DEPTH):
    rng = np.random.default_rng(3)
    lat = np.arange(-1.875, 2, 0.25).astype("float32")
    lon = np.arange(-1.875, 2, 0.25).astype("float32")
    t = rng.normal(15, 3, (1, len(WOA_DEPTH), lat.size, lon.size)).astype("float32")
    t[:, 6:, 3:6, 3:6] = np.nan  # a dry patch below 30 m
    woa = xr.Dataset({"t_an": (("time", "depth", "lat", "lon"), t, {"units": "degrees_celsius"})},
                     coords={"time": [4614.0], "depth": WOA_DEPTH.astype("float32"), "lat": lat, "lon": lon})
    woa_path = tmp_path / "woa_like.nc"
    woa.to_netcdf(woa_path, encoding={"t_an": {"_FillValue": np.float32(9.96921e36)}})
    giss = xr.Dataset({"d18o": (("depth", "lat", "lon"), np.zeros((len(giss_depth), 2, 2), "float32"))},
                      coords={"depth": giss_depth, "lat": [0.5, 1.5], "lon": [0.5, 1.5]})
    giss_path = tmp_path / "giss_like.nc"
    giss.to_netcdf(giss_path)
    return woa_path, giss_path, woa


def test_product_is_bit_identical_selected_levels_with_manifest(tmp_path):
    woa_path, giss_path, woa = make_inputs(tmp_path)
    out = tmp_path / "out"
    assert prep.main(["--woa", str(woa_path), "--giss", str(giss_path), "--out", str(out)]) == 0
    prod = xr.open_dataset(out / prep.PRODUCT_NAME)
    np.testing.assert_array_equal(prod["depth"].values, GISS_DEPTH.astype(float))
    want = woa["t_an"].isel(time=0).sel(depth=GISS_DEPTH.astype(float)).values
    np.testing.assert_array_equal(prod["t_an"].values, want)  # NaN pattern included; no fill, no change
    np.testing.assert_array_equal(prod["ocean_mask"].values.astype(bool), np.isfinite(want).any(0))
    assert prod.attrs["period"] == "annual" and "no vertical interpolation" in prod.attrs["processing"]
    m = json.loads((out / "MANIFEST.json").read_text("utf8"))["products"][prep.PRODUCT_NAME]
    assert m["values_identical_to_source"] is True and m["levels_m"] == [float(z) for z in GISS_DEPTH]
    assert m["sha256"] == prep.sha256(out / prep.PRODUCT_NAME) and m["source_sha256"] == prep.sha256(woa_path)


def test_source_files_are_not_modified(tmp_path):
    woa_path, giss_path, _ = make_inputs(tmp_path)
    before = (prep.sha256(woa_path), prep.sha256(giss_path))
    prep.main(["--woa", str(woa_path), "--giss", str(giss_path), "--out", str(tmp_path / "o")])
    assert (prep.sha256(woa_path), prep.sha256(giss_path)) == before


def test_refuses_to_interpolate_a_missing_level(tmp_path):
    woa_path, giss_path, _ = make_inputs(tmp_path, giss_depth=np.array([0, 10, 20, 35, 50], dtype="int32"))
    with pytest.raises(SystemExit, match="refusing to interpolate"):
        prep.main(["--woa", str(woa_path), "--giss", str(giss_path), "--out", str(tmp_path / "o")])


def test_prepared_product_is_readable_by_the_native_source(tmp_path):
    import foramcalcipy as fc
    from foramcalcipy.environment import NativeGridSource

    woa_path, giss_path, _ = make_inputs(tmp_path)
    out = tmp_path / "out"
    prep.main(["--woa", str(woa_path), "--giss", str(giss_path), "--out", str(out)])
    ds = xr.Dataset(
        {"d18o_VPDB": (("depth", "lat", "lon"), np.full((6, 2, 2), -0.5)),
         "depth_min": (("lat", "lon"), np.full((2, 2), -50.0)), "depth_max": (("lat", "lon"), np.full((2, 2), -90.0))},
        coords={"depth": GISS_DEPTH.astype(float), "lat": np.array([0.5, 1.5], "float32"), "lon": np.array([0.5, 1.5], "float32")})
    src = NativeGridSource(ds, out / prep.PRODUCT_NAME)
    assert src.verify_checksum()
    p = src.profile(0.6, 0.6)
    assert p.environment_status == "ok" and p.temperature_source.resolution_deg == 0.25
    src.close()
