"""Unit, integration, and legacy-regression tests for `foramcalcipy.data`.

Synthetic-dataset tests exercise the nearest-valid-cell search, distance
calculation, and profile extraction without touching the real runtime
dataset. Integration/regression tests near the bottom of this file use the
real runtime dataset and the frozen legacy oracle in
`tests/legacy_oracle/`; they are skipped automatically if either is not
available in this checkout.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import foramcalcipy
from foramcalcipy.data import default_runtime_dataset_path

REPO_ROOT = Path(__file__).resolve().parents[1]
ORACLE_DIR = REPO_ROOT / "tests" / "legacy_oracle"
CASES_INDEX = ORACLE_DIR / "representative_cases_index.csv"
REAL_DATASET_PATH = default_runtime_dataset_path()


# ---------------------------------------------------------------------------
# Synthetic dataset fixture
# ---------------------------------------------------------------------------
#
# A tiny 3-depth, 3x3 lat/lon grid with two valid ocean cells (at least one
# finite d18o_VPDB value across depth) and the rest masked out (all-NaN),
# mirroring how the real runtime dataset marks land/no-data cells.
#
#   lon:        -1.0        0.0        1.0
#   lat  1.0:  invalid    invalid    valid (far, non-coastal)
#   lat  0.0:  invalid    valid (near, coastal)   invalid
#   lat -1.0:  invalid    invalid    invalid
#
# Valid cell A: lat=0.0, lon=0.0 -- coastal (depth_min > -100).
# Valid cell B: lat=1.0, lon=1.0 -- non-coastal, and has one NaN temperature
# level despite a fully finite d18o_VPDB profile (independent NaN patterns
# per variable, as in the real dataset).


def _make_synthetic_dataset() -> xr.Dataset:
    depth = np.array([0, 10, 20], dtype="int32")
    lat = np.array([-1.0, 0.0, 1.0], dtype="float32")
    lon = np.array([-1.0, 0.0, 1.0], dtype="float32")
    shape = (len(depth), len(lat), len(lon))

    d18o = np.full(shape, np.nan, dtype="float32")
    t_an = np.full(shape, np.nan, dtype="float32")
    t_sdo = np.full(shape, np.nan, dtype="float32")

    # Cell A: lat index 1 (0.0), lon index 1 (0.0) -- fully valid, coastal.
    d18o[:, 1, 1] = [0.10, 0.20, 0.30]
    t_an[:, 1, 1] = [25.0, 20.0, 15.0]
    t_sdo[:, 1, 1] = [1.0, 1.1, 1.2]

    # Cell B: lat index 2 (1.0), lon index 2 (1.0) -- valid d18o_VPDB, but one
    # missing temperature level; non-coastal.
    d18o[:, 2, 2] = [0.50, 0.60, 0.70]
    t_an[:, 2, 2] = [26.0, np.nan, 16.0]
    t_sdo[:, 2, 2] = [1.3, 1.4, 1.5]

    depth_min = np.full((len(lat), len(lon)), np.nan)
    depth_max = np.full((len(lat), len(lon)), np.nan)
    depth_min[1, 1] = -50.0  # > -100 -> coastal
    depth_max[1, 1] = -3000.0
    depth_min[2, 2] = -3000.0  # <= -100 -> not coastal
    depth_max[2, 2] = -5000.0

    return xr.Dataset(
        {
            "d18o_VPDB": (("depth", "lat", "lon"), d18o),
            "t_an": (("depth", "lat", "lon"), t_an),
            "t_sdo": (("depth", "lat", "lon"), t_sdo),
            "depth_min": (("lat", "lon"), depth_min),
            "depth_max": (("lat", "lon"), depth_max),
        },
        coords={"depth": depth, "lat": lat, "lon": lon},
    )


@pytest.fixture()
def synthetic_dataset() -> xr.Dataset:
    return _make_synthetic_dataset()


# ---------------------------------------------------------------------------
# load_runtime_dataset
# ---------------------------------------------------------------------------


def test_load_runtime_dataset_missing_file_raises(tmp_path):
    missing = tmp_path / "does_not_exist.nc"
    with pytest.raises(FileNotFoundError):
        foramcalcipy.load_runtime_dataset(missing)


def test_load_runtime_dataset_default_path_is_cwd_independent(monkeypatch, tmp_path):
    """The default path must be resolved from this module's own file
    location, not the current working directory. Running from an unrelated directory must not change
    which file is found."""
    if not REAL_DATASET_PATH.exists():
        pytest.skip("Real runtime dataset not available in this checkout.")
    monkeypatch.chdir(tmp_path)
    dataset = foramcalcipy.load_runtime_dataset()
    assert "d18o_VPDB" in dataset.data_vars
    dataset.close()


def test_load_runtime_dataset_missing_required_variable_raises(tmp_path, synthetic_dataset):
    incomplete = synthetic_dataset.drop_vars("d18o_VPDB")
    path = tmp_path / "incomplete.nc"
    incomplete.to_netcdf(path)
    with pytest.raises(foramcalcipy.RuntimeDatasetError, match="d18o_VPDB"):
        foramcalcipy.load_runtime_dataset(path)


def test_load_runtime_dataset_missing_dimension_raises(tmp_path):
    ds = xr.Dataset(
        {"d18o_VPDB": (("lat", "lon"), np.zeros((2, 2))), "t_an": (("lat", "lon"), np.zeros((2, 2)))},
        coords={"lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    path = tmp_path / "no_depth.nc"
    ds.to_netcdf(path)
    with pytest.raises(foramcalcipy.RuntimeDatasetError, match="depth"):
        foramcalcipy.load_runtime_dataset(path)


def test_load_runtime_dataset_accepts_dataset_missing_optional_variables(tmp_path, synthetic_dataset):
    """t_sdo/depth_min/depth_max are optional; a dataset without them must
    still load."""
    minimal = synthetic_dataset.drop_vars(["t_sdo", "depth_min", "depth_max"])
    path = tmp_path / "minimal.nc"
    minimal.to_netcdf(path)
    dataset = foramcalcipy.load_runtime_dataset(path)
    assert "t_sdo" not in dataset.data_vars
    dataset.close()


# ---------------------------------------------------------------------------
# get_environmental_profile: coordinate validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("latitude", [-90.0, 0.0, 90.0])
def test_get_environmental_profile_valid_latitude_boundaries_accepted(synthetic_dataset, latitude):
    profile = foramcalcipy.get_environmental_profile(synthetic_dataset, latitude, 0.0)
    assert profile.requested_latitude == latitude


@pytest.mark.parametrize("latitude", [-90.001, 90.001, 200.0])
def test_get_environmental_profile_invalid_latitude_raises(synthetic_dataset, latitude):
    with pytest.raises(foramcalcipy.CoordinateError):
        foramcalcipy.get_environmental_profile(synthetic_dataset, latitude, 0.0)


@pytest.mark.parametrize("longitude", [-180.0, 0.0, 180.0])
def test_get_environmental_profile_valid_longitude_boundaries_accepted(synthetic_dataset, longitude):
    profile = foramcalcipy.get_environmental_profile(synthetic_dataset, 0.0, longitude)
    assert profile.requested_longitude == longitude


@pytest.mark.parametrize("longitude", [270.0, 359.0, -181.0])
def test_get_environmental_profile_invalid_longitude_raises(synthetic_dataset, longitude):
    """A 0-360-convention longitude (e.g. 270 instead of -90) must be
    rejected explicitly, not silently converted."""
    with pytest.raises(foramcalcipy.CoordinateError, match="0-360"):
        foramcalcipy.get_environmental_profile(synthetic_dataset, 0.0, longitude)


# ---------------------------------------------------------------------------
# get_environmental_profile: nearest-valid-cell search and distance
# ---------------------------------------------------------------------------


def test_get_environmental_profile_exact_valid_point_zero_distance(synthetic_dataset):
    profile = foramcalcipy.get_environmental_profile(synthetic_dataset, 0.0, 0.0)
    assert profile.used_latitude == pytest.approx(0.0)
    assert profile.used_longitude == pytest.approx(0.0)
    assert profile.distance_nm == pytest.approx(0.0, abs=1e-9)


def test_get_environmental_profile_falls_back_to_nearest_valid_neighbor(synthetic_dataset):
    """Requesting an invalid (masked) grid point must fall back to the
    nearest cell that has at least one finite d18o_VPDB value, not the
    geometrically nearest grid point regardless of validity."""
    # (-1.0, -1.0) is itself invalid (all-NaN); the nearest *valid* cell is
    # (0.0, 0.0), not any closer invalid point.
    profile = foramcalcipy.get_environmental_profile(synthetic_dataset, -1.0, -1.0)
    assert profile.used_latitude == pytest.approx(0.0)
    assert profile.used_longitude == pytest.approx(0.0)
    assert profile.distance_nm > 0.0


def test_get_environmental_profile_returns_requested_and_used_coordinates_distinctly(synthetic_dataset):
    profile = foramcalcipy.get_environmental_profile(synthetic_dataset, 0.3, 0.3)
    assert profile.requested_latitude == pytest.approx(0.3)
    assert profile.requested_longitude == pytest.approx(0.3)
    assert profile.used_latitude == pytest.approx(0.0)
    assert profile.used_longitude == pytest.approx(0.0)


def test_get_environmental_profile_distance_matches_legacy_formula(synthetic_dataset):
    """Reproduces legacy `estimate_distance_nm` independently of the
    library's own implementation, to confirm the exact formula (60 nm per
    degree, longitude weighted by cos of mean latitude) is preserved."""
    lat, lon = 0.3, 0.3
    profile = foramcalcipy.get_environmental_profile(synthetic_dataset, lat, lon)
    used_lat, used_lon = profile.used_latitude, profile.used_longitude

    delta_lat = used_lat - lat
    delta_lon = (used_lon - lon) * np.cos(np.radians((lat + used_lat) / 2.0))
    expected = 60.0 * np.sqrt(delta_lat**2 + delta_lon**2)

    assert profile.distance_nm == pytest.approx(expected)


def test_get_environmental_profile_no_valid_cells_raises():
    depth = np.array([0, 10], dtype="int32")
    lat = np.array([0.0, 1.0], dtype="float32")
    lon = np.array([0.0, 1.0], dtype="float32")
    all_nan = np.full((2, 2, 2), np.nan, dtype="float32")
    ds = xr.Dataset(
        {
            "d18o_VPDB": (("depth", "lat", "lon"), all_nan),
            "t_an": (("depth", "lat", "lon"), all_nan),
        },
        coords={"depth": depth, "lat": lat, "lon": lon},
    )
    with pytest.raises(foramcalcipy.RuntimeDatasetError):
        foramcalcipy.get_environmental_profile(ds, 0.0, 0.0)


# ---------------------------------------------------------------------------
# get_environmental_profile: profile content
# ---------------------------------------------------------------------------


def test_get_environmental_profile_contains_expected_fields(synthetic_dataset):
    profile = foramcalcipy.get_environmental_profile(synthetic_dataset, 0.0, 0.0)
    np.testing.assert_allclose(profile.depth, [0.0, 10.0, 20.0])
    np.testing.assert_allclose(profile.temperature, [25.0, 20.0, 15.0])
    np.testing.assert_allclose(profile.d18o_w, [0.10, 0.20, 0.30])
    np.testing.assert_allclose(profile.temperature_std, [1.0, 1.1, 1.2])
    assert profile.depth_min == pytest.approx(-50.0)
    assert profile.depth_max == pytest.approx(-3000.0)


def test_get_environmental_profile_coastal_diagnostic_present(synthetic_dataset):
    profile = foramcalcipy.get_environmental_profile(synthetic_dataset, 0.0, 0.0)
    assert profile.is_coastal is True
    assert any("Near coast" in message for message in profile.diagnostics)


def test_get_environmental_profile_non_coastal_no_coastal_diagnostic(synthetic_dataset):
    profile = foramcalcipy.get_environmental_profile(synthetic_dataset, 1.0, 1.0)
    assert profile.is_coastal is False
    assert not any("Near coast" in message for message in profile.diagnostics)


def test_get_environmental_profile_reports_nan_in_temperature_profile(synthetic_dataset):
    """Cell B has one missing t_an level despite a fully finite d18o_VPDB
    profile; the gap must be reported, not filled."""
    profile = foramcalcipy.get_environmental_profile(synthetic_dataset, 1.0, 1.0)
    assert np.isnan(profile.temperature[1])
    assert not np.any(np.isnan(profile.d18o_w))
    assert any("temperature" in message and "missing" in message for message in profile.diagnostics)


def test_get_environmental_profile_optional_fields_absent_are_none(synthetic_dataset):
    minimal = synthetic_dataset.drop_vars(["t_sdo", "depth_min", "depth_max"])
    profile = foramcalcipy.get_environmental_profile(minimal, 0.0, 0.0)
    assert profile.temperature_std is None
    assert profile.depth_min is None
    assert profile.depth_max is None
    assert profile.is_coastal is False


# ---------------------------------------------------------------------------
# Integration: real runtime dataset
# ---------------------------------------------------------------------------

pytestmark_real_dataset = pytest.mark.skipif(
    not REAL_DATASET_PATH.exists(),
    reason="Real runtime dataset not available in this checkout.",
)


@pytestmark_real_dataset
def test_get_environmental_profile_real_dataset_required_variables_present():
    dataset = foramcalcipy.load_runtime_dataset()
    profile = foramcalcipy.get_environmental_profile(dataset, -23.0, -42.0)
    assert profile.depth.size > 0
    assert profile.temperature.shape == profile.depth.shape
    assert profile.d18o_w.shape == profile.depth.shape
    dataset.close()


@pytestmark_real_dataset
def test_get_environmental_profile_real_dataset_longitude_convention():
    """The real runtime dataset's own longitude grid is confirmed to run
    -179.5..179.5; a request just inside -180..180 must
    succeed without any implicit conversion."""
    dataset = foramcalcipy.load_runtime_dataset()
    lon_min = float(dataset["lon"].min())
    lon_max = float(dataset["lon"].max())
    assert lon_min > -180.0 and lon_max < 180.0
    profile = foramcalcipy.get_environmental_profile(dataset, 0.0, 179.9)
    assert -180.0 <= profile.used_longitude <= 180.0
    dataset.close()


# ---------------------------------------------------------------------------
# Regression against the frozen legacy oracle
# ---------------------------------------------------------------------------

pytestmark_oracle = pytest.mark.skipif(
    not (REAL_DATASET_PATH.exists() and CASES_INDEX.exists()),
    reason="Real runtime dataset or legacy oracle not available in this checkout.",
)


def _oracle_cases() -> pd.DataFrame:
    return pd.read_csv(CASES_INDEX)


@pytestmark_oracle
@pytest.mark.parametrize("case_id", ["case_00", "case_01", "case_02", "case_08", "case_10", "case_16"])
def test_get_environmental_profile_matches_legacy_oracle_selected_cell(case_id):
    """For all 6 representative legacy_oracle cases, the used lat/lon and
    distance reproduced here match the legacy notebook's own frozen values
    exactly (verified: this repository's runtime dataset happens to agree
    with the legacy dataset for these cells; see the final report for this
    migration step -- this is not assumed in general, only checked here)."""
    cases = _oracle_cases()
    row = cases.loc[cases["case_id"] == case_id].iloc[0]

    dataset = foramcalcipy.load_runtime_dataset()
    profile = foramcalcipy.get_environmental_profile(
        dataset, float(row["requested_lat"]), float(row["requested_lon"])
    )
    dataset.close()

    assert profile.used_latitude == pytest.approx(float(row["used_lat"]))
    assert profile.used_longitude == pytest.approx(float(row["used_lon"]))
    assert profile.distance_nm == pytest.approx(float(row["distance_nm"]))


@pytestmark_oracle
@pytest.mark.parametrize("case_id", ["case_00", "case_01", "case_02", "case_08", "case_10", "case_16"])
def test_get_environmental_profile_matches_legacy_oracle_profile_values(case_id):
    """For all 6 representative cases, the extracted depth/t_an/t_sdo/
    d18o_VPDB profiles match the frozen legacy oracle profile CSVs, NaN
    positions included."""
    cases = _oracle_cases()
    row = cases.loc[cases["case_id"] == case_id].iloc[0]
    oracle_profile = pd.read_csv(ORACLE_DIR / "profiles" / f"{case_id}_profile.csv")

    dataset = foramcalcipy.load_runtime_dataset()
    profile = foramcalcipy.get_environmental_profile(
        dataset, float(row["requested_lat"]), float(row["requested_lon"])
    )
    dataset.close()

    np.testing.assert_allclose(profile.depth, oracle_profile["depth"].values, equal_nan=True)
    np.testing.assert_allclose(
        profile.temperature, oracle_profile["t_an"].values, equal_nan=True, atol=1e-4
    )
    np.testing.assert_allclose(
        profile.temperature_std, oracle_profile["t_sdo"].values, equal_nan=True, atol=1e-4
    )
    np.testing.assert_allclose(profile.d18o_w, oracle_profile["d18o_VPDB"].values, equal_nan=True, atol=1e-4)
