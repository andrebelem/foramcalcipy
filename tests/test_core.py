"""Unit and legacy-regression tests for `foramcalcipy.core`.

Synthetic-dataset tests exercise the pipeline (environmental profile ->
predicted profile -> depth inversion -> diagnostics) without touching the
real runtime dataset or catalog. The regression tests at the bottom compare
the full pipeline against the frozen legacy oracle in
`tests/legacy_oracle/`, for the two equations whose current catalog
coefficients are identical to their legacy counterparts (see
`tests/test_equations.py`): `KimONeil1997_Inorganic` (legacy oracle
`case_02`) and `Mulitza2003_G_ruber_w` (legacy oracle `case_10`).
`Shackleton1974_Uvigerina` (oracle `case_00`, `case_01`, `case_08`,
`case_16`) is NOT used here: its current catalog coefficients diverge from
the legacy `Shackleton1974` record (linear `b=-4.00` vs. legacy quadratic
`b=-4.38, c=0.10`), so end-to-end depth equivalence cannot be claimed. This also means neither of the
legacy oracle's two extrapolation-rejected (`NaN`) rows (`GeoB1116-1`,
`Shackleton1974`) is directly reproducible against the current catalog;
the extrapolation-rejection mechanism itself is covered instead by a
synthetic case below.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import foramcalcipy
from foramcalcipy.data import default_runtime_dataset_path
from foramcalcipy.equations import EquationRecord

REPO_ROOT = Path(__file__).resolve().parents[1]
ORACLE_DIR = REPO_ROOT / "tests" / "legacy_oracle"
CASES_INDEX = ORACLE_DIR / "representative_cases_index.csv"
REAL_DATASET_PATH = default_runtime_dataset_path()


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------
#
#   lon:        -1.0        0.0        1.0
#   lat  1.0:  invalid    invalid    valid B (non-coastal, 1 NaN temp level)
#   lat  0.0:  invalid    valid A    invalid
#            (coastal, fully finite)
#   lat -1.0:  valid C    invalid    invalid
#          (only 1 finite depth level -- insufficient data)


def _make_synthetic_dataset() -> xr.Dataset:
    depth = np.array([0, 10, 20], dtype="int32")
    lat = np.array([-1.0, 0.0, 1.0], dtype="float32")
    lon = np.array([-1.0, 0.0, 1.0], dtype="float32")
    shape = (len(depth), len(lat), len(lon))

    d18o = np.full(shape, np.nan, dtype="float64")
    t_an = np.full(shape, np.nan, dtype="float64")

    # Cell A: lat=0.0, lon=0.0 -- fully valid, coastal.
    d18o[:, 1, 1] = [0.10, 0.20, 0.30]
    t_an[:, 1, 1] = [25.0, 20.0, 15.0]

    # Cell B: lat=1.0, lon=1.0 -- valid d18o_VPDB, one missing temperature
    # level; non-coastal.
    d18o[:, 2, 2] = [0.50, 0.60, 0.70]
    t_an[:, 2, 2] = [26.0, np.nan, 16.0]

    # Cell C: lat=-1.0, lon=-1.0 -- only one finite depth level in either
    # variable (index 2) -- fewer than 2 valid points for interpolation.
    d18o[2, 0, 0] = 0.90
    t_an[2, 0, 0] = 15.0

    depth_min = np.full((len(lat), len(lon)), np.nan)
    depth_max = np.full((len(lat), len(lon)), np.nan)
    depth_min[1, 1] = -50.0  # > -100 -> coastal
    depth_max[1, 1] = -3000.0
    depth_min[2, 2] = -3000.0  # <= -100 -> not coastal
    depth_max[2, 2] = -5000.0
    depth_min[0, 0] = -3000.0
    depth_max[0, 0] = -5000.0

    return xr.Dataset(
        {
            "d18o_VPDB": (("depth", "lat", "lon"), d18o),
            "t_an": (("depth", "lat", "lon"), t_an),
            "depth_min": (("lat", "lon"), depth_min),
            "depth_max": (("lat", "lon"), depth_max),
        },
        coords={"depth": depth, "lat": lat, "lon": lon},
    )


@pytest.fixture()
def synthetic_dataset() -> xr.Dataset:
    return _make_synthetic_dataset()


@pytest.fixture()
def linear_equation() -> EquationRecord:
    """d18o_c = d18o_w + (T - 10) / -5, no validity range, no warning."""
    return EquationRecord(
        eq_id=9001,
        eq_name="synthetic_linear",
        reference="test",
        source="test",
        a=10.0,
        b=-5.0,
        c=None,
        vpdb_corr=0.0,
        t_min=None,
        t_max=None,
        obs="",
    )


# ---------------------------------------------------------------------------
# Simple valid case
# ---------------------------------------------------------------------------


def test_estimate_calcification_depth_simple_valid_case(synthetic_dataset, linear_equation):
    """Cell A predicted profile is [-2.9, -1.8, -0.7] at depths [0, 10, 20];
    an observation of exactly -1.8 must resolve to depth 10.0 (an exact
    profile point, not just "within range")."""
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=0.0, longitude=0.0, d18o_c=-1.8, equation=linear_equation, environment="hybrid_v0.2.1"
    )

    assert result.used_latitude == pytest.approx(0.0)
    assert result.used_longitude == pytest.approx(0.0)
    assert result.estimated_depth == pytest.approx(10.0)
    assert result.was_extrapolated is False
    assert result.insufficient_data is False
    assert result.interpolation_error is False


def test_estimate_calcification_depth_predicted_profile_values(synthetic_dataset, linear_equation):
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=0.0, longitude=0.0, d18o_c=-1.8, equation=linear_equation, environment="hybrid_v0.2.1"
    )
    np.testing.assert_allclose(
        result.predicted_profile.d18o_c_predicted, [-2.9, -1.8, -0.7]
    )


def test_estimate_calcification_depth_mismatch_profile(synthetic_dataset, linear_equation):
    """mismatch = predicted - observed, elementwise, per mil."""
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=0.0, longitude=0.0, d18o_c=-1.8, equation=linear_equation, environment="hybrid_v0.2.1"
    )
    np.testing.assert_allclose(result.predicted_profile.mismatch, [-1.1, 0.0, 1.1])


def test_estimate_calcification_depth_interpolated_between_grid_points(
    synthetic_dataset, linear_equation
):
    """An observed value between two profile points must interpolate
    linearly, not snap to the nearest grid depth."""
    # predicted profile: depth 0 -> -2.9, depth 10 -> -1.8; observed halfway
    # between them (-2.35) must land halfway in depth (5.0).
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=0.0, longitude=0.0, d18o_c=-2.35, equation=linear_equation, environment="hybrid_v0.2.1"
    )
    assert result.estimated_depth == pytest.approx(5.0)


def test_estimate_calcification_depth_temperature_is_none(synthetic_dataset, linear_equation):
    """No legacy behavior associates a temperature with the estimated
    depth (see core.py module docstring); this must not be invented."""
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=0.0, longitude=0.0, d18o_c=-1.8, equation=linear_equation, environment="hybrid_v0.2.1"
    )
    assert result.estimated_temperature is None


# ---------------------------------------------------------------------------
# NaNs preserved, not filled
# ---------------------------------------------------------------------------


def test_estimate_calcification_depth_nan_preserved_in_predicted_profile(
    synthetic_dataset, linear_equation
):
    """Cell B has one missing temperature level; the predicted profile must
    carry a NaN at that depth, not a filled value."""
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=1.0, longitude=1.0, d18o_c=-2.0, equation=linear_equation, environment="hybrid_v0.2.1"
    )
    assert np.isnan(result.predicted_profile.d18o_c_predicted[1])
    assert np.isfinite(result.predicted_profile.d18o_c_predicted[0])
    assert np.isfinite(result.predicted_profile.d18o_c_predicted[2])


def test_estimate_calcification_depth_still_resolves_with_two_finite_points(
    synthetic_dataset, linear_equation
):
    """Cell B has exactly 2 finite (predicted, depth) pairs after dropping
    the NaN level -- interpolation must still succeed (the >= 2 boundary is
    inclusive, matching legacy `np.count_nonzero(valid_mask) >= 2`).

    This is the v0.2.1 behaviour, which interpolates across the missing level
    (depths 0 and 20 m); it is kept as ``inversion_method="legacy"``."""
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=1.0, longitude=1.0, d18o_c=-2.0, equation=linear_equation,
        inversion_method="legacy", environment="hybrid_v0.2.1"
    )
    assert result.insufficient_data is False
    assert np.isfinite(result.estimated_depth)


def test_depth_ordered_inversion_does_not_bridge_a_missing_level(
    synthetic_dataset, linear_equation
):
    """Phase B decision: only adjacent valid depth levels are joined. Cell B has
    valid levels at 0 and 20 m with a missing level at 10 m, so no segment
    exists and no depth is reported (status "none"), unlike legacy."""
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=1.0, longitude=1.0, d18o_c=-2.0, equation=linear_equation, environment="hybrid_v0.2.1"
    )
    assert result.insufficient_data is False
    assert np.isnan(result.estimated_depth)
    assert result.solution_status == "none"
    assert result.crossings == ()


# ---------------------------------------------------------------------------
# Insufficient data
# ---------------------------------------------------------------------------


def test_estimate_calcification_depth_insufficient_data(synthetic_dataset, linear_equation):
    """Cell C has only one finite depth level; fewer than 2 points must
    resolve to NaN with insufficient_data=True, not raise."""
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=-1.0, longitude=-1.0, d18o_c=0.0, equation=linear_equation, environment="hybrid_v0.2.1"
    )
    assert result.insufficient_data is True
    assert np.isnan(result.estimated_depth)
    assert any("Insufficient" in message for message in result.diagnostics)


# ---------------------------------------------------------------------------
# Extrapolation rejected
# ---------------------------------------------------------------------------


def test_estimate_calcification_depth_extrapolation_rejected(synthetic_dataset, linear_equation):
    """Cell A's predicted range is [-2.9, -0.7]; an observation far outside
    it must resolve to NaN, with was_extrapolated=True and a diagnostic,
    even though interp1d itself (fill_value='extrapolate') would happily
    return a numeric value."""
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=0.0, longitude=0.0, d18o_c=50.0, equation=linear_equation, environment="hybrid_v0.2.1"
    )
    assert result.was_extrapolated is True
    assert np.isnan(result.estimated_depth)
    assert any("Extrapolation rejected" in message for message in result.diagnostics)


# ---------------------------------------------------------------------------
# Diagnostics propagated from data.py
# ---------------------------------------------------------------------------


def test_estimate_calcification_depth_propagates_coastal_diagnostic(
    synthetic_dataset, linear_equation
):
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=0.0, longitude=0.0, d18o_c=-1.8, equation=linear_equation, environment="hybrid_v0.2.1"
    )
    assert result.is_coastal is True
    assert any("Near coast" in message for message in result.diagnostics)


def test_estimate_calcification_depth_propagates_missing_temperature_diagnostic(
    synthetic_dataset, linear_equation
):
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=1.0, longitude=1.0, d18o_c=-2.0, equation=linear_equation, environment="hybrid_v0.2.1"
    )
    assert any(
        "temperature" in message and "missing" in message for message in result.diagnostics
    )


def test_estimate_calcification_depth_propagates_nearest_neighbor_distance(
    synthetic_dataset, linear_equation
):
    """Requesting an off-grid point must fall back to the nearest valid
    cell and report a nonzero distance, exactly as `get_environmental_
    profile` does on its own (see test_data.py)."""
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=0.3, longitude=0.3, d18o_c=-1.8, equation=linear_equation, environment="hybrid_v0.2.1"
    )
    assert result.used_latitude == pytest.approx(0.0)
    assert result.used_longitude == pytest.approx(0.0)
    assert result.distance_nm > 0.0
    assert any("nm away" in message for message in result.diagnostics)


# ---------------------------------------------------------------------------
# Input validation and error propagation
# ---------------------------------------------------------------------------


def test_estimate_calcification_depth_nonfinite_observation_raises(
    synthetic_dataset, linear_equation
):
    with pytest.raises(ValueError, match="finite"):
        foramcalcipy.estimate_calcification_depth(
            synthetic_dataset, latitude=0.0, longitude=0.0, d18o_c=float("nan"), equation=linear_equation, environment="hybrid_v0.2.1"
        )


def test_estimate_calcification_depth_unknown_equation_name_raises(synthetic_dataset):
    with pytest.raises(foramcalcipy.EquationNotFoundError):
        foramcalcipy.estimate_calcification_depth(
            synthetic_dataset, latitude=0.0, longitude=0.0, d18o_c=-1.8, equation="Unobtainium9999", environment="hybrid_v0.2.1"
        )


def test_estimate_calcification_depth_invalid_coordinates_raises(synthetic_dataset, linear_equation):
    with pytest.raises(foramcalcipy.CoordinateError):
        foramcalcipy.estimate_calcification_depth(
            synthetic_dataset, latitude=200.0, longitude=0.0, d18o_c=-1.8, equation=linear_equation, environment="hybrid_v0.2.1"
        )


def test_estimate_calcification_depth_equation_by_name_matches_equation_by_record(
    synthetic_dataset, linear_equation
):
    by_name = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset,
        latitude=0.0,
        longitude=0.0,
        d18o_c=-1.8,
        equation="KimONeil1997_Inorganic", environment="hybrid_v0.2.1"
    )
    record = foramcalcipy.get_equation("KimONeil1997_Inorganic")
    by_record = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=0.0, longitude=0.0, d18o_c=-1.8, equation=record, environment="hybrid_v0.2.1"
    )
    assert by_name.estimated_depth == pytest.approx(by_record.estimated_depth, nan_ok=True)
    assert by_name.equation == by_record.equation


# ---------------------------------------------------------------------------
# Result structure
# ---------------------------------------------------------------------------


def test_estimate_calcification_depth_result_field_types_and_shapes(
    synthetic_dataset, linear_equation
):
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=0.0, longitude=0.0, d18o_c=-1.8, equation=linear_equation, environment="hybrid_v0.2.1"
    )
    assert isinstance(result, foramcalcipy.CalcificationDepthResult)
    assert isinstance(result.predicted_profile, foramcalcipy.PredictedProfile)
    assert isinstance(result.environmental_profile, foramcalcipy.EnvironmentalProfile)
    assert isinstance(result.diagnostics, tuple)
    assert isinstance(result.estimated_depth, float)
    assert result.predicted_profile.d18o_c_predicted.shape == result.environmental_profile.depth.shape
    assert result.predicted_profile.mismatch.shape == result.environmental_profile.depth.shape


def test_estimate_calcification_depth_species_is_passthrough_metadata(
    synthetic_dataset, linear_equation
):
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset,
        latitude=0.0,
        longitude=0.0,
        d18o_c=-1.8,
        equation=linear_equation,
        species="G. ruber", environment="hybrid_v0.2.1"
    )
    assert result.species == "G. ruber"


def test_estimate_calcification_depth_with_create_equation_custom_equation(synthetic_dataset):
    """A record built by `create_equation` must flow through the exact same
    pipeline as a catalog/fixture `EquationRecord` -- no special branch in
    `core.py` for a non-catalog record."""
    custom = foramcalcipy.create_equation(eq_name="MyCustomEq", a=10.0, b=-5.0)
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=0.0, longitude=0.0, d18o_c=-1.8, equation=custom, environment="hybrid_v0.2.1"
    )
    assert result.equation.eq_name == "MyCustomEq"
    assert result.estimated_depth == pytest.approx(10.0)
    assert result.was_extrapolated is False


def test_estimate_calcification_depth_species_defaults_to_none(synthetic_dataset, linear_equation):
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=0.0, longitude=0.0, d18o_c=-1.8, equation=linear_equation, environment="hybrid_v0.2.1"
    )
    assert result.species is None


# ---------------------------------------------------------------------------
# to_record()
# ---------------------------------------------------------------------------


def test_to_record_returns_scalar_only_dict(synthetic_dataset, linear_equation):
    result = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset,
        latitude=0.0,
        longitude=0.0,
        d18o_c=-1.8,
        equation=linear_equation,
        species="G. ruber", environment="hybrid_v0.2.1"
    )
    record = result.to_record()

    assert record["equation"] == "synthetic_linear"
    assert record["species"] == "G. ruber"
    assert record["estimated_depth_m"] == pytest.approx(10.0)
    assert record["estimated_temperature_c"] is None
    assert record["is_coastal"] is True
    assert isinstance(record["diagnostics"], str)
    assert "Near coast" in record["diagnostics"]
    for value in record.values():
        assert not isinstance(value, (np.ndarray, tuple))


def test_to_record_is_dataframe_compatible(synthetic_dataset, linear_equation):
    """A list of to_record() dicts must build a well-formed DataFrame row
    per result, matching the future estimate_batch design."""
    results = [
        foramcalcipy.estimate_calcification_depth(
            synthetic_dataset, latitude=0.0, longitude=0.0, d18o_c=-1.8, equation=linear_equation, environment="hybrid_v0.2.1"
        ),
        foramcalcipy.estimate_calcification_depth(
            synthetic_dataset, latitude=0.0, longitude=0.0, d18o_c=50.0, equation=linear_equation, environment="hybrid_v0.2.1"
        ),
    ]
    df = pd.DataFrame([r.to_record() for r in results])
    assert len(df) == 2
    assert df.loc[0, "estimated_depth_m"] == pytest.approx(10.0)
    assert pd.isna(df.loc[1, "estimated_depth_m"])
    assert df.loc[1, "was_extrapolated"] == True  # noqa: E712


# ---------------------------------------------------------------------------
# Regression against the frozen legacy oracle
# ---------------------------------------------------------------------------

pytestmark_oracle = pytest.mark.skipif(
    not (REAL_DATASET_PATH.exists() and CASES_INDEX.exists()),
    reason="Real runtime dataset or legacy oracle not available in this checkout.",
)


def _oracle_case(case_id: str) -> pd.Series:
    cases = pd.read_csv(CASES_INDEX)
    return cases.loc[cases["case_id"] == case_id].iloc[0]


@pytestmark_oracle
def test_estimate_calcification_depth_matches_legacy_oracle_case_02_kimoneil():
    """case_02: same location as case_00, legacy eq_name 'KimONeil1997'
    (quadratic) -> current 'KimONeil1997_Inorganic', identical coefficients.
    Legacy frozen depth: 718.6 m, not extrapolated."""
    row = _oracle_case("case_02")
    dataset = foramcalcipy.load_runtime_dataset()
    result = foramcalcipy.estimate_calcification_depth(
        dataset,
        latitude=float(row["requested_lat"]),
        longitude=float(row["requested_lon"]),
        d18o_c=float(row["d18o_c_measured"]),
        equation="KimONeil1997_Inorganic", environment="hybrid_v0.2.1"
    )
    dataset.close()

    assert result.used_latitude == pytest.approx(float(row["used_lat"]))
    assert result.used_longitude == pytest.approx(float(row["used_lon"]))
    assert result.distance_nm == pytest.approx(float(row["distance_nm"]))
    assert result.estimated_depth == pytest.approx(718.6, abs=0.05)
    assert result.was_extrapolated is False
    assert result.insufficient_data is False


@pytestmark_oracle
def test_estimate_calcification_depth_matches_legacy_oracle_case_10_mulitza():
    """case_10: legacy eq_name 'Mulitza2003_G_ruber' (linear) -> current
    'Mulitza2003_G_ruber_w', identical coefficients. Legacy frozen depth:
    41.5 m, not extrapolated."""
    row = _oracle_case("case_10")
    dataset = foramcalcipy.load_runtime_dataset()
    result = foramcalcipy.estimate_calcification_depth(
        dataset,
        latitude=float(row["requested_lat"]),
        longitude=float(row["requested_lon"]),
        d18o_c=float(row["d18o_c_measured"]),
        equation="Mulitza2003_G_ruber_w", environment="hybrid_v0.2.1"
    )
    dataset.close()

    assert result.used_latitude == pytest.approx(float(row["used_lat"]))
    assert result.used_longitude == pytest.approx(float(row["used_lon"]))
    assert result.distance_nm == pytest.approx(float(row["distance_nm"]))
    assert result.estimated_depth == pytest.approx(41.5, abs=0.05)
    assert result.was_extrapolated is False
    assert result.insufficient_data is False


@pytestmark_oracle
def test_estimate_calcification_depth_predicted_profile_matches_oracle_profile_csv():
    """Full predicted-profile regression for case_10 against the frozen
    legacy_oracle/profiles/case_10_profile.csv 'd18o_c_predicted' column."""
    row = _oracle_case("case_10")
    oracle_profile = pd.read_csv(ORACLE_DIR / "profiles" / "case_10_profile.csv")

    dataset = foramcalcipy.load_runtime_dataset()
    result = foramcalcipy.estimate_calcification_depth(
        dataset,
        latitude=float(row["requested_lat"]),
        longitude=float(row["requested_lon"]),
        d18o_c=float(row["d18o_c_measured"]),
        equation="Mulitza2003_G_ruber_w", environment="hybrid_v0.2.1"
    )
    dataset.close()

    np.testing.assert_allclose(
        result.predicted_profile.d18o_c_predicted,
        oracle_profile["d18o_c_predicted"].values,
        equal_nan=True,
        atol=1e-4,
    )
