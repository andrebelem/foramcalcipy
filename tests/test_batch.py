"""Unit, integration, and legacy-regression tests for `foramcalcipy.batch`.

Synthetic-dataset tests exercise `estimate_batch` end to end (DataFrame in,
DataFrame out) without touching the real runtime dataset or catalog, reusing
a small hand-built dataset and equation catalog analogous to `test_core.py`'s
fixtures. The legacy-example test near the bottom replays the historical
``Example_calcipy.xlsx`` batch through `estimate_batch` against the real
runtime dataset; it is skipped automatically if the adjacent legacy
``calcipy`` repository is not available in this checkout.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import foramcalcipy
from foramcalcipy.batch import (
    COLUMN_D18O_C,
    COLUMN_EQUATION,
    COLUMN_ID,
    COLUMN_KWARGS,
    COLUMN_LATITUDE,
    COLUMN_LONGITUDE,
    COLUMN_SPECIES,
    BatchValidationResult,
    KwargsParseError,
    RowIssue,
    estimate_batch,
    parse_calcipy_kwargs,
    read_input_excel,
    validate_batch_input,
    write_output_excel,
)
from foramcalcipy.data import default_runtime_dataset_path
from foramcalcipy.equations import EquationRecord

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DATASET_PATH = default_runtime_dataset_path()
LEGACY_EXAMPLE_XLSX = REPO_ROOT.parent / "calcipy" / "backend" / "assets" / "Example_calcipy.xlsx"


# ---------------------------------------------------------------------------
# Synthetic fixtures (same cell layout as tests/test_core.py)
# ---------------------------------------------------------------------------
#
#   lon:        -1.0        0.0        1.0
#   lat  1.0:  invalid    invalid    valid B (non-coastal, 1 NaN temp level)
#   lat  0.0:  invalid    valid A    invalid
#            (coastal, fully finite)
#   lat -1.0:  invalid    invalid    invalid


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


@pytest.fixture()
def quadratic_equation() -> EquationRecord:
    """A second, independent equation for the same sample/location."""
    return EquationRecord(
        eq_id=9002,
        eq_name="synthetic_quadratic",
        reference="test",
        source="test",
        a=10.0,
        b=1.0,
        c=0.5,
        vpdb_corr=0.0,
        t_min=None,
        t_max=None,
        obs="",
    )


@pytest.fixture()
def biased_vpdb_equation() -> EquationRecord:
    """Same numeric form as `linear_equation` but with a nonzero, non-applied
    `vpdb_corr` -- used to confirm `vpdb_corr` never affects the result."""
    return EquationRecord(
        eq_id=9003,
        eq_name="synthetic_linear_vpdb_biased",
        reference="test",
        source="test",
        a=10.0,
        b=-5.0,
        c=None,
        vpdb_corr=99.0,
        t_min=None,
        t_max=None,
        obs="",
    )


@pytest.fixture()
def catalog(linear_equation, quadratic_equation, biased_vpdb_equation) -> tuple[EquationRecord, ...]:
    return (linear_equation, quadratic_equation, biased_vpdb_equation)


def _row(**overrides) -> dict:
    row = {
        COLUMN_ID: "sample-1",
        COLUMN_LATITUDE: 0.0,
        COLUMN_LONGITUDE: 0.0,
        COLUMN_SPECIES: "G. ruber",
        COLUMN_D18O_C: -1.8,
        COLUMN_EQUATION: "synthetic_linear",
        COLUMN_KWARGS: np.nan,
    }
    row.update(overrides)
    return row


# ---------------------------------------------------------------------------
# parse_calcipy_kwargs
# ---------------------------------------------------------------------------


def test_parse_calcipy_kwargs_none_is_empty():
    assert parse_calcipy_kwargs(None) == {}


def test_parse_calcipy_kwargs_nan_is_empty():
    assert parse_calcipy_kwargs(float("nan")) == {}


def test_parse_calcipy_kwargs_empty_string_is_empty():
    assert parse_calcipy_kwargs("") == {}
    assert parse_calcipy_kwargs("   ") == {}
    assert parse_calcipy_kwargs("{}") == {}


def test_parse_calcipy_kwargs_dict_passthrough():
    assert parse_calcipy_kwargs({"d18o_corr": -0.2}) == {"d18o_corr": -0.2}


def test_parse_calcipy_kwargs_braced_string():
    assert parse_calcipy_kwargs("{d18o_corr=-0.2}") == {"d18o_corr": -0.2}


def test_parse_calcipy_kwargs_unbraced_string():
    assert parse_calcipy_kwargs("d18o_corr=-0.2") == {"d18o_corr": -0.2}


def test_parse_calcipy_kwargs_multiple_pairs():
    result = parse_calcipy_kwargs("{d18o_corr=-0.2, note=coastal, flagged=true}")
    assert result == {"d18o_corr": -0.2, "note": "coastal", "flagged": True}


def test_parse_calcipy_kwargs_malformed_missing_equals_raises():
    with pytest.raises(KwargsParseError):
        parse_calcipy_kwargs("{d18o_corr}")


def test_parse_calcipy_kwargs_malformed_unbalanced_braces_raises():
    with pytest.raises(KwargsParseError):
        parse_calcipy_kwargs("{d18o_corr=-0.2")


def test_parse_calcipy_kwargs_malformed_empty_value_raises():
    with pytest.raises(KwargsParseError):
        parse_calcipy_kwargs("{d18o_corr=}")


def test_parse_calcipy_kwargs_unsupported_type_raises():
    with pytest.raises(KwargsParseError):
        parse_calcipy_kwargs(12345)


def test_parse_calcipy_kwargs_does_not_use_eval():
    """A string that would be dangerous under eval() must not execute
    anything -- it must either parse as a plain string value or raise."""
    result = parse_calcipy_kwargs("d18o_corr=__import__('os')")
    assert result == {"d18o_corr": "__import__('os')"}


# ---------------------------------------------------------------------------
# estimate_batch -- basic shape and column preservation
# ---------------------------------------------------------------------------


def test_estimate_batch_single_row(synthetic_dataset, catalog):
    df = pd.DataFrame([_row()])
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    assert len(result) == 1
    assert result.loc[0, "status"] == "ok"
    assert result.loc[0, "Calcification Depth [m]"] == pytest.approx(10.0)


def test_estimate_batch_multiple_rows(synthetic_dataset, catalog):
    df = pd.DataFrame(
        [
            _row(**{COLUMN_ID: "sample-1"}),
            _row(**{COLUMN_ID: "sample-2", COLUMN_LATITUDE: 1.0, COLUMN_LONGITUDE: 1.0, COLUMN_D18O_C: -2.0}),
        ]
    )
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    assert len(result) == 2
    assert list(result["status"]) == ["ok", "ok"]


def test_estimate_batch_preserves_original_columns(synthetic_dataset, catalog):
    df = pd.DataFrame([_row()])
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    for column in df.columns:
        assert column in result.columns
    assert result.loc[0, COLUMN_ID] == "sample-1"
    assert result.loc[0, COLUMN_LATITUDE] == pytest.approx(0.0)
    assert result.loc[0, COLUMN_D18O_C] == pytest.approx(-1.8)
    assert result.loc[0, COLUMN_EQUATION] == "synthetic_linear"


def test_estimate_batch_does_not_overwrite_original_d18o_c_column(synthetic_dataset, catalog):
    """The original measured d18o_c column must survive untouched even when
    a correction was applied for the calculation."""
    df = pd.DataFrame([_row(**{COLUMN_KWARGS: "{d18o_corr=-0.2}"})])
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    assert result.loc[0, COLUMN_D18O_C] == pytest.approx(-1.8)


def test_estimate_batch_adds_calculated_columns(synthetic_dataset, catalog):
    df = pd.DataFrame([_row()])
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    for column in (
        "Calcification Depth [m]",
        "Calcification Temperature [degC]",
        "used_latitude",
        "used_longitude",
        "distance_nm",
        "equation_used",
        "d18o_c_measured",
        "d18o_corr",
        "d18o_c_used",
        "is_coastal",
        "was_extrapolated",
        "insufficient_data",
        "interpolation_error",
        "diagnostics",
        "status",
    ):
        assert column in result.columns


# ---------------------------------------------------------------------------
# Same sample, multiple equations -> independent results
# ---------------------------------------------------------------------------


def test_estimate_batch_same_sample_two_equations_gives_two_independent_results(
    synthetic_dataset, catalog
):
    df = pd.DataFrame(
        [
            _row(**{COLUMN_EQUATION: "synthetic_linear"}),
            _row(**{COLUMN_EQUATION: "synthetic_quadratic"}),
        ]
    )
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    assert len(result) == 2
    assert result.loc[0, "equation_used"] == "synthetic_linear"
    assert result.loc[1, "equation_used"] == "synthetic_quadratic"
    assert result.loc[0, "status"] == "ok"
    assert result.loc[1, "status"] == "ok"
    # Different equations over the same location/observation must not
    # collapse to the same predicted profile / depth.
    assert result.loc[0, "Calcification Depth [m]"] != pytest.approx(
        result.loc[1, "Calcification Depth [m]"]
    )


# ---------------------------------------------------------------------------
# Row-level errors do not abort the batch
# ---------------------------------------------------------------------------


def test_estimate_batch_unknown_equation_does_not_abort_batch(synthetic_dataset, catalog):
    df = pd.DataFrame(
        [
            _row(**{COLUMN_ID: "bad-eq", COLUMN_EQUATION: "Unobtainium9999"}),
            _row(**{COLUMN_ID: "good-eq"}),
        ]
    )
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    assert len(result) == 2
    assert result.loc[0, "status"] == "error"
    assert pd.isna(result.loc[0, "Calcification Depth [m]"])
    assert "EquationNotFoundError" in result.loc[0, "diagnostics"]
    assert result.loc[1, "status"] == "ok"


def test_estimate_batch_invalid_coordinate_does_not_abort_batch(synthetic_dataset, catalog):
    df = pd.DataFrame(
        [
            _row(**{COLUMN_ID: "bad-lat", COLUMN_LATITUDE: 200.0}),
            _row(**{COLUMN_ID: "good-lat"}),
        ]
    )
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    assert len(result) == 2
    assert result.loc[0, "status"] == "error"
    assert pd.isna(result.loc[0, "Calcification Depth [m]"])
    assert result.loc[1, "status"] == "ok"


def test_estimate_batch_missing_d18o_c_does_not_abort_batch(synthetic_dataset, catalog):
    df = pd.DataFrame(
        [
            _row(**{COLUMN_ID: "missing-d18o", COLUMN_D18O_C: np.nan}),
            _row(**{COLUMN_ID: "good-row"}),
        ]
    )
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    assert result.loc[0, "status"] == "error"
    assert result.loc[1, "status"] == "ok"


def test_estimate_batch_malformed_kwargs_does_not_abort_batch(synthetic_dataset, catalog):
    df = pd.DataFrame(
        [
            _row(**{COLUMN_ID: "bad-kwargs", COLUMN_KWARGS: "{d18o_corr}"}),
            _row(**{COLUMN_ID: "good-row"}),
        ]
    )
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    assert result.loc[0, "status"] == "error"
    assert pd.isna(result.loc[0, "Calcification Depth [m]"])
    assert result.loc[1, "status"] == "ok"


def test_estimate_batch_unknown_kwargs_key_does_not_abort_batch(synthetic_dataset, catalog):
    df = pd.DataFrame(
        [
            _row(**{COLUMN_ID: "unknown-kwarg", COLUMN_KWARGS: "{foo=1}"}),
            _row(**{COLUMN_ID: "good-row"}),
        ]
    )
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    assert result.loc[0, "status"] == "error"
    assert "Unknown Calcipy_kwargs" in result.loc[0, "diagnostics"]


def test_estimate_batch_non_numeric_d18o_corr_value_does_not_abort_batch(synthetic_dataset, catalog):
    """A well-formed 'key=value' entry whose value is not numeric (wrong
    type for d18o_corr, e.g. a bare word that is not a quoted string
    either) must be a row-level error, not a crash or a silent 0.0."""
    df = pd.DataFrame(
        [
            _row(**{COLUMN_ID: "wrong-type-kwarg", COLUMN_KWARGS: "{d18o_corr=abc}"}),
            _row(**{COLUMN_ID: "good-row"}),
        ]
    )
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    assert result.loc[0, "status"] == "error"
    assert "must be numeric" in result.loc[0, "diagnostics"]
    assert result.loc[1, "status"] == "ok"
    assert result.loc[1, "status"] == "ok"


# ---------------------------------------------------------------------------
# Calcipy_kwargs forms
# ---------------------------------------------------------------------------


def test_estimate_batch_empty_kwargs(synthetic_dataset, catalog):
    df = pd.DataFrame([_row(**{COLUMN_KWARGS: np.nan})])
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    assert result.loc[0, "status"] == "ok"
    assert result.loc[0, "d18o_corr"] == pytest.approx(0.0)
    assert result.loc[0, "d18o_c_used"] == pytest.approx(-1.8)


def test_estimate_batch_kwargs_as_dict(synthetic_dataset, catalog):
    df = pd.DataFrame([_row(**{COLUMN_KWARGS: {"d18o_corr": -0.2}})])
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    assert result.loc[0, "status"] == "ok"
    assert result.loc[0, "d18o_corr"] == pytest.approx(-0.2)


def test_estimate_batch_kwargs_as_string(synthetic_dataset, catalog):
    df = pd.DataFrame([_row(**{COLUMN_KWARGS: "{d18o_corr=-0.2}"})])
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    assert result.loc[0, "status"] == "ok"
    assert result.loc[0, "d18o_corr"] == pytest.approx(-0.2)


# ---------------------------------------------------------------------------
# d18o_corr semantics
# ---------------------------------------------------------------------------


def test_estimate_batch_d18o_corr_changes_used_value(synthetic_dataset, catalog):
    """d18o_c_used must equal d18o_c_measured + d18o_corr, and must differ
    from the uncorrected result's used value/depth."""
    df = pd.DataFrame(
        [
            _row(**{COLUMN_ID: "uncorrected", COLUMN_KWARGS: np.nan}),
            _row(**{COLUMN_ID: "corrected", COLUMN_KWARGS: "{d18o_corr=-0.2}"}),
        ]
    )
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    uncorrected = result.loc[0]
    corrected = result.loc[1]

    assert uncorrected["d18o_c_measured"] == pytest.approx(-1.8)
    assert corrected["d18o_c_measured"] == pytest.approx(-1.8)  # original preserved
    assert uncorrected["d18o_c_used"] == pytest.approx(-1.8)
    assert corrected["d18o_c_used"] == pytest.approx(-1.8 + -0.2)
    assert corrected["Calcification Depth [m]"] != pytest.approx(
        uncorrected["Calcification Depth [m]"]
    )


def test_estimate_batch_vpdb_corr_is_not_applied(synthetic_dataset, catalog):
    """An equation with a large, nonzero vpdb_corr must produce the exact
    same result as the numerically identical equation with vpdb_corr=0 --
    vpdb_corr must never be applied."""
    df = pd.DataFrame(
        [
            _row(**{COLUMN_ID: "plain", COLUMN_EQUATION: "synthetic_linear"}),
            _row(**{COLUMN_ID: "vpdb_biased", COLUMN_EQUATION: "synthetic_linear_vpdb_biased"}),
        ]
    )
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    assert result.loc[0, "Calcification Depth [m]"] == pytest.approx(
        result.loc[1, "Calcification Depth [m]"]
    )
    assert result.loc[0, "d18o_c_used"] == pytest.approx(result.loc[1, "d18o_c_used"])


# ---------------------------------------------------------------------------
# to_record()/DataFrame compatibility
# ---------------------------------------------------------------------------


def test_estimate_batch_matches_direct_to_record_call(synthetic_dataset, linear_equation):
    """estimate_batch's output for one row must carry the same estimated
    values as calling estimate_calcification_depth directly and flattening
    via to_record()."""
    direct = foramcalcipy.estimate_calcification_depth(
        synthetic_dataset, latitude=0.0, longitude=0.0, d18o_c=-1.8, equation=linear_equation, environment="hybrid_v0.2.1"
    ).to_record()

    df = pd.DataFrame([_row()])
    result = estimate_batch(df, synthetic_dataset, catalog=(linear_equation,), environment="hybrid_v0.2.1")

    assert result.loc[0, "Calcification Depth [m]"] == pytest.approx(direct["estimated_depth_m"])
    assert result.loc[0, "distance_nm"] == pytest.approx(direct["distance_nm"])
    assert result.loc[0, "d18o_c_used"] == pytest.approx(direct["observed_d18o_c"])


# ---------------------------------------------------------------------------
# Missing required columns
# ---------------------------------------------------------------------------


def test_estimate_batch_missing_required_column_raises(synthetic_dataset, catalog):
    df = pd.DataFrame([_row()]).drop(columns=[COLUMN_EQUATION])
    with pytest.raises(ValueError, match="Calcipy"):
        estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")


# ---------------------------------------------------------------------------
# Custom equations (create_equation) alongside default-catalog equations
# ---------------------------------------------------------------------------


def test_estimate_batch_default_and_custom_equation_same_sample(synthetic_dataset):
    """The same sample compared against a packaged default-catalog equation
    and a caller-defined custom equation (`create_equation`) must coexist in
    one combined catalog, each producing its own independent result row --
    with no special-casing for the custom one anywhere in `estimate_batch`."""
    custom = foramcalcipy.create_equation(eq_name="MyCustomEq", a=10.0, b=-5.0)
    combined_catalog = foramcalcipy.load_equation_catalog() + (custom,)

    df = pd.DataFrame(
        [
            _row(**{COLUMN_ID: "sample-1", COLUMN_EQUATION: "Mulitza2003_G_ruber_w"}),
            _row(**{COLUMN_ID: "sample-1", COLUMN_EQUATION: "MyCustomEq"}),
        ]
    )
    result = estimate_batch(df, synthetic_dataset, catalog=combined_catalog, environment="hybrid_v0.2.1")

    assert len(result) == 2
    assert list(result["status"]) == ["ok", "ok"]
    assert result.loc[0, "equation_used"] == "Mulitza2003_G_ruber_w"
    assert result.loc[1, "equation_used"] == "MyCustomEq"
    # Different equations over the same sample must not collapse to the
    # same predicted profile / depth.
    assert result.loc[0, "Calcification Depth [m]"] != pytest.approx(
        result.loc[1, "Calcification Depth [m]"]
    )


def test_estimate_batch_custom_equation_not_added_to_packaged_catalog(synthetic_dataset):
    """Passing a custom equation via `catalog=` must not leak it into the
    packaged default catalog used by other calls."""
    custom = foramcalcipy.create_equation(eq_name="OneOffEq", a=10.0, b=-5.0)
    combined_catalog = foramcalcipy.load_equation_catalog() + (custom,)

    df = pd.DataFrame([_row(**{COLUMN_EQUATION: "OneOffEq"})])
    estimate_batch(df, synthetic_dataset, catalog=combined_catalog, environment="hybrid_v0.2.1")

    default_catalog = foramcalcipy.load_equation_catalog()
    assert all(record.eq_name != "OneOffEq" for record in default_catalog)


# ---------------------------------------------------------------------------
# validate_batch_input
# ---------------------------------------------------------------------------


def test_validate_batch_input_missing_required_column_raises(catalog):
    df = pd.DataFrame([_row()]).drop(columns=[COLUMN_EQUATION])
    with pytest.raises(ValueError, match="Calcipy"):
        validate_batch_input(df, catalog=catalog)


def test_validate_batch_input_empty_dataframe_raises(catalog):
    df = pd.DataFrame([_row()]).iloc[0:0]
    with pytest.raises(ValueError, match="no rows"):
        validate_batch_input(df, catalog=catalog)


def test_validate_batch_input_valid_table_has_no_issues(catalog):
    df = pd.DataFrame([_row(), _row(**{COLUMN_ID: "sample-2"})])
    result = validate_batch_input(df, catalog=catalog)

    assert isinstance(result, BatchValidationResult)
    assert result.is_valid is True
    assert result.row_issues == ()
    assert result.n_rows == 2


def test_validate_batch_input_unknown_equation_is_a_row_issue_not_a_raise(catalog):
    df = pd.DataFrame([_row(**{COLUMN_EQUATION: "Unobtainium9999"})])
    result = validate_batch_input(df, catalog=catalog)

    assert result.is_valid is False
    assert len(result.row_issues) == 1
    assert isinstance(result.row_issues[0], RowIssue)
    assert "Unobtainium9999" in result.row_issues[0].message


def test_validate_batch_input_invalid_coordinate_is_a_row_issue(catalog):
    df = pd.DataFrame([_row(**{COLUMN_LATITUDE: 200.0})])
    result = validate_batch_input(df, catalog=catalog)

    assert result.is_valid is False
    assert any("atitude" in issue.message for issue in result.row_issues)


def test_validate_batch_input_invalid_d18o_c_type_is_a_row_issue(catalog):
    df = pd.DataFrame([_row(**{COLUMN_D18O_C: "not-a-number"})])
    result = validate_batch_input(df, catalog=catalog)
    assert result.is_valid is False


def test_validate_batch_input_missing_required_value_is_a_row_issue(catalog):
    df = pd.DataFrame([_row(**{COLUMN_D18O_C: np.nan})])
    result = validate_batch_input(df, catalog=catalog)
    assert result.is_valid is False


def test_validate_batch_input_malformed_kwargs_is_a_row_issue(catalog):
    df = pd.DataFrame([_row(**{COLUMN_KWARGS: "{d18o_corr}"})])
    result = validate_batch_input(df, catalog=catalog)
    assert result.is_valid is False


def test_validate_batch_input_one_bad_row_does_not_hide_the_rest(catalog):
    """One row's content problems must not stop the other rows from being
    inspected -- mirrors estimate_batch's own row-level error handling."""
    df = pd.DataFrame(
        [
            _row(**{COLUMN_ID: "bad", COLUMN_EQUATION: "Unobtainium9999"}),
            _row(**{COLUMN_ID: "good"}),
        ]
    )
    result = validate_batch_input(df, catalog=catalog)

    assert result.n_rows == 2
    assert len(result.row_issues) == 1
    assert result.row_issues[0].row_index == 0


def test_validate_batch_input_defaults_to_packaged_catalog_when_omitted():
    """Without an explicit `catalog`, unknown-equation detection must use
    the packaged default catalog, matching `estimate_batch`'s own default."""
    df = pd.DataFrame([_row(**{COLUMN_EQUATION: "Mulitza2003_G_ruber_w"})])
    result = validate_batch_input(df)
    assert result.is_valid is True


# ---------------------------------------------------------------------------
# Excel I/O
# ---------------------------------------------------------------------------


def test_read_input_excel(tmp_path, synthetic_dataset, catalog):
    df = pd.DataFrame([_row(), _row(**{COLUMN_ID: "sample-2"})])
    path = tmp_path / "input.xlsx"
    df.to_excel(path, index=False)

    read_back = read_input_excel(path)
    assert list(read_back[COLUMN_ID]) == ["sample-1", "sample-2"]
    assert COLUMN_EQUATION in read_back.columns


def test_write_and_reread_output_excel(tmp_path, synthetic_dataset, catalog):
    df = pd.DataFrame([_row(), _row(**{COLUMN_ID: "sample-2", COLUMN_EQUATION: "synthetic_quadratic"})])
    result = estimate_batch(df, synthetic_dataset, catalog=catalog, environment="hybrid_v0.2.1")

    path = tmp_path / "output.xlsx"
    write_output_excel(result, path)
    reread = read_input_excel(path)

    assert len(reread) == len(result)
    assert list(reread["status"]) == ["ok", "ok"]
    np.testing.assert_allclose(
        reread["Calcification Depth [m]"].values,
        result["Calcification Depth [m]"].values,
    )


# ---------------------------------------------------------------------------
# Legacy example workbook (optional, requires adjacent ../calcipy checkout)
# ---------------------------------------------------------------------------

pytestmark_legacy_example = pytest.mark.skipif(
    not (LEGACY_EXAMPLE_XLSX.exists() and REAL_DATASET_PATH.exists()),
    reason="Adjacent legacy 'calcipy' repository (Example_calcipy.xlsx) or the real "
    "runtime dataset is not available in this checkout.",
)


@pytestmark_legacy_example
def test_estimate_batch_runs_full_legacy_example_workbook_without_aborting():
    """The historical 24-row Example_calcipy.xlsx must process end to end
    through estimate_batch with the real runtime dataset and default
    catalog -- every row gets a status, none raise, regardless of whether
    the current catalog's coefficients still match the legacy ones."""
    df = read_input_excel(LEGACY_EXAMPLE_XLSX)
    dataset = foramcalcipy.load_runtime_dataset()
    try:
        result = estimate_batch(df, dataset, environment="hybrid_v0.2.1")
    finally:
        dataset.close()

    assert len(result) == len(df)
    assert set(result["status"]) <= {"ok", "error"}
    # Every row references an equation name from the input, not a
    # species-inferred one (see module docstring, "Equation selection").
    assert result.loc[result["status"] == "ok", "equation_used"].isin(df[COLUMN_EQUATION]).all()
