"""Full-catalog functional validation: every currently supported equation.

Complements the curated 5-case suite in `tests/test_validation_plan.py` (one
representative case per scientific behavior) with an exhaustive,
catalog-driven sweep over *every* equation currently packaged in
`foramcalcipy/catalog/foramcalcipy_equations.csv`. The equation list is
always discovered dynamically via `foramcalcipy.load_equation_catalog` --
never hardcoded as a fixed name list -- so this module automatically covers
however many equations the catalog holds today or in the future.

Five sweeps, all driven by the same dynamically-loaded catalog:

1. `predict_d18o` alone, over the real dataset's environmental profile at
   one fixed open-ocean coordinate -- exercises the raw equation evaluator
   (both the linear and quadratic code paths) for every catalog record, and
   independently re-derives the expected value from the record's own raw
   ``a``/``b``/``c`` coefficients (not by re-calling `predict_d18o`), so a
   catalog-parsing or coefficient-plumbing bug would be caught even if the
   evaluator itself were internally self-consistent.
2. Quadratic root selection and negative-discriminant rejection, applied to
   every one of the catalog's quadratic equations (not only a synthetic
   one) -- confirms the "smallest absolute value" root-selection rule
   (see `foramcalcipy.equations.predict_d18o`) and the discriminant guard
   against each equation's own real coefficients.
3. `estimate_calcification_depth`, same coordinate/observation, for every
   equation -- the full pipeline, end to end, for the whole catalog.
4. `estimate_batch`, one row per equation in a single table -- batch mode
   exercised for the full catalog, then compared row-for-row against the
   equivalent direct `estimate_calcification_depth` calls.
5. The running Streamlit app (`streamlit.testing.v1.AppTest`), interactive
   and batch tabs, for the full catalog -- proves the frontend selectbox
   exposes, and correctly executes, every equation via the same library
   calls used directly, with no duplicated scientific logic.

The tests that use the real runtime dataset are skipped automatically when it is not
present in this checkout, exactly like `tests/test_validation_plan.py`.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import foramcalcipy
from foramcalcipy.batch import (
    COLUMN_D18O_C,
    COLUMN_EQUATION,
    COLUMN_ID,
    COLUMN_KWARGS,
    COLUMN_LATITUDE,
    COLUMN_LONGITUDE,
    COLUMN_SPECIES,
)
from foramcalcipy.data import default_runtime_dataset_path
from foramcalcipy.equations import predict_d18o

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "app" / "foramcalcipy_app.py"
REAL_DATASET_PATH = default_runtime_dataset_path()

# No module-level skip: tests that need the historical hybrid NetCDF request the
# ``dataset`` fixture, which skips only those tests when the file is absent.

# Equations are always discovered dynamically (see module docstring) -- this
# load happens at collection time only to build parametrize IDs; it does not
# touch the runtime dataset (the catalog CSV is always packaged) and is safe
# to run even when the module is later skipped for missing the dataset.
_CATALOG = foramcalcipy.load_equation_catalog()
_QUADRATIC_RECORDS = [record for record in _CATALOG if record.c is not None]
_LINEAR_RECORDS = [record for record in _CATALOG if record.c is None]

# One fixed, open-ocean, non-coastal coordinate/observation -- the same
# location as tests/test_validation_plan.py's CASE_LINEAR_OPEN_OCEAN,
# confirmed (by actually running the pipeline) to resolve to a finite, non-extrapolated
# depth for every one of the currently packaged equations.
LATITUDE = -3.6233
LONGITUDE = -13.1867
D18O_C = 0.0


@pytest.fixture(scope="module")
def dataset():
    if not REAL_DATASET_PATH.exists():
        pytest.skip("hybrid runtime dataset not installed (not distributed with v1.0.0)")
    ds = foramcalcipy.load_runtime_dataset()
    yield ds
    ds.close()


def test_catalog_has_both_linear_and_quadratic_equations():
    """Sanity check on the sweep itself: the packaged catalog must contain
    at least one of each form, or sweeps 1-2 below would silently cover
    only one code path."""
    assert len(_LINEAR_RECORDS) > 0
    assert len(_QUADRATIC_RECORDS) > 0
    assert len(_LINEAR_RECORDS) + len(_QUADRATIC_RECORDS) == len(_CATALOG)


# ---------------------------------------------------------------------------
# 1. predict_d18o for every catalog equation, cross-checked against the
#    record's own raw coefficients (not a second call to predict_d18o).
# ---------------------------------------------------------------------------


def _manual_expected_value(record, temperature: float, d18o_w: float) -> float:
    """Recompute the expected predict_d18o value directly from the raw
    catalog coefficients, independently of `foramcalcipy.equations`'s own
    internal control flow -- this exists to catch a coefficient-plumbing
    bug (e.g. a swapped column), not to re-validate the formula itself
    (already covered generically in tests/test_equations.py)."""
    if record.c is None:
        result = d18o_w + (temperature - record.a) / record.b
    else:
        coeff_a, coeff_b, coeff_c = record.c, record.b, record.a - temperature
        discriminant = coeff_b**2 - 4 * coeff_a * coeff_c
        sqrt_disc = discriminant**0.5
        root_1 = (-coeff_b + sqrt_disc) / (2 * coeff_a)
        root_2 = (-coeff_b - sqrt_disc) / (2 * coeff_a)
        result = d18o_w + (root_2 if abs(root_2) < abs(root_1) else root_1)
    return round(result, 4)


@pytest.mark.parametrize("record", _CATALOG, ids=lambda r: r.eq_name)
def test_predict_d18o_every_catalog_equation_matches_manual_computation(dataset, record):
    profile = foramcalcipy.get_environmental_profile(dataset, LATITUDE, LONGITUDE)
    prediction = predict_d18o(record, profile.temperature, profile.d18o_w)

    assert isinstance(prediction.value, np.ndarray)
    assert prediction.value.shape == profile.temperature.shape

    finite = np.isfinite(profile.temperature) & np.isfinite(profile.d18o_w)
    for t, w, got in zip(
        profile.temperature[finite], profile.d18o_w[finite], prediction.value[finite]
    ):
        expected = _manual_expected_value(record, float(t), float(w))
        assert got == pytest.approx(expected, abs=1e-9)


# ---------------------------------------------------------------------------
# 2. Quadratic root selection and negative-discriminant rejection, applied
#    to every catalog quadratic equation's own real coefficients.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("record", _QUADRATIC_RECORDS, ids=lambda r: r.eq_name)
def test_quadratic_root_selection_matches_smallest_absolute_value(record):
    """At an ordinary temperature (20 degC), predict_d18o's selected root
    must be whichever of the two real roots has the smaller absolute value
    -- verified per equation from its own a/b/c, not a synthetic stand-in."""
    temperature, d18o_w = 20.0, 0.5
    coeff_a, coeff_b, coeff_c = record.c, record.b, record.a - temperature
    discriminant = coeff_b**2 - 4 * coeff_a * coeff_c
    assert discriminant >= 0, "test temperature must be inside the real-root domain"
    sqrt_disc = discriminant**0.5
    root_1 = (-coeff_b + sqrt_disc) / (2 * coeff_a)
    root_2 = (-coeff_b - sqrt_disc) / (2 * coeff_a)
    expected = round(d18o_w + (root_2 if abs(root_2) < abs(root_1) else root_1), 4)

    got = predict_d18o(record, temperature, d18o_w).value
    assert got == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("record", _QUADRATIC_RECORDS, ids=lambda r: r.eq_name)
def test_quadratic_negative_discriminant_raises_for_every_equation(record):
    """For every quadratic catalog equation, a temperature chosen (from its
    own a/b/c) to push the discriminant negative must raise ValueError --
    not return a complex/garbage result and not silently clip."""
    t_break = record.a - (record.b**2) / (4 * record.c)
    t_bad = t_break - 5.0
    with pytest.raises(ValueError, match="[Nn]egative discriminant"):
        predict_d18o(record, t_bad, 0.0)


# ---------------------------------------------------------------------------
# 3. Full pipeline (estimate_calcification_depth) for every catalog equation.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("record", _CATALOG, ids=lambda r: r.eq_name)
def test_estimate_calcification_depth_every_catalog_equation_executes(dataset, record):
    result = foramcalcipy.estimate_calcification_depth(
        dataset, LATITUDE, LONGITUDE, D18O_C, record, catalog=_CATALOG, environment="hybrid_v0.2.1"
    )
    assert result.equation.eq_name == record.eq_name
    assert result.interpolation_error is False
    assert result.insufficient_data is False
    # At this fixed, real-dataset location every packaged equation resolves
    # to a finite, non-extrapolated depth (confirmed by actually running
    # the sweep -- see module docstring); a future catalog addition that
    # regresses this would be a real signal, not sweep noise.
    assert result.was_extrapolated is False
    assert np.isfinite(result.estimated_depth)
    assert result.estimated_depth >= 0.0


# ---------------------------------------------------------------------------
# 4. estimate_batch: one row per catalog equation, compared against the
#    equivalent direct estimate_calcification_depth calls.
# ---------------------------------------------------------------------------


def _all_equations_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                COLUMN_ID: record.eq_name,
                COLUMN_LATITUDE: LATITUDE,
                COLUMN_LONGITUDE: LONGITUDE,
                COLUMN_SPECIES: "unspecified",
                COLUMN_D18O_C: D18O_C,
                COLUMN_EQUATION: record.eq_name,
                COLUMN_KWARGS: "",
            }
            for record in _CATALOG
        ]
    )


def test_estimate_batch_every_catalog_equation_matches_direct_call(dataset):
    df = _all_equations_dataframe()
    validation = foramcalcipy.validate_batch_input(df, catalog=_CATALOG)
    assert validation.is_valid, validation.row_issues

    batch_result = foramcalcipy.estimate_batch(df, dataset, catalog=_CATALOG, environment="hybrid_v0.2.1")
    assert list(batch_result["status"]) == ["ok"] * len(_CATALOG)

    for record, (_, row) in zip(_CATALOG, batch_result.iterrows()):
        direct = foramcalcipy.estimate_calcification_depth(
            dataset, LATITUDE, LONGITUDE, D18O_C, record, catalog=_CATALOG, environment="hybrid_v0.2.1"
        )
        assert row["Calcification Depth [m]"] == pytest.approx(
            direct.estimated_depth, abs=0.05, nan_ok=True
        )
        assert bool(row["was_extrapolated"]) is direct.was_extrapolated
        assert bool(row["is_coastal"]) is direct.is_coastal
        assert row["equation_used"] == record.eq_name


# ---------------------------------------------------------------------------
# 5. Frontend (Streamlit app) coverage of every catalog equation.
# ---------------------------------------------------------------------------


def test_interactive_tab_equation_dropdown_lists_every_catalog_equation():
    """The interactive tab's equation selectbox must offer exactly the
    catalog's equation names -- no fewer (a hidden equation), no more (a
    stale/duplicated one), discovered dynamically on both sides."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    assert not at.exception, f"App raised: {at.exception}"

    dropdown_options = set(at.tabs[0].selectbox[0].options)
    catalog_names = {record.eq_name for record in _CATALOG}
    assert dropdown_options == catalog_names


@pytest.mark.parametrize("record", _CATALOG, ids=lambda r: r.eq_name)
def test_interactive_tab_every_catalog_equation_matches_direct_call(dataset, record):
    from streamlit.testing.v1 import AppTest

    direct = foramcalcipy.estimate_calcification_depth(
        dataset, LATITUDE, LONGITUDE, D18O_C, record, catalog=_CATALOG, environment="hybrid_v0.2.1"
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    at.tabs[0].number_input[0].set_value(LATITUDE)
    at.tabs[0].number_input[1].set_value(LONGITUDE)
    at.tabs[0].number_input[2].set_value(D18O_C)
    at.tabs[0].selectbox[0].set_value(record.eq_name)
    at.selectbox(key="interactive_environment").set_value(foramcalcipy.ENV_HYBRID)  # explicit historical source
    at.tabs[0].button[0].click().run()
    assert not at.exception, f"App raised for equation '{record.eq_name}': {at.exception}"

    metrics = {m.label: m.value for m in at.tabs[0].metric}
    expected_depth_display = (
        f"{direct.estimated_depth:.1f} m" if not np.isnan(direct.estimated_depth) else "N/A"
    )
    assert metrics["Calcification Depth [m]"] == expected_depth_display
    assert metrics["Equation used"] == direct.equation.eq_name

    summary_table = at.tabs[0].table[0].value
    assert summary_table.loc["d18o_c used (measured + d18o_corr)", "Value"] == (
        f"{direct.observed_d18o_c:.4f}"
    )
    assert summary_table.loc["Extrapolation rejected", "Value"] == (
        "Yes" if direct.was_extrapolated else "No"
    )


def test_batch_tab_every_catalog_equation_matches_direct_call(dataset):
    from streamlit.testing.v1 import AppTest

    df = _all_equations_dataframe()
    direct_result = foramcalcipy.estimate_batch(df, dataset, catalog=_CATALOG, environment="hybrid_v0.2.1")

    buf = io.BytesIO()
    df.to_excel(buf, index=False)

    at = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at.run()
    at.tabs[1].file_uploader[0].upload(
        "all_equations_batch_input.xlsx",
        buf.getvalue(),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ).run()
    assert not at.exception, f"App raised on upload: {at.exception}"

    at.selectbox(key="batch_environment").set_value(foramcalcipy.ENV_HYBRID)  # explicit historical source
    at.tabs[1].button[0].click().run()
    assert not at.exception, f"App raised on batch processing: {at.exception}"

    # The app's own preview is head(20); pull the underlying full result
    # from session_state to compare all rows, not only the first 20.
    rendered = at.session_state["batch_result_df"]
    assert list(rendered["status"]) == list(direct_result["status"])
    np.testing.assert_allclose(
        rendered["Calcification Depth [m]"].astype(float).values,
        direct_result["Calcification Depth [m]"].astype(float).values,
        equal_nan=True,
    )
    assert list(rendered["equation_used"]) == list(direct_result["equation_used"])
    assert list(rendered["was_extrapolated"]) == list(direct_result["was_extrapolated"])
