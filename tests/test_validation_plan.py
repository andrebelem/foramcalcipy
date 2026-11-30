"""Functional validation pass: representative-case regression coverage plus
an actual, running-app proof of frontend/library consistency.

This complements (does not replace) the existing unit/integration/legacy
-oracle suites in `test_core.py`, `test_data.py`, `test_equations.py`, and
`test_batch.py`. Those already cover the scientific pipeline exhaustively at
the function level, including two of the cases below (`case_02`/`case_10`,
reused here verbatim from `tests/legacy_oracle/representative_cases_index.
csv`). What this module adds:

1. A single, curated set of representative end-to-end cases -- one linear
   equation, one quadratic equation, one coastal coordinate, one open-ocean
   coordinate, one `Calcipy_kwargs`/`d18o_corr` case, one case that exercises
   a warning/diagnostic message (both the equation-validity-range warning
   and the extrapolation-rejection diagnostic), and one batch table -- run
   directly against `foramcalcipy.estimate_calcification_depth`/
   `estimate_batch` with the real runtime dataset and packaged catalog, with
   their exact numeric results pinned as regression values (see
   `test_load_runtime_dataset_default_path_is_cwd_independent`-style skip
   pattern used elsewhere: skipped automatically if the real dataset is not
   present in this checkout).

2. `TestFrontendLibraryConsistency` actually drives `app/foramcalcipy_app.py`
   through `streamlit.testing.v1.AppTest` -- a real (headless) Streamlit
   session, not a mock -- for both the interactive tab and the batch tab,
   and asserts the numbers the app displays are identical to a direct
   library call for the same input. By design the
   frontend calls the public library API and does not duplicate scientific
   equations or interpolation logic, so the app is architecturally a thin client with no scientific
   logic of its own; this is the automated proof of that claim, not a
   restatement of it. If a future change to the app ever reorders an
   argument, mislabels a widget, or transforms a value before passing it to
   the library, these tests are the ones that would catch it -- a plain
   source-code read would not.

Known, expected divergence from the legacy oracle
------------------------------------------------------------------------
The `case_16` non-coastal location is checked here against
`Shackleton1974_Uvigerina`, whose current catalog coefficients (linear,
`b=-4.00`) differ from the legacy `Shackleton1974` record (quadratic,
`b=-4.38, c=0.10`) -- a documented, intentional divergence. The depth pinned below (159.5 m) is
therefore a regression value for the *current* catalog, not a reproduction
of the legacy oracle's 168.9 m for that row -- this is not a bug.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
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

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "app" / "foramcalcipy_app.py"
REAL_DATASET_PATH = default_runtime_dataset_path()

# No module-level skip: tests that need the historical hybrid NetCDF request the
# ``dataset`` fixture, which skips only those tests when the file is absent.


# ---------------------------------------------------------------------------
# Representative cases
# ---------------------------------------------------------------------------
#
# Locations/observations reused verbatim from
# tests/legacy_oracle/representative_cases_index.csv (case_02, case_10,
# case_16) where available, so these numbers are cross-checked against an
# independently frozen source, not invented for this module.


@dataclass(frozen=True)
class Case:
    label: str
    latitude: float
    longitude: float
    d18o_c: float
    equation: str
    d18o_corr: float
    expected_depth: float  # NaN encoded as float("nan")
    expected_is_coastal: bool
    expected_was_extrapolated: bool


CASE_QUADRATIC_COASTAL = Case(
    label="quadratic_coastal",
    latitude=17.575,
    longitude=-65.37,
    d18o_c=1.86,
    equation="KimONeil1997_Inorganic",  # quadratic (c present)
    d18o_corr=0.0,
    expected_depth=718.6,
    expected_is_coastal=True,
    expected_was_extrapolated=False,
)

CASE_LINEAR_OPEN_OCEAN = Case(
    label="linear_open_ocean",
    latitude=-3.6233,
    longitude=-13.1867,
    d18o_c=-1.56,
    equation="Mulitza2003_G_ruber_w",  # linear (c is None)
    d18o_corr=0.0,
    expected_depth=41.5,
    expected_is_coastal=False,
    expected_was_extrapolated=False,
)

CASE_NON_COASTAL = Case(
    label="non_coastal",
    latitude=8.5717,
    longitude=-40.4367,
    d18o_c=1.3,
    equation="Shackleton1974_Uvigerina",
    d18o_corr=0.0,
    expected_depth=159.5,  # see module docstring: diverges from legacy oracle by design
    expected_is_coastal=False,
    expected_was_extrapolated=False,
)

CASE_EXTRAPOLATION_WARNING = Case(
    label="extrapolation_warning",
    latitude=-3.6233,
    longitude=-13.1867,
    d18o_c=-1.56,
    equation="KimONeil1997_Inorganic",  # same location as the linear case, different equation
    d18o_corr=0.0,
    expected_depth=float("nan"),
    expected_is_coastal=False,
    expected_was_extrapolated=True,
)

CASE_D18O_CORR = Case(
    label="d18o_corr_kwargs",
    latitude=-3.6233,
    longitude=-13.1867,
    d18o_c=-1.56,
    equation="Mulitza2003_G_ruber_w",
    d18o_corr=-0.2,
    expected_depth=36.7,
    expected_is_coastal=False,
    expected_was_extrapolated=False,
)

ALL_CASES = (
    CASE_QUADRATIC_COASTAL,
    CASE_LINEAR_OPEN_OCEAN,
    CASE_NON_COASTAL,
    CASE_EXTRAPOLATION_WARNING,
    CASE_D18O_CORR,
)


@pytest.fixture(scope="module")
def dataset():
    if not REAL_DATASET_PATH.exists():
        pytest.skip("hybrid runtime dataset not installed (not distributed with v1.0.0)")
    ds = foramcalcipy.load_runtime_dataset()
    yield ds
    ds.close()


@pytest.fixture(scope="module")
def catalog():
    return foramcalcipy.load_equation_catalog()


# ---------------------------------------------------------------------------
# 1. Direct library calls -- pinned regression values for each representative case
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ALL_CASES, ids=lambda c: c.label)
def test_representative_case_direct_call(dataset, catalog, case: Case):
    result = foramcalcipy.estimate_calcification_depth(
        dataset,
        case.latitude,
        case.longitude,
        case.d18o_c,
        case.equation,
        catalog=catalog,
        d18o_corr=case.d18o_corr, environment="hybrid_v0.2.1"
    )
    assert result.estimated_depth == pytest.approx(case.expected_depth, abs=0.05, nan_ok=True)
    assert result.is_coastal is case.expected_is_coastal
    assert result.was_extrapolated is case.expected_was_extrapolated


def test_case_linear_equation_is_actually_linear(catalog):
    eq = foramcalcipy.get_equation(CASE_LINEAR_OPEN_OCEAN.equation, catalog)
    assert eq.c is None


def test_case_quadratic_equation_is_actually_quadratic(catalog):
    eq = foramcalcipy.get_equation(CASE_QUADRATIC_COASTAL.equation, catalog)
    assert eq.c is not None


def test_case_linear_open_ocean_carries_validity_range_warning(dataset, catalog):
    """The 'open-ocean' case also happens to exercise the equation's
    temperature-validity-range warning -- one case, two of the requested
    validation angles at once."""
    result = foramcalcipy.estimate_calcification_depth(
        dataset,
        CASE_LINEAR_OPEN_OCEAN.latitude,
        CASE_LINEAR_OPEN_OCEAN.longitude,
        CASE_LINEAR_OPEN_OCEAN.d18o_c,
        CASE_LINEAR_OPEN_OCEAN.equation,
        catalog=catalog, environment="hybrid_v0.2.1"
    )
    assert any("outside valid range" in message for message in result.diagnostics)


def test_case_extrapolation_warning_diagnostic_text(dataset, catalog):
    result = foramcalcipy.estimate_calcification_depth(
        dataset,
        CASE_EXTRAPOLATION_WARNING.latitude,
        CASE_EXTRAPOLATION_WARNING.longitude,
        CASE_EXTRAPOLATION_WARNING.d18o_c,
        CASE_EXTRAPOLATION_WARNING.equation,
        catalog=catalog, environment="hybrid_v0.2.1"
    )
    assert np.isnan(result.estimated_depth)
    assert any("Extrapolation rejected" in message for message in result.diagnostics)


def test_case_d18o_corr_changes_depth_relative_to_uncorrected(dataset, catalog):
    """Same location/equation/measured d18o_c as CASE_LINEAR_OPEN_OCEAN, but
    with an explicit Calcipy_kwargs-style d18o_corr -- must resolve to a
    different depth than the uncorrected case."""
    corrected = foramcalcipy.estimate_calcification_depth(
        dataset,
        CASE_D18O_CORR.latitude,
        CASE_D18O_CORR.longitude,
        CASE_D18O_CORR.d18o_c,
        CASE_D18O_CORR.equation,
        catalog=catalog,
        d18o_corr=CASE_D18O_CORR.d18o_corr, environment="hybrid_v0.2.1"
    )
    uncorrected = foramcalcipy.estimate_calcification_depth(
        dataset,
        CASE_LINEAR_OPEN_OCEAN.latitude,
        CASE_LINEAR_OPEN_OCEAN.longitude,
        CASE_LINEAR_OPEN_OCEAN.d18o_c,
        CASE_LINEAR_OPEN_OCEAN.equation,
        catalog=catalog, environment="hybrid_v0.2.1"
    )
    assert corrected.observed_d18o_c == pytest.approx(
        CASE_D18O_CORR.d18o_c + CASE_D18O_CORR.d18o_corr
    )
    assert corrected.estimated_depth != pytest.approx(uncorrected.estimated_depth)


# ---------------------------------------------------------------------------
# 2. Batch table combining the representative cases
# ---------------------------------------------------------------------------


def _batch_input_dataframe() -> pd.DataFrame:
    rows = []
    for case in ALL_CASES:
        rows.append(
            {
                COLUMN_ID: case.label,
                COLUMN_LATITUDE: case.latitude,
                COLUMN_LONGITUDE: case.longitude,
                COLUMN_SPECIES: "unspecified",
                COLUMN_D18O_C: case.d18o_c,
                COLUMN_EQUATION: case.equation,
                COLUMN_KWARGS: (
                    f"{{d18o_corr={case.d18o_corr}}}" if case.d18o_corr != 0.0 else ""
                ),
            }
        )
    return pd.DataFrame(rows)


def test_batch_representative_cases_match_direct_calls(dataset, catalog):
    """Running all five representative cases through `estimate_batch` in one
    table must produce, row for row, the exact same depths/flags as calling
    `estimate_calcification_depth` on each one directly -- `estimate_batch`
    owns no scientific logic of its own (see foramcalcipy.batch module
    docstring)."""
    df = _batch_input_dataframe()
    validation = foramcalcipy.validate_batch_input(df, catalog=catalog)
    assert validation.is_valid, validation.row_issues

    result = foramcalcipy.estimate_batch(df, dataset, catalog=catalog, environment="hybrid_v0.2.1")
    assert list(result["status"]) == ["ok"] * len(ALL_CASES)

    for case, (_, row) in zip(ALL_CASES, result.iterrows()):
        assert row["Calcification Depth [m]"] == pytest.approx(
            case.expected_depth, abs=0.05, nan_ok=True
        )
        assert bool(row["is_coastal"]) is case.expected_is_coastal
        assert bool(row["was_extrapolated"]) is case.expected_was_extrapolated


# ---------------------------------------------------------------------------
# 3. Frontend/library consistency -- drives the real Streamlit app
# ---------------------------------------------------------------------------


class TestFrontendLibraryConsistency:
    """Each test here runs `app/foramcalcipy_app.py` headlessly via
    `streamlit.testing.v1.AppTest`, sets the same widget values a user would
    for one representative case, and compares the app's displayed result
    against a direct `foramcalcipy.estimate_calcification_depth`/
    `estimate_batch` call for the identical input."""

    @staticmethod
    def _run_interactive(case: Case) -> "list":
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(APP_PATH), default_timeout=120)
        at.run()
        at.tabs[0].number_input[0].set_value(case.latitude)
        at.tabs[0].number_input[1].set_value(case.longitude)
        at.tabs[0].number_input[2].set_value(case.d18o_c)
        at.tabs[0].selectbox[0].set_value(case.equation)
        at.tabs[0].number_input[3].set_value(case.d18o_corr)
        at.selectbox(key="interactive_environment").set_value(foramcalcipy.ENV_HYBRID)  # explicit historical source
        at.tabs[0].button[0].click().run()
        assert not at.exception, f"App raised: {at.exception}"
        return at

    @pytest.mark.parametrize(
        "case",
        [CASE_QUADRATIC_COASTAL, CASE_LINEAR_OPEN_OCEAN, CASE_EXTRAPOLATION_WARNING],
        ids=lambda c: c.label,
    )
    def test_interactive_tab_matches_direct_call(self, dataset, catalog, case: Case):
        direct = foramcalcipy.estimate_calcification_depth(
            dataset,
            case.latitude,
            case.longitude,
            case.d18o_c,
            case.equation,
            catalog=catalog,
            d18o_corr=case.d18o_corr, environment="hybrid_v0.2.1"
        )

        at = self._run_interactive(case)
        metrics = {m.label: m.value for m in at.tabs[0].metric}

        expected_depth_display = (
            f"{direct.estimated_depth:.1f} m" if not np.isnan(direct.estimated_depth) else "N/A"
        )
        assert metrics["Calcification Depth [m]"] == expected_depth_display
        assert metrics["Equation used"] == direct.equation.eq_name

        summary_table = at.tabs[0].table[0].value  # indexed by "Field"
        assert summary_table.loc["d18o_c used (measured + d18o_corr)", "Value"] == (
            f"{direct.observed_d18o_c:.4f}"
        )
        assert summary_table.loc["Near coast", "Value"] == ("Yes" if direct.is_coastal else "No")
        assert summary_table.loc["Extrapolation rejected", "Value"] == (
            "Yes" if direct.was_extrapolated else "No"
        )

    def test_batch_tab_matches_direct_call(self, dataset, catalog):
        from streamlit.testing.v1 import AppTest

        df = _batch_input_dataframe()
        direct_result = foramcalcipy.estimate_batch(df, dataset, catalog=catalog, environment="hybrid_v0.2.1")

        buf = io.BytesIO()
        df.to_excel(buf, index=False)

        at = AppTest.from_file(str(APP_PATH), default_timeout=180)
        at.run()
        at.tabs[1].file_uploader[0].upload(
            "batch_input.xlsx",
            buf.getvalue(),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ).run()
        assert not at.exception, f"App raised on upload: {at.exception}"

        at.selectbox(key="batch_environment").set_value(foramcalcipy.ENV_HYBRID)  # explicit historical source
        at.tabs[1].button[0].click().run()
        assert not at.exception, f"App raised on batch processing: {at.exception}"

        rendered = at.tabs[1].dataframe[-1].value  # the results table (head(20))
        assert list(rendered["status"]) == list(direct_result["status"])
        np.testing.assert_allclose(
            rendered["Calcification Depth [m]"].astype(float).values,
            direct_result["Calcification Depth [m]"].astype(float).values,
            equal_nan=True,
        )
        assert list(rendered["is_coastal"]) == list(direct_result["is_coastal"])
        assert list(rendered["was_extrapolated"]) == list(direct_result["was_extrapolated"])
