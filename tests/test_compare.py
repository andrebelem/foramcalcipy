"""Tests for foramcalcipy.compare (multi-equation comparison) and the
custom-equation JSON helpers. The comparison must be numerically identical to
individual `estimate_calcification_depth` calls (same shared procedure)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import foramcalcipy as fc
import foramcalcipy.compare as compare_module
from foramcalcipy.compare import (
    STATUS_ERROR,
    STATUS_EXTRAPOLATION_REJECTED,
    STATUS_INSUFFICIENT_DATA,
    STATUS_INTERPOLATION_ERROR,
    STATUS_OK,
)

from test_core import _make_synthetic_dataset

CELLS = {"A_full": (0.0, 0.0), "B_nan_temp": (1.0, 1.0), "C_one_level": (-1.0, -1.0)}


@pytest.fixture()
def dataset():
    return _make_synthetic_dataset()


@pytest.fixture()
def equations():
    return [
        fc.create_equation("lin", 10.0, -5.0, t_min=0.0, t_max=20.0),
        fc.create_equation("quad", 16.0, -4.5, 0.08),
        fc.create_equation("lin2", 12.0, -4.0),
    ]


def _same_value(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _assert_same(result_a, result_b):
    rec_a, rec_b = result_a.to_record(), result_b.to_record()
    assert rec_a.keys() == rec_b.keys()
    assert all(_same_value(rec_a[k], rec_b[k]) for k in rec_a), (rec_a, rec_b)
    np.testing.assert_array_equal(
        result_a.predicted_profile.d18o_c_predicted, result_b.predicted_profile.d18o_c_predicted
    )
    np.testing.assert_array_equal(
        result_a.predicted_profile.mismatch, result_b.predicted_profile.mismatch
    )


@pytest.mark.parametrize("cell", list(CELLS))
@pytest.mark.parametrize("corr", [0.0, 0.25])
@pytest.mark.parametrize("d18o_c", [-1.8, 0.35, 5.0])
def test_comparison_matches_individual_calls(dataset, equations, cell, corr, d18o_c):
    lat, lon = CELLS[cell]
    comparison = fc.compare_equations(dataset, lat, lon, d18o_c, equations, d18o_corr=corr, environment="hybrid_v0.2.1")
    assert [o.equation for o in comparison.outcomes] == equations
    for eq, outcome in zip(equations, comparison.outcomes):
        single = fc.estimate_calcification_depth(dataset, lat, lon, d18o_c, eq, d18o_corr=corr, environment="hybrid_v0.2.1")
        _assert_same(outcome.result, single)


def test_single_equation_identical_to_standard(dataset, equations):
    single = fc.estimate_calcification_depth(dataset, 0.0, 0.0, -1.8, equations[0], environment="hybrid_v0.2.1")
    cmp = fc.compare_equations(dataset, 0.0, 0.0, -1.8, [equations[0]], environment="hybrid_v0.2.1")
    assert len(cmp.outcomes) == 1
    assert cmp.outcomes[0].result.estimated_depth == single.estimated_depth
    assert cmp.outcomes[0].status == STATUS_OK


def test_profile_retrieved_once_and_shared(dataset, equations, monkeypatch):
    calls = []
    from foramcalcipy.environment import HybridRuntimeSource

    real = HybridRuntimeSource.profile

    def counting(self, *args, **kwargs):
        calls.append(1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(HybridRuntimeSource, "profile", counting)
    comparison = fc.compare_equations(dataset, 0.0, 0.0, -1.8, equations, environment="hybrid_v0.2.1")
    assert len(calls) == 1
    assert all(o.result.environmental_profile is comparison.profile for o in comparison.outcomes)


def test_full_official_catalog_by_name(dataset):
    catalog = fc.load_equation_catalog()
    names = [r.eq_name for r in catalog]
    comparison = fc.compare_equations(dataset, 0.0, 0.0, -1.8, names, catalog=catalog, environment="hybrid_v0.2.1")
    assert len(comparison.outcomes) == len(catalog)  # no arbitrary limit
    valid = {
        STATUS_OK, STATUS_EXTRAPOLATION_REJECTED, STATUS_INSUFFICIENT_DATA,
        STATUS_INTERPOLATION_ERROR, STATUS_ERROR,
    }
    assert all(o.status in valid for o in comparison.outcomes)


def test_invalid_equation_is_isolated(dataset):
    good = fc.create_equation("good", 10.0, -5.0)
    zero_b = fc.create_equation("zero_b", 10.0, 0.0)  # accepted by create_equation, fails on use
    neg_disc = fc.create_equation("neg_disc", 0.0, 0.1, -50.0)
    comparison = fc.compare_equations(
        dataset, 0.0, 0.0, -1.8, [zero_b, good, neg_disc, "no_such_equation"], catalog=[good], environment="hybrid_v0.2.1"
    )
    outcomes = comparison.outcomes
    assert [o.status for o in outcomes] == [STATUS_ERROR, STATUS_OK, STATUS_ERROR, STATUS_ERROR]
    for i in (0, 2, 3):
        assert outcomes[i].result is None
        assert outcomes[i].message  # specific message preserved
    single = fc.estimate_calcification_depth(dataset, 0.0, 0.0, -1.8, good, environment="hybrid_v0.2.1")
    assert outcomes[1].result.estimated_depth == single.estimated_depth


def test_status_categories(dataset):
    eq = fc.create_equation("lin", 10.0, -5.0)
    assert fc.compare_equations(dataset, 0.0, 0.0, -1.8, [eq], environment="hybrid_v0.2.1").outcomes[0].status == STATUS_OK
    extrap = fc.compare_equations(dataset, 0.0, 0.0, 9.0, [eq], environment="hybrid_v0.2.1").outcomes[0]
    assert extrap.status == STATUS_EXTRAPOLATION_REJECTED
    assert math.isnan(extrap.result.estimated_depth)
    assert "Extrapolation rejected" in extrap.message
    insufficient = fc.compare_equations(dataset, -1.0, -1.0, -1.8, [eq], environment="hybrid_v0.2.1").outcomes[0]
    assert insufficient.status == STATUS_INSUFFICIENT_DATA


def test_validity_range_warning_preserved_and_not_fatal(dataset):
    eq = fc.create_equation("narrow", 10.0, -5.0, t_min=100.0, t_max=110.0)
    outcome = fc.compare_equations(dataset, 0.0, 0.0, -1.8, [eq], environment="hybrid_v0.2.1").outcomes[0]
    assert "outside valid range" in outcome.message
    assert outcome.result.predicted_profile.equation_warning


def test_observation_level_errors_are_raised(dataset):
    eq = fc.create_equation("lin", 10.0, -5.0)
    with pytest.raises(ValueError):
        fc.compare_equations(dataset, 0.0, 0.0, float("nan"), [eq], environment="hybrid_v0.2.1")
    with pytest.raises(ValueError):
        fc.compare_equations(dataset, 0.0, 0.0, -1.8, [eq], d18o_corr=float("inf"), environment="hybrid_v0.2.1")
    with pytest.raises(fc.CoordinateError):
        fc.compare_equations(dataset, 95.0, 0.0, 0.2, [eq], environment="hybrid_v0.2.1")


def test_isotope_convention_corr_added_once_vpdb_corr_never_applied(dataset):
    a = fc.create_equation("a", 10.0, -5.0, vpdb_corr=0.0)
    b = fc.create_equation("b", 10.0, -5.0, vpdb_corr=0.27)
    cmp = fc.compare_equations(dataset, 0.0, 0.0, -1.9, [a, b], d18o_corr=0.1, environment="hybrid_v0.2.1")
    assert cmp.observed_d18o_c == pytest.approx(-1.8)
    for o in cmp.outcomes:
        assert o.result.observed_d18o_c == pytest.approx(-1.8)
        assert o.result.d18o_c_measured == -1.9
        assert o.status == STATUS_OK
    assert cmp.outcomes[0].result.estimated_depth == cmp.outcomes[1].result.estimated_depth
    assert cmp.outcomes[1].result.equation.vpdb_corr == 0.27
    assert all(o.result.estimated_temperature is None for o in cmp.outcomes)


# ---------------------------------------------------------------------------
# Custom-equation JSON
# ---------------------------------------------------------------------------

def test_json_round_trip():
    eqs = [
        fc.create_equation("my_lin", 16.1, -4.64, t_min=0, t_max=30, vpdb_corr=0.27,
                           reference="A; B", source="G. ruber", obs="VPDB"),
        fc.create_equation("my_quad", 16.0, -4.5, 0.08),
    ]
    assert fc.equations_from_json(fc.equations_to_json(eqs)) == tuple(eqs)


def _doc(equations, **over):
    d = {"schema": "foramcalcipy.custom_equations", "schema_version": 1, "equations": equations}
    d.update(over)
    return json.dumps(d)


@pytest.mark.parametrize("text", [
    "not json",
    "[]",
    json.dumps({"schema": "other", "schema_version": 1, "equations": []}),
    _doc([], schema_version=2),
    _doc([], extra=1),
    _doc("x"),
    _doc([{"eq_name": "x", "a": 1}]),
    _doc([{"eq_name": "x", "a": 1, "b": 2, "bogus": 3}]),
    _doc([{"eq_name": "x", "a": "1", "b": 2}]),
    _doc([{"eq_name": "x", "a": True, "b": 2}]),
    _doc([{"eq_name": "x", "a": 1, "b": 2, "t_min": 5, "t_max": 1}]),
    _doc([{"eq_name": " ", "a": 1, "b": 2}]),
    _doc([{"eq_name": "x", "a": 1, "b": 2}, {"eq_name": " X ", "a": 1, "b": 3}]),
    _doc([{"eq_name": "ok", "a": 1, "b": 2}, {"eq_name": "bad", "a": 1}]),
])
def test_json_import_rejections(text):
    with pytest.raises(fc.InvalidEquationError):
        fc.equations_from_json(text)
