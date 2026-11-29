"""Unit and regression tests for `foramcalcipy.equations`.

Regression values marked "legacy oracle" are read from
`tests/legacy_oracle/profiles/`, frozen by executing the previous Calcipy
prototype. They are
usable here only for the two equations whose coefficients are identical
between the legacy catalog and the current packaged catalog:
`KimONeil1997_Inorganic` (quadratic) and `Mulitza2003_G_ruber_w` (linear).
`Shackleton1974_Uvigerina` is NOT used for oracle comparison: its current
catalog coefficients (`b=-4.00`, no `c`) diverge from the legacy
`Shackleton1974` record (`b=-4.38`, `c=0.10`).
"""

import csv
import math
from pathlib import Path

import numpy as np
import pytest

import foramcalcipy
from foramcalcipy.equations import EquationRecord

ORACLE_PROFILES = Path(__file__).parent / "legacy_oracle" / "profiles"


def _read_oracle_profile(name: str) -> list[dict[str, float]]:
    """Read a legacy_oracle profile CSV, keeping only fully finite rows."""
    with open(ORACLE_PROFILES / name, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    finite_rows = []
    for row in rows:
        if any(value == "" for value in row.values()):
            continue
        finite_rows.append({key: float(value) for key, value in row.items()})
    return finite_rows


# ---------------------------------------------------------------------------
# Catalog loading
# ---------------------------------------------------------------------------


def test_load_equation_catalog_record_count():
    """The packaged catalog currently holds 38 non-empty equation rows."""
    catalog = foramcalcipy.load_equation_catalog()
    assert len(catalog) == 38


def test_load_equation_catalog_returns_equation_records():
    catalog = foramcalcipy.load_equation_catalog()
    assert all(isinstance(record, EquationRecord) for record in catalog)


def test_load_equation_catalog_eq_ids_unique():
    catalog = foramcalcipy.load_equation_catalog()
    ids = [record.eq_id for record in catalog]
    assert len(ids) == len(set(ids))


def test_load_equation_catalog_eq_names_unique():
    catalog = foramcalcipy.load_equation_catalog()
    names = [record.eq_name.lower() for record in catalog]
    assert len(names) == len(set(names))


def test_load_equation_catalog_linear_and_quadratic_counts():
    """7 of the 38 current rows define a quadratic form (`c` present)."""
    catalog = foramcalcipy.load_equation_catalog()
    quadratic = [record for record in catalog if record.c is not None]
    linear = [record for record in catalog if record.c is None]
    assert len(quadratic) == 7
    assert len(linear) == 31


def test_load_equation_catalog_known_record_fields():
    """Spot-check one record's fields, including decimal-comma parsing."""
    catalog = foramcalcipy.load_equation_catalog()
    record = foramcalcipy.get_equation("KimONeil1997_Inorganic", catalog)
    assert record.eq_id == 1
    assert record.reference == "Kim and ONeil (1997)"
    assert record.source == "Inorganic Calcite"
    assert record.a == pytest.approx(16.10)
    assert record.b == pytest.approx(-4.64)
    assert record.c == pytest.approx(0.09)
    assert record.vpdb_corr == pytest.approx(0.27)
    assert record.t_min == pytest.approx(0.0)
    assert record.t_max == pytest.approx(40.0)


def test_load_equation_catalog_strips_external_whitespace_only():
    """Only *external* whitespace is stripped; the source CSV
    has a trailing space after 'T. sacculifer' that must not survive, while
    the identifier itself is otherwise preserved verbatim (not renamed)."""
    catalog = foramcalcipy.load_equation_catalog()
    record = foramcalcipy.get_equation("ErezLuz1983_T_sacculifer", catalog)
    assert record.source == "T. sacculifer"


def test_load_equation_catalog_does_not_modify_source_file():
    csv_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "foramcalcipy"
        / "catalog"
        / "foramcalcipy_equations.csv"
    )
    before = csv_path.read_bytes()
    foramcalcipy.load_equation_catalog()
    after = csv_path.read_bytes()
    assert before == after


# ---------------------------------------------------------------------------
# Catalog structural validation (synthetic malformed CSVs)
# ---------------------------------------------------------------------------


def _write_csv(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "catalog.csv"
    path.write_bytes(text.encode("utf-8-sig"))
    return path


def test_load_equation_catalog_missing_column_raises(tmp_path):
    text = "eq_id;eq_name;reference;Source;a;b;c;vpdb_corr;t_min;t_max\n1;Foo;Ref;Src;1,0;-1,0;;0,0;0;10\n"
    path = _write_csv(tmp_path, text)
    with pytest.raises(foramcalcipy.CatalogError, match="obs"):
        foramcalcipy.load_equation_catalog(path)


def test_load_equation_catalog_missing_required_value_raises(tmp_path):
    header = "eq_id;eq_name;reference;Source;a;b;c;vpdb_corr;t_min;t_max;obs\n"
    row = "1;Foo;;Src;1,0;-1,0;;0,0;0;10;note\n"  # blank reference
    path = _write_csv(tmp_path, header + row)
    with pytest.raises(foramcalcipy.CatalogError, match="reference"):
        foramcalcipy.load_equation_catalog(path)


def test_load_equation_catalog_duplicate_eq_id_raises(tmp_path):
    header = "eq_id;eq_name;reference;Source;a;b;c;vpdb_corr;t_min;t_max;obs\n"
    rows = (
        "1;Foo;Ref;Src;1,0;-1,0;;0,0;0;10;note\n"
        "1;Bar;Ref;Src;2,0;-2,0;;0,0;0;10;note\n"
    )
    path = _write_csv(tmp_path, header + rows)
    with pytest.raises(foramcalcipy.CatalogError, match="Duplicate eq_id"):
        foramcalcipy.load_equation_catalog(path)


def test_load_equation_catalog_duplicate_eq_name_raises(tmp_path):
    header = "eq_id;eq_name;reference;Source;a;b;c;vpdb_corr;t_min;t_max;obs\n"
    rows = (
        "1;Foo;Ref;Src;1,0;-1,0;;0,0;0;10;note\n"
        "2;foo;Ref;Src;2,0;-2,0;;0,0;0;10;note\n"  # case-insensitive duplicate
    )
    path = _write_csv(tmp_path, header + rows)
    with pytest.raises(foramcalcipy.CatalogError, match="Duplicate eq_name"):
        foramcalcipy.load_equation_catalog(path)


def test_load_equation_catalog_ignores_blank_rows_and_columns(tmp_path):
    text = (
        "eq_id;eq_name;reference;Source;a;b;c;vpdb_corr;t_min;t_max;obs;;\n"
        "1;Foo;Ref;Src;1,5;-2,5;;0,1;0;10;note;;\n"
        ";;;;;;;;;;;;\n"
        "2;Bar;Ref;Src;3,0;-3,0;0,1;0,2;0;10;note;;\n"
    )
    path = _write_csv(tmp_path, text)
    catalog = foramcalcipy.load_equation_catalog(path)
    assert len(catalog) == 2
    assert catalog[0].a == pytest.approx(1.5)
    assert catalog[0].b == pytest.approx(-2.5)
    assert catalog[1].c == pytest.approx(0.1)


def test_load_equation_catalog_unparsable_number_raises(tmp_path):
    header = "eq_id;eq_name;reference;Source;a;b;c;vpdb_corr;t_min;t_max;obs\n"
    row = "1;Foo;Ref;Src;not-a-number;-1,0;;0,0;0;10;note\n"
    path = _write_csv(tmp_path, header + row)
    with pytest.raises(foramcalcipy.CatalogError, match="unparsable"):
        foramcalcipy.load_equation_catalog(path)


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------


def test_get_equation_valid_name():
    record = foramcalcipy.get_equation("KimONeil1997_Inorganic")
    assert record.eq_name == "KimONeil1997_Inorganic"


def test_get_equation_is_trimmed_and_case_insensitive():
    exact = foramcalcipy.get_equation("KimONeil1997_Inorganic")
    padded = foramcalcipy.get_equation("  kimoneil1997_inorganic  ")
    assert exact == padded


def test_get_equation_unknown_name_raises_with_informative_message():
    with pytest.raises(foramcalcipy.EquationNotFoundError, match="Unobtainium9999"):
        foramcalcipy.get_equation("Unobtainium9999")


def test_get_equation_legacy_name_is_absent_documents_catalog_divergence():
    """The current catalog renamed legacy 'Mulitza2003_G_ruber' to
    'Mulitza2003_G_ruber_w'; this is a known, documented divergence and must not be silently papered over by the lookup."""
    with pytest.raises(foramcalcipy.EquationNotFoundError):
        foramcalcipy.get_equation("Mulitza2003_G_ruber")
    # the renamed record does exist, with the same coefficients as legacy
    renamed = foramcalcipy.get_equation("Mulitza2003_G_ruber_w")
    assert renamed.a == pytest.approx(14.20)
    assert renamed.b == pytest.approx(-4.44)
    assert renamed.c is None


# ---------------------------------------------------------------------------
# predict_d18o: linear equations
# ---------------------------------------------------------------------------


def test_predict_d18o_linear_scalar_known_value():
    """Hand-computed against legacy_oracle case_10 profile, depth=0 row:
    T=26.029026, d18o_w=0.50614893 -> d18o_c=-2.158 (Mulitza2003_G_ruber_w)."""
    prediction = foramcalcipy.predict_d18o(
        "Mulitza2003_G_ruber_w", temperature=26.029026, d18o_w=0.50614893
    )
    assert prediction.value == pytest.approx(-2.158, abs=1e-4)
    assert isinstance(prediction.value, float)


def test_predict_d18o_linear_regression_against_legacy_oracle_profile():
    """Full-profile regression: current 'Mulitza2003_G_ruber_w' coefficients
    are identical to the legacy 'Mulitza2003_G_ruber' used to freeze
    legacy_oracle/profiles/case_10_profile.csv."""
    rows = _read_oracle_profile("case_10_profile.csv")
    temperature = np.array([row["t_an"] for row in rows])
    d18o_w = np.array([row["d18o_VPDB"] for row in rows])
    expected = np.array([row["d18o_c_predicted"] for row in rows])

    prediction = foramcalcipy.predict_d18o("Mulitza2003_G_ruber_w", temperature, d18o_w)

    np.testing.assert_allclose(prediction.value, expected, atol=1e-4)


def test_predict_d18o_zero_b_raises_zero_division():
    record = EquationRecord(
        eq_id=9999,
        eq_name="synthetic_zero_b",
        reference="test",
        source="test",
        a=1.0,
        b=0.0,
        c=None,
        vpdb_corr=0.0,
        t_min=None,
        t_max=None,
        obs="",
    )
    with pytest.raises(ZeroDivisionError):
        foramcalcipy.predict_d18o(record, temperature=10.0, d18o_w=0.0)


# ---------------------------------------------------------------------------
# predict_d18o: quadratic equations and root selection
# ---------------------------------------------------------------------------


def test_predict_d18o_quadratic_scalar_known_value():
    """Hand-computed against legacy_oracle case_02 profile, depth=0 row:
    T=27.648275, d18o_w=0.42721763 -> d18o_c=-1.9519 (KimONeil1997_Inorganic)."""
    prediction = foramcalcipy.predict_d18o(
        "KimONeil1997_Inorganic", temperature=27.648275, d18o_w=0.42721763
    )
    assert prediction.value == pytest.approx(-1.9519, abs=1e-4)


def test_predict_d18o_quadratic_regression_against_legacy_oracle_profile():
    """Full-profile regression: current 'KimONeil1997_Inorganic' coefficients
    are identical to the legacy 'KimONeil1997' used to freeze
    legacy_oracle/profiles/case_02_profile.csv."""
    rows = _read_oracle_profile("case_02_profile.csv")
    temperature = np.array([row["t_an"] for row in rows])
    d18o_w = np.array([row["d18o_VPDB"] for row in rows])
    expected = np.array([row["d18o_c_predicted"] for row in rows])

    prediction = foramcalcipy.predict_d18o("KimONeil1997_Inorganic", temperature, d18o_w)

    np.testing.assert_allclose(prediction.value, expected, atol=1e-4)


def test_predict_d18o_quadratic_root_selection_smallest_absolute_value():
    """Legacy root selection picks whichever root has the smaller |value|,
    not (e.g.) the physically larger or the positive one. Construct a case
    where the two roots have opposite signs and confirm the smaller-|.|
    one wins, matching a hand solution of the quadratic."""
    record = EquationRecord(
        eq_id=9998,
        eq_name="synthetic_quadratic",
        reference="test",
        source="test",
        a=16.0,
        b=-4.0,
        c=0.1,
        vpdb_corr=0.0,
        t_min=None,
        t_max=None,
        obs="",
    )
    temperature = 20.0
    # coeff_a=c=0.1, coeff_b=b=-4.0, coeff_c=(a - T)=-4.0
    # discriminant = 16 - 4*0.1*(-4.0) = 17.6
    coeff_a, coeff_b, coeff_c = 0.1, -4.0, -4.0
    discriminant = coeff_b**2 - 4 * coeff_a * coeff_c
    sqrt_disc = math.sqrt(discriminant)
    root_1 = (-coeff_b + sqrt_disc) / (2 * coeff_a)
    root_2 = (-coeff_b - sqrt_disc) / (2 * coeff_a)
    expected_root = root_2 if abs(root_2) < abs(root_1) else root_1

    prediction = foramcalcipy.predict_d18o(record, temperature=temperature, d18o_w=0.0)
    assert prediction.value == pytest.approx(round(expected_root, 4), abs=1e-4)
    # sanity: confirm the two candidate roots really do differ (not a
    # degenerate/tied case that would make the test vacuous)
    assert abs(root_1) != pytest.approx(abs(root_2))


def test_predict_d18o_negative_discriminant_raises():
    record = EquationRecord(
        eq_id=9997,
        eq_name="synthetic_no_real_root",
        reference="test",
        source="test",
        a=16.0,
        b=0.0,
        c=1.0,
        vpdb_corr=0.0,
        t_min=None,
        t_max=None,
        obs="",
    )
    # coeff_a=1, coeff_b=0, coeff_c=(a-T); need discriminant<0: -4*1*(a-T)<0 => a-T>0 => T<a
    with pytest.raises(ValueError, match="[Dd]iscriminant"):
        foramcalcipy.predict_d18o(record, temperature=10.0, d18o_w=0.0)


# ---------------------------------------------------------------------------
# predict_d18o: scalar vs. array input, rounding, and validity warnings
# ---------------------------------------------------------------------------


def test_predict_d18o_accepts_equation_record_or_name_equivalently():
    record = foramcalcipy.get_equation("Mulitza2003_G_ruber_w")
    by_record = foramcalcipy.predict_d18o(record, temperature=22.0, d18o_w=0.3)
    by_name = foramcalcipy.predict_d18o("Mulitza2003_G_ruber_w", temperature=22.0, d18o_w=0.3)
    assert by_record == by_name


def test_predict_d18o_scalar_input_returns_python_float():
    prediction = foramcalcipy.predict_d18o("Mulitza2003_G_ruber_w", temperature=22.0, d18o_w=0.3)
    assert isinstance(prediction.value, float)
    assert not isinstance(prediction.value, np.ndarray)


def test_predict_d18o_numpy_array_input_returns_numpy_array():
    temperature = np.array([20.0, 22.0, 24.0])
    prediction = foramcalcipy.predict_d18o("Mulitza2003_G_ruber_w", temperature, d18o_w=0.3)
    assert isinstance(prediction.value, np.ndarray)
    assert prediction.value.shape == (3,)


def test_predict_d18o_result_rounded_to_four_decimals():
    prediction = foramcalcipy.predict_d18o("Mulitza2003_G_ruber_w", temperature=22.3456789, d18o_w=0.3)
    rounded = round(prediction.value, 4)
    assert prediction.value == rounded


def test_predict_d18o_default_d18o_w_is_zero():
    prediction = foramcalcipy.predict_d18o("Mulitza2003_G_ruber_w", temperature=22.0)
    record = foramcalcipy.get_equation("Mulitza2003_G_ruber_w")
    expected = round((22.0 - record.a) / record.b, 4)
    assert prediction.value == pytest.approx(expected, abs=1e-4)


def test_predict_d18o_temperature_within_range_no_warning():
    record = foramcalcipy.get_equation("Mulitza2003_G_ruber_w")  # t_min=16, t_max=31
    prediction = foramcalcipy.predict_d18o(record, temperature=20.0, d18o_w=0.0)
    assert prediction.warning == ""


def test_predict_d18o_temperature_outside_range_warns_but_does_not_raise():
    record = foramcalcipy.get_equation("Mulitza2003_G_ruber_w")  # t_min=16, t_max=31
    prediction = foramcalcipy.predict_d18o(record, temperature=5.0, d18o_w=0.0)
    assert "outside valid range" in prediction.warning
    assert prediction.value is not None  # still computed, not rejected


def test_predict_d18o_no_documented_range_never_warns():
    record = foramcalcipy.get_equation("Spero2003_G_menardii")
    assert record.t_min is None and record.t_max is None
    prediction = foramcalcipy.predict_d18o(record, temperature=-50.0, d18o_w=0.0)
    assert prediction.warning == ""


def test_predict_d18o_array_partially_out_of_range_warns_once():
    record = foramcalcipy.get_equation("Mulitza2003_G_ruber_w")  # t_min=16, t_max=31
    temperature = np.array([10.0, 20.0, 25.0])
    prediction = foramcalcipy.predict_d18o(record, temperature, d18o_w=0.0)
    assert "outside valid range" in prediction.warning
    assert prediction.value.shape == (3,)


# ---------------------------------------------------------------------------
# create_equation
# ---------------------------------------------------------------------------


def test_create_equation_linear_minimal():
    """Omitting `c` produces a linear record, mirroring a catalog row with a
    blank `c` cell."""
    eq = foramcalcipy.create_equation(eq_name="MyLinearEq", a=16.0, b=-4.0)
    assert isinstance(eq, foramcalcipy.EquationRecord)
    assert eq.eq_name == "MyLinearEq"
    assert eq.a == pytest.approx(16.0)
    assert eq.b == pytest.approx(-4.0)
    assert eq.c is None
    assert eq.vpdb_corr == pytest.approx(0.0)
    assert eq.t_min is None
    assert eq.t_max is None
    assert eq.eq_id == -1  # not sourced from the packaged catalog


def test_create_equation_linear_full_metadata():
    eq = foramcalcipy.create_equation(
        eq_name="MyLinearEq",
        a=16.0,
        b=-4.0,
        t_min=0.0,
        t_max=30.0,
        vpdb_corr=0.27,
        reference="Doe et al. (2024)",
        source="Test source",
        obs="unit test equation",
        eq_id=12345,
    )
    assert eq.reference == "Doe et al. (2024)"
    assert eq.source == "Test source"
    assert eq.obs == "unit test equation"
    assert eq.vpdb_corr == pytest.approx(0.27)
    assert eq.t_min == pytest.approx(0.0)
    assert eq.t_max == pytest.approx(30.0)
    assert eq.eq_id == 12345


def test_create_equation_quadratic():
    """Providing `c` produces a quadratic record, evaluated by the same
    predict_d18o quadratic branch as a catalog record."""
    eq = foramcalcipy.create_equation(eq_name="MyQuadEq", a=16.10, b=-4.64, c=0.09)
    assert eq.c == pytest.approx(0.09)

    prediction = foramcalcipy.predict_d18o(eq, temperature=27.648275, d18o_w=0.42721763)
    # Same coefficients as KimONeil1997_Inorganic -> same predicted value.
    assert prediction.value == pytest.approx(-1.9519, abs=1e-4)


def test_create_equation_does_not_apply_vpdb_corr():
    """A nonzero vpdb_corr on a custom equation must not change the
    predicted value, exactly as for a catalog equation."""
    plain = foramcalcipy.create_equation(eq_name="plain", a=16.0, b=-4.0, vpdb_corr=0.0)
    biased = foramcalcipy.create_equation(eq_name="biased", a=16.0, b=-4.0, vpdb_corr=99.0)

    plain_prediction = foramcalcipy.predict_d18o(plain, temperature=20.0, d18o_w=0.5)
    biased_prediction = foramcalcipy.predict_d18o(biased, temperature=20.0, d18o_w=0.5)
    assert plain_prediction.value == pytest.approx(biased_prediction.value)


def test_create_equation_missing_eq_name_raises():
    with pytest.raises(foramcalcipy.InvalidEquationError, match="eq_name"):
        foramcalcipy.create_equation(eq_name="", a=16.0, b=-4.0)


def test_create_equation_non_numeric_a_raises():
    with pytest.raises(foramcalcipy.InvalidEquationError, match="'a'"):
        foramcalcipy.create_equation(eq_name="Bad", a="sixteen", b=-4.0)


def test_create_equation_non_finite_b_raises():
    with pytest.raises(foramcalcipy.InvalidEquationError, match="'b'"):
        foramcalcipy.create_equation(eq_name="Bad", a=16.0, b=float("nan"))


def test_create_equation_non_numeric_c_raises():
    with pytest.raises(foramcalcipy.InvalidEquationError, match="'c'"):
        foramcalcipy.create_equation(eq_name="Bad", a=16.0, b=-4.0, c="zero-point-oh-nine")


def test_create_equation_t_min_greater_than_t_max_raises():
    with pytest.raises(foramcalcipy.InvalidEquationError, match="t_min"):
        foramcalcipy.create_equation(eq_name="Bad", a=16.0, b=-4.0, t_min=30.0, t_max=0.0)


def test_create_equation_non_int_eq_id_raises():
    with pytest.raises(foramcalcipy.InvalidEquationError, match="eq_id"):
        foramcalcipy.create_equation(eq_name="Bad", a=16.0, b=-4.0, eq_id="not-an-int")


def test_create_equation_does_not_modify_default_catalog():
    """Creating a custom equation must not add it to, or otherwise change,
    the packaged default catalog."""
    before = foramcalcipy.load_equation_catalog()
    foramcalcipy.create_equation(eq_name="Throwaway", a=1.0, b=-1.0)
    after = foramcalcipy.load_equation_catalog()
    assert before == after
