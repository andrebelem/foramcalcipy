"""Tests for the Advanced comparison mode of the Streamlit app.

Pure helpers in ``app/comparison.py`` are tested directly (session state is
stood in by a plain dict); a few end-to-end checks use Streamlit's
``AppTest`` against the real app and runtime dataset.
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

import foramcalcipy as fc  # noqa: E402
from test_app_helpers import _load_app_module  # noqa: E402
from test_core import _make_synthetic_dataset  # noqa: E402

_APP_FILE = Path(__file__).resolve().parents[1] / "app" / "foramcalcipy_app.py"


@pytest.fixture(scope="module")
def app():
    return _load_app_module()


@pytest.fixture(scope="module")
def comp(app):
    import comparison  # importable: the app module put app/ on sys.path

    return comparison


@pytest.fixture(scope="module")
def catalog():
    return fc.load_equation_catalog()


# ---- species matching / options ------------------------------------------

def test_source_matching_is_normalized_and_label_wording(comp, catalog):
    ruber = next(r for r in catalog if r.eq_name == "Mulitza2003_G_ruber_w")
    assert comp.source_matches_species(ruber, "  g.  RUBER ")
    assert not comp.source_matches_species(ruber, "")
    assert not comp.source_matches_species(ruber, "G. bulloides")
    assert comp.SOURCE_MATCH_LABEL in comp.equation_label(ruber, "G. ruber", is_custom=False)
    other = comp.equation_label(ruber, "G. bulloides", is_custom=False)
    assert comp.SOURCE_OTHER_LABEL in other and "not calibrated" not in other


def test_all_official_equations_always_offered(comp, catalog):
    everything = {r.eq_name for r in catalog}
    assert set(comp.build_options(catalog, {})) == everything
    custom = {"custom:1": fc.create_equation("My_Custom", 16.1, -4.64)}
    options = comp.build_options(catalog, custom)
    assert set(options) == everything | {"custom:1"}
    assert options["custom:1"][1] is True
    assert not hasattr(comp, "show_all")


def test_shared_labels_and_custom_identifiable(comp, app, catalog):
    for r in catalog:
        assert comp.equation_display_label(r) == r.eq_name
    custom = fc.create_equation("My_Custom", 16.1, -4.64)
    label = comp.equation_display_label(custom, is_custom=True)
    assert label != custom.eq_name and "custom" in label
    assert app.equation_display_label is comp.equation_display_label


def test_default_selection_follows_species_only_when_it_changes(comp, catalog):
    state: dict = {}
    comp.sync_default_selection(state, catalog, "G. ruber")
    assert state[comp._SELECTION_KEY] == comp.default_selection(catalog, "G. ruber")
    state[comp._SELECTION_KEY] = ["KimONeil1997_Inorganic"]  # user override
    comp.sync_default_selection(state, catalog, "  g. ruber ")  # same normalized species
    assert state[comp._SELECTION_KEY] == ["KimONeil1997_Inorganic"]
    comp.sync_default_selection(state, catalog, "G. bulloides")
    assert state[comp._SELECTION_KEY] == comp.default_selection(catalog, "G. bulloides")


# ---- custom equations / session state ------------------------------------

def test_custom_add_remove_unique_keys_and_collisions(comp, catalog):
    official = [r.eq_name for r in catalog]
    state: dict = {}
    k1 = comp.add_custom_equations(state, [fc.create_equation("mine", 10.0, -5.0)], official)
    k2 = comp.add_custom_equations(state, [fc.create_equation("mine2", 10.0, -5.0)], official)
    assert k1 == ["custom:1"] and k2 == ["custom:2"]
    with pytest.raises(fc.InvalidEquationError):
        comp.add_custom_equations(state, [fc.create_equation(" MINE ", 1.0, 2.0)], official)
    with pytest.raises(fc.InvalidEquationError):
        comp.add_custom_equations(state, [fc.create_equation(official[0].upper(), 1.0, 2.0)], official)
    state[comp._SELECTION_KEY] = ["custom:1", "custom:2"]
    comp.remove_custom_equation(state, "custom:1")
    assert list(state[comp.CUSTOM_STATE_KEY]) == ["custom:2"]
    assert state[comp._SELECTION_KEY] == ["custom:2"]
    k3 = comp.add_custom_equations(state, [fc.create_equation("mine", 1.0, 2.0)], official)
    assert k3 == ["custom:3"]  # keys are never reused


def test_custom_domain_validation(comp, catalog):
    official = [r.eq_name for r in catalog]
    for bad in (fc.create_equation("zb", 10.0, 0.0), fc.create_equation("zc", 10.0, -4.0, 0.0)):
        with pytest.raises(fc.InvalidEquationError):
            comp.add_custom_equations({}, [bad], official)


def test_custom_import_is_atomic_and_export_round_trips(comp, catalog):
    official = [r.eq_name for r in catalog]
    state: dict = {}
    comp.add_custom_equations(state, [fc.create_equation("mine", 10.0, -5.0)], official)
    exported = comp.export_custom_equations_json(state)
    fresh: dict = {}
    assert comp.import_custom_equations_json(fresh, exported, official) == ["custom:1"]
    assert list(fresh[comp.CUSTOM_STATE_KEY].values()) == list(state[comp.CUSTOM_STATE_KEY].values())
    # importing again collides -> nothing changes
    before = dict(fresh[comp.CUSTOM_STATE_KEY])
    with pytest.raises(fc.InvalidEquationError):
        comp.import_custom_equations_json(fresh, exported, official)
    assert fresh[comp.CUSTOM_STATE_KEY] == before
    # one bad entry in a document -> none imported
    doc = ('{"schema": "foramcalcipy.custom_equations", "schema_version": 1, "equations": '
           '[{"eq_name": "ok", "a": 1, "b": 2}, {"eq_name": "zero", "a": 1, "b": 0}]}')
    with pytest.raises(fc.InvalidEquationError):
        comp.import_custom_equations_json(fresh, doc, official)
    assert fresh[comp.CUSTOM_STATE_KEY] == before


def test_custom_equation_uses_same_engine_as_official(catalog):
    ds = _make_synthetic_dataset()
    official_like = fc.create_equation("clone", 10.0, -5.0)
    a = fc.compare_equations(ds, 0.0, 0.0, -1.8, [official_like], environment="hybrid_v0.2.1").outcomes[0].result
    b = fc.estimate_calcification_depth(ds, 0.0, 0.0, -1.8, official_like, environment="hybrid_v0.2.1")
    assert a.estimated_depth == b.estimated_depth


# ---- table / figure / export ---------------------------------------------

def _comparison():
    ds = _make_synthetic_dataset()
    eqs = [
        fc.create_equation("ok_eq", 10.0, -5.0),
        fc.create_equation("bad_b", 10.0, 0.0),
        fc.create_equation("extrap", 10.0, -5.0, t_min=100, t_max=110),
        fc.create_equation("quad", 16.0, -4.5, 0.08),
    ]
    return fc.compare_equations(ds, 0.0, 0.0, -1.8, eqs, species="X", environment="hybrid_v0.2.1")


def test_table_content_and_csv(comp):
    comparison = _comparison()
    table = comp.build_comparison_table(comparison, [False, True, True, False])
    assert list(table["Equation"]) == ["ok_eq", "bad_b", "extrap", "quad"]
    assert list(table["Type"]) == ["official", "custom", "custom", "official"]
    assert set(table["Temperature at estimated depth"]) == {comp.TEMPERATURE_NOT_CALCULATED}
    assert table.loc[1, "Status"] == "error" and table.loc[1, "Message / warnings"]
    assert math.isnan(table.loc[1, "Estimated depth (m)"])
    assert "outside valid range" in table.loc[2, "Message / warnings"]
    csv = comp.table_csv_bytes(table).decode("utf-8")
    assert csv.splitlines()[0].startswith("Equation,Type,Estimated depth (m)")
    assert "error" in csv and "Not currently calculated" in csv


@pytest.mark.parametrize("legend", ["Best position", "Below figure", "Hidden"])
def test_multi_equation_figure_and_all_exports(app, comp, legend):
    comparison = _comparison()
    fig = comp.plot_comparison(comparison, legend)
    try:
        ax_left, ax_right = fig.axes[:2]
        _handles, labels = ax_left.get_legend_handles_labels()
        assert len(labels) == len(comparison.outcomes) + 1  # one per equation + observed line
        assert any("(error)" in lab for lab in labels) and any("Observed" in lab for lab in labels)
        assert ax_left.yaxis_inverted() and ax_right.get_xlabel().startswith("Temperature")
        exports = app._export_figure_bytes(fig)
    finally:
        plt.close(fig)
    assert exports["png"].startswith(b"\x89PNG") and exports["pdf"].startswith(b"%PDF")
    assert b"<svg" in exports["svg"]
    # PNG is 300 dpi: width in pixels ~ inches * 300
    from PIL import Image

    width_px = Image.open(io.BytesIO(exports["png"])).size[0]
    assert width_px > 2000


def test_color_cycle_distinct_for_many_equations(comp):
    for n in (3, 12, 38):
        assert len(set(comp.color_cycle(n))) == n


def test_export_stem(app, comp):
    assert comp.comparison_export_stem("G. ruber", 4, app._safe_filename_part) == (
        "foramcalcipy_comparison_G__ruber_4eq"
    )
    assert comp.comparison_export_stem(None, 2, app._safe_filename_part) == "foramcalcipy_comparison_2eq"


# ---- end-to-end (AppTest) -------------------------------------------------

def _new_app_test():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(_APP_FILE), default_timeout=180)


def test_default_mode_standard_and_inputs_survive_mode_switch():
    at = _new_app_test().run()
    assert not at.exception
    assert at.session_state["interactive_mode"] == "Standard"
    at.number_input(key="in_latitude").set_value(12.5)
    at.text_input(key="in_species").set_value("G. ruber")
    at.run()
    at.session_state["interactive_mode"] = "Advanced"
    at.run()
    assert not at.exception
    assert at.number_input(key="in_latitude").value == 12.5
    at.session_state["interactive_mode"] = "Standard"
    at.run()
    assert at.number_input(key="in_latitude").value == 12.5
    assert at.text_input(key="in_species").value == "G. ruber"


def test_advanced_single_equation_matches_standard_and_warns_above_three():
    eq_name = "KimONeil1997_Inorganic"
    std = _new_app_test().run()
    std.button[0].click().run()
    assert not std.exception
    stored = std.session_state["interactive_result"]["result"]

    adv = _new_app_test().run()
    adv.session_state["interactive_mode"] = "Advanced"
    adv.run()
    adv.session_state["advanced_selected_keys"] = [eq_name]
    adv.run()
    adv.button(key="advanced_compare").click().run()
    assert not adv.exception and not adv.error
    outcome = adv.session_state["comparison_result"]["comparison"].outcomes[0]
    assert outcome.equation.eq_name == eq_name
    assert outcome.result.estimated_depth == stored.estimated_depth or (
        math.isnan(outcome.result.estimated_depth) and math.isnan(stored.estimated_depth)
    )
    assert outcome.result.to_record().keys() == stored.to_record().keys()
    assert not any("More than three" in w.value for w in adv.warning)

    adv.session_state["advanced_selected_keys"] = [r.eq_name for r in fc.load_equation_catalog()[:4]]
    adv.run()
    assert any("More than three equations are selected" in w.value for w in adv.warning)
    adv.button(key="advanced_compare").click().run()  # warning is non-blocking
    assert len(adv.session_state["comparison_result"]["comparison"].outcomes) == 4


def test_missing_environmental_data_reports_error_not_crash():
    at = _new_app_test().run()
    at.session_state["interactive_mode"] = "Advanced"
    at.run()
    at.session_state["advanced_selected_keys"] = ["KimONeil1997_Inorganic"]
    at.number_input(key="in_d18o_c").set_value(50.0)  # far outside any predicted profile
    at.run()
    at.button(key="advanced_compare").click().run()
    assert not at.exception
    outcome = at.session_state["comparison_result"]["comparison"].outcomes[0]
    assert outcome.status == "extrapolation rejected" and math.isnan(outcome.result.estimated_depth)


def _advanced_app(species: str = ""):
    at = _new_app_test().run()
    if species:
        at.text_input(key="in_species").set_value(species)
    at.session_state["interactive_mode"] = "Advanced"
    return at.run()


def test_advanced_multiselect_lists_all_official_regardless_of_species():
    everything = {r.eq_name for r in fc.load_equation_catalog()}
    for species in ("", "G. ruber", "zzz"):
        at = _advanced_app(species)
        assert not at.exception
        assert not [c for c in at.checkbox if "Show all" in (c.label or "")]
        ms = at.multiselect(key="advanced_selected_keys")
        assert set(ms.options) == everything


def test_standard_and_advanced_show_identical_labels():
    std = _new_app_test().run()
    std_labels = list(std.selectbox(key="in_equation").options)
    adv = _advanced_app()
    adv_labels = list(adv.multiselect(key="advanced_selected_keys").options)
    assert sorted(std_labels) == sorted(adv_labels)
    assert not any("(official)" in label or "--" in label for label in adv_labels)


def test_custom_equation_selectable_and_labelled_in_advanced():
    at = _advanced_app()
    at.text_input(key="cust_name").set_value("My_Custom")
    at.button(key="cust_add").click().run()
    assert not at.exception
    ms = at.multiselect(key="advanced_selected_keys")
    custom_labels = [o for o in ms.options if "custom" in o and "My_Custom" in o]
    assert len(custom_labels) == 1
    ms.select(custom_labels[0]).run()
    assert "custom:1" in at.session_state["advanced_selected_keys"]


def test_custom_form_precedes_d18o_corr_and_warning_is_accurate():
    at = _advanced_app()
    labels = [e.label for e in at.expander]
    assert labels.index("Add a custom equation") < labels.index("Advanced: d18o_corr")
    warns = [w.value for w in at.warning if "Isotopic correction" in w.value]
    assert len(warns) == 1
    text = warns[0]
    assert "VPDB" in text and "optional" in text.lower()
    assert "vpdb_corr" in text and "not automatically applied" in text
    assert "mandatory" not in text.lower() and "must" not in text.lower()
    # Standard mode: no such warning, d18o_corr control unchanged
    std = _new_app_test().run()
    assert not [w for w in std.warning if "Isotopic correction" in w.value]
    assert std.number_input(key="in_d18o_corr").value == 0.0
