"""Advanced equation-comparison mode (presentation layer only).

Everything scientific is delegated to the public `foramcalcipy` API:
`foramcalcipy.compare_equations` (one environmental-profile retrieval shared
by all equations, then the same per-equation procedure used by
`estimate_calcification_depth`), `foramcalcipy.create_equation` and the
custom-equation JSON helpers. This module only handles equation selection,
session state, the comparative figure, the results table and exports.

Species handling: the entered species is matched (trimmed, case-insensitive)
against each equation's ``source`` field **only** to filter/pre-select and
label options in the UI. It is not a species-to-equation mapping and never
influences a calculation; any equation can be selected manually.

``estimated_temperature`` is not calculated by the library (see
``foramcalcipy.core``), so the table reports "Not currently calculated".
"""

from __future__ import annotations

import math
from typing import Callable, MutableMapping, Sequence

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import foramcalcipy as fc
from foramcalcipy.compare import STATUS_OK

SOURCE_MATCH_LABEL = "Source matches selected species"
SOURCE_OTHER_LABEL = "Other or unspecified source"
TEMPERATURE_NOT_CALCULATED = "Not currently calculated"
MANY_EQUATIONS_WARNING = (
    "More than three equations are selected. The comparative figure may become "
    "difficult to interpret. Consider reducing the number of displayed equations."
)
VPDB_CORR_WARNING = (
    "Each equation's vpdb_corr is applied automatically, once, to the VSMOW seawater d18O "
    "(k = -vpdb_corr) before the equation is evaluated. A custom equation with the default "
    "vpdb_corr = 0 receives the water unshifted. Ensure that the coefficients use "
    "consistent reference conventions."
)
LEGEND_MODES = ("Best position", "Below figure", "Hidden")
MANY_EQUATIONS_THRESHOLD = 3

CUSTOM_STATE_KEY = "custom_equations"  # dict: "custom:<n>" -> EquationRecord
_CUSTOM_COUNTER_KEY = "custom_equations_counter"
_SELECTION_KEY = "advanced_selected_keys"
_DEFAULT_SPECIES_KEY = "advanced_default_species"


# --------------------------------------------------------------------------
# Species matching / option labels (UI filtering only)
# --------------------------------------------------------------------------

def normalize_text(text: "str | None") -> str:
    return " ".join((text or "").lower().split())


def source_matches_species(record: fc.EquationRecord, species: "str | None") -> bool:
    """True when the normalized ``source`` and species text overlap.

    Used exclusively to filter, pre-select and label options in the UI.
    """
    sp = normalize_text(species)
    src = normalize_text(record.source)
    if not sp or not src:
        return False
    return sp in src or src in sp


def equation_display_label(record: fc.EquationRecord, *, is_custom: bool = False) -> str:
    """Short label shared by Standard and Advanced selectors.

    Official equations show their catalog identifier (``eq_name``) unchanged;
    custom equations are suffixed so they stay identifiable.
    """
    return f"{record.eq_name} (custom)" if is_custom else record.eq_name


def equation_label(record: fc.EquationRecord, species: "str | None", *, is_custom: bool) -> str:
    match = SOURCE_MATCH_LABEL if source_matches_species(record, species) else SOURCE_OTHER_LABEL
    kind = "custom" if is_custom else "official"
    detail = " | ".join(p for p in (record.reference, record.source.strip()) if p)
    return f"{record.eq_name} ({kind}) -- {detail} [{match}]" if detail else (
        f"{record.eq_name} ({kind}) [{match}]"
    )


# --------------------------------------------------------------------------
# Custom equations in session state (session-only, never persisted)
# --------------------------------------------------------------------------

def validate_custom_domain(record: fc.EquationRecord) -> None:
    """UI-level domain guard for caller-defined equations.

    `create_equation` deliberately accepts ``b == 0``; evaluating such a
    linear equation raises, and a quadratic with ``c == 0`` would divide by
    zero silently in NumPy. Both are rejected up front here.
    """
    if record.c is None and record.b == 0:
        raise fc.InvalidEquationError("Linear equation: coefficient 'b' must not be zero.")
    if record.c is not None:
        if record.c == 0:
            raise fc.InvalidEquationError(
                "Quadratic equation: coefficient 'c' must not be zero "
                "(leave 'c' empty to define a linear equation)."
            )
        if record.b == 0 and record.a == 0:
            raise fc.InvalidEquationError("Quadratic equation: 'a' and 'b' must not both be zero.")


def _taken_names(state: MutableMapping, official_names: Sequence[str]) -> set:
    names = {n.strip().lower() for n in official_names}
    names.update(r.eq_name.strip().lower() for r in state.get(CUSTOM_STATE_KEY, {}).values())
    return names


def _next_key(state: MutableMapping) -> str:
    n = int(state.get(_CUSTOM_COUNTER_KEY, 0)) + 1
    state[_CUSTOM_COUNTER_KEY] = n
    return f"custom:{n}"


def add_custom_equations(
    state: MutableMapping, records: Sequence[fc.EquationRecord], official_names: Sequence[str],
) -> list:
    """Atomically add validated records to ``state``; returns the new keys.

    Raises `InvalidEquationError` (and adds nothing) on a domain problem or
    on a name that collides with an official or existing custom equation.
    """
    taken = _taken_names(state, official_names)
    for record in records:
        validate_custom_domain(record)
        key = record.eq_name.strip().lower()
        if key in taken:
            raise fc.InvalidEquationError(
                f"An equation named '{record.eq_name}' already exists (official or custom)."
            )
        taken.add(key)
    store = dict(state.get(CUSTOM_STATE_KEY, {}))
    keys = []
    for record in records:
        key = _next_key(state)
        store[key] = record
        keys.append(key)
    state[CUSTOM_STATE_KEY] = store
    return keys


def remove_custom_equation(state: MutableMapping, key: str) -> None:
    store = dict(state.get(CUSTOM_STATE_KEY, {}))
    store.pop(key, None)
    state[CUSTOM_STATE_KEY] = store
    if key in state.get(_SELECTION_KEY, []):
        state[_SELECTION_KEY] = [k for k in state[_SELECTION_KEY] if k != key]


def import_custom_equations_json(
    state: MutableMapping, payload: "str | bytes", official_names: Sequence[str],
) -> list:
    """Parse (via the library's validated schema) and add atomically."""
    return add_custom_equations(state, fc.equations_from_json(payload), official_names)


def export_custom_equations_json(state: MutableMapping) -> str:
    return fc.equations_to_json(list(state.get(CUSTOM_STATE_KEY, {}).values()))


# --------------------------------------------------------------------------
# Options / selection
# --------------------------------------------------------------------------

def build_options(
    catalog: Sequence[fc.EquationRecord],
    custom: "dict[str, fc.EquationRecord]",
) -> "dict[str, tuple[fc.EquationRecord, bool]]":
    """Ordered ``{stable key: (record, is_custom)}``.

    Official keys are ``eq_name``; custom keys are ``custom:<n>``. Every
    official equation is always offered (independent of species), followed
    by any custom equations.
    """
    options: dict = {r.eq_name: (r, False) for r in sorted(catalog, key=lambda r: r.eq_name)}
    for key, record in custom.items():
        options[key] = (record, True)
    return options


def default_selection(catalog: Sequence[fc.EquationRecord], species: "str | None") -> list:
    return [r.eq_name for r in sorted(catalog, key=lambda r: r.eq_name)
            if source_matches_species(r, species)]


def sync_default_selection(
    state: MutableMapping, catalog: Sequence[fc.EquationRecord], species: "str | None",
) -> None:
    """Pre-select source-matching equations when the species text changes
    (and on first use); otherwise leave the user's selection untouched."""
    norm = normalize_text(species)
    if _SELECTION_KEY not in state or state.get(_DEFAULT_SPECIES_KEY) != norm:
        state[_DEFAULT_SPECIES_KEY] = norm
        state[_SELECTION_KEY] = default_selection(catalog, species)


# --------------------------------------------------------------------------
# Results table
# --------------------------------------------------------------------------

def build_comparison_table(
    comparison: "fc.ComparisonResult", is_custom_flags: Sequence[bool],
) -> pd.DataFrame:
    rows = []
    for outcome, is_custom in zip(comparison.outcomes, is_custom_flags):
        eq = outcome.equation
        name = eq.eq_name if eq is not None else str(outcome.requested)
        depth = outcome.result.estimated_depth if outcome.result is not None else float("nan")
        rows.append({
            "Equation": name,
            "Type": "custom" if is_custom else "official",
            "Estimated depth (m)": depth,
            "Temperature at estimated depth": TEMPERATURE_NOT_CALCULATED,
            "d18o_c used (permil)": comparison.observed_d18o_c,
            "Seawater adjustment k (permil)": outcome.result.water_correction if outcome.result is not None else float("nan"),
            "Adjustment source": outcome.result.water_correction_source if outcome.result is not None else "",
            "Status": outcome.status,
            "Message / warnings": outcome.message,
        })
    return pd.DataFrame(rows)


def table_csv_bytes(table: pd.DataFrame) -> bytes:
    return table.to_csv(index=False).encode("utf-8")


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------

def color_cycle(n: int) -> list:
    """Distinct colors: tab10 up to 10, tab20 up to 20, turbo beyond."""
    if n <= 10:
        cmap = plt.get_cmap("tab10")
        return [cmap(i) for i in range(n)]
    if n <= 20:
        cmap = plt.get_cmap("tab20")
        return [cmap(i) for i in range(n)]
    cmap = plt.get_cmap("turbo")
    return [cmap(i / max(n - 1, 1)) for i in range(n)]


def plot_comparison(comparison: "fc.ComparisonResult", legend_mode: str = LEGEND_MODES[0]) -> plt.Figure:
    """Two-panel comparative figure (same structure as the Standard figure).

    Visualization of already-computed results only. Left: predicted d18o_c
    per equation, shared observed line, estimated depth markers; results that
    were rejected/failed are drawn dashed or listed with their status. Right:
    the unchanged environmental temperature profile.
    """
    profile = comparison.profile
    n = len(comparison.outcomes)
    fig, (ax_d18o, ax_temp) = plt.subplots(1, 2, figsize=(11 if legend_mode != "Below figure" else 9, 5.5), sharey=True)

    for outcome, color in zip(comparison.outcomes, color_cycle(n)):
        eq = outcome.equation
        name = eq.eq_name if eq is not None else str(outcome.requested)
        result = outcome.result
        if result is None:
            ax_d18o.plot([], [], color=color, linestyle=":", label=f"{name} (error)")
            continue
        ok = outcome.status == STATUS_OK
        label = name if ok else f"{name} ({outcome.status})"
        ax_d18o.plot(
            result.predicted_profile.d18o_c_predicted, profile.depth,
            marker="o", markersize=3, color=color, linestyle="-" if ok else "--", label=label,
        )
        if ok and not math.isnan(result.estimated_depth):
            ax_d18o.plot(
                comparison.observed_d18o_c, result.estimated_depth, "o", color=color,
                markersize=9, markeredgecolor="black", zorder=5,
            )
            ax_d18o.axhline(result.estimated_depth, color=color, linestyle=":", linewidth=1.0, alpha=0.7)

    ax_d18o.axvline(
        comparison.observed_d18o_c, color="tab:red", linestyle="--", linewidth=1.2,
        label=f"Observed d18o_c used ({comparison.observed_d18o_c:.3f})",
    )
    ax_d18o.invert_yaxis()  # depth increases downward
    ax_d18o.set_xlabel("d18o_c predicted (permil)")
    ax_d18o.set_ylabel("Depth (m)")
    ax_d18o.grid(alpha=0.3)
    if legend_mode == "Best position":
        ax_d18o.legend(fontsize=7, loc="best")
    elif legend_mode == "Below figure":
        handles, labels = ax_d18o.get_legend_handles_labels()
        fig.legend(handles, labels, fontsize=7, loc="lower center", ncol=min(3, max(1, len(labels))))

    ax_temp.plot(profile.temperature, profile.depth, marker="o", markersize=3, color="tab:orange")
    ax_temp.set_xlabel("Temperature (degC, t_an)")
    ax_temp.grid(alpha=0.3)

    t_src = profile.temperature_source
    if profile.environment_source != fc.ENV_HYBRID and t_src is not None:
        fig.suptitle(
            f"d18O box: lat {profile.used_latitude:.2f}, lon {profile.used_longitude:.2f}  |  "
            f"T box: lat {t_src.cell_latitude:.3f}, lon {t_src.cell_longitude:.3f}", fontsize=10,
        )
    else:
        fig.suptitle(f"Used cell: lat {profile.used_latitude:.2f}, lon {profile.used_longitude:.2f}")
    if legend_mode == "Below figure":
        fig.tight_layout(rect=(0, 0.12 + 0.03 * (n // 3), 1, 1))
    else:
        fig.tight_layout()
    return fig


def comparison_export_stem(
    species: "str | None", n_equations: int, safe_part: Callable[[str], str],
) -> str:
    parts = ["foramcalcipy_comparison"]
    if species:
        parts.append(safe_part(str(species)))
    parts.append(f"{n_equations}eq")
    return "_".join(p for p in parts if p)


# --------------------------------------------------------------------------
# Streamlit rendering
# --------------------------------------------------------------------------

def render_custom_equation_form(catalog: "Sequence[fc.EquationRecord]") -> None:
    """Custom-equation form; the caller places it before the d18o_corr control."""
    official_names = [r.eq_name for r in catalog]
    with st.expander("Add a custom equation"):
        st.caption(
            "Temporary, session-only calibration evaluated by the same engine as the "
            "official equations. The official catalog is never modified."
        )
        st.warning(VPDB_CORR_WARNING)
        name = st.text_input("Equation name", key="cust_name")
        col_a, col_b = st.columns(2)
        author = col_a.text_input("Author (optional)", key="cust_author")
        reference = col_b.text_input("Reference (optional)", key="cust_reference")
        source = st.text_input("Applicable species / source (optional)", key="cust_source")
        form = st.radio("Formulation", ["Linear", "Quadratic"], horizontal=True, key="cust_form")
        if form == "Linear":
            st.latex(r"\delta^{18}O_c = \delta^{18}O_w + (T - a)/b")
        else:
            st.latex(r"c X^2 + b X + (a - T) = 0,\quad \delta^{18}O_c = \delta^{18}O_w + X")
            st.caption("Root selection is the backend's (smaller absolute value), as for official equations.")
        cols = st.columns(3)
        a = cols[0].number_input("a", value=16.1, format="%.6f", key="cust_a")
        b = cols[1].number_input("b", value=-4.64, format="%.6f", key="cust_b")
        c = cols[2].number_input("c (quadratic only)", value=0.09, format="%.6f", key="cust_c",
                                 disabled=form == "Linear")
        use_range = st.checkbox("Define temperature validity range (degC)", key="cust_range")
        t_min = t_max = None
        if use_range:
            rc = st.columns(2)
            t_min = rc[0].number_input("t_min", value=0.0, key="cust_tmin")
            t_max = rc[1].number_input("t_max", value=30.0, key="cust_tmax")
        vpdb_corr = st.number_input("vpdb_corr (positive magnitude; applied as k = -vpdb_corr to the water)", value=0.0, format="%.4f", key="cust_vpdb")
        convention = st.text_input(
            "Isotopic reference convention (free text, metadata only)", key="cust_convention",
        )
        if st.button("Add equation", key="cust_add"):
            ref = "; ".join(p.strip() for p in (author, reference) if p.strip())
            obs = f"Isotope convention: {convention.strip()}" if convention.strip() else ""
            try:
                record = fc.create_equation(
                    name, a, b, c if form == "Quadratic" else None,
                    t_min=t_min, t_max=t_max, vpdb_corr=vpdb_corr,
                    reference=ref, source=source, obs=obs,
                )
                add_custom_equations(st.session_state, [record], official_names)
            except fc.InvalidEquationError as exc:
                st.error(f"Custom equation rejected: {exc}")
            else:
                st.success(f"Added custom equation '{record.eq_name}'.")

        custom = st.session_state.get(CUSTOM_STATE_KEY, {})
        if custom:
            st.markdown("**Custom equations in this session**")
            for key, record in list(custom.items()):
                row = st.columns([5, 1])
                row[0].caption(f"{record.eq_name} ({'quadratic' if record.c is not None else 'linear'})")
                if row[1].button("Remove", key=f"cust_remove_{key}"):
                    remove_custom_equation(st.session_state, key)
                    st.rerun()
            st.download_button(
                "Export custom equations (JSON)",
                data=export_custom_equations_json(st.session_state),
                file_name="foramcalcipy_custom_equations.json",
                mime="application/json", key="cust_export",
            )
        upload_gen = st.session_state.get("cust_upload_gen", 0)
        uploaded = st.file_uploader(
            "Import custom equations (JSON)", type=["json"], key=f"cust_upload_{upload_gen}",
        )
        if uploaded is not None:
            try:
                keys = import_custom_equations_json(st.session_state, uploaded.getvalue(), official_names)
            except (fc.InvalidEquationError, UnicodeDecodeError) as exc:
                st.error(f"Import rejected (nothing was imported): {exc}")
            else:
                st.session_state["cust_upload_gen"] = upload_gen + 1
                st.session_state["cust_import_msg"] = f"Imported {len(keys)} custom equation(s)."
                st.rerun()
        msg = st.session_state.pop("cust_import_msg", None)
        if msg:
            st.success(msg)


def render_advanced_mode(
    catalog: "tuple[fc.EquationRecord, ...]",
    *,
    dataset_loader: Callable,
    inputs: dict,
    expected_errors: tuple,
    export_bytes: Callable[[plt.Figure], "dict[str, bytes]"],
    export_formats: Sequence,
    safe_part: Callable[[str], str],
) -> None:
    """Advanced (multi-equation) mode. ``inputs`` carries the shared values
    (latitude, longitude, d18o_c, d18o_corr, species) from the Interactive tab."""
    species = inputs["species"]
    official_names = [r.eq_name for r in catalog]
    custom = st.session_state.get(CUSTOM_STATE_KEY, {})
    sync_default_selection(st.session_state, catalog, species)
    options = build_options(catalog, custom)
    selected_now = [k for k in st.session_state.get(_SELECTION_KEY, []) if k in options]
    st.session_state[_SELECTION_KEY] = selected_now

    selected = st.multiselect(
        "Equations to compare (type to search by name)",
        list(options), key=_SELECTION_KEY,
        format_func=lambda k: equation_display_label(options[k][0], is_custom=options[k][1]),
    )
    if len(selected) > MANY_EQUATIONS_THRESHOLD:
        st.warning(MANY_EQUATIONS_WARNING)

    legend_mode = st.selectbox("Legend", LEGEND_MODES, key="advanced_legend")

    if st.button("Compare equations", type="primary", width="stretch", key="advanced_compare"):
        if not selected:
            st.warning("Select at least one equation.")
        else:
            entries = [(k, options[k][1]) for k in selected]
            try:
                comparison = fc.compare_equations(
                    dataset_loader(inputs.get("environment")), inputs["latitude"], inputs["longitude"], inputs["d18o_c"],
                    [options[k][0] for k in selected],
                    species=species or None, d18o_corr=inputs["d18o_corr"],
                    water_correction=inputs.get("water_correction"),
                    inversion_method=inputs.get("inversion_method", "depth_ordered"),
                    depth_selection=inputs.get("depth_selection", "none"),
                    environment=inputs.get("environment"),
                )
            except (*expected_errors, FileNotFoundError) as exc:
                st.session_state.pop("comparison_result", None)
                st.error(f"Could not compute the comparison: {exc}")
            else:
                st.session_state["comparison_result"] = {
                    "comparison": comparison,
                    "is_custom": [c for _k, c in entries],
                    "species": species or None,
                    "exports": {},
                }

    stored = st.session_state.get("comparison_result")
    if stored is None:
        return
    comparison = stored["comparison"]

    st.markdown("### Comparison")
    fig = plot_comparison(comparison, legend_mode)  # visualization only
    try:
        if legend_mode not in stored["exports"]:
            stored["exports"][legend_mode] = export_bytes(fig)
        st.pyplot(fig)
    finally:
        plt.close(fig)
    exports = stored["exports"][legend_mode]

    stem = comparison_export_stem(stored["species"], len(comparison.outcomes), safe_part)
    cols = st.columns(len(export_formats))
    for col, (label, ext, mime, _kw) in zip(cols, export_formats):
        col.download_button(
            f"Download figure: {label}", data=exports[ext], file_name=f"{stem}.{ext}",
            mime=mime, key=f"download_comparison_{ext}", width="stretch",
        )

    table = build_comparison_table(comparison, stored["is_custom"])
    st.markdown("### Comparative results")
    st.dataframe(table, width="stretch", hide_index=True)
    st.download_button(
        "Download comparison table (CSV)", data=table_csv_bytes(table),
        file_name=f"{stem}.csv", mime="text/csv", key="download_comparison_csv",
    )
