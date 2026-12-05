"""ForamCalcipy -- first functional web interface (Streamlit).

This app is a thin client of the `foramcalcipy` public API only. It must not, and does not, implement any scientific logic: no
equation evaluation, no nearest-valid-cell search, no distance calculation,
no vertical interpolation, no `d18o_corr` application, and no
`Calcipy_kwargs` parsing. Every scientific step is delegated to
`foramcalcipy.estimate_calcification_depth` (interactive mode) or
`foramcalcipy.estimate_batch` (batch mode) -- the exact same functions used
by direct library callers.

Three tabs are offered:

1. Interactive: one observation at a time, with a profile plot.
2. Batch Excel: upload a table, validate it, process it, download results.
3. Documentation: renders the plain-Markdown docs under `docs/` (see
   `app/documentation.py`) -- no scientific logic, purely presentational.

Caching (`st.cache_resource` for the runtime dataset, `st.cache_data` for
the equation catalog) is used only to avoid repeatedly reopening the NetCDF
file/re-parsing the CSV on every Streamlit rerun -- no caching is
introduced inside the scientific library itself.

Run with::

    streamlit run app/foramcalcipy_app.py

This module is visual/branding only (hero header, layout, spacing). No function
listed above was changed to produce this layer.
"""

from __future__ import annotations

import base64
import io
import math
import sys
import tempfile
import uuid
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import foramcalcipy as fc

# `documentation.py` lives alongside this file in app/. Explicitly ensure
# this file's own directory is importable (not assumed from sys.path[0])
# so the import works both under `streamlit run app/foramcalcipy_app.py`
# and when this module is loaded directly via importlib, e.g. by
# tests/test_app_helpers.py.
_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from comparison import (  # noqa: E402
    equation_display_label,
    render_advanced_mode,
    render_custom_equation_form,
)
from documentation import render_documentation_tab  # noqa: E402

# Exceptions expected from normal, incorrect user input -- translated into a
# clear `st.error` message rather than a traceback. `CoordinateError`,
# `RuntimeDatasetError`, and `EquationNotFoundError` are ValueError/KeyError
# subclasses (see foramcalcipy.data/.equations), listed explicitly for
# clarity. An exception outside this set is a programming error and is left
# to propagate -- no broad `except
# Exception` is used anywhere in this module.
D18O_CORR_WARNING = (
    "**Isotopic correction (optional):** The environmental d18o_w is the GISS value on the "
    "VSMOW scale; each equation's own `vpdb_corr` (catalog) is applied automatically, once, "
    "to the water as k = -vpdb_corr. d18o_corr is a separate, additional correction to the "
    "measured carbonate: apply it only when scientifically justified and consistent with the "
    "isotopic convention of each selected calibration equation."
)

_EXPECTED_INPUT_ERRORS = (
    ValueError,
    KeyError,
    ZeroDivisionError,
)

# Errors expected specifically from reading an uploaded file as an Excel
# workbook (a corrupt file, or one that isn't actually an .xlsx).
_EXPECTED_EXCEL_READ_ERRORS = (ValueError, KeyError, zipfile.BadZipFile)


def _project_root() -> Path:
    """Repository root, resolved from this file's own location (never the
    current working directory)."""
    return Path(__file__).resolve().parents[1]


# --- Branding assets ---------------------------------------------------
# Resolved from this file's own location, never the current working
# directory. Purely visual: no
# scientific data lives under app/assets/.
APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"
_HERO_BACKGROUND_FILENAME = "background_foramcalcipy.jpg"
_LOGO_FILENAME = "ForamCalcipy_logo.png"


@st.cache_resource(show_spinner=False)
def _asset_data_uri(filename: str, mime: str) -> str | None:
    """Base64 data-URI for an image under ``ASSETS_DIR``, or None if missing.

    A local file path is not reachable by the browser's CSS/HTML, so the
    hero banner (a CSS background-image) and the overlaid logo are embedded
    inline instead. Cached so the file is read/encoded once per process,
    not on every Streamlit rerun. Missing assets degrade gracefully (no
    hero/logo) rather than crashing the app.
    """
    path = ASSETS_DIR / filename
    if not path.is_file():
        return None
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _inject_base_css() -> None:
    """Small, scoped CSS for the hero header and input-widget styling.

    Purely cosmetic (colors, borders, spacing) -- it does not touch widget
    behavior, values, or labels. The hero rules target our own
    ``.foramcalcipy-*`` classes; the input rules target Streamlit's public
    ``data-testid``/``data-baseweb`` attributes (the standard, documented
    styling hooks for these widgets), never generated/hashed class names, so
    this stays reasonably stable across Streamlit versions.
    """
    st.markdown(
        """
        <style>
        .foramcalcipy-hero {
            position: relative;
            height: 190px;
            border-radius: 16px;
            background-size: cover;
            background-position: center;
            display: flex;
            align-items: flex-start;
            justify-content: flex-start;
            overflow: hidden;
            box-sizing: border-box;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
        }
        /* Rounded, softly translucent badge behind the logo -- avoids the
         * previous "poster glued in the middle" look and keeps the logo
         * integrated with the banner instead of floating on top of it. */
        .foramcalcipy-logo-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 140px;
            height: 140px;
            padding: 0;
            border-radius: 50%;
            overflow: hidden;
            background: rgba(255, 255, 255, 0.18);
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.22);
        }
        .foramcalcipy-hero img.foramcalcipy-logo {
            width: 100%;
            height: 100%;
            max-height: none;
            object-fit: cover;
            display: block;
            border-radius: 50%;
            filter: drop-shadow(0 1px 4px rgba(0, 0, 0, 0.35));
        }
        @media (max-width: 640px) {
            .foramcalcipy-hero {
                height: 140px;
                padding: 0.85rem 1rem;
            }

            .foramcalcipy-logo-badge {
                width: 96px;
                height: 96px;
                padding: 0;
                border-radius: 50%;
            }

            .foramcalcipy-hero img.foramcalcipy-logo {
                width: 100%;
                height: 100%;
                max-height: none;
                object-fit: cover;
                border-radius: 50%;
            }
        }

        /* --- Input widgets: contrast/legibility refinement only ---------
         * Applies to st.number_input / st.text_input / st.text_area /
         * st.selectbox / st.file_uploader. Colors, borders and radius only
         * -- no widget logic, values, or labels are affected.
         */
        div[data-testid="stTextInput"] input,
        div[data-testid="stNumberInput"] input,
        div[data-testid="stTextArea"] textarea {
            background-color: #f2f7fa;
            color: #16232b;
            border: 1px solid #c7d6de;
            border-radius: 8px;
            padding: 0.45rem 0.65rem;
            transition: border-color 0.15s ease, box-shadow 0.15s ease,
                background-color 0.15s ease;
        }
        div[data-testid="stTextInput"] input::placeholder,
        div[data-testid="stTextArea"] textarea::placeholder {
            color: #6b8494;
        }
        div[data-testid="stTextInput"] input:hover,
        div[data-testid="stNumberInput"] input:hover,
        div[data-testid="stTextArea"] textarea:hover {
            border-color: #8fb4c4;
            background-color: #eef4f7;
        }
        div[data-testid="stTextInput"] input:focus,
        div[data-testid="stNumberInput"] input:focus,
        div[data-testid="stTextArea"] textarea:focus {
            border-color: #1b7f8b;
            box-shadow: 0 0 0 2px rgba(27, 127, 139, 0.18);
            background-color: #ffffff;
            outline: none;
        }

        /* Selectbox: styles the BaseWeb control that wraps the real input */
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            background-color: #f2f7fa;
            border: 1px solid #c7d6de;
            border-radius: 8px;
            color: #16232b;
            transition: border-color 0.15s ease, box-shadow 0.15s ease,
                background-color 0.15s ease;
        }
        div[data-testid="stSelectbox"] div[data-baseweb="select"]:hover > div {
            border-color: #8fb4c4;
            background-color: #eef4f7;
        }
        div[data-testid="stSelectbox"] div[data-baseweb="select"][aria-expanded="true"] > div {
            border-color: #1b7f8b;
            box-shadow: 0 0 0 2px rgba(27, 127, 139, 0.18);
            background-color: #ffffff;
        }

        /* File uploader dropzone (batch tab) */
        section[data-testid="stFileUploaderDropzone"],
        div[data-testid="stFileUploaderDropzone"] {
            background-color: #f2f7fa;
            border: 1px dashed #b7cbd6;
            border-radius: 10px;
            transition: border-color 0.15s ease, background-color 0.15s ease;
        }
        section[data-testid="stFileUploaderDropzone"]:hover,
        div[data-testid="stFileUploaderDropzone"]:hover {
            border-color: #1b7f8b;
            background-color: #eef4f7;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_hero_header() -> None:
    """Render the branding hero: background band + overlaid logo.

    Falls back to a plain text title when either asset is unavailable, so
    the app still runs cleanly without app/assets/ present.
    """
    background_uri = _asset_data_uri(_HERO_BACKGROUND_FILENAME, "image/jpeg")
    logo_uri = _asset_data_uri(_LOGO_FILENAME, "image/png")

    if background_uri is None:
        st.title("ForamCalcipy")
        if logo_uri is not None:
            st.image(logo_uri, width=220)
        return

    # A subtle dark overlay (layered above the photo, below the logo) keeps
    # the logo legible regardless of the background image's own contrast.
    overlay = "linear-gradient(180deg, rgba(0,0,0,0.35), rgba(0,0,0,0.15))"
    # The logo sits in a small rounded, translucent badge anchored to the
    # top-left of the banner (via .foramcalcipy-hero's flex-start alignment)
    # instead of a large centered block -- integrated branding rather than a
    # poster glued in the middle of the hero.
    logo_html = (
        f'<div class="foramcalcipy-logo-badge">'
        f'<img class="foramcalcipy-logo" src="{logo_uri}" alt="ForamCalcipy" />'
        f'</div>'
        if logo_uri is not None
        else ""
    )
    st.markdown(
        f"""
        <div class="foramcalcipy-hero"
             style="background-image: {overlay}, url('{background_uri}');">
            {logo_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading runtime dataset...")
def _load_dataset():
    """Load the runtime dataset once per Streamlit session/process.

    A thin cached call to `foramcalcipy.load_runtime_dataset` -- no dataset
    logic lives here.
    """
    return fc.load_runtime_dataset()


def _dataset_for(environment=None):
    """Dataset argument for a library call: the cached runtime dataset only for the
    explicit hybrid source; ``None`` otherwise (the native source reads the
    original GISS, WOA23 and ETOPO products and never opens the hybrid NetCDF)."""
    return _load_dataset() if environment == fc.ENV_HYBRID else None


@st.cache_data(show_spinner="Loading equation catalog...")
def _load_catalog() -> "tuple[fc.EquationRecord, ...]":
    """Load the packaged equation catalog once per Streamlit session.

    A thin cached call to `foramcalcipy.load_equation_catalog` -- no catalog
    parsing lives here.
    """
    return fc.load_equation_catalog()


def _read_uploaded_excel(uploaded_file) -> pd.DataFrame:
    """Read an uploaded file through `foramcalcipy.read_input_excel`.

    `read_input_excel` only accepts a path, so the uploaded bytes are
    written to a temporary file first; the actual parsing is still done
    entirely by the library function, not reimplemented here.
    """
    tmp_path = Path(tempfile.gettempdir()) / f"foramcalcipy_upload_{uuid.uuid4().hex}.xlsx"
    tmp_path.write_bytes(uploaded_file.getvalue())
    try:
        return fc.read_input_excel(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _write_output_excel_bytes(dataframe: pd.DataFrame) -> bytes:
    """Serialize a result table through `foramcalcipy.write_output_excel`,
    returning bytes suitable for `st.download_button`."""
    tmp_path = Path(tempfile.gettempdir()) / f"foramcalcipy_result_{uuid.uuid4().hex}.xlsx"
    try:
        fc.write_output_excel(dataframe, tmp_path)
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


def _plot_profiles(result: "fc.CalcificationDepthResult") -> plt.Figure:
    """Plot the already-computed predicted d18o_c and temperature profiles.

    Pure visualization of `result.environmental_profile` /
    `result.predicted_profile` -- no new scientific calculation is
    performed here.
    """
    profile = result.environmental_profile
    predicted = result.predicted_profile

    fig, (ax_d18o, ax_temp) = plt.subplots(1, 2, figsize=(9, 5), sharey=True)

    ax_d18o.plot(
        predicted.d18o_c_predicted, profile.depth, marker="o", markersize=3,
        color="tab:blue", label="Predicted d18o_c",
    )
    ax_d18o.axvline(
        result.observed_d18o_c, color="tab:red", linestyle="--", linewidth=1.2,
        label=f"Observed d18o_c used ({result.observed_d18o_c:.3f})",
    )
    if not math.isnan(result.estimated_depth):
        ax_d18o.axhline(
            result.estimated_depth, color="tab:green", linestyle=":", linewidth=1.5,
            label=f"Estimated depth ({result.estimated_depth:.1f} m)",
        )
        ax_d18o.plot(
            result.observed_d18o_c, result.estimated_depth, "o", color="tab:green",
            markersize=8, zorder=5,
        )
    ax_d18o.invert_yaxis()  # depth increases downward
    ax_d18o.set_xlabel("d18o_c predicted (permil)")
    ax_d18o.set_ylabel("Depth (m)")
    ax_d18o.legend(fontsize=8, loc="best")
    ax_d18o.grid(alpha=0.3)

    ax_temp.plot(
        profile.temperature, profile.depth, marker="o", markersize=3, color="tab:orange",
    )
    ax_temp.set_xlabel("Temperature (degC, t_an)")
    ax_temp.grid(alpha=0.3)

    t_src = profile.temperature_source
    if profile.environment_source != fc.ENV_HYBRID and t_src is not None:
        title = (
            f"d18O box: lat {result.used_latitude:.2f}, lon {result.used_longitude:.2f}  |  "
            f"T box: lat {t_src.cell_latitude:.3f}, lon {t_src.cell_longitude:.3f}"
        )
    else:
        title = f"Used cell: lat {result.used_latitude:.2f}, lon {result.used_longitude:.2f}"
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


_FIGURE_EXPORT_FORMATS = (
    # (label, extension, MIME type, savefig kwargs)
    ("PNG (300 dpi)", "png", "image/png", {"dpi": 300}),
    ("PDF (vector)", "pdf", "application/pdf", {}),
    ("SVG (vector)", "svg", "image/svg+xml", {}),
)


def _safe_filename_part(text: str) -> str:
    """Reduce free text (species/equation id) to a filename-safe token."""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in text.strip()).strip("_")


def _figure_export_stem(result: "fc.CalcificationDepthResult") -> str:
    parts = ["foramcalcipy_profile"]
    if result.species:
        parts.append(_safe_filename_part(str(result.species)))
    parts.append(_safe_filename_part(result.equation.eq_name))
    return "_".join(p for p in parts if p)


def _export_figure_bytes(fig: plt.Figure) -> "dict[str, bytes]":
    """Render `fig` to PNG/PDF/SVG in memory (no files written)."""
    exports: dict[str, bytes] = {}
    for _label, ext, _mime, kwargs in _FIGURE_EXPORT_FORMATS:
        buffer = io.BytesIO()
        fig.savefig(buffer, format=ext, bbox_inches="tight", **kwargs)
        exports[ext] = buffer.getvalue()
    return exports


_ENVIRONMENT_LABELS = {
    fc.ENV_NATIVE: "Native: GISS 1deg d18O + WOA23 0.25deg temperature (default)",
    fc.ENV_HYBRID: "Hybrid dataset (historical configuration; pair with inversion_method='legacy')",
}


def _render_environment_options(key_prefix: str) -> str:
    """Execution-level environmental source (not Calcipy_kwargs); presentation only."""
    options = list(_ENVIRONMENT_LABELS)
    with st.expander("Advanced: environmental data source"):
        st.caption(
            "Native: each variable is read on its own grid (GISS d18O 1deg box, WOA23 0.25deg box "
            "containing the point); no averaging, no filling, no extrapolation; a box without data "
            "gives 'environmental data unavailable'. Hybrid: the combined dataset (nearest valid "
            "cell, gaps filled at build time). 'Environmental data status' describes data "
            "availability only, not the validity of the estimate."
        )
        choice = st.selectbox(
            "environment", options, index=options.index(fc.default_environment()),
            key=f"{key_prefix}_environment", format_func=lambda k: _ENVIRONMENT_LABELS[k],
        )
        if choice == fc.ENV_NATIVE and not fc.native_product_available():
            st.warning(
                "The native environmental data are not (all) installed (GISS d18O, WOA23 temperature, ETOPO 2022). "
                "Run `foramcalcipy-data install` (see docs/environment_data.md). Nothing falls back silently: "
                "choose the hybrid source explicitly or install them."
            )
    return choice


def _render_inversion_options(key_prefix: str) -> "tuple[str, str]":
    """Execution-level inversion options (not Calcipy_kwargs); presentation only."""
    with st.expander("Advanced: inversion options"):
        st.caption(
            "Default: depth-ordered inversion, which reports every mathematical "
            "solution and leaves the depth empty when there is more than one. "
            "A mathematical solution is not, by itself, a validated calcification depth. "
            "'legacy' is the original interp1d inversion. 'shallowest'/'deepest' are explicit, opt-in "
            "choices among isolated solutions (never flat intervals)."
        )
        method = st.selectbox(
            "inversion_method", list(fc.core.INVERSION_METHODS), key=f"{key_prefix}_inv_method",
        )
        selection = st.selectbox(
            "depth_selection", list(fc.core.DEPTH_SELECTIONS), key=f"{key_prefix}_inv_selection",
        )
    return method, selection


def render_interactive_tab(catalog: "tuple[fc.EquationRecord, ...]") -> None:
    st.subheader("Interactive calculation")
    st.caption(
        "Estimate the calcification depth for a single observation. The "
        "equation is chosen explicitly -- it is never inferred from Species."
    )
    mode = st.segmented_control(
        "Mode", ["Standard", "Advanced"], default="Standard", key="interactive_mode",
        help="Standard: one equation. Advanced: compare several equations "
             "(official and custom) for the same observation.",
    ) or "Standard"

    equation_names = sorted(record.eq_name for record in catalog)
    catalog_by_name = {record.eq_name: record for record in catalog}

    # Row 1: Latitude / Longitude
    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        latitude = st.number_input(
            "Latitude", min_value=-90.0, max_value=90.0, value=17.575, step=0.1, format="%.4f",
            key="in_latitude",
        )
    with row1_col2:
        longitude = st.number_input(
            "Longitude", min_value=-180.0, max_value=180.0, value=-65.37, step=0.1, format="%.4f",
            key="in_longitude",
        )

    # Row 2: measured d18o_c / Equation
    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        d18o_c = st.number_input(
            "d18o_c (VPDB) [permil], measured", value=1.86, step=0.01, format="%.4f",
            key="in_d18o_c",
        )
    with row2_col2:
        default_index = (
            equation_names.index("KimONeil1997_Inorganic")
            if "KimONeil1997_Inorganic" in equation_names
            else 0
        )
        if mode == "Standard":
            eq_name = st.selectbox(
                "Equation", equation_names, index=default_index, key="in_equation",
                format_func=lambda n: equation_display_label(catalog_by_name[n]),
            )
            eq_record = catalog_by_name[eq_name]
        else:
            st.caption("Advanced mode: choose the equations to compare below.")

    species = st.text_input(
        "Species (optional, metadata only -- does not select the equation)", value="",
        key="in_species",
    )

    # Equation metadata: informational, visually separated from the input
    # controls above -- not itself an input.
    if mode == "Standard":
        t_range = (
            f"{eq_record.t_min:g} to {eq_record.t_max:g} degC"
            if eq_record.t_min is not None and eq_record.t_max is not None
            else "not documented"
        )
        with st.container(border=True):
            st.caption(f"**Equation metadata -- {eq_record.eq_name}**")
            st.caption(f"Reference: {eq_record.reference or '(none)'}")
            st.caption(f"Validity range (T): {t_range}")
            if eq_record.obs:
                st.caption(f"Notes: {eq_record.obs}")

    if mode == "Advanced":
        render_custom_equation_form(catalog)

    with st.expander("Advanced: d18o_corr"):
        if mode == "Advanced":
            st.warning(D18O_CORR_WARNING)
        st.caption(
            "Optional, explicit correction added once to d18o_c before "
            "the depth estimate: d18o_c_used = d18o_c + d18o_corr. This "
            "is NOT vpdb_corr (applied automatically to the water, per equation) and is "
            "NOT a VPDB/VSMOW scale conversion."
        )
        d18o_corr = st.number_input(
            "d18o_corr", value=0.0, step=0.01, format="%.4f", key="in_d18o_corr",
        )

    with st.expander("Advanced: seawater adjustment"):
        st.caption(
            "By default each equation adjusts the VSMOW seawater d18O by its own catalog value "
            "(k = -vpdb_corr, added to the water). Set a value only to override it; 0 disables it."
        )
        water_correction = _render_water_adjustment("interactive")

    environment = _render_environment_options("interactive")
    inversion_method, depth_selection = _render_inversion_options("interactive")

    if mode == "Advanced":
        render_advanced_mode(
            catalog,
            dataset_loader=_dataset_for,
            inputs={
                "latitude": latitude, "longitude": longitude, "d18o_c": d18o_c,
                "d18o_corr": d18o_corr, "water_correction": water_correction, "species": species.strip(),
                "inversion_method": inversion_method, "depth_selection": depth_selection,
                "environment": environment,
            },
            expected_errors=_EXPECTED_INPUT_ERRORS,
            export_bytes=_export_figure_bytes,
            export_formats=_FIGURE_EXPORT_FORMATS,
            safe_part=_safe_filename_part,
        )
        return

    calculate_clicked = st.button(
        "Calculate calcification depth", type="primary", width="stretch",
    )

    if calculate_clicked:
        dataset = _dataset_for(environment)
        try:
            result = fc.estimate_calcification_depth(
                dataset,
                latitude,
                longitude,
                d18o_c,
                equation=eq_name,
                species=species.strip() or None,
                catalog=catalog,
                d18o_corr=d18o_corr,
                water_correction=water_correction,
                inversion_method=inversion_method,
                depth_selection=depth_selection,
                environment=environment,
            )
        except (*_EXPECTED_INPUT_ERRORS, FileNotFoundError) as exc:
            st.session_state.pop("interactive_result", None)
            st.error(f"Could not compute a calcification depth: {exc}")
            return

        # Keep the computed result (and the pre-rendered export files) across
        # Streamlit reruns, e.g. those triggered by a download button click,
        # so that downloading never recomputes the scientific result.
        fig = _plot_profiles(result)
        try:
            exports = _export_figure_bytes(fig)
        finally:
            plt.close(fig)
        st.session_state["interactive_result"] = {"result": result, "exports": exports}

    stored = st.session_state.get("interactive_result")
    if stored is not None:
        _render_interactive_result(stored["result"], stored["exports"])


def _environment_rows(result: "fc.CalcificationDepthResult") -> "list[dict]":
    """Presentation of the library's per-variable provenance (no recomputation)."""
    p = result.environmental_profile
    rows = [
        {"Field": "Environmental source", "Value": p.environment_source},
        {"Field": "Environmental data status (data availability, not validity)", "Value": p.environment_status},
    ]
    for label, rec in (("Temperature", p.temperature_source), ("d18O_w", p.d18o_source)):
        if rec is None:
            continue
        flags = ", ".join(f for f, on in (("edge cell", rec.edge_cell), ("fallback", rec.fallback_used)) if on)
        rows.append({
            "Field": f"{label} source box ({rec.resolution_deg:g} deg, {rec.method})",
            "Value": f"{rec.cell_latitude:.3f}, {rec.cell_longitude:.3f}; {rec.distance_nm:.1f} nm from its centre"
                     + (f"; {flags}" if flags else ""),
        })
    t = p.temperature_source
    if t is not None and t.candidates:
        rows.append({
            "Field": f"Temperature box tie ({t.n_candidates} equally near boxes; resolved by '{t.tie_resolution}')",
            "Value": "; ".join(
                f"{c.cell_latitude:.3f}, {c.cell_longitude:.3f}: {c.n_usable_levels} usable / "
                f"{c.n_admissible_levels} above seabed" + (" [selected]" if c.selected else "")
                + (" [excluded]" if c.excluded else "") for c in t.candidates),
        })
    deepest = "-" if math.isnan(p.deepest_usable_depth) else f"{p.deepest_usable_depth:.0f} m"
    rows.append({"Field": "Usable levels (T and d18O_w both present)",
                 "Value": f"{p.n_levels_usable} of {p.n_levels_total}; deepest {deepest}"})
    b = p.bathymetry
    if b is not None:
        if b.classification == "ocean":
            val = (f"{b.bottom_depth_m:.0f} m (ETOPO 2022, {b.sampling}); {p.n_levels_below_local_bottom} usable "
                   f"level(s) below it" + ("; polar: bed elevation does not establish open ocean" if b.ice_caution else ""))
            below = (not math.isnan(result.estimated_depth)) and result.estimated_depth > b.bottom_depth_m
            if below:
                val += "; the estimated depth lies below the local seabed"
        elif b.classification == "land":
            val = f"land (elevation {b.elevation_m:.0f} m, ETOPO 2022); levels cannot be assessed"
        else:
            val = "unavailable at this point"
        rows.append({"Field": "Local bathymetry (diagnostic only)", "Value": val})
    return rows


def _render_interactive_result(
    result: "fc.CalcificationDepthResult", exports: "dict[str, bytes]",
) -> None:
    st.markdown("### Results")
    depth_display = (
        f"{result.estimated_depth:.1f} m" if not math.isnan(result.estimated_depth)
        else ("Environmental data unavailable"
              if result.environmental_profile.environment_status in ("no_d18o", "no_temperature")
              else "Multiple solutions" if result.solution_status == "multiple"
              else "Flat interval" if result.solution_status == "flat_interval" else "N/A")
    )
    temperature_display = (
        "Not currently calculated" if result.estimated_temperature is None
        else f"{result.estimated_temperature:.2f} degC"
    )

    with st.container(border=True):
        metric_cols = st.columns(3)
        metric_cols[0].metric("Calcification Depth [m]", depth_display)
        metric_cols[1].metric("Equation used", result.equation.eq_name)
        metric_cols[2].metric("Calcification Temperature", temperature_display)

        summary_table = pd.DataFrame(
            [
                {"Field": "d18o_c measured (input, VPDB)", "Value": f"{result.d18o_c_measured:.4f}"},
                {"Field": "d18o_corr applied", "Value": f"{result.d18o_corr:.4f}"},
                {"Field": "d18o_c used (measured + d18o_corr)", "Value": f"{result.observed_d18o_c:.4f}"},
                {"Field": "Seawater d18O scale of the profile", "Value": result.environmental_profile.d18o_w_scale},
                {"Field": "Seawater adjustment k added to the water", "Value": f"{result.water_correction:+.4f} ({result.water_correction_source})"},
                {"Field": "Requested coordinates", "Value": f"{result.requested_latitude:.4f}, {result.requested_longitude:.4f}"},
                {"Field": "Used cell coordinates (legacy field; GISS box for the native source)", "Value": f"{result.used_latitude:.4f}, {result.used_longitude:.4f}"},
                {"Field": "Distance to used cell", "Value": f"{result.distance_nm:.1f} nm"},
                *_environment_rows(result),
                {"Field": "Near coast", "Value": "Yes" if result.is_coastal else "No"},
                {"Field": "Extrapolation rejected", "Value": "Yes" if result.was_extrapolated else "No"},
                {"Field": "Insufficient profile data", "Value": "Yes" if result.insufficient_data else "No"},
                {"Field": "Interpolation error", "Value": "Yes" if result.interpolation_error else "No"},
                {"Field": "Solution status (numerical, not a validity statement)", "Value": result.solution_status},
                {"Field": "Crossings [m]", "Value": "; ".join(f"{z:.1f}" for z in result.crossings) or "-"},
                {"Field": "Flat intervals [m]", "Value": "; ".join(f"{a:.1f}-{b:.1f}" for a, b in result.flat_intervals) or "-"},
                {"Field": "Tangent contact", "Value": "Yes" if result.tangent_touch else "No"},
                {"Field": "Boundary contact", "Value": "Yes" if result.boundary_touch else "No"},
                {"Field": "Surface flag (no solution; observed lighter than the whole profile, closest at the surface; depth undetermined)",
                 "Value": "Yes" if result.surface_flag else "No"},
            ]
        )
        st.table(summary_table.set_index("Field"))

    if result.diagnostics:
        st.markdown("**Diagnostics**")
        for message in result.diagnostics:
            st.write(f"- {message}")

    st.markdown("### Profile")
    fig = _plot_profiles(result)  # visualization only; no recomputation
    st.pyplot(fig)
    plt.close(fig)

    stem = _figure_export_stem(result)
    download_cols = st.columns(len(_FIGURE_EXPORT_FORMATS))
    for col, (label, ext, mime, _kwargs) in zip(download_cols, _FIGURE_EXPORT_FORMATS):
        col.download_button(
            f"Download figure: {label}",
            data=exports[ext],
            file_name=f"{stem}.{ext}",
            mime=mime,
            key=f"download_figure_{ext}",
            width="stretch",
        )


def _render_water_adjustment(prefix: str) -> "float | None":
    """Optional manual seawater adjustment. ``None`` (default) means "use each equation's own value"."""
    manual = st.checkbox(
        "Set the seawater d18O adjustment manually (replaces each equation's own value)",
        value=False, key=f"{prefix}_water_manual",
        help="Off (default): each equation uses its own catalog value, k = -vpdb_corr. "
             "On: the number below is ADDED to the VSMOW seawater d18O for every equation "
             "(0 = no adjustment, -0.20 = subtract 0.20 per mil).",
    )
    if not manual:
        return None
    return float(st.number_input(
        "Seawater adjustment k (per mil, added to the water)", value=0.0, step=0.01, format="%.4f",
        key=f"{prefix}_water_value",
    ))


def render_batch_tab() -> None:
    st.subheader("Batch Excel processing")
    st.caption(
        "Upload a table of sample x equation rows. Each row is processed "
        "independently through foramcalcipy.estimate_batch; a bad row is "
        "marked status='error' and never aborts the rest of the table."
    )

    template_path = _project_root() / "docs" / "foramcalcipy_input_template.xlsx"
    if template_path.exists():
        st.download_button(
            "Download input template",
            data=template_path.read_bytes(),
            file_name=template_path.name,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    else:
        st.warning(f"Input template not found at {template_path}.")

    uploaded_file = st.file_uploader("Upload batch input (.xlsx)", type=["xlsx"])
    if uploaded_file is None:
        return

    try:
        input_df = _read_uploaded_excel(uploaded_file)
    except _EXPECTED_EXCEL_READ_ERRORS as exc:
        st.error(f"Could not read the uploaded file as an Excel table: {exc}")
        return

    st.markdown(f"**{len(input_df)} row(s) loaded.**")
    st.dataframe(input_df.head(10))
    st.divider()

    try:
        validation = fc.validate_batch_input(input_df)
    except ValueError as exc:
        st.error(f"Structural problem with the input table: {exc}")
        return

    st.markdown(
        f"**Validation:** {validation.n_rows} row(s) checked, "
        f"{len(validation.row_issues)} row-level issue(s) found."
    )
    if validation.row_issues:
        issues_df = pd.DataFrame(
            [{"row_index": issue.row_index, "message": issue.message} for issue in validation.row_issues]
        )
        st.dataframe(issues_df)
        st.info(
            "Rows with issues will be processed and marked status='error' "
            "with their diagnostics -- the rest of the table can still run."
        )

    batch_environment = _render_environment_options("batch")
    batch_method, batch_selection = _render_inversion_options("batch")
    batch_water = _render_water_adjustment("batch")
    st.write("")
    if st.button("Process batch", type="primary", width="stretch"):
        dataset = _dataset_for(batch_environment)
        with st.spinner("Running estimate_batch..."):
            try:
                result_df = fc.estimate_batch(
                    input_df, dataset,
                    inversion_method=batch_method, depth_selection=batch_selection,
                    environment=batch_environment, water_correction=batch_water,
                )
            except FileNotFoundError as exc:
                st.session_state.pop("batch_result_df", None)
                st.error(f"Could not start the batch: {exc}")
                return
        st.session_state["batch_result_df"] = result_df

    result_df = st.session_state.get("batch_result_df")
    if result_df is None:
        return

    st.divider()
    st.markdown("### Results")
    n_total = len(result_df)
    n_ok = int((result_df["status"] == "ok").sum())
    n_error = int((result_df["status"] == "error").sum())
    n_extrapolated = int(result_df["was_extrapolated"].fillna(False).astype(bool).sum())

    with st.container(border=True):
        count_cols = st.columns(4)
        count_cols[0].metric("Total rows", n_total)
        count_cols[1].metric("status = ok", n_ok)
        count_cols[2].metric("status = error", n_error)
        count_cols[3].metric("Extrapolations rejected", n_extrapolated)

    st.dataframe(result_df.head(20))

    st.download_button(
        "Download processed Excel",
        data=_write_output_excel_bytes(result_df),
        file_name="foramcalcipy_batch_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def main() -> None:
    st.set_page_config(page_title="ForamCalcipy", layout="wide")
    _inject_base_css()
    _render_hero_header()
    st.caption(
        "Estimate planktonic foraminiferal calcification depth from measured "
        "calcite δ18O using the scientific routines implemented in the "
        "ForamCalcipy library."
    )

    catalog = _load_catalog()
    tab_interactive, tab_batch, tab_docs = st.tabs(
        ["Interactive", "Batch Excel", "Documentation"]
    )
    with tab_interactive:
        render_interactive_tab(catalog)
    with tab_batch:
        render_batch_tab()
    with tab_docs:
        render_documentation_tab(catalog)


if __name__ == "__main__":
    main()
