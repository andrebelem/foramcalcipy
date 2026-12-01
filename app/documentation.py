"""ForamCalcipy Streamlit frontend -- Documentation tab.

This module is visual/presentation only, exactly like the rest of
`app/foramcalcipy_app.py`: it renders the plain-Markdown documentation tree under
`docs/`. It performs **no scientific
calculation** of its own -- the one piece of "logic" here (looking up an
equation record in the "Equations & References" quick lookup) reuses the
same `EquationRecord` objects the Interactive tab already displays
metadata from; it does not evaluate or reinterpret anything.

Kept in its own file, separate from `app/foramcalcipy_app.py`, so adding
the Documentation entry does not touch the already-validated Interactive/
Batch Excel code paths (see task instructions, restriction 13).

Content lives in `docs/*.md` (see `docs/README.md`) so it stays a single
source of truth, reusable as-is by GitHub/MkDocs/ReadTheDocs later -- this
module only reads and renders it, never duplicates it.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

import foramcalcipy as fc

# Resolved from this file's own location, never the current working
# directory.
_APP_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _APP_DIR.parent
_DOCS_DIR = _PROJECT_ROOT / "docs"

_UNDER_DEVELOPMENT_NOTICE = (
    "_Documentation under development for this section. See `docs/README.md` "
    "for the current status of every documentation section._"
)


def _read_doc(filename: str) -> str:
    """Read one `docs/<filename>` file, or a stub notice if it is missing.

    Never raises -- a missing doc file degrades to a visible notice rather
    than crashing the Documentation tab.
    """
    path = _DOCS_DIR / filename
    if not path.is_file():
        return _UNDER_DEVELOPMENT_NOTICE
    text = path.read_text(encoding="utf-8").strip()
    return text or _UNDER_DEVELOPMENT_NOTICE


def _extract_readme_section(heading: str) -> str:
    """Extract the body of one ``## <heading>`` section from `docs/README.md`.

    Returns the "under development" notice if `docs/README.md` is missing
    or the heading is not found -- this module never assumes a section
    exists.
    """
    readme_path = _DOCS_DIR / "README.md"
    if not readme_path.is_file():
        return _UNDER_DEVELOPMENT_NOTICE

    lines = readme_path.read_text(encoding="utf-8").splitlines()
    target = f"## {heading}"
    start = None
    for index, line in enumerate(lines):
        if line.strip() == target:
            start = index + 1
            break
    if start is None:
        return _UNDER_DEVELOPMENT_NOTICE

    end = len(lines)
    for index in range(start, len(lines)):
        if lines[index].startswith("## "):
            end = index
            break

    body = "\n".join(lines[start:end]).strip()
    return body or _UNDER_DEVELOPMENT_NOTICE


def _render_overview() -> None:
    st.markdown(_extract_readme_section("Overview"))


def _render_getting_started() -> None:
    st.markdown(_read_doc("getting_started.md"))


def _render_scientific_method() -> None:
    st.markdown(_extract_readme_section("Scientific Method"))


def _render_equations(catalog: "tuple[fc.EquationRecord, ...]") -> None:
    st.caption(
        f"{len(catalog)} equation(s) currently in the packaged catalog "
        "(counted live from `foramcalcipy.load_equation_catalog()` -- not "
        "hardcoded)."
    )

    with st.expander("Quick lookup: one equation's metadata", expanded=False):
        names = sorted(record.eq_name for record in catalog)
        by_name = {record.eq_name: record for record in catalog}
        selected = st.selectbox("Equation", names, key="doc_equation_lookup")
        record = by_name[selected]
        eq_type = "Quadratic" if record.c is not None else "Linear"
        t_range = (
            f"{record.t_min:g} to {record.t_max:g} degC"
            if record.t_min is not None and record.t_max is not None
            else "Not documented in catalog"
        )
        st.write(
            {
                "eq_id": record.eq_id,
                "eq_name": record.eq_name,
                "species / material": record.source,
                "reference": record.reference,
                "type": eq_type,
                "a": record.a,
                "b": record.b,
                "c": record.c,
                "valid temperature range": t_range,
                "vpdb_corr (applied to the water as k = -vpdb_corr)": record.vpdb_corr,
                "notes": record.obs,
            }
        )

    st.markdown(_read_doc("equations.md"))


def _render_batch_input() -> None:
    st.markdown(_read_doc("batch_format.md"))


def _render_environment() -> None:
    st.markdown(_read_doc("environment.md"))
    st.markdown(_read_doc("environment_data.md"))


def _render_diagnostics() -> None:
    st.markdown(_read_doc("diagnostics.md"))


def _render_about() -> None:
    st.markdown(_extract_readme_section("About"))
    st.divider()
    st.markdown("### TODO / Roadmap")
    st.markdown(_extract_readme_section("TODO / Roadmap"))


def render_documentation_tab(catalog: "tuple[fc.EquationRecord, ...]") -> None:
    """Render the full Documentation tab.

    Parameters
    ----------
    catalog:
        The already-loaded equation catalog (see
        `app.foramcalcipy_app._load_catalog`) -- passed in rather than
        reloaded here, so the catalog is still read exactly once per
        Streamlit session/process.
    """
    st.subheader("Documentation")
    st.caption(
        "Scientific traceability, usage reference, and examples for the "
        "ForamCalcipy library. This tab renders the plain-Markdown docs "
        "under `docs/` -- the same files usable directly on GitHub or "
        "through MkDocs/ReadTheDocs later."
    )

    sections = {
        "Overview": _render_overview,
        "Getting Started": _render_getting_started,
        "Scientific Method": _render_scientific_method,
        "Equations & References": lambda: _render_equations(catalog),
        "Batch Input": _render_batch_input,
        "Environmental Data": _render_environment,
        "Diagnostics": _render_diagnostics,
        "About": _render_about,
    }

    selected_section = st.radio(
        "Section", list(sections.keys()), horizontal=True, key="documentation_section",
    )
    st.divider()
    sections[selected_section]()
