"""Tests for the small pure helpers in ``app/foramcalcipy_app.py``.

End-to-end Streamlit tests are out of scope here; this only covers
the one helper that is a plain, dependency-free function: path resolution.
Everything else in the app module either does I/O or requires a live
Streamlit runtime and is exercised by a manual smoke test instead.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_APP_PATH = Path(__file__).resolve().parents[1] / "app" / "foramcalcipy_app.py"


def _load_app_module():
    """Import app/streamlit_app.py without requiring `streamlit run`."""
    spec = importlib.util.spec_from_file_location("foramcalcipy_streamlit_app", _APP_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_project_root_resolves_repository_root():
    app = _load_app_module()
    root = app._project_root()
    assert (root / "pyproject.toml").is_file()
    assert (root / "src" / "foramcalcipy").is_dir()
    assert (root / "docs" / "foramcalcipy_input_template.xlsx").is_file()
