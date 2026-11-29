"""`import foramcalcipy` must be lightweight (no scientific I/O at import time)."""

import sys


def test_import_is_lightweight(monkeypatch):
    """Importing the package must not read any project data file (equation
    catalog CSV, runtime NetCDF dataset, docs, etc.).

    Importing ``xarray``/``numpy`` themselves triggers a few
    ``importlib.metadata``-driven reads of *installed-package* metadata
    (``*.dist-info/METADATA``, ``direct_url.json``) as part of their own
    version-compatibility checks -- that is inherent to importing those
    libraries at all, not I/O performed by ForamCalcipy, and is excluded
    here. What this test guards against is ForamCalcipy itself opening a
    catalog, dataset, or other project file at import time.
    """
    # Snapshot the modules being removed so they can be restored afterward.
    # A bare `sys.modules.pop(...)` with no restore leaves this test's own
    # reimport (`foramcalcipy`/`.data`/`.equations`, re-executed fresh below)
    # permanently in `sys.modules` once the test returns, while
    # `foramcalcipy.core`/`foramcalcipy.batch` (deliberately NOT reloaded
    # here, since this test only concerns the top-level package/`.data`/
    # `.equations`) keep referring to the pre-test module objects. That
    # leaves two live, structurally-identical-but-distinct `EquationRecord`
    # classes for the rest of the process -- any later `isinstance(x,
    # EquationRecord)` check that crosses the old/new boundary (e.g.
    # `foramcalcipy.equations.predict_d18o`, called from the still-old
    # `foramcalcipy.core`, checking an `EquationRecord` obtained through the
    # freshly reloaded top-level `foramcalcipy.get_equation`) then fails
    # unpredictably in whichever *other* test happens to run afterward in
    # the same pytest session, including the Streamlit frontend via
    # `streamlit.testing.v1.AppTest` (see tests/test_validation_plan.py).
    # Restoring the original module objects keeps this test's own import
    # side effects from leaking into the rest of the suite.
    _original_modules = {
        name: sys.modules.get(name)
        for name in ("foramcalcipy", "foramcalcipy.data", "foramcalcipy.equations")
    }
    for name in _original_modules:
        sys.modules.pop(name, None)

    calls: list[tuple[str, tuple, dict]] = []

    import pathlib

    original_read_text = pathlib.Path.read_text

    def _guard_read_text(self, *args, **kwargs):
        calls.append((str(self), args, kwargs))
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", _guard_read_text)

    try:
        import foramcalcipy  # noqa: F401

        project_reads = [call for call in calls if ".dist-info" not in call[0]]
        assert project_reads == []
    finally:
        for name, module in _original_modules.items():
            if module is not None:
                sys.modules[name] = module
            else:
                sys.modules.pop(name, None)


def test_public_api_symbols_present():
    import foramcalcipy

    for name in (
        "load_equation_catalog",
        "get_equation",
        "predict_d18o",
        "EquationRecord",
        "EquationPrediction",
        "CatalogError",
        "EquationNotFoundError",
        "load_runtime_dataset",
        "get_environmental_profile",
        "EnvironmentalProfile",
        "RuntimeDatasetError",
        "CoordinateError",
        "estimate_calcification_depth",
        "CalcificationDepthResult",
        "estimate_batch",
        "parse_calcipy_kwargs",
        "read_input_excel",
        "write_output_excel",
        "KwargsParseError",
        "create_equation",
        "InvalidEquationError",
        "validate_batch_input",
        "BatchValidationResult",
        "RowIssue",
    ):
        assert hasattr(foramcalcipy, name)
