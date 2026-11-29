"""Regenerate the legacy Calcipy regression oracle.

This script freezes the observable behavior of the previous Calcipy
implementation (adjacent ``calcipy`` repository) *before* any of its logic is
migrated into ``src/foramcalcipy/``. It does not implement, reinterpret, or
correct any scientific behavior.

Known reproducibility blocker and the minimal fix applied
-----------------------------------------------------------
As committed, ``notebooks/new_prototype.ipynb`` never imports
``scipy.interpolate.interp1d`` in any cell, yet Cell 7 (the batch loop)
calls it. Running the notebook exactly as saved raises a ``NameError``
inside Cell 7's ``try/except`` block on every row; because the ``except``
branch only builds its own diagnostic message when the notebook-level
``DEBUG`` flag is ``True`` (it is ``False`` in the committed notebook), the
``NameError`` is silently swallowed and ``update_note`` re-appends whatever
message string was already in scope -- so every row silently gets
``Calcification Depth [m] = NaN`` with no "Interpolation error" text, which
is indistinguishable from a legitimate empty result unless you inspect the
traceback directly. This is a second, independent bug in the notebook's
error handling, not a scientific behavior -- it is reported here, not
fixed, and not migrated.

The oracle in this repository is generated with exactly one minimal,
non-scientific patch: a single ``from scipy.interpolate import interp1d``
statement is inserted as a new cell *before* the batch loop runs. No other
line of any legacy cell is added, removed, or reordered. This patch was
verified to reproduce, digit for digit, the ``Calcification Depth [m]``
values and ``Calcipy MSGs`` text that were already cached inside
``new_prototype.ipynb`` from a prior (undocumented) run -- i.e. it restores
the behavior the notebook's own saved outputs already claimed, rather than
introducing new behavior.

What this script does
----------------------
1. Loads ``notebooks/new_prototype.ipynb`` from the legacy ``calcipy``
   repository exactly as it is on disk (read-only; the legacy file is never
   modified or written back to).
2. Inserts the single missing-import fix cell described above, then appends
   **one** extra cell at the end, in memory only, that:
   - serializes the ``df_output`` table already produced by the legacy loop
     (Cell 7) to a CSV file ("full oracle"), adding a few boolean columns
     that only *parse* the existing ``Calcipy MSGs`` text -- no new value is
     computed;
   - re-executes the identical nearest-valid-cell-selection and
     profile-extraction statements that already exist in Cell 7 (copied
     verbatim, not reformulated) for a handful of representative rows, so
     that intermediate vertical profiles can be preserved for regression
     purposes.
3. Executes the resulting notebook with ``nbclient``, using the legacy
   notebook's own directory as the working directory so that its relative
   paths (``../backend/assets/...``) keep resolving exactly as they did
   originally.
4. Writes the resulting CSV files under ``tests/legacy_oracle/``.

What this script deliberately does NOT do
------------------------------------------
- It does not change any equation formula, coefficient, or quadratic root
  selection rule.
- It does not change the isotope scale or apply any new correction
  (``vpdb_corr`` or ``Calcipy_kwargs`` / ``d18o_corr`` are left exactly as
  unused as they are in the legacy notebook).
- It does not change the nearest-valid-cell search, the distance formula, or
  the vertical interpolation/extrapolation logic.
- It does not touch bathymetry (``depth_min`` / ``depth_max``) handling.
- It does not modify the legacy repository's files in any way.

Usage
-----
    python scripts/generate_legacy_oracle.py
    python scripts/generate_legacy_oracle.py --legacy-repo D:\\path\\to\\calcipy

Requirements (needed only to regenerate the reference data; the committed
oracle files and the tests that read them need none of this)
------------------------------------------------------------------------
* The legacy ``calcipy`` repository, available locally (sibling of this
  repository by default, or passed with ``--legacy-repo``), with its
  original assets (``backend/assets/calcipy_equations.csv``,
  ``backend/assets/dataset_d18ogiss+WOA23_decav.nc`` and
  ``backend/assets/Example_calcipy.xlsx``). These legacy files are not
  distributed with ForamCalcipy.
* ``nbformat`` and ``nbclient`` (imported by this script) and ``ipykernel``
  (provides the registered ``python3`` Jupyter kernel that executes the
  legacy notebook; register it with ``python -m ipykernel install --user``
  if needed).
* ``pandas``, ``numpy``, ``xarray``, ``scipy`` and ``openpyxl`` in the
  kernel's environment (the legacy notebook and the cell appended to it use
  them; ``pip install foramcalcipy`` already provides these five).

``nbformat``, ``nbclient`` and ``ipykernel`` are not dependencies of
ForamCalcipy or of its ``dev`` extra; install them separately, for example::

    pip install nbformat nbclient ipykernel
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import nbformat
from nbclient import NotebookClient

FORAMCALCIPY_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEGACY_REPO = FORAMCALCIPY_ROOT.parent / "calcipy"
DEFAULT_ORACLE_DIR = FORAMCALCIPY_ROOT / "tests" / "legacy_oracle"
NOTEBOOK_RELATIVE_PATH = Path("notebooks") / "new_prototype.ipynb"

# Rows of Example_calcipy.xlsx (0-indexed, matching df_test.iterrows() order)
# chosen to represent distinct legacy behaviors.
REPRESENTATIVE_ROW_INDICES = [0, 1, 2, 8, 10, 16]


def _build_capture_cell_source(oracle_dir: Path) -> str:
    """Return the source of the extra cell appended to the legacy notebook.

    Every statement that touches the nearest-cell search or the equation
    evaluator is copied verbatim from Cell 7 of ``new_prototype.ipynb``; this
    cell only *observes* and serializes values, it does not recompute them
    differently.
    """
    oracle_dir_posix = oracle_dir.as_posix()
    representative = REPRESENTATIVE_ROW_INDICES
    return f'''
# --- Legacy oracle capture cell (appended by generate_legacy_oracle.py) ---
# This cell is NOT part of the legacy notebook. It only serializes values
# already computed by the cells above, plus a verbatim re-run of the
# nearest-cell/profile-extraction statements from Cell 7 for a few rows, so
# their intermediate profiles can be preserved. No formula, coefficient,
# isotope-scale handling, interpolation call, or root-selection rule is
# changed here.
from pathlib import Path as _Path

_ORACLE_DIR = _Path(r"{oracle_dir_posix}")
_PROFILES_DIR = _ORACLE_DIR / "profiles"
_ORACLE_DIR.mkdir(parents=True, exist_ok=True)
_PROFILES_DIR.mkdir(parents=True, exist_ok=True)

# 1) Full 24-row oracle table: the legacy df_output columns, verbatim, plus
#    boolean flags that only parse the existing 'Calcipy MSGs' text.
_oracle_df = df_output.copy()
_oracle_df["has_extrapolation_warning"] = _oracle_df["Calcipy MSGs"].str.contains("Extrapolation", na=False)
_oracle_df["has_coastal_warning"] = _oracle_df["Calcipy MSGs"].str.contains("Near coast", na=False)
_oracle_df["has_interpolation_error"] = _oracle_df["Calcipy MSGs"].str.contains("Interpolation error", na=False)
_oracle_df["has_insufficient_data"] = _oracle_df["Calcipy MSGs"].str.contains("Not enough valid data", na=False)
_oracle_df.to_csv(_ORACLE_DIR / "example_calcipy_legacy_oracle.csv", index=False, encoding="utf-8-sig")

# 2) Representative cases: verbatim re-run of the Cell 7 nearest-cell and
#    profile-extraction statements, only for a few rows, to capture the
#    intermediate vertical profiles and the selected coordinates/distance
#    that Cell 7 computes but does not keep after the loop moves on.
_representative_idx = {representative!r}
_case_records = []
for i in _representative_idx:
    row = df_output.loc[i]
    lat = row[lat_col]
    lon = row[lon_col]
    d18Oc_measured = row[d18Oc_col]
    sel_eq = row[calcipy_col]

    # --- verbatim from Cell 7 ---
    lat2d, lon2d = np.meshgrid(ds_d18ow['lat'].values, ds_d18ow['lon'].values, indexing='ij')
    dist_sq = (lat2d - lat)**2 + (lon2d - lon)**2
    dist_sq = xr.DataArray(dist_sq, coords={{'lat': ds_d18ow.lat, 'lon': ds_d18ow.lon}})
    dist_sq = dist_sq.where(mask_d18ow, other=np.inf)
    idx = dist_sq.argmin(dim=['lat', 'lon'])
    nearest_lat = ds_d18ow['lat'].isel(lat=idx['lat']).values
    nearest_lon = ds_d18ow['lon'].isel(lon=idx['lon']).values
    nearest_profile = ds_d18ow.sel(lat=nearest_lat, lon=nearest_lon)
    dist_nm = estimate_distance_nm(lat, lon, nearest_lat, nearest_lon)

    T_series = nearest_profile['t_an'].values
    std = nearest_profile['t_sdo'].values
    d18Ow_series = nearest_profile['d18o_VPDB'].values
    depths = nearest_profile['depth'].values
    d18Oc_pred, warn_series = model.predict_d18o(sel_eq, T_w=T_series, d18Ow=d18Ow_series)
    # --- end verbatim from Cell 7 ---

    case_id = f"case_{{i:02d}}"
    prof_df = pd.DataFrame({{
        "depth": depths,
        "t_an": T_series,
        "t_sdo": std,
        "d18o_VPDB": d18Ow_series,
        "d18o_c_predicted": d18Oc_pred,
    }})
    prof_df.to_csv(_PROFILES_DIR / f"{{case_id}}_profile.csv", index=False, encoding="utf-8-sig")

    _case_records.append({{
        "row_index": i,
        "case_id": case_id,
        "ID": row["ID"],
        "requested_lat": lat,
        "requested_lon": lon,
        "used_lat": float(nearest_lat),
        "used_lon": float(nearest_lon),
        "distance_nm": float(dist_nm),
        "eq_name": sel_eq,
        "calcipy_kwargs": row.get(calcipy_kwargs, None),
        "d18o_c_measured": float(d18Oc_measured),
        "calcification_depth_m": row["Calcification Depth [m]"],
        "calcipy_msgs": row["Calcipy MSGs"],
    }})

_cases_df = pd.DataFrame(_case_records)
_cases_df.to_csv(_ORACLE_DIR / "representative_cases_index.csv", index=False, encoding="utf-8-sig")

print("=== legacy oracle summary ===")
print("rows executed:", len(_oracle_df))
print("valid (non-NaN) depths:", int(_oracle_df["Calcification Depth [m]"].notna().sum()))
print("NaN depths:", int(_oracle_df["Calcification Depth [m]"].isna().sum()))
print("extrapolation warnings:", int(_oracle_df["has_extrapolation_warning"].sum()))
print("coastal warnings:", int(_oracle_df["has_coastal_warning"].sum()))
print("interpolation errors:", int(_oracle_df["has_interpolation_error"].sum()))
print("insufficient-data warnings:", int(_oracle_df["has_insufficient_data"].sum()))
print("representative cases saved:", len(_cases_df))
'''


def generate_oracle(legacy_repo: Path, oracle_dir: Path, kernel_name: str = "python3") -> None:
    notebook_path = legacy_repo / NOTEBOOK_RELATIVE_PATH
    if not notebook_path.exists():
        raise FileNotFoundError(
            f"Legacy notebook not found at: {notebook_path}\n"
            "Pass --legacy-repo pointing to the adjacent 'calcipy' repository."
        )

    nb = nbformat.read(notebook_path, as_version=4)
    nb = copy.deepcopy(nb)  # work on an in-memory copy; never write back to the legacy file

    # Minimal, non-scientific reproducibility fix: the committed notebook
    # calls scipy.interpolate.interp1d in Cell 7 without ever importing it.
    # See the module docstring for the full explanation and the digit-for-
    # digit verification against the notebook's own cached outputs.
    fix_cell = nbformat.v4.new_code_cell(
        source=(
            "# --- reproducibility fix inserted by generate_legacy_oracle.py ---\n"
            "# The committed notebook uses scipy.interpolate.interp1d in the batch\n"
            "# loop below without importing it anywhere. This import is the only\n"
            "# statement added to the legacy cells; no formula, coefficient,\n"
            "# isotope-scale handling, interpolation method, or root-selection\n"
            "# rule is changed.\n"
            "from scipy.interpolate import interp1d\n"
        )
    )
    nb.cells.insert(2, fix_cell)

    capture_cell = nbformat.v4.new_code_cell(source=_build_capture_cell_source(oracle_dir))
    nb.cells.append(capture_cell)

    # Run with the legacy notebook's own directory as cwd so its relative
    # paths ('../backend/assets/...') resolve exactly as they did originally.
    resources = {"metadata": {"path": str(notebook_path.parent)}}
    client = NotebookClient(nb, timeout=600, kernel_name=kernel_name, resources=resources)
    client.execute()

    print(f"Legacy oracle regenerated under: {oracle_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--legacy-repo",
        type=Path,
        default=DEFAULT_LEGACY_REPO,
        help="Path to the adjacent legacy 'calcipy' repository (default: ../calcipy).",
    )
    parser.add_argument(
        "--oracle-dir",
        type=Path,
        default=DEFAULT_ORACLE_DIR,
        help="Output directory for the oracle files (default: tests/legacy_oracle).",
    )
    parser.add_argument(
        "--kernel-name",
        default="python3",
        help="Jupyter kernel name to execute the notebook with (default: python3).",
    )
    args = parser.parse_args()
    generate_oracle(args.legacy_repo.resolve(), args.oracle_dir.resolve(), args.kernel_name)


if __name__ == "__main__":
    main()
