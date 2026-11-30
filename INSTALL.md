# Installing ForamCalcipy

This document describes how to install **ForamCalcipy** as a Python library and, optionally, how to install and run the Streamlit graphical interface locally.

ForamCalcipy is designed so that the scientific Python library can be used independently of the Streamlit frontend.

There are two supported installation paths:

- **Path A** — a graphical, double-click installer for Windows users who mainly want the Streamlit app.
- **Path B** — the manual `pip`-based installation, for library use, development, or non-Windows platforms.

---

## Path A — Windows: recommended graphical installation

This path is for Windows users with minimal Python experience who want the interactive Streamlit app with as few manual steps as possible. The scientific library remains fully usable on its own; this installer simply automates the manual steps in Path B and adds a Desktop shortcut.

### Requirements

- Windows 10 or 11
- Python 3.10 or newer, installed and available from the command line (either the `py` launcher or `python`) — see [python.org/downloads](https://www.python.org/downloads/)
- An internet connection during installation (to download the Python packages)

### Steps

1. Download the ForamCalcipy release/repository ZIP file.
2. Extract the **complete** folder (do not run the installer from inside the ZIP viewer).
3. Double-click `INSTALL_FORAMCALCIPY.bat` in the extracted folder.
4. Wait for the installer to finish; it prints progress and a summary at the end.
5. Afterwards, use the **ForamCalcipy** shortcut created on your Desktop to launch the app.

### What the installer does

`INSTALL_FORAMCALCIPY.bat` runs `installer/install_foramcalcipy.ps1` with a process-local PowerShell execution-policy bypass (it does **not** change your system-wide execution policy). The script:

1. checks that a compatible Python (>= 3.10) is available, preferring the `py` launcher;
2. creates a `.venv` virtual environment in the project folder (or reuses an existing, working one — it never deletes an existing environment automatically);
3. upgrades `pip` inside that environment;
4. installs ForamCalcipy together with the optional Streamlit frontend (`pip install -e ".[app]"`);
5. validates that `foramcalcipy` imports correctly;
6. validates that `streamlit` runs correctly;
7. installs the environmental data for the default (native) environment (about 545 MB) by running `python -m foramcalcipy install` (see "Scientific datasets" below): the three files are downloaded from the version-pinned ForamCalcipy GitHub Release assets (`v1.0.0`, never "latest", for reproducibility) into temporary `.part` files, verified for size and SHA-256 against the packaged manifest, and only then renamed into place; a failed download or a checksum mismatch leaves no file at the final path, and an existing file that fails verification is never overwritten or deleted automatically;
8. creates a Desktop shortcut named `ForamCalcipy` that points at `launch_foramcalcipy.bat`;
9. prints a summary (Python version, project path, `.venv` path, package/Streamlit/environmental-data/shortcut status);
10. optionally offers to launch ForamCalcipy immediately.

You do not need Git or Git LFS for the environmental data — they are downloaded directly as GitHub Release assets over HTTPS and are not tracked in the Git repository.

The source code remains a normal folder on disk after installation — it is not hidden away. You can still open it in VS Code or any editor. VS Code users can select

```text
.venv\Scripts\python.exe
```

as the Python interpreter for the project (Command Palette → "Python: Select Interpreter").

To launch the app again later, double-click the **ForamCalcipy** Desktop shortcut, or run `launch_foramcalcipy.bat` directly from the project folder. Both do the same thing:

```text
.venv\Scripts\python.exe -m streamlit run app\foramcalcipy_app.py --server.headless false
```

using the virtual environment's Python directly (no activation required).

### Troubleshooting Path A

**Python not found**
The installer stops with a message asking you to install Python 3.10+ from [python.org](https://www.python.org/downloads/) and to make sure it is available from the command line (check "Add python.exe to PATH", or install the `py` launcher, during Python setup). Re-run `INSTALL_FORAMCALCIPY.bat` afterwards.

**Python version too old**
The installer only accepts Python 3.10 or newer. If only an older Python is installed, install a newer Python 3.10+ release alongside it (the `py` launcher can select a specific version) and re-run the installer.

**`.venv` problems**
If a previous `.venv` folder exists but is broken (its `python.exe` does not run), the installer reports this and stops rather than deleting it automatically. Remove or rename the `.venv` folder manually, then re-run `INSTALL_FORAMCALCIPY.bat`.

**`streamlit` command/module not available**
If the installer reports that Streamlit could not be validated, re-run `INSTALL_FORAMCALCIPY.bat`, or manually run `.venv\Scripts\python.exe -m pip install -e ".[app]"` from the project folder and check the pip output for errors.

**Environmental data download failure**
If the installer cannot download the environmental data (no internet connection, GitHub unreachable, or an interrupted download), it reports the failure, discards the incomplete `.part` file and leaves no file at the final path. ForamCalcipy and Streamlit remain installed and the app still starts, but the installer will **not** report a fully successful installation, and calculations with the default (native) environment will raise an error naming the missing file until the data are in place. Re-run `INSTALL_FORAMCALCIPY.bat` (or `python -m foramcalcipy install` from the activated environment) once you have a working connection, or use the offline option below.

**Checksum or size mismatch**
If a download completes but its size or SHA-256 does not match the packaged manifest, it is treated as corrupt: it is discarded and nothing is placed at the final path. Re-run the installer to try again. If an existing file at the expected location fails verification, it is reported and **not** overwritten or deleted automatically; move it away, or re-run `foramcalcipy-data install --force` to replace it with the verified copy.

**Offline installation**
Python package installation over `pip` still needs network access unless you have a local package mirror, but the data step can be done offline:

1. On a machine with internet access, download the three assets of the `v1.0.0` release (see [docs/environment_data.md](docs/environment_data.md) for names, sizes and checksums) from `https://github.com/andrebelem/foramcalcipy/releases/tag/v1.0.0` into one folder.
2. Copy that folder to the target machine and, from the project folder, run `.venv\Scripts\python.exe -m foramcalcipy install --from-dir FOLDER` (or `foramcalcipy-data install --from-dir FOLDER` with the environment activated). The folder must contain all three files, named as in the manifest; each file is verified (size and SHA-256) before it is placed, and nothing is placed if verification fails.

Alternatively, put the files at the paths the library looks for (`data\raw\calculated_d18O_v1_1.nc`, `data\raw\ETOPO_2022_v1_60s_N90W180_bed.nc`, `data\native\woa23_decav_t_an_0.25deg_giss_levels.nc`) and run `INSTALL_FORAMCALCIPY.bat`: the installer finds them already present and verifies their SHA-256 instead of downloading them.

**Desktop shortcut not created**
If shortcut creation fails (for example, due to a restricted Desktop location), the installer reports the error but the Python environment itself may still be installed correctly. You can launch the app manually by double-clicking `launch_foramcalcipy.bat` in the project folder.

---

## Path B — manual / library installation

Use this path for Python-library use, development, non-Windows platforms, or if you prefer manual control over the installation.

### 1. Requirements

- Python **3.10 or newer**
- `pip`
- Git, if installing from a cloned repository

The core package currently depends on:

- NumPy
- pandas
- xarray
- Matplotlib
- netCDF4
- openpyxl
- SciPy

The Streamlit frontend is optional.

---

### 2. Clone the repository

```bash
git clone https://github.com/andrebelem/foramcalcipy.git
cd foramcalcipy
```

---

### 3. Create a virtual environment

Using a dedicated virtual environment is strongly recommended. Create it in the project folder and **activate it before running any `pip install` command below** (the Windows installer in Path A does this step for you automatically). While the environment is active, your prompt starts with `(.venv)`.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell prevents activation because of the execution policy, you may use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Windows Command Prompt (cmd.exe)

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

After activation, update `pip`:

```bash
python -m pip install --upgrade pip
```

---

### 4. Install the ForamCalcipy library only

For users who want to work directly in Python, scripts, or another application, install only the scientific library:

```bash
pip install -e .
```

The `-e` option installs the project in **editable mode**, which is convenient when working from a cloned repository because source-code changes become immediately available without reinstalling the package.

For a non-editable local installation, use:

```bash
pip install .
```

---

### 5. Verify the library installation

Open Python:

```bash
python
```

Then test:

```python
import foramcalcipy

print(foramcalcipy)
```

You should be able to import the package without an exception.

You can also inspect the equation catalog from Python using the public API provided by the package.

---

### 6. Install the optional Streamlit frontend

The Streamlit interface is an **optional component**. It is not required to use ForamCalcipy as a Python library.

Install the package together with the application dependencies:

```bash
pip install -e ".[app]"
```

This installs the normal ForamCalcipy dependencies plus the optional Streamlit dependency defined in `pyproject.toml`.

If the core package has already been installed with:

```bash
pip install -e .
```

you can still install the app extra afterwards:

```bash
pip install -e ".[app]"
```

---

### 7. Run the Streamlit application locally

From the repository root, with the virtual environment activated:

```bash
streamlit run app/foramcalcipy_app.py
```

Streamlit will normally start a local web server and open the application in your default browser.

If the browser does not open automatically, Streamlit will print the local address in the terminal, typically something similar to:

```text
http://localhost:8501
```

Open that address manually in a browser.

To stop the application, return to the terminal and press:

```text
Ctrl+C
```

---

### 8. Install development tools

Contributors or users who want to run the test suite can install the development dependencies:

```bash
pip install -e ".[dev]"
```

To install both development tools and the Streamlit frontend:

```bash
pip install -e ".[dev,app]"
```

The development extra installs `pytest`.

---

### 9. Run the tests

After installing the development dependencies:

```bash
pytest -q
```

or:

```bash
python -m pytest -q
```

The full test suite validates the scientific library, equation coverage, batch processing, and frontend/backend consistency.

Tests that need the hybrid runtime dataset (not distributed) or the legacy `calcipy` repository are skipped automatically when those files are absent. With only the three environmental products installed (`foramcalcipy-data install`), the remaining tests run; set `FORAMCALCIPY_DATA_DIR` or the per-file variables if the data are elsewhere.

---

### 10. Scientific datasets

ForamCalcipy uses oceanographic and isotopic data for calcification-depth calculations. Large scientific datasets are intentionally not tracked in the Git repository and are not part of the `pip` package; the official files for a release are distributed as **GitHub Release assets**, tied to that release for reproducibility.

### Environmental data for the default (native) environment

The default environment (`environment="native_woa23_giss"`) reads three NetCDF products that are **not**
part of the package or of the Git history (about **545 MB** in total: NASA GISS δ18O 8.6 MB, WOA23 0.25° temperature
45.4 MB, NOAA ETOPO 2022 491.3 MB). After installing the package, run once:

```bash
foramcalcipy-data install      # download + SHA-256 verification (python -m foramcalcipy install is equivalent)
foramcalcipy-data status       # what is installed and where
foramcalcipy-data verify       # re-hash the installed files
```

Files go to `data/raw/` and `data/native/` of a source checkout, otherwise to a per-user folder
(`foramcalcipy-data path`); `FORAMCALCIPY_DATA_DIR` or the per-file variables `FORAMCALCIPY_GISS_D18O`,
`FORAMCALCIPY_WOA_TEMPERATURE`, `FORAMCALCIPY_ETOPO` select other locations, and `--from-dir` installs offline from a
folder. A corrupted download is discarded, an existing file that fails verification is never overwritten without
`--force`, and a missing product raises an error naming it and the install command (no silent fallback to the legacy
data). Sizes, checksums, attribution and licensing notes: [docs/environment_data.md](docs/environment_data.md). The
hybrid dataset (`environment="hybrid_v0.2.1"`, used with `inversion_method="legacy"`) is **not** distributed; if you have that NetCDF file, load it with `foramcalcipy.load_runtime_dataset(path)` (or set `FORAMCALCIPY_RUNTIME_DATASET`). Maintainers can rebuild the WOA23 product with
`scripts/prepare_woa23_native.py` (see `docs/environment.md`).

---

### 11. Updating an editable installation

If ForamCalcipy was installed using:

```bash
pip install -e .
```

changes to the Python source code are available immediately.

If `pyproject.toml` dependencies change, reinstall the relevant extras:

### Core library

```bash
pip install -e .
```

### Core + Streamlit

```bash
pip install -e ".[app]"
```

### Core + development tools + Streamlit

```bash
pip install -e ".[dev,app]"
```

---

### 12. Troubleshooting

### Python not found

If `python` (or `python3`) is not recognized, Python is either not installed or not available from the command line. Install Python 3.10+ from [python.org/downloads](https://www.python.org/downloads/), enabling the option to add Python to `PATH` (Windows) or use your platform's package manager, then reopen your terminal.

### Python version too old

ForamCalcipy requires Python 3.10 or newer. Check the active interpreter's version with:

```bash
python --version
```

If it is older than 3.10, install a newer Python 3.10+ release and create the virtual environment with that interpreter instead (on Windows, the `py` launcher can select a specific version, e.g. `py -3.12 -m venv .venv`).

### `.venv` problems

If activation fails, or commands behave unexpectedly, verify that `.venv\Scripts\python.exe` (Windows) or `.venv/bin/python` (Linux/macOS) exists and runs (`<path> --version`). If the environment appears broken, remove the `.venv` folder and recreate it (see "3. Create a virtual environment" above) — this project's tooling never deletes an existing `.venv` automatically, so this step is manual.

### `streamlit` command not found

The Streamlit optional dependency is probably not installed in the active environment.

Run:

```bash
pip install -e ".[app]"
```

Then try:

```bash
streamlit run app/foramcalcipy_app.py
```

### `ModuleNotFoundError: foramcalcipy`

Make sure you are in the repository root and that the virtual environment is active, then run:

```bash
pip install -e .
```

### Wrong Python environment

Check which Python executable is active.

Windows:

```powershell
Get-Command python
```

Linux/macOS:

```bash
which python
```

It should point to the `.venv` environment.

### Missing environmental data

If the package imports successfully but a calculation reports that a data file such as `ETOPO_2022_v1_60s_N90W180_bed.nc` was not found, the environmental data have not been installed (or are not where the library looks). Run:

```bash
foramcalcipy-data status    # what is installed, and where
foramcalcipy-data install   # download and verify what is missing
```

See "Scientific datasets" above. The Python package and the Streamlit frontend install successfully without the data, but calculations with the default environment will not run until the three files are available.

---

### 13. Installation choices at a glance

### Library only

```bash
pip install -e .
```

### Library + Streamlit frontend

```bash
pip install -e ".[app]"
```

### Library + development tools

```bash
pip install -e ".[dev]"
```

### Complete development environment

```bash
pip install -e ".[dev,app]"
```

Then launch the frontend with:

```bash
streamlit run app/foramcalcipy_app.py
```

---

## Authors

ForamCalcipy project authorship is maintained in the project metadata and main README.

The scientific concept was conceived by **Andre L. Belem** and **Igor M. Venancio**. The software architecture, implementation, frontend, and current documentation were developed primarily by **Andre L. Belem**, with development support from **F.R.I.D.A.Y.** ([Observatório](https://observatoriooceanografico.org/people/friday-bot/), [GitHub](https://github.com/FRIDAY-o2)).
