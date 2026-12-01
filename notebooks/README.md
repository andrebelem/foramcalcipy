# ForamCalcipy tutorials

**Authors:** [Andre L. Belem](mailto:andrebelem@id.uff.br) and [Igor M. Venancio](mailto:ivenancio@id.uff.br)  
**Last updated:** 2026-11-30

These Jupyter notebooks introduce the Python API in ForamCalcipy 1.0.0.

| Notebook | What you will do |
|---|---|
| [01 · Getting started](01_getting_started.ipynb) | Check the Python environment and environmental data, then explore the equation catalog. |
| [02 · Estimate one depth](02_single_calcification_depth.ipynb) | Calculate and interpret a calcification depth, plot the predicted profile, and see the seawater adjustment of the equation and of an explicit user value. |
| [03 · Compare equations](03_compare_equations.ipynb) | Compare several calibrations for one observation, each with its own seawater adjustment, or all with one explicit value. |
| [04 · Batch processing](04_batch_processing.ipynb) | Validate several observations, set a per-row `water_correction` in `Calcipy_kwargs`, and export the results to Excel. |

## Set up and run

Follow [INSTALL.md](../INSTALL.md) to install ForamCalcipy and the GISS,
WOA23 and ETOPO products. The first notebook can explore the catalog
before the data are installed. Notebooks 02–04 need the three products.

From the repository root, with the project virtual environment active:

```shell
python -m pip install jupyterlab ipykernel
python -m jupyterlab
```

In JupyterLab, open a notebook and select a kernel from the environment where
you installed ForamCalcipy. If the environment is missing from the kernel
picker, register it with `python -m ipykernel install --user --name foramcalcipy`
from that same environment. In VS Code, open the notebook and select the
project's Python interpreter as the kernel.

The seawater δ¹⁸O is kept on the VSMOW scale and each equation adds its own
catalog adjustment `k = −vpdb_corr` once, unless you pass `water_correction`
(`0.0` disables it); see [seawater adjustment](../docs/seawater_adjustment.md).
The saved outputs were produced with the adjustment applied, so a Malevich et al.
(2019) equation, whose adjustment is zero, can have no solution for the example
observation.

Notebook 04 writes a workbook to `tutorial_outputs/` relative to the kernel's
working directory. For more detail, see [equations and references](../docs/equations.md),
[batch input](../docs/batch_format.md), and [diagnostics](../docs/diagnostics.md).
