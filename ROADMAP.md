# ForamCalcipy roadmap

## Current release

ForamCalcipy 1.0.0 estimates the apparent calcification depth (ACD) of planktonic foraminifera from measured
calcite δ¹⁸O and environmental profiles. For a given location, it builds a predicted δ¹⁸O–depth profile from seawater
δ¹⁸O (GISS) and ocean temperature (WOA23), using a published δ¹⁸O–temperature calibration, and inverts that profile
against the measured value. The calibration is chosen from a curated catalog of published equations, or supplied
by the user as a custom equation, and each catalog equation applies its own seawater δ¹⁸O adjustment (see
[Seawater adjustment](docs/seawater_adjustment.md)). The inversion reports every crossing between the observation and the
predicted profile, and returns a single ACD only when the solution is unique. Diagnostics describe the solution
status (unique, multiple, flat intervals, tangent and boundary contacts, no solution), interpolation,
coastal and extrapolation handling, and a surface flag for no-crossing profiles whose observed δ¹⁸O is lighter
than the whole predicted profile (see [Diagnostics](docs/diagnostics.md)). The calculations are available as a Python library
for single observations and batches, and through an optional Streamlit interface with interactive and batch
Excel modes. Tutorial notebooks are in [`notebooks/`](notebooks/README.md).

## v2.0 — Mg/Ca support

**Status: In development**

We are working on adding Mg/Ca paleotemperature calibrations to ForamCalcipy.

The extension will incorporate Mg/Ca measurements of foraminifera to estimate calcification temperatures, and
will explore how those temperatures can be applied to depth estimation using the temperature profiles that the
package already handles. Nothing described in this section is part of the current release.

## Planned work for v2.0

- Select and document the relevant Mg/Ca paleotemperature calibrations and their domains of application.
- Implement the temperature calculation from Mg/Ca and integrate it with the existing profile structure and
  diagnostics.
- Evaluate the implementation with example data, including its sensitivity to the choice of calibration and to
  measurement uncertainty.

## Paired Mg/Ca and δ¹⁸O

Where paired measurements are available, we plan to evaluate how Mg/Ca-derived temperatures can complement the
δ¹⁸O-based estimates. How the two proxies are best combined, and whether this better constrains depth, remain open
questions for that evaluation.
