<p align="center">
  <img src="app/assets/ForamCalcipy_logo.png"
       alt="ForamCalcipy"
       width="240"><br>
</p>

<p align="center">
  <strong>Scientific Python toolkit for estimating planktonic foraminiferal calcification depth from δ¹⁸O and oceanographic data.</strong>
</p>

<p align="center">
  Python library · Scientific equations · Oceanographic datasets · Optional Streamlit interface
</p>

<p align="center">
  <img src="app/assets/background_foramcalcipy.jpg"
       alt="ForamCalcipy — planktonic foraminifera"
       width="100%">
</p>

---

## About

**ForamCalcipy** estimates planktonic foraminiferal calcification depth by
combining measured calcite δ¹⁸O with seawater isotopic composition,
temperature profiles, and published paleotemperature calibrations.

The project provides:

- a reusable **Python scientific library**;
- a curated catalog of published isotopic equations;
- single-observation and batch-processing workflows;
- diagnostic handling for interpolation, coastal locations, and extrapolation;
- an optional **Streamlit graphical interface**;
- user documentation and a test suite.

The scientific calculations are implemented in the `foramcalcipy` library.
The Streamlit application provides a user interface to the same validated
scientific routines.

---

## Installation

For the scientific Python library only:

```bash
pip install -e .
```

To install the library together with the optional Streamlit interface:

```bash
pip install -e ".[app]"
```

For a complete development environment:

```bash
pip install -e ".[dev,app]"
```

Then download and verify the environmental data used by the default (native) environment, about 545 MB
(see **[docs/environment_data.md](docs/environment_data.md)** for sizes, checksums, attribution and offline use):

```bash
foramcalcipy-data install
```

The optional historical hybrid source (`environment="hybrid_v0.2.1", inversion_method="legacy"`) must be requested explicitly and requires a hybrid NetCDF that is not distributed with ForamCalcipy (see [INSTALL.md](INSTALL.md)).

See **[INSTALL.md](INSTALL.md)** for complete installation instructions for
Windows, Linux, and macOS.

---

## Basic usage

### Single observation

```python
import foramcalcipy

# One-time download and checksum verification of the environmental data (~545 MB):
#     foramcalcipy-data install        (see docs/environment_data.md)
result = foramcalcipy.estimate_calcification_depth(
    None,                              # default native GISS/WOA23/ETOPO environment
    latitude=17.575,
    longitude=-65.37,
    d18o_c=1.86,
    equation="KimONeil1997_Inorganic",
)

print(result.estimated_depth)
print(result.diagnostics)
```

---

## Batch processing

```python
import foramcalcipy

df = foramcalcipy.read_input_excel("my_samples.xlsx")

foramcalcipy.validate_batch_input(df)

result = foramcalcipy.estimate_batch(
    df,
    None,          # default native environment (data: foramcalcipy-data install)
)

foramcalcipy.write_output_excel(
    result,
    "my_results.xlsx",
)
```

A ready-to-use input template is available at:

[`docs/foramcalcipy_input_template.xlsx`](docs/foramcalcipy_input_template.xlsx)

---

## Custom equations

ForamCalcipy can also evaluate caller-defined linear or quadratic equations
using the same computational machinery as the packaged catalog.

```python
my_equation = foramcalcipy.create_equation(
    eq_name="MyEquation",
    a=16.0,
    b=-4.5,
)

combined_catalog = (
    foramcalcipy.load_equation_catalog()
    + (my_equation,)
)

result = foramcalcipy.estimate_batch(
    df,
    None,
    catalog=combined_catalog,
)
```

---

## Streamlit interface

The optional graphical interface can be launched locally with:

```bash
pip install -e ".[app]"
streamlit run app/foramcalcipy_app.py
```

The interface currently provides:

### Interactive

Enter:

- latitude and longitude;
- measured calcite δ¹⁸O;
- equation;
- optional species metadata;
- optional `d18o_corr` (correction of the measured carbonate);
- optional seawater adjustment (*Advanced: seawater adjustment*): by default each
  equation adjusts the VSMOW seawater δ¹⁸O by its own catalog value; a manual
  value replaces it (see [Seawater adjustment](docs/seawater_adjustment.md)).

The application returns the estimated calcification depth, diagnostics,
and the predicted δ¹⁸O–depth profile.

### Batch Excel

Upload an Excel table, validate its structure, optionally set a batch-wide
seawater adjustment, run the complete batch calculation, and download the
processed workbook.

---

## Scientific equations

The packaged calibration catalog is stored in:

```text
src/foramcalcipy/catalog/foramcalcipy_equations.csv
```

The catalog currently includes linear and quadratic paleotemperature /
oxygen-isotope calibrations derived from the scientific literature.

Each equation also carries `vpdb_corr`, the positive magnitude of the VSMOW→VPDB
discount its calibration expects on the seawater. The calculation adds
`k = −vpdb_corr` to the VSMOW water **once** (0.27, 0.22, 0.20, or 0 for the
Malevich et al. equations), unless you pass your own `water_correction`
(`0.0` disables it, `-0.20` subtracts 0.20 ‰). See
**[Seawater adjustment](docs/seawater_adjustment.md)** for the sign, the default,
the output fields and which catalog values are verified.

Full equation documentation is available in:

**[Equations & References](docs/equations.md)**

Equation documentation can be regenerated directly from the live catalog:

```bash
python scripts/generate_equation_docs.py
```

---

## Documentation

Project documentation is available under [`docs/`](docs/).

Start with:

- [Getting Started](docs/getting_started.md)
- [Equations & References](docs/equations.md)
- [Seawater adjustment](docs/seawater_adjustment.md)
- [Batch Input](docs/batch_format.md)
- [Diagnostics](docs/diagnostics.md)
- [Environmental data](docs/environment_data.md)
- [Tutorial notebooks](notebooks/README.md)
- [Roadmap](ROADMAP.md) (current release and work in development)

The same documentation is also accessible from the **Documentation** tab
of the Streamlit application.

---

## Testing

Run the complete test suite with:

```bash
python -m pytest -q
```

The current validation suite covers:

- the complete equation catalog;
- linear and quadratic calculations;
- calcification-depth estimation;
- `Calcipy_kwargs`;
- batch processing;
- diagnostics;
- frontend/backend numerical consistency.

---

## Authors

**ForamCalcipy** was conceived by:

- [Andre L. Belem](https://observatoriooceanografico.org/people/andre-belem/)
- [Igor M. Venancio](https://geoquimica-uff.com.br/detalhes-do-docente/?idd=10057)

Software architecture, implementation, frontend development, and current
documentation were developed primarily by [Andre L. Belem](https://observatoriooceanografico.org/people/andre-belem/)

Development support, including software and interface development and
documentation, was provided by
[F.R.I.D.A.Y.](https://observatoriooceanografico.org/people/friday-bot/)
([GitHub profile](https://github.com/FRIDAY-o2)).

---

## History

ForamCalcipy was developed throughout 2026. It evolved from an implementation
that relied on a single combined environmental dataset. The identifier
`hybrid_v0.2.1` refers to that historical configuration; it is preserved in the
API so that earlier calculations can be reproduced, but the hybrid dataset
itself is not distributed with the release.

Version 1.0.0 is the first public release. By default it reads three separate
datasets: seawater δ¹⁸O, ocean temperature and bathymetry.

---

## Contributing

Suggestions, corrections and improvements are very welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md) for how to get in touch.

---

## License

ForamCalcipy is distributed under the **MIT License**. See [LICENSE](LICENSE).
