# Raw Data Directory

## Document metadata

- Document: `README_raw.md`
- Created: 2026-04-04
- Last updated: 2026-04-04
- Scope: description and provenance of raw datasets used in ForamCalciPy
- Author: Andre L. Belem

This directory stores the large raw and intermediate datasets used during the development and preprocessing stages of ForamCalciPy. These files are kept for reproducibility and data preparation, but they are not required for normal package execution. The package should eventually rely on a smaller runtime dataset stored separately.

## Files

### `woa23_decav_t00_01.nc` and `woa23_decav_t00_04.nc` files

These files are raw temperature products from the **World Ocean Atlas 2023 (WOA23)** distributed by **NOAA NCEI**.

Filename meaning:
- `woa23` = World Ocean Atlas 2023
- `decav` = average of seven decadal means spanning 1955–2022
- `t` = temperature
- `00` = annual field
- `01` = 1° grid resolution
- `04` = 0.25° grid resolution

Therefore:
- `woa23_decav_t00_01.nc` is the **annual temperature climatology on a 1° grid**
- `woa23_decav_t00_04.nc` is the **annual temperature climatology on a 0.25° grid**

In ForamCalciPy, these files are used as the original seawater temperature sources during preprocessing and dataset integration. The quarter-degree file (`t00_04`) provides the higher-resolution temperature field, while the one-degree file (`t00_01`) is retained for comparison, testing, or simpler preprocessing workflows.

Original source and download:
- WOA23 data portal: https://www.ncei.noaa.gov/access/world-ocean-atlas-2023/
- WOA23 product documentation: https://odv.awi.de/fileadmin/user_upload/odv/data/WOA23/woa23documentation.pdf
- Locarnini, R.A., A.V. Mishonov, O.K. Baranova, J.R. Reagan, T.P. Boyer, D. Seidov, Z. Wang, H.E. Garcia, C. Bouchard, S.L. Cross, C.R. Paver, and D. Dukhovskoy. World Ocean Atlas 2023, Volume 1: Temperature. A. Mishonov Technical Ed. NOAA Atlas NESDIS 89, [doi.org/10.25923/54bh-1613](https://doi.org/10.25923/54bh-1613)

### `calculated_d18O_v1_1.nc`

This file is the gridded seawater oxygen isotope dataset used as the original source of seawater `d18O` in ForamCalciPy.

It comes from the **NASA GISS Global Seawater Oxygen-18 Database**, in the gridded product described by **LeGrande and Schmidt (2006)**. The dataset is provided as **version 1.1** in **NetCDF** format and is available on **33 Levitus climatology depth levels** at **1° × 1° spatial resolution**.

In the ForamCalciPy workflow, this file provides the seawater `d18O` field that is later combined with temperature data from WOA23 to generate the hybrid runtime dataset used by the model.

Main role in the project:
- source of seawater `d18O`
- input for building the hybrid runtime dataset

Original source and download:
- NASA GISS Global Seawater Oxygen-18 Database: https://data.giss.nasa.gov/o18data/
- NASA GISS Gridded Data page: https://data.giss.nasa.gov/o18data/grid.html
- Direct NetCDF download: https://data.giss.nasa.gov/o18data/calculated_d18O_v1_1.nc

### `ETOPO_2022_v1_60s_N90W180_bed.nc`

Global bathymetry/topography dataset from **NOAA ETOPO 2022**.

In ForamCalciPy, this file is not used as a core scientific input for the isotope calculations themselves. Instead, it is used as a **realistic local depth constraint**, especially when the user provides coordinates very close to the coastline. In such cases, the model may still interpolate the nearest valid `d18O` and temperature values within a predefined spatial limit, but the local bathymetry is checked to ensure that the estimated calcification depth remains physically plausible.

This helps prevent unrealistic depth estimates in shallow coastal areas or near land-ocean boundaries, where interpolation alone could otherwise suggest values deeper than the actual seafloor.

Main role in the project:
- provide realistic local bathymetric context
- constrain calcification-depth estimates near the coast
- support plausibility checks when nearby ocean values are interpolated
- not a direct scientific input for the isotope calculations, but an important auxiliary dataset for model robustness

Original source and download:
- NOAA ETOPO Global Relief Model: https://www.ncei.noaa.gov/products/etopo-global-relief-model
- ETOPO 2022 dataset landing page: https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ngdc.mgg.dem:etopo_2022
- From the dataset landing page, use the **60 arc-second bedrock elevation netCDF** download option

### Output `dataset_hybrid_giss_woa23_d18o_vpdb_decav.nc` (data/runtime)

This file is a **project-derived hybrid dataset** generated during the ForamCalciPy preprocessing workflow. It is not an original external download, but an internally constructed dataset that combines seawater `d18O`, seawater temperature, temperature uncertainty, and local bathymetric context on a common grid.

The dataset was built from the following sources:
- the **NASA GISS Global Seawater Oxygen-18 Database** (`calculated_d18O_v1_1.nc`)
- the **NOAA World Ocean Atlas 2023** annual decadal-average temperature product at **0.25° resolution** (`woa23_decav_t00_04.nc`)
- the **NOAA ETOPO 2022** global relief model (`ETOPO_2022_v1_60s_N90W180_bed.nc`)

Construction workflow (the construction notebook is not part of the public distribution):
- seawater `d18O` was taken from the GISS gridded dataset
- `d18O` values were converted from **VSMOW to VPDB** using `d18O_VPDB = d18O - 0.27`
- WOA23 temperature variables `t_an` and `t_sdo` were interpolated onto the GISS `d18O` grid
- for each `d18O` depth level, the nearest WOA23 depth was selected
- temperature fields were interpolated in latitude/longitude space using linear interpolation
- remaining gaps were filled using nearest-neighbor interpolation and depth-wise extrapolation where needed
- the final temperature fields were masked so they only remained where valid `d18O` values existed
- coarse bathymetric constraints were added from ETOPO 2022 as `depth_min` and `depth_max`, representing the shallowest and deepest ocean depths within each 1° grid cell

The resulting file is therefore a harmonized runtime-ready scientific dataset with consistent `depth`, `lat`, and `lon` dimensions, designed to support depth-profile calculations in ForamCalciPy.

Main role in the project:
- merged intermediate dataset for model development
- harmonized scientific input for interpolation and calcification-depth estimation
- precursor to a future lightweight runtime dataset

Provenance of source datasets:
- NASA GISS seawater oxygen-18 database: https://data.giss.nasa.gov/o18data/
- NOAA World Ocean Atlas 2023: https://www.ncei.noaa.gov/access/world-ocean-atlas-2023/
- NOAA ETOPO 2022: https://www.ncei.noaa.gov/products/etopo-global-relief-model

### Derived native-grid temperature product (`data/native/`)

`scripts/prepare_woa23_native.py` derives `data/native/woa23_decav_t_an_0.25deg_giss_levels.nc` from `woa23_decav_t00_04.nc`: `t_an` only, at the 33 GISS depth levels (all standard WOA23 levels), values bit-identical to the original, no interpolation/extrapolation/filling. It is used by the native-grid environmental source (see `docs/environment.md`) and is not tracked by Git. `calculated_d18O_v1_1.nc` (SHA-256
`b368b3bc01d135b5c82a8d0be4f36f731396a56c6c04eb259f80014566aee865`) is read directly by the native environmental source, as is `ETOPO_2022_v1_60s_N90W180_bed.nc` (SHA-256
`d92483407c6a8f87be6fc8a47e4809332357e2d40c90a49de2e91c39cce08c54`; local bathymetry diagnostic and WOA23 tie ranking, never modified); `data/native/MANIFEST.json` records the checksums.

## Notes

- The files in this directory are large raw inputs used only for data preparation and reproducibility, and they should not be versioned in Git.
- These raw datasets are used by preprocessing workflows, typically through scripts in `scripts/`, to generate a smaller project-specific runtime dataset.
- The final runtime-ready dataset should be written to `data/runtime/` and used by the ForamCalciPy library during normal execution.
- In regular package use, the library should depend only on the compact runtime dataset, not on the original raw source files.