# Environmental data: installation, verification, attribution

The default (native) environment of ForamCalcipy reads three NetCDF products. They are too large for the Git
history and are **not** part of the `pip` package.

| Asset (file name) | What | Size | SHA-256 |
|---|---|---|---|
| `calculated_d18O_v1_1.nc` | NASA GISS gridded seawater δ18O v1.1, original, unmodified | 8.6 MB | `b368b3bc01d135b5c82a8d0be4f36f731396a56c6c04eb259f80014566aee865` |
| `woa23_decav_t_an_0.25deg_giss_levels.nc` | WOA23 decadal-average annual temperature (`t_an`), 0.25°, at the 33 GISS levels (values bit-identical to the original; prepared by `scripts/prepare_woa23_native.py`) | 45.4 MB | `30f88bbdef16b6912a4138bdca044593eb3e676d5cbcca3c0e3488a2219eaa5a` |
| `ETOPO_2022_v1_60s_N90W180_bed.nc` | NOAA ETOPO 2022, 60 arc-second bedrock elevation, original, unmodified | 491.3 MB | `d92483407c6a8f87be6fc8a47e4809332357e2d40c90a49de2e91c39cce08c54` |

**Disk space: about 545 MB** (0.55 GB). Source of truth: `src/foramcalcipy/catalog/environmental_data_manifest.json`.
The legacy hybrid dataset of v0.2.1 (`dataset_hybrid_giss_woa23_d18o_vpdb_decav.nc`, 26.7 MB) is needed only for
`environment="hybrid_v0.2.1"` and is **not** distributed with v1.0.0 (it is not a release asset and `foramcalcipy-data`
does not install it); load a copy you already have with `fc.load_runtime_dataset(path)`.

## Install

```bash
pip install -e ".[app]"          # library + Streamlit
foramcalcipy-data install        # download, verify (size + SHA-256), place
foramcalcipy-data status         # what is installed, where (instant)
foramcalcipy-data verify         # re-hash every file
```

`python -m foramcalcipy install|status|verify` is equivalent when the script is not on `PATH`.

* Files go to `<data dir>/raw/` (GISS, ETOPO) and `<data dir>/native/` (WOA23 product). The data dir is, in order:
  `FORAMCALCIPY_DATA_DIR`; the repository's `data/` folder for a source checkout; otherwise a per-user folder
  (`%LOCALAPPDATA%\ForamCalcipy`, or `~/.local/share/foramcalcipy`). `foramcalcipy-data path` prints it.
* Every download goes to a `.part` file and is renamed only after the size and SHA-256 match the manifest. A failed or
  mismatching download leaves nothing at the final path. An existing file that fails verification is **never**
  overwritten unless you pass `--force`.
* `--source release|upstream|auto`: GitHub Release asset, the original provider, or release first and provider as
  fallback (default). The WOA23 product is a ForamCalcipy-derived file and has no upstream copy (rebuild it with
  `scripts/prepare_woa23_native.py` from the original `woa23_decav_t00_04.nc`, SHA-256
  `d5837eadc87f4e12c6d169720460a3008ddd4ff2426f653d425d9f50074a495d`).
* Offline: copy the three files (names as above) into a folder and run `foramcalcipy-data install --from-dir FOLDER`.
* Alternative locations: `FORAMCALCIPY_GISS_D18O`, `FORAMCALCIPY_WOA_TEMPERATURE`, `FORAMCALCIPY_ETOPO` point to
  individual files and take precedence.
* Nothing falls back to the legacy hybrid data. A missing product raises `FileNotFoundError` naming the file, the
  expected path and the install command; a truncated/corrupt file raises `RuntimeDatasetError` pointing to
  `foramcalcipy-data verify`.

## Using the legacy configuration

```python
ds = fc.load_runtime_dataset()
fc.estimate_calcification_depth(ds, lat, lon, d18o_c, eq, environment="hybrid_v0.2.1", inversion_method="legacy")
```

## Attribution (please cite the data you use)

* **NASA GISS δ18O**: LeGrande, A. N., and G. A. Schmidt (2006), Global gridded data set of the oxygen isotopic
  composition in seawater, *Geophys. Res. Lett.*, 33, L12604, doi:10.1029/2006GL026011; Schmidt, G. A., G. R. Bigg and
  E. J. Rohling (1999), *Global Seawater Oxygen-18 Database – v1.22*, https://data.giss.nasa.gov/o18data/.
* **WOA23 temperature**: Locarnini, R. A., et al. (2024), *World Ocean Atlas 2023, Volume 1: Temperature*, NOAA Atlas
  NESDIS 89, doi:10.25923/54bh-1613 (NOAA NCEI). The 0.25° product used here is a depth-level subset of
  `woa23_decav_t00_04.nc`; no value was altered.
* **ETOPO 2022**: NOAA National Centers for Environmental Information (2022), *ETOPO 2022 15 Arc-Second Global Relief
  Model*, doi:10.25921/fd45-gt74.

## Provenance, redistribution and licensing

The three datasets are third-party products. They are **not** covered by the ForamCalcipy MIT licence and remain the
property of their providers; please cite the sources above whenever results are published.

For long-term reproducibility, byte-identical copies of the original GISS and ETOPO files, and the derived WOA23
product, are preserved as assets of the versioned GitHub Release (`v1.0.0`), so that native calculations do not depend
on the continued availability of the providers' websites. The installer downloads the release assets by default and
verifies each SHA-256 before accepting it. The official NASA/NOAA URLs listed in the table remain documented
alternatives (`foramcalcipy-data install --source upstream`) and are used as a fallback when a release asset cannot be
fetched; the WOA23 product has no upstream copy (rebuild it with `scripts/prepare_woa23_native.py` from the original
`woa23_decav_t00_04.nc`).

Provider pages checked on 2026-10-22 (GISS, WOA23, ETOPO 2022) state no explicit redistribution restriction; the GISS
page permits download for research and asks for citation. If a restriction is identified in the future, it will be
recorded here and in the manifest field `redistribution_status`.
