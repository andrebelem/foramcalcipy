# Migrating from v0.2.1 to v0.3.0

## Defaults changed

| | v0.2.1 | v0.3.0 |
|---|---|---|
| `environment=None` | the `dataset` you pass is the hybrid source | **native** GISS 1° d18O + WOA23 0.25° temperature, ETOPO 2022 diagnostics |
| `inversion_method` | `interp1d` inversion | **`"depth_ordered"`** (all crossings reported; several crossings → no single depth unless `depth_selection` is chosen) |
| Streamlit default | hybrid | native, depth-ordered (the same defaults as the library) |
| `FORAMCALCIPY_ENVIRONMENT` | selected the frontend default | removed (no hidden switch); pass `environment=` explicitly |

Results can therefore differ from v0.2.1 for the same input (different environmental grids, nearest-cell handling and
inversion). That is expected; see [environment.md](environment.md) and [diagnostics.md](diagnostics.md).

## Reproducing v0.2.1 exactly

```python
ds = fc.load_runtime_dataset()            # data/runtime/dataset_hybrid_giss_woa23_d18o_vpdb_decav.nc, unchanged
fc.estimate_calcification_depth(ds, lat, lon, d18o_c, eq, environment="hybrid_v0.2.1", inversion_method="legacy")
fc.estimate_batch(df, ds, environment="hybrid_v0.2.1", inversion_method="legacy")
fc.compare_equations(ds, lat, lon, d18o_c, [eq], environment="hybrid_v0.2.1", inversion_method="legacy")
```

In the Streamlit app: *Advanced → environmental data source → Hybrid v0.2.1* and *inversion_method → legacy*.

## API compatibility

* Signatures are unchanged. The `dataset` argument stays first and positional; pass `None` for the native source.
* **Breaking:** a hybrid `xr.Dataset` with `environment=None` now raises `ValueError` (it would otherwise be either
  silently ignored or silently used). Add `environment="hybrid_v0.2.1"`.
* New: `foramcalcipy.datasets`, the `foramcalcipy-data` command and `python -m foramcalcipy` (install / verify the
  environmental data).

## Known limitations

See [environment.md](environment.md), "Known limitations and open decisions". Bathymetry stays diagnostic only; `t_sdo`
is not a calcification-depth uncertainty; species remains metadata.
