# Environmental data sources

ForamCalcipy needs, at the requested location, a vertical profile of seawater
temperature `T(z)` and seawater oxygen-isotope composition `d18o_w(z)`. Where
those profiles come from is an **execution-level choice**
(`environment=`; not a `Calcipy_kwargs` key):

| `environment` | Source | Use |
|---|---|---|
| `"native_woa23_giss"` | GISS d18O (1°) + WOA23 temperature (0.25°), each on its own grid; ETOPO 2022 diagnostics | **default** (what `None` means) |
| `"hybrid_v0.2.1"` | a hybrid NetCDF (not distributed) | historical reproduction (pair it with `inversion_method="legacy"`) |
| `None` (default) | resolves to `"native_woa23_giss"`. A hybrid `xr.Dataset` passed with `environment=None` raises `ValueError` (it is never silently ignored or silently used) | default |
| an `EnvironmentSource` object | any source implementing `profile(lat, lon)` | tests / custom data |

The depth inversion never sees the environmental grids: it receives a profile
and performs **no environmental interpolation** of its own.

```python
import foramcalcipy as fc
# Install the data once:  foramcalcipy-data install     (see environment_data.md)
res = fc.estimate_calcification_depth(None, 12.09, -61.243, -2.17,   # no dataset needed: the native source reads
                                      "Malevich2019_G_ruber")         # the original GISS, WOA23 and ETOPO files
# environment=None == "native_woa23_giss"; inversion_method defaults to "depth_ordered"
res.environmental_profile.temperature_source          # SourceRecord (box, resolution, distance, ...)
res.to_record()["environment_status"]                 # data availability, see below
```

Historical hybrid configuration (requires a hybrid NetCDF, which is not distributed):

```python
ds = fc.load_runtime_dataset()                       # the legacy hybrid NetCDF
fc.estimate_calcification_depth(ds, lat, lon, d18o_c, eq,
                                environment="hybrid_v0.2.1", inversion_method="legacy")
```

## The native-grid source

* **d18O_w**: the **original** NASA GISS v1.1 file (LeGrande and Schmidt 2006;
  `calculated_d18O_v1_1.nc`, variable `d18o`, per mil **VSMOW**, 1°, 33 levels,
  `data/raw/`). The GISS grid, depth levels and valid-data mask are used as
  they are (`missing_value = -1e30` is the mask). The water is
  **not** shifted when the file is loaded: it stays on the VSMOW scale
  (`EnvironmentalProfile.d18o_w_scale == "VSMOW"`) and each equation's own
  factor `k = −vpdb_corr` (0.27, 0.22, 0.20 or 0 ‰, catalog column `vpdb_corr`;
  Gaskell & Hull 2023, Table 1) is added **once** in the calculation
  (`CalcificationDepthResult.water_correction`). The fixed −0.27 ‰
  (`foramcalcipy.VSMOW_TO_VPDB_OFFSET`) belongs to the legacy hybrid dataset only.
  A variable whose `units` are not VSMOW is refused instead of being converted. The legacy hybrid NetCDF is **not opened**
  and `environment="native_woa23_giss"` accepts `dataset=None`. Checked: the
  raw GISS values minus the legacy 0.27 ‰ are bit-identical to the hybrid
  `d18o_VPDB` at every one of its 1,154,166 valid (cell, level) pairs and the
  valid-data masks coincide (no discrepancy; `tests/test_environment_giss.py`,
  needs the hybrid dataset). See [seawater_adjustment.md](seawater_adjustment.md). `GISS_V11_SHA256` pins the
  confirmed original file (`NativeGridSource().verify_giss_checksum()`).
* **Temperature**: WOA23 decadal-average annual `t_an` (1955–2022), 0.25°,
  sampled **exactly** at the 33 GISS levels (every GISS level is a WOA23
  standard level, so there is no vertical interpolation). Distributed as the
  prepared product `data/native/woa23_decav_t_an_0.25deg_giss_levels.nc`
  (≈45 MB; values bit-identical to the original; see installation below).
* **Common vertical reference**: the GISS levels. A level is **usable only where
  both variables are finite**; neither variable's mask overrides the other's.
* **Spatial rule**:
  * A point **strictly inside** a grid box uses the box that **contains** it
    (both variables).
  * A WOA23 point **exactly on a box edge or corner** is a *tie* among the two
    or four equally near 0.25° boxes (every GISS box centre, x.5, is a four-way
    tie; so is any multiple of 0.25°). Selection, in order: (1) boxes with no
    usable temperature profile are excluded; (2) the candidate with the **most
    usable levels that are not below the local ETOPO seabed** wins (a level is
    usable where temperature and the selected GISS d18O_w are finite; without
    ocean bathymetry the plain number of usable levels is used); (3) then the
    one with the deepest such level; (4) any remaining tie is resolved by the
    **lowest latitude index, then the lowest longitude index**, and reported as
    `tie_resolution = "deterministic_tiebreak"` (a pure, reproducible
    convention: it carries no physical argument, and equal-coverage candidates
    are the common case in the open ocean). **No direction is favoured.** Every
    candidate's coverage is kept in `SourceRecord.candidates` and the batch
    column `temperature_candidates`. Adjacent boxes are never averaged.
  * The **GISS** box keeps the half-open rule: on a 1° edge the higher-index
    (northern / eastern) box is used and `edge_cell=True`. (A tie rule for GISS
    edges was not part of this change.)
  * `tie_rule="northeast"` (constructor option) reproduces the interim
    rule used in early prototyping (higher-index WOA23 box). It exists only for sensitivity studies and is
    not offered in the frontend.
* **No averaging** of adjacent boxes, **no automatic substitution** of a dry box,
  **no extrapolation** or filling of temperature (neither downward nor
  horizontally), **no interpolation across missing levels** (the inversion
  does not bridge them either).
* **Opt-in nearest-wet fallback** (`NativeGridSource(..., nearest_wet_fallback=True)`,
  off by default and not exposed in the frontend): a dry containing box is
  replaced by the nearest wet box of that variable; `fallback_used` and the
  distance are recorded.

## Provenance fields

Each variable has its own `foramcalcipy.SourceRecord` on the
`EnvironmentalProfile` (`temperature_source`, `d18o_source`): `product`,
`resolution_deg`, `cell_latitude`, `cell_longitude`, `distance_nm` (requested
point → **centre of the selected box**; for a containing box this is the offset
inside the box, not a search distance), `method` (`containing_cell`,
`nearest_wet_cell`, `nearest_valid_cell` for the hybrid), `edge_cell`,
`available`, `n_valid_levels`, `fallback_used`, and, for a temperature tie,
`n_candidates`, `tie_resolution` (`none`, `most_admissible_levels`,
`most_usable_levels`, `deepest_level`, `deterministic_tiebreak`) and `candidates`
(a `CandidateRecord` per box: centre, distance, valid / usable / admissible
levels, deepest usable depth, excluded, selected). `method` is `containing_cell`
for an unambiguous point and `tied_cell_<resolution>` for a tie.

Also on the profile: `environment_source`, `environment_status`,
`n_levels_total`, `n_levels_usable`, `deepest_usable_depth`,
`temperature_missing_depths`, `d18o_missing_depths`,
`n_levels_below_box_bathymetry` (hybrid source only: usable levels deeper than
the deepest bathymetry of the 1° cell, from the hybrid file's `depth_max`). The
native source never reads the hybrid `depth_min`/`depth_max`: for it these are
`None`, the legacy 1° "near coast" caution is not issued, and bathymetry is the
independent ETOPO record described in the next section.

## Bathymetry (independent ETOPO 2022 reference; diagnostic only)

`EtopoBathymetry` reads the original `ETOPO_2022_v1_60s_N90W180_bed.nc` (NOAA NCEI,
60 arc-second, bedrock elevation, EGM2008 height, metres, positive up; SHA-256
`d9248340…8c54`, `ETOPO_2022_SHA256`) from `data/raw/` (or `FORAMCALCIPY_ETOPO`).
The file is only read, in decoded 1,350 × 2,700-pixel blocks (the last four are
kept; a batch is processed grouped by block and returned in the input order).

* **Sampling**: the 1′ pixel **containing** the requested point; no interpolation. A
  point on a pixel edge (every multiple of 1′, e.g. every x.5° coordinate) is
  shared by two or four pixels: all are read and listed
  (`BathymetryRecord.sample_elevations`) and the **ocean pixel with the shallowest
  seabed** defines the bottom depth (the conservative choice for the diagnostics).
* **Classification** (`bathymetry_class`): `ocean` (elevation < 0; `bottom_depth_m`
  = −elevation, positive down), `land` (elevation ≥ 0; an elevation of exactly 0
  counts as land) or `unavailable` (no finite pixel). Land and unavailable give no
  bottom depth and no admissibility diagnostics.
* **Reported** (profile fields and batch columns): `bottom_depth_m`,
  `bathymetry_elevation_m`, `n_levels_admissible` (usable levels not deeper than the
  seabed), `n_levels_below_local_bottom` (usable levels deeper than it),
  `acd_below_local_bottom` (the estimated depth is deeper than the seabed) and
  `n_solutions_below_local_bottom` (crossings deeper than it). Nothing is removed:
  **bathymetry is not a constraint of the inversion**; it only (i) ranks the
  candidates of a WOA23 tie and (ii) is reported. Hybrid records show
  `bathymetry_class = "not_assessed"`.
* **Ice**: `bathymetry_ice_caution` is set poleward of 60°. The `bed` product is bed
  elevation: it does not establish open ocean under ice shelves, ice sheets or sea
  ice (e.g. the Ross Ice Shelf has an ocean-depth bed but no WOA23 temperature, so
  its status is `no_temperature`). It is a flag, not a rule.

**Limitations to keep in mind.** (1) ETOPO is sampled at a *point*, whereas a WOA23
temperature profile describes a 0.25° box (and GISS a 1° box) whose deepest levels
can lie below the seabed at the point; "usable levels below the local seabed" therefore
mixes a scale mismatch with possible data problems and should not be read as an error
of either product. (2) The shallowest-pixel rule at exact edges lowers
`n_levels_admissible` where the four pixels differ strongly (Grenada: 71 m vs 244 m).
(3) A more complete temperature profile is not necessarily the better local
hydrography: the ranking prefers coverage, not realism. (4) ETOPO heights are EGM2008
heights, not depths below the instantaneous sea surface; the offset (metres) is below the
vertical resolution used here.

Batch / `to_record` columns (also `temperature_source_method`,
`temperature_n_candidate_cells`, `temperature_tie_resolution`, `temperature_candidates`,
and the bathymetry columns of the next section): `environment_source`, `environment_status`,
`temperature_source_{latitude,longitude,distance_nm,resolution_deg}`,
`temperature_edge_cell`, `d18o_source_{latitude,longitude,distance_nm,resolution_deg}`,
`d18o_edge_cell`, `n_levels_total`, `n_levels_usable`, `deepest_usable_depth_m`,
`n_levels_below_box_bathymetry`.

**Legacy fields.** `used_latitude`, `used_longitude`, `distance_nm` keep their
names. For the hybrid source they refer to the nearest valid cell. For the native source they refer to the **GISS (d18O)
box**, the reference grid; the temperature box is in `temperature_source_*`.

## `environment_status` is data availability

| `environment_status` | Meaning |
|---|---|
| `ok` | at least two levels have both temperature and d18O_w |
| `no_d18o` | the selected GISS box has no d18O_w |
| `no_temperature` | the selected 0.25° WOA23 box has no temperature (islands, ice shelves, land, narrow coasts) |
| `insufficient_levels` | both exist but fewer than two levels are common (e.g. a single-level GISS column) |

For `no_d18o` / `no_temperature` the profile arrays are all `NaN`, the depth is
`NaN`, and comparison mode reports `environmental data unavailable`. This field
is **not** the numerical `solution_status` of the inversion and says nothing
about biological or calibration validity.

## Files required for native operation

| File | Role | Where | Tracked by Git |
|---|---|---|---|
| `calculated_d18O_v1_1.nc` (NASA GISS v1.1, original, SHA-256 `b368b3bc…ee865`) | seawater d18O, the 1° reference grid | `data/raw/` (or `FORAMCALCIPY_GISS_D18O`) | no (`data/raw/*` is ignored) |
| `ETOPO_2022_v1_60s_N90W180_bed.nc` (NOAA NCEI ETOPO 2022, original, SHA-256 `d9248340…8c54`) | local bathymetry (diagnostic, tie ranking) | `data/raw/` (or `FORAMCALCIPY_ETOPO`) | no |
| `woa23_decav_t_an_0.25deg_giss_levels.nc` (derived from the original WOA23 file) | temperature, 0.25°, GISS levels | `data/native/` (or `FORAMCALCIPY_WOA_TEMPERATURE`) | no (`data/native/*.nc` is ignored); `MANIFEST.json` is small |

Download, verification, locations and attribution: **[environment_data.md](environment_data.md)**
(`foramcalcipy-data install`). The hybrid runtime dataset is **not** needed (the original ETOPO file is, unless
`NativeGridSource(bathymetry=False)` disables bathymetry explicitly). If either file is missing, the
native option raises `FileNotFoundError` naming the file and the install command; nothing falls back to the
hybrid source.

## Installing the environmental data

Use `foramcalcipy-data install` (details, sizes, checksums and licensing in [environment_data.md](environment_data.md)).
Maintainers can regenerate the derived temperature product from the original WOA23 file with
`scripts/prepare_woa23_native.py` (keeps every value bit-identical, never extrapolates or fills; writes
`data/native/MANIFEST.json`):

```bash
python scripts/prepare_woa23_native.py --woa data/raw/woa23_decav_t00_04.nc \
    --giss data/raw/calculated_d18O_v1_1.nc --out data/native
```

Per-file locations can be overridden with `FORAMCALCIPY_GISS_D18O`, `FORAMCALCIPY_WOA_TEMPERATURE` and
`FORAMCALCIPY_ETOPO`; `FORAMCALCIPY_DATA_DIR` relocates the whole `raw/` + `native/` tree. If a product is missing the
native option raises `FileNotFoundError` with the install command (in batch, before any row is run). The Streamlit
frontend defaults to the native source exactly as the library does; there is no installation-dependent fallback.

## Known limitations and open decisions (development checkpoint)

These are documented, not resolved; none blocks the development branch.

1. **Deterministic tie-break convention.** When tied WOA23 candidates have identical
   coverage (97% of GISS cell centres in the full-grid run, mostly open ocean), the
   lowest latitude index and then the lowest longitude index, i.e. the south-west
   box, is selected and reported as `deterministic_tiebreak`. This is a reproducible
   convention with **no physical preference**.
2. **Sensitivity of cell-boundary selections.** Which tied box is used can change usable
   levels, profile shape, solution status and the ACD (synthetic-observation study: usable
   levels differ by 5 or more among candidates in about 11% of cases, solution status
   differs in about 31%; coverage rule versus the north-east rule changes status in about
   24%, with a median |ΔACD| of about 2 m and long tails up to hundreds of metres where
   a profile flips between one and several crossings). GISS 1° edge ties still use the
   higher-index box.
3. **Shallowest-pixel ETOPO rule.** At an exact pixel edge or corner the shallowest ocean
   pixel defines the bottom depth. This is conservative but sensitive where the pixels
   differ strongly (Grenada: 71 m versus 244 m, which makes all four candidate boxes
   equally "admissible" and leaves the choice to the deterministic rule).
4. **Bathymetry is diagnostic only.** It ranks tie candidates and is reported; it never
   removes levels or solutions. A point seabed is compared with 0.25° / 1° box profiles, so
   "levels below the local seabed" mixes a scale mismatch with possible data problems. The
   ETOPO bed elevation does not establish open ocean under ice (polar flag only).
5. **M35003-4 isotopic input provenance** (records A, B, C with different d18O_c) is
   unresolved; the native ACD depends on the choice (20.7-35.7 m).
6. **Pending decision:** the distribution of the prepared WOA23 product beyond the GitHub release asset (for example an archive DOI).

## Future temperature products (not implemented)

A seasonal or monthly WOA23 field is a different file of the same layout and a
different `TemperatureProduct`; the inversion is unchanged. Two caveats must be
resolved before that is offered: the GISS d18O_w field is a single annual
climatology with no seasonal or interannual signal (seasonal temperature with
annual d18O_w mixes time bases), and, to the best of our knowledge, the WOA23
seasonal/monthly fields do not reach the depth of the annual field (to be
verified when those files are acquired).
