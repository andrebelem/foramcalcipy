"""Environmental data sources: how T(z) and d18O_w(z) reach the inversion.

An `EnvironmentSource` turns a requested latitude/longitude into an
`foramcalcipy.data.EnvironmentalProfile`. Two sources exist; the depth
inversion (`foramcalcipy.core`) only ever sees the resulting profile and
performs no environmental interpolation of its own.

``HybridRuntimeSource`` (id ``"hybrid_v0.2.1"``)
    The v0.2.1 behaviour, unchanged: the packaged hybrid NetCDF (GISS d18O with
    WOA23 temperature interpolated onto the GISS grid, gaps filled by
    nearest-neighbour operations at build time) queried through
    `foramcalcipy.data.get_environmental_profile`. Kept for exact historical
    reproduction (combine with ``inversion_method="legacy"``).

``NativeGridSource`` (id ``"native_woa23_giss"``; the default since v0.3.0, see
``DEFAULT_ENVIRONMENT``; install its data with ``foramcalcipy-data install``)
    GISS-centred, WOA-native retrieval. Each variable keeps its own grid and
    its own validity mask:

    * seawater d18O: the ORIGINAL NASA GISS v1.1 file
      (``calculated_d18O_v1_1.nc``, 1 degree, 33 levels, VSMOW) read directly;
      returned UNCHANGED on the VSMOW scale (``EnvironmentalProfile.d18o_w_scale ==
      "VSMOW"``); no fixed VSMOW-to-VPDB offset is applied here. The calibration's
      own factor (``-vpdb_corr`` of the equation evaluated) is added once, in
      `foramcalcipy.core` (the legacy hybrid NetCDF is never opened). Its levels
      define the common vertical reference;
    * temperature: WOA23 ``t_an`` on its native 0.25 degree grid, sampled
      EXACTLY at the GISS levels (all GISS levels are WOA23 standard levels, so
      no vertical interpolation is involved), distributed as a prepared
      product (``scripts/prepare_woa23_native.py``).

    Spatial rule. A point strictly inside a box uses the box CONTAINING it (both
    variables). A WOA23 temperature point exactly on a box edge or corner is a TIE
    between two or four equally near boxes: candidates without a usable temperature
    profile are excluded; ETOPO 2022 at the requested point separates levels in the
    water column from levels below the local seabed; the candidate with the most
    usable, not-below-seabed levels is chosen (then the deepest such level; then,
    reported as ``deterministic_tiebreak``, the lowest latitude and longitude
    index). No direction is preferred, every candidate's coverage is kept in
    ``SourceRecord.candidates`` and nothing is averaged. The GISS box keeps the
    half-open rule (``[edge_k, edge_(k+1))``; the higher-index box on an edge, with
    ``edge_cell=True``). There is no averaging of adjacent boxes and no automatic substitution of another box: a
    box without data yields an ``environment_status`` of ``"no_d18o"`` or
    ``"no_temperature"`` and an all-NaN profile. An opt-in
    ``nearest_wet_fallback=True`` (off by default, not exposed in the frontend)
    substitutes the nearest wet box and records ``fallback_used`` and its
    distance.

    Vertical rule: a level is usable only where BOTH variables are finite;
    neither variable's mask overrides the other's. Temperature is never
    extrapolated or filled, in depth or horizontally; missing levels stay NaN
    and are never interpolated across (the inversion never bridges them either).

Bathymetry: ``EtopoBathymetry`` samples the original ETOPO 2022 60 arc-second bed
file (containing pixel, no interpolation) and reports ocean depth, land elevation or
unavailable bathymetry, whether usable levels lie below the local seabed, and a polar
ice caution. It is a diagnostic and a tie-ranking aid, never an inversion constraint.

Environmental status (``EnvironmentalProfile.environment_status``) describes
DATA availability only; it is independent of, and must not be read as, the
numerical ``solution_status`` of the inversion or a statement about biological
or calibration validity.

Future temperature products (WOA23 decadal seasonal/monthly fields) are
selected through `TemperatureProduct`, not through the inversion; no seasonal
processing exists yet.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import xarray as xr

from foramcalcipy import datasets as _datasets
from foramcalcipy.data import (
    D18O_W_SCALE_LEGACY,
    D18O_W_SCALE_VSMOW,
    BathymetryRecord,
    CandidateRecord,
    CoordinateError,
    EnvironmentalProfile,
    RuntimeDatasetError,
    SourceRecord,
    _distance_nm,
    _validate_latitude,
    _validate_longitude,
    get_environmental_profile,
)

__all__ = [
    "EtopoBathymetry",
    "ETOPO_2022_SHA256",
    "default_etopo_path",
    "ENV_HYBRID",
    "ENV_NATIVE",
    "ENVIRONMENTS",
    "DEFAULT_ENVIRONMENT",
    "EnvironmentSource",
    "HybridRuntimeSource",
    "NativeGridSource",
    "GissProduct",
    "TemperatureProduct",
    "VSMOW_TO_VPDB_OFFSET",
    "default_environment",
    "default_giss_path",
    "default_temperature_product_path",
    "native_product_available",
    "resolve_environment",
    "validate_environment",
]

logger = logging.getLogger(__name__)

ENV_HYBRID = "hybrid_v0.2.1"
ENV_NATIVE = "native_woa23_giss"
ENVIRONMENTS = (ENV_NATIVE, ENV_HYBRID)

# The default environment since v0.3.0 (PI decision): ``environment=None`` resolves to
# this source in the library, batch, comparison and the Streamlit frontend alike.
# The v0.2.1 hybrid source is available only by explicit request
# (``environment="hybrid_v0.2.1"``, normally with ``inversion_method="legacy"``).
DEFAULT_ENVIRONMENT = ENV_NATIVE

_PRODUCT_ENV_VAR = "FORAMCALCIPY_WOA_TEMPERATURE"
_PRODUCT_FILENAME = "woa23_decav_t_an_0.25deg_giss_levels.nc"

_GISS_ENV_VAR = "FORAMCALCIPY_GISS_D18O"
_GISS_FILENAME = "calculated_d18O_v1_1.nc"
# SHA-256 of the original GISS v1.1 file confirmed by the PI as the reference
# (used by ``NativeGridSource.verify_giss_checksum``; not enforced at load time).
GISS_V11_SHA256 = "b368b3bc01d135b5c82a8d0be4f36f731396a56c6c04eb259f80014566aee865"

# The fixed VSMOW -> VPDB offset used when the v0.2.1 hybrid runtime dataset was built:
# d18o_VPDB = d18o - 0.27 (per mil). The NativeGridSource no longer applies
# it: the water stays on VSMOW and each equation's own factor (-vpdb_corr) is added
# once in `foramcalcipy.core`. The constant remains for the legacy hybrid dataset and
# for callers that build their own pre-shifted ``d18o_VPDB`` fields.
VSMOW_TO_VPDB_OFFSET = 0.27
_GISS_MISSING_BELOW = -1e29  # GISS missing_value is -1e30

_ETOPO_ENV_VAR = "FORAMCALCIPY_ETOPO"
_ETOPO_FILENAME = "ETOPO_2022_v1_60s_N90W180_bed.nc"
ETOPO_2022_SHA256 = "d92483407c6a8f87be6fc8a47e4809332357e2d40c90a49de2e91c39cce08c54"
_ICE_CAUTION_LATITUDE = 60.0  # |lat| >= this: bed elevation does not establish open water

TIE_RULE_COVERAGE = "coverage"
TIE_RULE_NORTHEAST = "northeast"  # interim prototyping rule, kept ONLY for sensitivity studies

_DEPTH_TOL = 1e-6
_EDGE_TOL = 1e-9


@runtime_checkable
class EnvironmentSource(Protocol):
    """Anything that can return an `EnvironmentalProfile` for a coordinate."""

    source_id: str

    def profile(self, latitude: float, longitude: float) -> EnvironmentalProfile: ...


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def _usable_summary(
    depth: np.ndarray, temperature: np.ndarray, d18o: np.ndarray, depth_max: "float | None"
) -> dict:
    usable = np.isfinite(temperature) & np.isfinite(d18o)
    n_usable = int(usable.sum())
    below = 0
    if depth_max is not None and n_usable:
        below = int((usable & (depth > -depth_max)).sum())
    return dict(
        n_levels_total=int(depth.size),
        n_levels_usable=n_usable,
        deepest_usable_depth=float(depth[usable].max()) if n_usable else float("nan"),
        temperature_missing_depths=tuple(float(z) for z in depth[~np.isfinite(temperature)]),
        d18o_missing_depths=tuple(float(z) for z in depth[~np.isfinite(d18o)]),
        n_levels_below_box_bathymetry=below,
    )


def _status(t_available: bool, d_available: bool, n_usable: int) -> str:
    if not d_available:
        return "no_d18o"
    if not t_available:
        return "no_temperature"
    return "ok" if n_usable >= 2 else "insufficient_levels"


# ---------------------------------------------------------------------------
# hybrid (v0.2.1)
# ---------------------------------------------------------------------------


class HybridRuntimeSource:
    """The v0.2.1 hybrid runtime dataset (unchanged numerical behaviour).

    Delegates to `foramcalcipy.data.get_environmental_profile` and only adds
    provenance/diagnostic fields to the returned profile; every legacy field
    keeps its exact v0.2.1 value. Temperature and d18O come from the SAME
    cell, so both source records describe that cell.
    """

    source_id = ENV_HYBRID

    def __init__(self, dataset: xr.Dataset):
        self.dataset = dataset

    def profile(self, latitude: float, longitude: float) -> EnvironmentalProfile:
        base = get_environmental_profile(self.dataset, latitude, longitude)
        lat_c = self.dataset["lat"].values
        res = float(abs(lat_c[1] - lat_c[0])) if lat_c.size > 1 else float("nan")
        n_t = int(np.isfinite(base.temperature).sum())
        n_d = int(np.isfinite(base.d18o_w).sum())
        rec = dict(
            resolution_deg=res,
            cell_latitude=base.used_latitude,
            cell_longitude=base.used_longitude,
            distance_nm=base.distance_nm,
            method="nearest_valid_cell",
            edge_cell=False,
            available=True,
        )
        summary = _usable_summary(base.depth, base.temperature, base.d18o_w, base.depth_max)
        return replace(
            base,
            environment_source=self.source_id,
            temperature_source=SourceRecord(
                product="v0.2.1 hybrid dataset t_an (WOA23 0.25deg interpolated to the GISS grid; "
                "gaps filled at build time)",
                n_valid_levels=n_t,
                **rec,
            ),
            d18o_source=SourceRecord(
                product="v0.2.1 hybrid dataset d18o_VPDB (GISS v1.1 minus 0.27)",
                n_valid_levels=n_d,
                **rec,
            ),
            environment_status=_status(True, True, summary["n_levels_usable"]),
            **summary,
        )


# ---------------------------------------------------------------------------
# native grids
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TemperatureProduct:
    """A prepared temperature product (file + descriptive metadata).

    Today only the WOA23 decadal-average ANNUAL field exists
    (``period="annual"``). A seasonal or monthly field is a different file of
    the same layout and a different ``TemperatureProduct``; nothing in the
    inversion changes.
    """

    path: Path
    variable: str = "t_an"
    period: str = "annual"

    @classmethod
    def default(cls) -> "TemperatureProduct":
        return cls(default_temperature_product_path())


@dataclass(frozen=True)
class GissProduct:
    """The original NASA GISS v1.1 seawater d18O file (VSMOW, per mil)."""

    path: Path
    variable: str = "d18o"

    @classmethod
    def default(cls) -> "GissProduct":
        return cls(default_giss_path())


def _open_product(path: Path, asset_id: str) -> "xr.Dataset":
    """`xr.open_dataset` with an actionable error when the file is unreadable."""
    try:
        return xr.open_dataset(path)
    except Exception as exc:  # netCDF4/h5py raise heterogeneous errors for truncated files
        raise RuntimeDatasetError(
            f"{path} exists but could not be read as NetCDF ({type(exc).__name__}: {exc}). The file may be "
            "truncated or corrupted: run `foramcalcipy-data verify` and, if it reports a mismatch, "
            "`foramcalcipy-data install --force`."
        ) from exc


def default_giss_path() -> Path:
    """Path of the original GISS file (``FORAMCALCIPY_GISS_D18O`` overrides the
    default location ``data/raw/calculated_d18O_v1_1.nc``)."""
    env = os.environ.get(_GISS_ENV_VAR)
    return Path(env) if env else _datasets.data_root() / "raw" / _GISS_FILENAME


def default_temperature_product_path() -> Path:
    """Path of the prepared WOA23 0.25 degree product (``FORAMCALCIPY_WOA_TEMPERATURE``
    overrides the packaged default location ``data/native/``)."""
    env = os.environ.get(_PRODUCT_ENV_VAR)
    return Path(env) if env else _datasets.data_root() / "native" / _PRODUCT_FILENAME


def native_product_available() -> bool:
    """True when all native inputs (prepared WOA23 product, original GISS file, original ETOPO 2022 file) are installed."""
    return (default_temperature_product_path().exists() and default_giss_path().exists()
            and default_etopo_path().exists())


def default_environment() -> str:
    """Environment used when none is requested: `DEFAULT_ENVIRONMENT` (native).

    Single source of truth for the library (``environment=None``), batch,
    comparison and the Streamlit frontend. There is deliberately no environment
    variable or installation-dependent fallback: the hybrid v0.2.1 source is used
    only when asked for by name.
    """
    return DEFAULT_ENVIRONMENT


@dataclass
class _Grid:
    """A regular lat/lon grid of box centres with half-open box selection."""

    lat: np.ndarray
    lon: np.ndarray

    def __post_init__(self) -> None:
        self.lat = np.asarray(self.lat, dtype="float64")
        self.lon = np.asarray(self.lon, dtype="float64")
        for name, ax in (("lat", self.lat), ("lon", self.lon)):
            if ax.size < 2 or not np.allclose(np.diff(ax), ax[1] - ax[0], rtol=0, atol=1e-6) or ax[1] <= ax[0]:
                raise RuntimeDatasetError(f"{name} axis must be regular and ascending for box selection.")
        self.dlat = float(self.lat[1] - self.lat[0])
        self.dlon = float(self.lon[1] - self.lon[0])
        self._lat0 = float(self.lat[0]) - self.dlat / 2
        self._lon0 = float(self.lon[0]) - self.dlon / 2

    @staticmethod
    def _index(x: float, x0: float, dx: float, n: int) -> tuple[int, bool]:
        pos = (x - x0) / dx
        nearest = round(pos)
        edge = abs(pos - nearest) < _EDGE_TOL
        if edge:
            pos = float(nearest)
        return int(np.clip(np.floor(pos), 0, n - 1)), bool(edge)

    @staticmethod
    def _indices(x: float, x0: float, dx: float, n: int) -> tuple[list[int], bool]:
        """Indices of ALL boxes equally near ``x`` along one axis: two on an interior edge, one otherwise."""
        pos = (x - x0) / dx
        nearest = round(pos)
        if abs(pos - nearest) < _EDGE_TOL:
            lo, hi = nearest - 1, nearest
            idx = [k for k in (lo, hi) if 0 <= k < n]
            return (idx or [int(np.clip(nearest, 0, n - 1))]), True
        return [int(np.clip(np.floor(pos), 0, n - 1))], False

    def tied(self, latitude: float, longitude: float) -> tuple[list[tuple[int, int]], bool]:
        """Every box equally near the point (``(lat idx, lon idx)``, ascending) and the edge flag.

        A point strictly inside a box has exactly one candidate; on a shared edge it has two, on
        a shared corner four. The outer boundary of the grid yields a single (clipped) candidate
        but is still flagged as an edge.
        """
        li, e1 = self._indices(latitude, self._lat0, self.dlat, self.lat.size)
        lj, e2 = self._indices(longitude, self._lon0, self.dlon, self.lon.size)
        return [(i, j) for i in li for j in lj], bool(e1 or e2)

    def containing(self, latitude: float, longitude: float) -> tuple[int, int, bool]:
        """(lat index, lon index, on_edge) of the half-open box containing the point.

        A point on a shared edge goes to the higher-index box. ``on_edge`` is
        also ``True`` on the outer boundary of the grid (e.g. 90N, +-180).
        """
        i, e1 = self._index(latitude, self._lat0, self.dlat, self.lat.size)
        j, e2 = self._index(longitude, self._lon0, self.dlon, self.lon.size)
        return i, j, (e1 or e2)


def _chord_nearest(grid: _Grid, wet: np.ndarray, latitude: float, longitude: float) -> "tuple[int, int] | None":
    """Nearest wet box by chord distance (great-circle consistent). Used only by the opt-in fallback."""
    ii, jj = np.nonzero(wet)
    if ii.size == 0:
        return None
    la = np.radians(grid.lat[ii])
    lo = np.radians(grid.lon[jj])
    p, q = np.radians(latitude), np.radians(longitude)
    d = (np.cos(la) * np.cos(lo) - np.cos(p) * np.cos(q)) ** 2 \
        + (np.cos(la) * np.sin(lo) - np.cos(p) * np.sin(q)) ** 2 \
        + (np.sin(la) - np.sin(p)) ** 2
    k = int(np.argmin(d))
    return int(ii[k]), int(jj[k])


def default_etopo_path() -> Path:
    """Path of the original ETOPO 2022 file (``FORAMCALCIPY_ETOPO`` overrides the default
    ``data/raw/ETOPO_2022_v1_60s_N90W180_bed.nc``)."""
    env = os.environ.get(_ETOPO_ENV_VAR)
    return Path(env) if env else _datasets.data_root() / "raw" / _ETOPO_FILENAME


class EtopoBathymetry:
    """Independent local bathymetry from NOAA NCEI ETOPO 2022 (60 arc-second, bedrock, "bed").

    Sampling method: NO interpolation. The value of the 1 arc-minute pixel CONTAINING the
    requested point is used (the half-open box rule of the other grids). A point exactly on a
    pixel edge (every x.5 degree coordinate is one) is shared by two or four pixels; all of them
    are read, listed in ``BathymetryRecord.sample_elevations``, and the ocean pixel with the
    SHALLOWEST seabed defines the bottom depth (the conservative choice for the admissibility
    diagnostic). The original file is only read, never modified; 1,350 x 2,700-pixel blocks are
    decoded on demand and the last ``max_cached_blocks`` are kept.

    Elevation ``z`` is metres, positive up, referenced to EGM2008 height. ``z < 0`` is ocean
    (bottom depth ``-z``, positive down), ``z >= 0`` is land (a value of exactly 0 is treated as
    land), a missing value is "unavailable". The ``bed`` product is bed elevation: under ice
    shelves, ice sheets and sea ice it does NOT establish the presence of open ocean, so
    ``ice_caution`` is set poleward of ``60`` degrees (a flag only).
    Bathymetry is a diagnostic here, never a hard constraint.
    """

    source_id = "ETOPO 2022 v1 60 arc-second bedrock"

    def __init__(self, source: "str | Path | xr.Dataset | None" = None, *, max_cached_blocks: int = 4):
        if isinstance(source, xr.Dataset):
            ds, self._owns, self._path = source, False, None
        else:
            path = Path(source) if source is not None else default_etopo_path()
            if not path.exists():
                raise FileNotFoundError(
                    _datasets.missing_assets_message(path, "etopo2022_60s_bed")
                )
            ds, self._owns, self._path = _open_product(path, "etopo2022_60s_bed"), True, path
        if "z" not in ds.data_vars or set(ds["z"].dims) != {"lat", "lon"}:
            raise RuntimeDatasetError("The ETOPO dataset needs a variable 'z' on dims (lat, lon).")
        self._ds = ds
        self._z = ds["z"].transpose("lat", "lon")
        self._grid = _Grid(ds["lat"].values, ds["lon"].values)
        chunks = ds["z"].encoding.get("chunksizes") or (1350, 2700)
        names = ds["z"].dims
        self._bh, self._bw = (int(chunks[names.index("lat")]), int(chunks[names.index("lon")]))
        self._cache: "dict[tuple[int, int], np.ndarray]" = {}
        self._max_blocks = max(1, int(max_cached_blocks))
        self._res_arcmin = self._grid.dlat * 60.0

    def close(self) -> None:
        if self._owns:
            self._ds.close()

    @property
    def path(self) -> "Path | None":
        return self._path

    def verify_checksum(self) -> bool:
        """SHA-256 of the file against the pinned `ETOPO_2022_SHA256` (reads ~1 GB)."""
        if self._path is None:
            raise ValueError("verify_checksum requires a file-backed source.")
        h = hashlib.sha256()
        with open(self._path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 22), b""):
                h.update(block)
        return h.hexdigest() == ETOPO_2022_SHA256

    def _pixel(self, i: int, j: int) -> float:
        key = (i // self._bh, j // self._bw)
        blk = self._cache.pop(key, None)
        if blk is None:
            i0, j0 = key[0] * self._bh, key[1] * self._bw
            blk = np.asarray(self._z.isel(lat=slice(i0, i0 + self._bh), lon=slice(j0, j0 + self._bw)).values)
        self._cache[key] = blk  # most recently used last
        while len(self._cache) > self._max_blocks:
            self._cache.pop(next(iter(self._cache)))
        return float(blk[i - key[0] * self._bh, j - key[1] * self._bw])

    def block_key(self, latitude: float, longitude: float) -> "tuple[int, int]":
        """Index of the decoded block that holds the point's pixel (used to order batch processing)."""
        (i, j), = [self._grid.containing(latitude, longitude)[:2]]
        return (i // self._bh, j // self._bw)

    def sample(self, latitude: float, longitude: float) -> BathymetryRecord:
        pixels, edge = self._grid.tied(latitude, longitude)
        z = [self._pixel(i, j) for i, j in pixels]
        finite = [v for v in z if np.isfinite(v)]
        ocean = [v for v in finite if v < 0.0]
        if ocean:
            cls, elev, bottom = "ocean", max(ocean), -max(ocean)  # shallowest seabed
        elif finite:
            cls, elev, bottom = "land", max(finite), float("nan")
        else:
            cls, elev, bottom = "unavailable", float("nan"), float("nan")
        return BathymetryRecord(
            source=self.source_id, resolution_arcmin=self._res_arcmin,
            sampling="containing_pixel" if len(pixels) == 1 else "tied_pixels_shallowest_seabed",
            classification=cls, elevation_m=float(elev), bottom_depth_m=float(bottom),
            n_samples=len(pixels), edge_cell=bool(edge), sample_elevations=tuple(float(v) for v in z),
            ice_caution=bool(abs(latitude) >= _ICE_CAUTION_LATITUDE),
        )


class NativeGridSource:
    """GISS-centred, WOA-native environmental source (see module docstring).

    Parameters
    ----------
    d18o:
        Seawater d18O source. ``None`` (default): the original GISS v1.1 file at
        `default_giss_path`. A path or `GissProduct`: that original file
        (variable ``d18o``, VSMOW, per mil). An ``xarray.Dataset`` (tests and
        custom data only) on dims ``(depth, lat, lon)`` with either ``d18o_VPDB``
        (a pre-shifted legacy field: used as is, ``d18o_w_scale`` is
        ``"legacy_vpdb_fixed_offset"`` and ``vpdb_corr`` is not applied on top) or
        ``d18o`` (VSMOW; kept on VSMOW, ``d18o_w_scale == "VSMOW"``, and the
        equation's ``-vpdb_corr`` is added once in the core). For a file this is
        always the VSMOW variable. The legacy hybrid NetCDF is not used.
    temperature:
        A `TemperatureProduct`, a path, an in-memory ``xarray.Dataset`` (tests),
        or ``None`` for the default product (see
        `default_temperature_product_path`). The product holds ``t_an`` on its
        own ``(depth, lat, lon)`` grid at (a subset of) the GISS depth levels.
        Reference levels absent from the product are NaN, never interpolated.
    bathymetry:
        Independent local bathymetry for the admissibility diagnostic and the
        tie ranking: an `EtopoBathymetry`, a path to the original ETOPO 2022
        file, an in-memory dataset with ``z`` (tests), ``None`` (default: the
        file at `default_etopo_path`, which must exist), or ``False`` to disable
        bathymetry explicitly (ties are then ranked by usable levels only and the
        profile reports no bathymetry). The hybrid ``depth_min``/``depth_max`` are
        never used. Bathymetry is a diagnostic; it never changes the inversion.
    tie_rule:
        ``"coverage"`` (default): a point exactly on a WOA23 box edge or corner is
        shared by two or four equally near boxes; boxes without a usable
        temperature profile are excluded and the one with the most usable levels
        that are not below the local seabed is chosen (then the deepest such level;
        then the lowest latitude index, then the lowest longitude index, reported
        as ``"deterministic_tiebreak"``). ``"northeast"``: the interim prototyping rule
        (higher-index box), kept only for sensitivity studies.
    nearest_wet_fallback:
        Opt-in (default ``False``). When ``True`` a dry containing box is
        replaced by the nearest wet box of that variable; the substitution and
        its distance are recorded. Not used by default.
    """

    source_id = ENV_NATIVE

    def __init__(
        self,
        d18o: "GissProduct | str | Path | xr.Dataset | None" = None,
        temperature: "TemperatureProduct | str | Path | xr.Dataset | None" = None,
        *,
        bathymetry: "EtopoBathymetry | str | Path | xr.Dataset | bool | None" = None,
        tie_rule: str = TIE_RULE_COVERAGE,
        nearest_wet_fallback: bool = False,
    ):
        if tie_rule not in (TIE_RULE_COVERAGE, TIE_RULE_NORTHEAST):
            raise ValueError(f"tie_rule must be {TIE_RULE_COVERAGE!r} or {TIE_RULE_NORTHEAST!r}; got {tie_rule!r}.")
        self.tie_rule = tie_rule
        self.nearest_wet_fallback = bool(nearest_wet_fallback)
        self._owns_bathy = False
        if bathymetry is False:
            self._bathy = None
        elif isinstance(bathymetry, EtopoBathymetry):
            self._bathy = bathymetry
        else:
            self._bathy = EtopoBathymetry(bathymetry)
            self._owns_bathy = True
        self._giss_path: "Path | None" = None

        # --- GISS (d18O) side: loaded once (8.5 MB) -----------------------------
        if isinstance(d18o, xr.Dataset):
            giss = d18o
            owns = False
            self._d18o_label = "GISS d18O v1.1 (in-memory dataset)"
        else:
            if isinstance(d18o, GissProduct):
                gp = d18o
            elif d18o is not None:
                gp = GissProduct(Path(d18o))
            else:
                gp = GissProduct.default()
            if not gp.path.exists():
                raise FileNotFoundError(
                    _datasets.missing_assets_message(gp.path, "giss_d18o")
                )
            giss = _open_product(gp.path, "giss_d18o")
            owns = True
            self._giss_path = gp.path
            self._d18o_label = "GISS d18O v1.1 (VSMOW)"
        try:
            missing = [n for n in ("depth", "lat", "lon") if n not in giss.dims]
            has_vpdb = "d18o_VPDB" in giss.data_vars
            has_raw = "d18o" in giss.data_vars
            if missing or not (has_vpdb or has_raw):
                raise RuntimeDatasetError(
                    "The d18O dataset needs dims (depth, lat, lon) and the variable 'd18o' (VSMOW) "
                    f"or 'd18o_VPDB'; missing dims {missing}" + ("" if (has_vpdb or has_raw) else " and variable d18o") + "."
                )
            self._depth = np.asarray(giss["depth"].values, dtype="float64")
            if has_raw:
                var = giss["d18o"]
                units = str(var.attrs.get("units", ""))
                if "VSMOW" not in units.upper():
                    raise RuntimeDatasetError(
                        f"GISS variable units are {units!r}; the VSMOW->VPDB offset is applied only to a "
                        "VSMOW variable (refusing to convert twice or to guess the scale)."
                    )
                raw = np.asarray(var.transpose("depth", "lat", "lon").values, dtype="float32")
                raw = np.where(np.isfinite(raw) & (raw > _GISS_MISSING_BELOW), raw, np.float32(np.nan))
                values = raw  # VSMOW, untouched: the equation's own factor is added in the core
                self._d18o_scale = D18O_W_SCALE_VSMOW
            else:
                values = np.asarray(giss["d18o_VPDB"].transpose("depth", "lat", "lon").values, dtype="float32")
                self._d18o_scale = D18O_W_SCALE_LEGACY
            self._d18o = np.asarray(values, dtype="float64")
            self._d_grid = _Grid(giss["lat"].values, giss["lon"].values)
            self._d_wet = np.isfinite(self._d18o).any(axis=0)
        finally:
            if owns:
                giss.close()

        # --- temperature side: lazy column reads -------------------------------
        variable = "t_an"
        if isinstance(temperature, xr.Dataset):
            self._t_ds = temperature
            self._t_label = "in-memory temperature dataset"
            self._t_period = "unknown"
            self._owns_t = False
            self._t_path = None
        else:
            product = (
                temperature if isinstance(temperature, TemperatureProduct)
                else TemperatureProduct(Path(temperature)) if temperature is not None
                else TemperatureProduct.default()
            )
            if not product.path.exists():
                raise FileNotFoundError(
                    _datasets.missing_assets_message(product.path, "woa23_t_an_025")
                )
            self._t_ds = _open_product(product.path, "woa23_t_an_025")
            self._t_path = product.path
            self._t_period = product.period
            self._owns_t = True
            self._t_label = str(self._t_ds.attrs.get("product_id", f"WOA23 {product.variable}"))
            variable = product.variable
        if variable not in self._t_ds.data_vars:
            raise RuntimeDatasetError(f"Temperature product has no variable {variable!r}.")
        tv = self._t_ds[variable]
        if set(tv.dims) != {"depth", "lat", "lon"}:
            raise RuntimeDatasetError(
                f"Temperature variable {variable!r} must have dims (depth, lat, lon); got {tv.dims}."
            )
        self._tv = tv.transpose("depth", "lat", "lon")
        self._t_grid = _Grid(tv["lat"].values, tv["lon"].values)
        t_depth = np.asarray(tv["depth"].values, dtype="float64")
        # exact level matching; a reference level absent from the product is NaN
        self._t_level_idx = np.full(self._depth.size, -1, dtype=int)
        for k, z in enumerate(self._depth):
            hit = np.nonzero(np.abs(t_depth - z) <= _DEPTH_TOL)[0]
            if hit.size:
                self._t_level_idx[k] = int(hit[0])
        self.n_reference_levels_in_product = int((self._t_level_idx >= 0).sum())
        if "ocean_mask" in self._t_ds.data_vars:
            self._t_wet = np.asarray(self._t_ds["ocean_mask"].values).astype(bool)
        else:
            self._t_wet = np.asarray(self._tv.notnull().any("depth").values)
        self._t_res = self._t_grid.dlat

    # -- construction helper ------------------------------------------------
    def close(self) -> None:
        if self._owns_t:
            self._t_ds.close()
        if self._owns_bathy and self._bathy is not None:
            self._bathy.close()

    @property
    def bathymetry(self) -> "EtopoBathymetry | None":
        return self._bathy

    def locality_key(self, latitude: float, longitude: float) -> "tuple[int, int]":
        """Ordering hint for batch processing (rows sharing a key reuse the same decoded bathymetry block)."""
        return self._bathy.block_key(latitude, longitude) if self._bathy is not None else (0, 0)

    @property
    def giss_path(self) -> "Path | None":
        return self._giss_path

    def verify_giss_checksum(self) -> bool:
        """SHA-256 of the GISS file against the pinned `GISS_V11_SHA256`."""
        if self._giss_path is None:
            raise ValueError("verify_giss_checksum requires a file-backed GISS source.")
        h = hashlib.sha256()
        with open(self._giss_path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest() == GISS_V11_SHA256

    @property
    def temperature_product_path(self) -> "Path | None":
        return self._t_path

    # -- integrity -----------------------------------------------------------
    def verify_checksum(self) -> bool:
        """Compare the SHA-256 of the product file with the one recorded in the
        manifest next to it (``MANIFEST.json``)."""
        if self._t_path is None:
            raise ValueError("verify_checksum requires a file-backed product.")
        expected = None
        manifest = self._t_path.with_name("MANIFEST.json")
        if manifest.exists():
            expected = json.loads(manifest.read_text(encoding="utf8")).get("products", {}).get(
                self._t_path.name, {}).get("sha256")
        if not expected:
            raise ValueError("No recorded checksum found (MANIFEST.json missing).")
        h = hashlib.sha256()
        with open(self._t_path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest() == expected

    # -- retrieval -----------------------------------------------------------
    def _temperature_column(self, i: int, j: int) -> np.ndarray:
        raw = np.asarray(self._tv.isel(lat=i, lon=j).values, dtype="float64")
        out = np.full(self._depth.size, np.nan)
        ok = self._t_level_idx >= 0
        out[ok] = raw[self._t_level_idx[ok]]
        return out

    def _select_temperature_box(
        self, latitude: float, longitude: float, d18o: np.ndarray, bottom: "float | None",
    ) -> "tuple[int, int, bool, bool, np.ndarray, str, tuple[CandidateRecord, ...]]":
        """Choose the WOA23 box; returns (i, j, edge, fallback, column, resolution, candidates)."""
        cells, edge = self._t_grid.tied(latitude, longitude)
        info = []
        for (i, j) in cells:
            col = self._temperature_column(i, j)
            wet = bool(self._t_wet[i, j]) and bool(np.isfinite(col).any())
            usable = np.isfinite(col) & np.isfinite(d18o)
            adm = usable & (self._depth <= bottom + _DEPTH_TOL) if bottom is not None else usable
            info.append(dict(
                ij=(i, j), col=col, wet=wet, n_valid=int(np.isfinite(col).sum()), n_usable=int(usable.sum()),
                n_adm=int(adm.sum()),
                deepest=float(self._depth[adm].max()) if adm.any() else float("nan"),
                lat=float(self._t_grid.lat[i]), lon=float(self._t_grid.lon[j]),
            ))
        for c in info:
            c["dist"] = _distance_nm(latitude, longitude, c["lat"], c["lon"])
            c["excluded"] = not c["wet"]
        ranked_by = "admissible" if bottom is not None else "usable"
        if len(info) == 1:
            chosen, resolution = info[0], "none"
        elif self.tie_rule == TIE_RULE_NORTHEAST:
            chosen, resolution = max(info, key=lambda c: c["ij"]), "northeast_rule"
        else:
            pool = [c for c in info if not c["excluded"]] or info
            key1 = lambda c: c["n_adm"] if bottom is not None else c["n_usable"]  # noqa: E731
            best1 = max(key1(c) for c in pool)
            tier1 = [c for c in pool if key1(c) == best1]
            if len(tier1) == 1:
                chosen, resolution = tier1[0], f"most_{ranked_by}_levels"
            else:
                key2 = lambda c: -1.0 if np.isnan(c["deepest"]) else c["deepest"]  # noqa: E731
                best2 = max(key2(c) for c in tier1)
                tier2 = [c for c in tier1 if key2(c) == best2]
                if len(tier2) == 1:
                    chosen, resolution = tier2[0], "deepest_level"
                else:
                    chosen, resolution = min(tier2, key=lambda c: c["ij"]), "deterministic_tiebreak"
        cands = tuple(
            CandidateRecord(
                cell_latitude=c["lat"], cell_longitude=c["lon"], distance_nm=c["dist"],
                n_valid_levels=c["n_valid"], n_usable_levels=c["n_usable"], n_admissible_levels=c["n_adm"],
                deepest_usable_depth=c["deepest"], available=c["wet"], excluded=c["excluded"] and len(info) > 1,
                selected=c is chosen,
                reason=("no temperature" if c["excluded"] else ""),
            )
            for c in info
        ) if len(info) > 1 else ()
        i, j = chosen["ij"]
        fallback = False
        col = chosen["col"]
        if not self._t_wet[i, j] and self.nearest_wet_fallback:
            near = _chord_nearest(self._t_grid, self._t_wet, latitude, longitude)
            if near is not None:
                i, j, fallback = near[0], near[1], True
                col = self._temperature_column(i, j)
        return i, j, edge, fallback, col, resolution, cands

    def profile(self, latitude: float, longitude: float) -> EnvironmentalProfile:
        _validate_latitude(latitude)
        _validate_longitude(longitude)
        diagnostics: list[str] = []

        # ---- d18O (GISS) box: containing box; GISS edge ties keep the higher-index box ---------
        di, dj, d_edge = self._d_grid.containing(latitude, longitude)
        d_fallback = False
        if not self._d_wet[di, dj] and self.nearest_wet_fallback:
            near = _chord_nearest(self._d_grid, self._d_wet, latitude, longitude)
            if near is not None:
                di, dj, d_fallback = near[0], near[1], True
        d_lat, d_lon = float(self._d_grid.lat[di]), float(self._d_grid.lon[dj])
        d18o = self._d18o[:, di, dj].copy()
        d_avail = bool(self._d_wet[di, dj])
        d_dist = _distance_nm(latitude, longitude, d_lat, d_lon)

        # ---- independent local bathymetry (diagnostic) ---------------------------------------
        bathy = self._bathy.sample(latitude, longitude) if self._bathy is not None else None
        bottom = bathy.bottom_depth_m if bathy is not None and bathy.classification == "ocean" else None

        # ---- temperature (WOA23) box -----------------------------------------------------------
        ti, tj, t_edge, t_fallback, temperature, t_resolution, t_cands = self._select_temperature_box(
            latitude, longitude, d18o, bottom)
        t_lat, t_lon = float(self._t_grid.lat[ti]), float(self._t_grid.lon[tj])
        t_avail = bool(self._t_wet[ti, tj]) and bool(np.isfinite(temperature).any())
        t_dist = _distance_nm(latitude, longitude, t_lat, t_lon)

        summary = _usable_summary(self._depth, temperature, d18o, None)
        status = _status(t_avail, d_avail, summary["n_levels_usable"])
        usable = np.isfinite(temperature) & np.isfinite(d18o)
        n_adm = below = None
        deepest_adm = float("nan")
        if bottom is not None:
            adm = usable & (self._depth <= bottom + _DEPTH_TOL)
            n_adm, below = int(adm.sum()), int((usable & ~adm).sum())
            deepest_adm = float(self._depth[adm].max()) if adm.any() else float("nan")

        diagnostics.append(
            f"Environment: native WOA23 0.25deg + GISS 1deg; d18O box ({d_lat:.3f}, {d_lon:.3f}) "
            f"[{d_dist:.1f} nm from its centre], temperature box ({t_lat:.3f}, {t_lon:.3f}) "
            f"[{t_dist:.1f} nm from its centre]."
        )
        if t_cands:
            diagnostics.append(
                f"Requested point lies exactly on a WOA23 box edge/corner shared by {len(t_cands)} equally near "
                f"boxes; selected by rule '{t_resolution}' (usable levels per candidate: "
                + ", ".join(f"{c.n_usable_levels}" + ("*" if c.selected else "") for c in t_cands) + ")."
            )
            if t_resolution == "deterministic_tiebreak":
                diagnostics.append(
                    "Tie between candidates with identical coverage resolved by the deterministic rule "
                    "(lowest latitude index, then lowest longitude index)."
                )
        if d_edge and not t_cands:
            diagnostics.append("Requested point lies exactly on a grid-box edge; the higher-index box was used.")
        elif d_edge:
            diagnostics.append("Requested point lies on a GISS box edge; the higher-index GISS box was used.")
        if d_fallback or t_fallback:
            diagnostics.append("Opt-in nearest-wet fallback replaced a dry containing box.")
        if bathy is not None:
            if bathy.classification == "ocean":
                diagnostics.append(
                    f"ETOPO 2022 local seabed: {bathy.bottom_depth_m:.0f} m ({bathy.sampling}); "
                    f"{below} usable level(s) lie below it (diagnostic only)."
                )
            elif bathy.classification == "land":
                diagnostics.append(
                    f"ETOPO 2022 gives land (elevation {bathy.elevation_m:.0f} m) at the requested point; "
                    "admissibility of levels cannot be assessed."
                )
            else:
                diagnostics.append("ETOPO 2022 bathymetry unavailable at the requested point.")
            if bathy.ice_caution:
                diagnostics.append(
                    "Caution: polar latitude; ETOPO bed elevation does not establish open ocean beneath "
                    "ice shelves, ice sheets or sea ice."
                )
        if status == "no_d18o":
            diagnostics.append("No d18O_w data in the selected GISS box (no substitute box is used).")
        elif status == "no_temperature":
            diagnostics.append("No WOA23 temperature data in the selected 0.25deg box (no substitute box is used).")
        elif status == "insufficient_levels":
            diagnostics.append(
                f"Only {summary['n_levels_usable']} level(s) have both temperature and d18O_w; at least 2 are needed."
            )
        if d_avail and t_avail:
            n_t_missing = len(summary["temperature_missing_depths"])
            n_d_missing = len(summary["d18o_missing_depths"])
            if n_t_missing:
                diagnostics.append(
                    f"{n_t_missing} of {summary['n_levels_total']} reference levels have no WOA23 temperature "
                    "(not filled or extrapolated)."
                )
            if n_d_missing:
                diagnostics.append(
                    f"{n_d_missing} of {summary['n_levels_total']} reference levels have no GISS d18O_w."
                )

        t_method = (
            "nearest_wet_cell" if t_fallback
            else "containing_cell" if not t_cands
            else {"northeast_rule": "tied_cell_northeast", "deterministic_tiebreak": "tied_cell_deterministic_tiebreak"}
            .get(t_resolution, "tied_cell_" + t_resolution)
        )
        d_rec = SourceRecord(
            product=self._d18o_label, resolution_deg=self._d_grid.dlat,
            cell_latitude=d_lat, cell_longitude=d_lon, distance_nm=d_dist,
            method="nearest_wet_cell" if d_fallback else "containing_cell", edge_cell=d_edge,
            available=d_avail, n_valid_levels=int(np.isfinite(d18o).sum()), fallback_used=d_fallback,
        )
        t_rec = SourceRecord(
            product=f"{self._t_label} ({self._t_period})", resolution_deg=self._t_res,
            cell_latitude=t_lat, cell_longitude=t_lon, distance_nm=t_dist,
            method=t_method, edge_cell=t_edge,
            available=t_avail, n_valid_levels=int(np.isfinite(temperature).sum()), fallback_used=t_fallback,
            n_candidates=max(1, len(t_cands)), tie_resolution=t_resolution, candidates=t_cands,
        )
        return EnvironmentalProfile(
            requested_latitude=float(latitude),
            requested_longitude=float(longitude),
            used_latitude=d_lat,
            used_longitude=d_lon,
            distance_nm=d_dist,
            depth=self._depth.copy(),
            temperature=temperature,
            d18o_w=d18o,
            temperature_std=None,
            depth_min=None,
            depth_max=None,
            is_coastal=False,
            diagnostics=tuple(diagnostics),
            environment_source=self.source_id,
            temperature_source=t_rec,
            d18o_source=d_rec,
            environment_status=status,
            d18o_w_scale=self._d18o_scale,
            bathymetry=bathy,
            n_levels_admissible=n_adm,
            n_levels_below_local_bottom=below,
            deepest_admissible_depth=deepest_adm,
            **summary,
        )


# ---------------------------------------------------------------------------
# resolution of the execution-level option
# ---------------------------------------------------------------------------

_NATIVE_CACHE: "list[tuple[tuple[str, str, str], NativeGridSource]]" = []


def validate_environment(environment: object) -> None:
    """Raise ``ValueError`` unless ``environment`` is ``None``, a known id or a source."""
    if environment is None or isinstance(environment, EnvironmentSource):
        return
    if environment not in ENVIRONMENTS:
        raise ValueError(
            f"environment must be None, one of {ENVIRONMENTS} or an EnvironmentSource; got {environment!r}."
        )


def resolve_environment(dataset: "xr.Dataset | EnvironmentSource | None", environment: object = None) -> EnvironmentSource:
    """Resolve the (dataset, environment) pair of a public call to a source.

    * ``dataset`` is already an `EnvironmentSource`: used as is (``environment``
      must be ``None`` or its id).
    * ``environment is None``: `default_environment()` (the native source). A
      hybrid ``xr.Dataset`` passed together with ``environment=None`` is refused
      (``ValueError``), never silently ignored or silently used.
    * ``environment == "hybrid_v0.2.1"``: `HybridRuntimeSource(dataset)`.
    * ``environment == "native_woa23_giss"``: `NativeGridSource` built from the
      original GISS file, the default prepared WOA23 product and the original
      ETOPO 2022 file (cached per triple of paths). ``dataset`` is ignored (it may be ``None``): the legacy
      hybrid NetCDF is neither opened nor consulted. Raises ``FileNotFoundError``
      if either file is not installed (no fallback to the hybrid source).
    * an `EnvironmentSource` instance as ``environment``: used as is.
    """
    validate_environment(environment)
    if isinstance(environment, EnvironmentSource):
        return environment
    if isinstance(dataset, EnvironmentSource):
        if environment not in (None, dataset.source_id):
            raise ValueError(
                f"dataset is already an EnvironmentSource with id {dataset.source_id!r}; "
                f"environment={environment!r} conflicts with it."
            )
        return dataset
    if environment is None:
        if dataset is not None:
            raise ValueError(
                f"environment=None resolves to the default source {DEFAULT_ENVIRONMENT!r} since v0.3.0, which does not "
                "use a runtime dataset. To use the v0.2.1 hybrid dataset pass environment='hybrid_v0.2.1' "
                "(and inversion_method='legacy' for exact historical reproduction); otherwise omit the dataset."
            )
        environment = default_environment()
    if environment == ENV_HYBRID:
        if dataset is None:
            raise ValueError("The hybrid source needs the runtime dataset; pass load_runtime_dataset().")
        return HybridRuntimeSource(dataset)
    key = (str(default_giss_path()), str(default_temperature_product_path()), str(default_etopo_path()))
    for cached_key, src in _NATIVE_CACHE:
        if cached_key == key:
            return src
    src = NativeGridSource()
    _NATIVE_CACHE.append((key, src))
    del _NATIVE_CACHE[:-2]
    return src
