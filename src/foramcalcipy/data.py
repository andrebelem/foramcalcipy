"""Runtime dataset loading and environmental-profile queries.

This module implements the data-layer step of ForamCalcipy's migration plan
: loading the packaged runtime NetCDF dataset and, given a requested
latitude/longitude, selecting the nearest ocean grid cell that has at least
one valid seawater-d18O value, then extracting its vertical profiles.

Scientific scope and open questions
------------------------------------
This module is a *behavioral* migration of the nearest-valid-cell search and
profile extraction already implemented in the legacy
``new_prototype.ipynb`` batch loop. It deliberately
preserves, without re-deriving or "improving":

- the validity mask (a grid cell is usable if ``d18o_VPDB`` has at least one
  finite value across depth -- other variables are not checked);
- the nearest-cell search metric (squared Euclidean distance in raw
  degrees, masked to +inf on invalid cells -- not a distance-based metric,
  and not weighted by latitude);
- the reported distance metric (a separate planar approximation in
  nautical miles, longitude-weighted by the cosine of the mean latitude --
  intentionally not the same computation as the search above, and not
  haversine/geodesic);
- the coastal-caution threshold on ``depth_min`` (``> -100``).

Isotope scale note: the returned ``d18o_w`` values are exactly the runtime
dataset's ``d18o_VPDB`` variable. That variable was
produced by the dataset-construction notebook as GISS seawater d18O
(VSMOW) shifted by an approximately ``-0.27`` offset and labeled VPDB; this
module does not re-derive, question, or further adjust that value, and does
not apply the equation catalog's separate ``vpdb_corr`` field. The relationship between the
two is not resolved here.

Depth/bathymetry sign note: ``depth`` is positive downward. ``depth_min``
and ``depth_max``, when present, are the negative-elevation bathymetric
extremes of the grid cell (legacy ETOPO-derived convention); they are exposed here only as
diagnostic metadata (mirroring the legacy "Near coast" caution message) and
are never used to reject or constrain a query in this module.

Not implemented here (deliberately): applying
``vpdb_corr`` or ``Calcipy_kwargs``/``d18o_corr``, equation evaluation,
vertical interpolation/extrapolation, best-fit depth selection, and any
bathymetric constraint on the result.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import xarray as xr

# Isotope scale of ``EnvironmentalProfile.d18o_w``.
#   "VSMOW": seawater d18O exactly as in the source file (GISS v1.1, per mil VSMOW). The
#       calibration-specific factor (``-vpdb_corr``) is added once, in
#       `foramcalcipy.core`, according to the equation actually evaluated.
#   "legacy_vpdb_fixed_offset": the v0.2.1 hybrid ``d18o_VPDB`` (VSMOW - 0.27, fixed for
#       every equation) or a caller-supplied pre-shifted ``d18o_VPDB`` field. Used as
#       is; ``vpdb_corr`` is NOT applied again.
D18O_W_SCALE_VSMOW = "VSMOW"
D18O_W_SCALE_LEGACY = "legacy_vpdb_fixed_offset"

__all__ = [
    "D18O_W_SCALE_VSMOW",
    "D18O_W_SCALE_LEGACY",
    "RuntimeDatasetError",
    "CoordinateError",
    "EnvironmentalProfile",
    "SourceRecord",
    "load_runtime_dataset",
    "get_environmental_profile",
    "default_runtime_dataset_path",
]

logger = logging.getLogger(__name__)

# Environment variable that overrides the default runtime dataset path.
_ENV_VAR = "FORAMCALCIPY_RUNTIME_DATASET"
_DEFAULT_FILENAME = "dataset_hybrid_giss_woa23_d18o_vpdb_decav.nc"

# src/foramcalcipy/data.py -> parents[2] is the repository root. Resolved from
# this file's own location, never from the current working directory.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DATASET_PATH = _REPO_ROOT / "data" / "runtime" / _DEFAULT_FILENAME

_REQUIRED_DIMS = ("depth", "lat", "lon")
_REQUIRED_VARS = ("d18o_VPDB", "t_an")
_OPTIONAL_VARS = ("t_sdo", "depth_min", "depth_max")

# Legacy "Near coast" caution threshold on depth_min (negative-elevation
# convention), preserved verbatim from new_prototype.ipynb Cell 7.
_COASTAL_DEPTH_MIN_THRESHOLD = -100.0


class RuntimeDatasetError(ValueError):
    """Raised for structural problems with the runtime dataset."""


class CoordinateError(ValueError):
    """Raised when a requested latitude or longitude is invalid.

    This is a validation error only -- it never triggers a silent
    coordinate conversion (e.g. 0-360 to -180-180 longitude).
    """


@dataclass(frozen=True)
class CandidateRecord:
    """One candidate box of a grid-edge tie (audit trail; see `foramcalcipy.environment`).

    All candidates of a tie are equally near in grid space (the requested point lies
    exactly on their shared edge/corner). ``n_usable_levels`` counts reference
    levels where this candidate's temperature AND the selected GISS d18O are
    finite; ``n_admissible_levels`` those of them that are not deeper than the
    local ETOPO seabed (equal to ``n_usable_levels`` when no ocean bathymetry
    is available).
    """

    cell_latitude: float
    cell_longitude: float
    distance_nm: float
    n_valid_levels: int
    n_usable_levels: int
    n_admissible_levels: int
    deepest_usable_depth: float
    available: bool
    excluded: bool
    selected: bool
    reason: str = ""


@dataclass(frozen=True)
class BathymetryRecord:
    """Local seabed from the independent ETOPO 2022 reference (diagnostic only).

    ``classification`` distinguishes ``"ocean"`` (elevation < 0; ``bottom_depth_m``
    is positive down), ``"land"`` (elevation >= 0) and ``"unavailable"`` (no
    finite sample). ``elevation_m`` is the ETOPO value (positive up, EGM2008
    height, metres); at an exact pixel-edge tie of the 1 arc-minute grid the
    ocean pixel with the SHALLOWEST seabed is used (conservative) and every
    pixel is listed in ``sample_elevations``. ``ice_caution`` flags polar
    latitudes where bed elevation does not establish open water.
    """

    source: str
    resolution_arcmin: float
    sampling: str
    classification: str
    elevation_m: float
    bottom_depth_m: float
    n_samples: int
    edge_cell: bool
    sample_elevations: tuple[float, ...]
    ice_caution: bool
    vertical_datum: str = "EGM2008 height (positive up)"


@dataclass(frozen=True)
class SourceRecord:
    """Provenance of ONE environmental variable in an `EnvironmentalProfile`.

    Each variable (temperature, seawater d18O) is retrieved on its own grid,
    so each has its own record (see `foramcalcipy.environment`).

    Attributes
    ----------
    product:
        Human-readable product identifier (e.g. ``"WOA23 decav annual t_an
        0.25deg"``).
    resolution_deg:
        Horizontal grid spacing of the source grid, degrees (``nan`` if
        unknown).
    cell_latitude, cell_longitude:
        Centre of the source grid box that supplied the column (``nan`` when
        no box was selected).
    distance_nm:
        Planar-approximation distance (nautical miles, same metric as
        ``EnvironmentalProfile.distance_nm``) from the requested point to that
        box CENTRE. For a containing box this is an offset within the box, not
        a search distance.
    method:
        Selection method, e.g. ``"containing_cell"``, ``"nearest_wet_cell"``
        (opt-in fallback) or ``"nearest_valid_cell"`` (v0.2.1 hybrid).
    edge_cell:
        ``True`` when the requested point lies exactly on a box edge (the
        higher-index box was selected by the half-open rule; see
        `foramcalcipy.environment`).
    available:
        ``True`` when the selected box supplied at least one finite value.
    n_valid_levels:
        Finite levels in the column among the common reference levels.
    fallback_used:
        ``True`` only when the opt-in nearest-wet fallback replaced a dry
        containing box.
    """

    product: str
    resolution_deg: float
    cell_latitude: float
    cell_longitude: float
    distance_nm: float
    method: str
    edge_cell: bool
    available: bool
    n_valid_levels: int
    fallback_used: bool = False
    n_candidates: int = 1
    tie_resolution: str = "none"
    candidates: tuple[CandidateRecord, ...] = ()


@dataclass(frozen=True)
class EnvironmentalProfile:
    """Environmental profile at the nearest valid ocean grid cell.

    Attributes
    ----------
    requested_latitude, requested_longitude:
        The coordinates as supplied by the caller, unmodified.
    used_latitude, used_longitude:
        The coordinates of the grid cell actually selected (the nearest
        cell with at least one finite ``d18o_VPDB`` value). Equal to the
        requested coordinates only if they happen to fall exactly on a
        valid grid point.
    distance_nm:
        Planar-approximation distance, in nautical miles, between the
        requested point and the used cell (see module docstring; not the
        same metric used to search for the cell).
    depth:
        Depth levels, meters, positive downward, as declared by the
        dataset's ``depth`` coordinate.
    temperature:
        ``t_an`` profile (degrees Celsius) at the used cell, one value per
        depth level; may contain NaN.
    d18o_w:
        Seawater d18O profile (per mil) at the used cell, one value per
        depth level; may contain NaN. Its isotope scale is ``d18o_w_scale``:
        for the native source it is the GISS VSMOW value, untouched (the
        equation's own factor is added later, in `foramcalcipy.core`); for the
        hybrid source it is the legacy ``d18o_VPDB`` (VSMOW - 0.27).
    d18o_w_scale:
        ``"VSMOW"`` or ``"legacy_vpdb_fixed_offset"`` (see
        `D18O_W_SCALE_VSMOW` / `D18O_W_SCALE_LEGACY`). Decides whether
        `foramcalcipy.core` applies the equation's ``vpdb_corr`` (VSMOW only).
    temperature_std:
        ``t_sdo`` profile (degrees Celsius) at the used cell, when present
        in the dataset; ``None`` otherwise. Not interpreted or propagated
        as an uncertainty here.
    depth_min, depth_max:
        Cell-level bathymetric extremes, when present in the dataset, in
        the dataset's own negative-elevation convention (see module
        docstring). Diagnostic metadata only; never used to reject a
        result here.
    is_coastal:
        ``True`` when the used cell's ``depth_min`` exceeds the legacy
        "Near coast" threshold, mirroring the legacy caution message.
        ``False`` when ``depth_min`` is absent or NaN.
    diagnostics:
        Human-readable diagnostic messages, in the order they were
        generated, mirroring (not identical text to, but same content as)
        the legacy ``Calcipy MSGs`` semicolon-joined string.
    environment_source:
        Identifier of the `foramcalcipy.environment.EnvironmentSource` that
        produced the profile (``"hybrid_v0.2.1"`` or
        ``"native_woa23_giss"``).
    temperature_source, d18o_source:
        Independent `SourceRecord` provenance of the temperature and the
        seawater-d18O columns. Legacy fields above keep their v0.2.1
        meaning for the hybrid source; for the native source
        ``used_latitude``/``used_longitude``/``distance_nm`` refer to the GISS
        (d18O) box, the reference grid.
    environment_status:
        DATA availability, not a numerical solution status: ``"ok"`` (at least
        two levels with both variables finite), ``"no_d18o"``,
        ``"no_temperature"`` (the selected box of that variable has no valid
        data) or ``"insufficient_levels"`` (fewer than two common valid
        levels).
    n_levels_total, n_levels_usable, deepest_usable_depth:
        Reference levels, levels where temperature AND d18O are finite, and
        the deepest such level (m; NaN if none).
    temperature_missing_depths, d18o_missing_depths:
        Reference-level depths at which that variable is missing.
    n_levels_below_box_bathymetry:
        Usable levels deeper than the deepest bathymetry of the GISS 1 degree
        box (``-depth_max``); diagnostic only, never used as a constraint.
    """

    requested_latitude: float
    requested_longitude: float
    used_latitude: float
    used_longitude: float
    distance_nm: float
    depth: npt.NDArray[np.float64]
    temperature: npt.NDArray[np.float64]
    d18o_w: npt.NDArray[np.float64]
    temperature_std: "npt.NDArray[np.float64] | None"
    depth_min: "float | None"
    depth_max: "float | None"
    is_coastal: bool
    diagnostics: tuple[str, ...]
    # --- environmental-source provenance (added with `foramcalcipy.environment`;
    # defaulted so every pre-existing construction/consumer is unaffected) -----
    environment_source: str = "hybrid_v0.2.1"
    temperature_source: "SourceRecord | None" = None
    d18o_source: "SourceRecord | None" = None
    environment_status: str = "ok"
    n_levels_total: int = 0
    n_levels_usable: int = 0
    deepest_usable_depth: float = float("nan")
    temperature_missing_depths: tuple[float, ...] = ()
    d18o_missing_depths: tuple[float, ...] = ()
    n_levels_below_box_bathymetry: int = 0
    # --- independent local bathymetry (native source; diagnostic only) --------
    bathymetry: "BathymetryRecord | None" = None
    # --- isotope scale of ``d18o_w`` (see D18O_W_SCALE_VSMOW / _LEGACY) ---------
    d18o_w_scale: str = D18O_W_SCALE_LEGACY
    n_levels_admissible: "int | None" = None
    n_levels_below_local_bottom: "int | None" = None
    deepest_admissible_depth: float = float("nan")


def default_runtime_dataset_path() -> Path:
    """Return the default runtime dataset path, resolved from this module's
    own location (independent of the current working directory)."""
    return _DEFAULT_DATASET_PATH


def load_runtime_dataset(path: "str | Path | None" = None) -> xr.Dataset:
    """Load and structurally validate the ForamCalcipy runtime dataset.

    Parameters
    ----------
    path:
        Optional explicit path to a runtime dataset NetCDF file. When
        omitted, the ``FORAMCALCIPY_RUNTIME_DATASET`` environment variable
        is used if set; otherwise the packaged default
        (``data/runtime/dataset_hybrid_giss_woa23_d18o_vpdb_decav.nc``,
        resolved relative to this module's own file location, never the
        current working directory) is used.

    Returns
    -------
    xarray.Dataset
        Opened lazily (``xarray.open_dataset`` default backend); calling
        this function does not itself read the full dataset into memory.

    Raises
    ------
    FileNotFoundError
        If the resolved path does not exist.
    RuntimeDatasetError
        If the dataset is missing required dimensions or variables.
    """
    if path is not None:
        resolved = Path(path)
    else:
        env_value = os.environ.get(_ENV_VAR)
        resolved = Path(env_value) if env_value else _DEFAULT_DATASET_PATH

    if not resolved.exists():
        raise FileNotFoundError(
            f"Runtime dataset not found at: {resolved}. Pass an explicit path, "
            f"or set the {_ENV_VAR} environment variable."
        )

    dataset = xr.open_dataset(resolved)
    _validate_runtime_dataset(dataset, resolved)
    return dataset


def _validate_runtime_dataset(dataset: xr.Dataset, source: "str | Path") -> None:
    missing_dims = [name for name in _REQUIRED_DIMS if name not in dataset.dims]
    if missing_dims:
        raise RuntimeDatasetError(
            f"Runtime dataset at {source} is missing required dimension(s): {missing_dims}"
        )

    missing_vars = [name for name in _REQUIRED_VARS if name not in dataset.data_vars]
    if missing_vars:
        raise RuntimeDatasetError(
            f"Runtime dataset at {source} is missing required variable(s): {missing_vars}"
        )

    for name in _REQUIRED_VARS:
        var_dims = set(dataset[name].dims)
        if not set(_REQUIRED_DIMS).issubset(var_dims):
            raise RuntimeDatasetError(
                f"Runtime dataset variable '{name}' has dims {dataset[name].dims}; "
                f"expected it to include {_REQUIRED_DIMS}."
            )

    missing_optional = [name for name in _OPTIONAL_VARS if name not in dataset.data_vars]
    if missing_optional:
        logger.debug(
            "Runtime dataset at %s does not include optional variable(s) %s; "
            "the corresponding EnvironmentalProfile fields will be None.",
            source,
            missing_optional,
        )


def _validate_latitude(latitude: float) -> None:
    if not (-90.0 <= latitude <= 90.0):
        raise CoordinateError(f"Latitude {latitude} is outside the valid range [-90, 90].")


def _validate_longitude(longitude: float) -> None:
    if not (-180.0 <= longitude <= 180.0):
        raise CoordinateError(
            f"Longitude {longitude} is outside the -180..180 convention used by the "
            "runtime dataset. This function does "
            "not silently convert a 0-360 longitude; if your input uses that convention, "
            "convert it explicitly (e.g. subtract 360 when > 180) before calling it."
        )


def _distance_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Planar-approximation distance in nautical miles.

    Reproduces legacy ``estimate_distance_nm`` from ``new_prototype.ipynb``
    verbatim: 1 degree of latitude is approximated as 60 nautical miles,
    and the longitude difference is weighted by the cosine of the mean
    latitude. This is deliberately not haversine/geodesic, and is a
    different computation from the nearest-cell search metric (see module
    docstring).
    """
    delta_lat = lat2 - lat1
    delta_lon = (lon2 - lon1) * np.cos(np.radians((lat1 + lat2) / 2.0))
    return float(60.0 * np.sqrt(delta_lat**2 + delta_lon**2))


def _find_nearest_valid_cell(dataset: xr.Dataset, latitude: float, longitude: float) -> tuple[float, float]:
    """Return the (lat, lon) of the nearest grid cell with a finite d18o_VPDB
    value, reproducing the legacy nearest-cell search from
    ``new_prototype.ipynb`` Cell 7 verbatim: squared Euclidean distance in
    raw degrees, masked to +inf on cells with no finite ``d18o_VPDB`` value
    at any depth.
    """
    valid_mask = dataset["d18o_VPDB"].notnull().any(dim="depth")

    lat_vals = dataset["lat"].values
    lon_vals = dataset["lon"].values
    lat2d, lon2d = np.meshgrid(lat_vals, lon_vals, indexing="ij")
    dist_sq = (lat2d - latitude) ** 2 + (lon2d - longitude) ** 2
    dist_sq_da = xr.DataArray(
        dist_sq, coords={"lat": dataset["lat"], "lon": dataset["lon"]}, dims=("lat", "lon")
    )
    dist_sq_da = dist_sq_da.where(valid_mask, other=np.inf)

    if bool(np.isinf(dist_sq_da).all()):
        raise RuntimeDatasetError(
            "No grid cell with a finite d18o_VPDB value was found in the runtime dataset; "
            "cannot select a nearest valid ocean cell."
        )

    idx = dist_sq_da.argmin(dim=["lat", "lon"])
    nearest_lat = float(dataset["lat"].isel(lat=idx["lat"]).values)
    nearest_lon = float(dataset["lon"].isel(lon=idx["lon"]).values)
    return nearest_lat, nearest_lon


def get_environmental_profile(
    dataset: xr.Dataset,
    latitude: float,
    longitude: float,
) -> EnvironmentalProfile:
    """Query the nearest valid ocean profile for a requested coordinate.

    Selects the nearest grid cell with at least one finite ``d18o_VPDB``
    value (legacy behavior; see module docstring), then extracts its
    vertical profiles. Does not horizontally interpolate a profile at the
    requested coordinate -- it returns the nearest valid cell's own values,
    unmodified.

    Parameters
    ----------
    dataset:
        A runtime dataset, typically from `load_runtime_dataset`. Also
        accepts a smaller/synthetic dataset for testing, as long as it has
        the required dimensions/variables (validated here as well).
    latitude:
        Requested latitude, degrees north, in ``[-90, 90]``.
    longitude:
        Requested longitude, degrees east, in ``[-180, 180]``. Not
        normalized from a 0-360 convention -- see `CoordinateError`.

    Returns
    -------
    EnvironmentalProfile

    Raises
    ------
    CoordinateError
        If ``latitude`` or ``longitude`` is out of range.
    RuntimeDatasetError
        If ``dataset`` is structurally invalid, or no valid ocean cell
        exists in it.
    """
    _validate_runtime_dataset(dataset, source="<provided dataset>")
    _validate_latitude(latitude)
    _validate_longitude(longitude)

    used_latitude, used_longitude = _find_nearest_valid_cell(dataset, latitude, longitude)
    cell = dataset.sel(lat=used_latitude, lon=used_longitude)
    distance_nm = _distance_nm(latitude, longitude, used_latitude, used_longitude)

    depth = np.asarray(cell["depth"].values, dtype=float)
    temperature = np.asarray(cell["t_an"].values, dtype=float)
    d18o_w = np.asarray(cell["d18o_VPDB"].values, dtype=float)

    temperature_std = (
        np.asarray(cell["t_sdo"].values, dtype=float) if "t_sdo" in dataset.data_vars else None
    )

    depth_min = None
    depth_max = None
    if "depth_min" in dataset.data_vars:
        raw_depth_min = float(cell["depth_min"].values)
        depth_min = raw_depth_min if not np.isnan(raw_depth_min) else None
    if "depth_max" in dataset.data_vars:
        raw_depth_max = float(cell["depth_max"].values)
        depth_max = raw_depth_max if not np.isnan(raw_depth_max) else None

    diagnostics: list[str] = [f"Nearest profile at ~{distance_nm:.1f} nm away"]

    is_coastal = depth_min is not None and depth_min > _COASTAL_DEPTH_MIN_THRESHOLD
    if is_coastal:
        depth_max_display = -depth_max if depth_max is not None else float("nan")
        diagnostics.append(
            f"Caution: GISS cell with Depth Min: {-depth_min:.1f} & "
            f"Max: {depth_max_display:.1f} m (Near coast)"
        )

    n_depth = d18o_w.size
    n_finite_d18o = int(np.isfinite(d18o_w).sum())
    if n_finite_d18o < n_depth:
        diagnostics.append(
            f"{n_depth - n_finite_d18o} of {n_depth} d18o_VPDB depth levels are missing (NaN)."
        )
    n_finite_t = int(np.isfinite(temperature).sum())
    if n_finite_t < temperature.size:
        diagnostics.append(
            f"{temperature.size - n_finite_t} of {temperature.size} temperature depth levels "
            "are missing (NaN)."
        )

    return EnvironmentalProfile(
        requested_latitude=float(latitude),
        requested_longitude=float(longitude),
        used_latitude=used_latitude,
        used_longitude=used_longitude,
        distance_nm=distance_nm,
        depth=depth,
        temperature=temperature,
        d18o_w=d18o_w,
        temperature_std=temperature_std,
        depth_min=depth_min,
        depth_max=depth_max,
        is_coastal=is_coastal,
        diagnostics=tuple(diagnostics),
    )
