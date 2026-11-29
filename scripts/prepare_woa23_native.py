"""Prepare the native-grid WOA23 temperature product used by ``NativeGridSource``.

Reads the ORIGINAL WOA23 decadal-average annual temperature file on its
native 0.25 degree grid (``woa23_decav_t00_04.nc``) and writes a compact
product holding ``t_an`` ONLY at the GISS depth levels (all of which are WOA23
standard levels, so levels are selected exactly, never interpolated).

Guarantees (verified before the product is written and recorded in the
manifest):

* no value is changed: the product's ``t_an`` is bit-identical to the source at
  the selected levels (float32; missing stays missing);
* no extrapolation and no filling of any kind;
* the horizontal grid and the depth values are those of the source.

Large binary products are NOT tracked by Git (``data/native/*.nc`` is ignored);
the small ``MANIFEST.json`` written next to the product records source and
product SHA-256 checksums and the preparation parameters.

Usage::

    python scripts/prepare_woa23_native.py \
        --woa data/raw/woa23_decav_t00_04.nc \
        --giss data/raw/calculated_d18O_v1_1.nc \
        --out data/native

The GISS file only supplies the depth levels (``--levels-from`` may instead
point to the runtime dataset). Source files are never modified.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

PRODUCT_NAME = "woa23_decav_t_an_0.25deg_giss_levels.nc"
PRODUCT_ID = "WOA23 decav annual t_an 0.25deg (GISS levels)"
SCRIPT_VERSION = "1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--woa", type=Path, required=True, help="woa23_decav_t00_04.nc (original, 0.25 degree)")
    ap.add_argument("--giss", type=Path, default=None, help="calculated_d18O_v1_1.nc (supplies the depth levels)")
    ap.add_argument("--levels-from", type=Path, default=None, help="alternative: a runtime dataset whose depth axis is used")
    ap.add_argument("--out", type=Path, default=Path("data/native"))
    ap.add_argument("--variable", default="t_an")
    ap.add_argument("--complevel", type=int, default=4)
    args = ap.parse_args(argv)

    lev_src = args.giss or args.levels_from
    if lev_src is None:
        ap.error("one of --giss or --levels-from is required")
    levels = xr.open_dataset(lev_src)["depth"].values.astype("float64")

    src = xr.open_dataset(args.woa, decode_times=False)
    da = src[args.variable]
    if "time" in da.dims:
        da = da.isel(time=0, drop=True)
    missing = [z for z in levels if not np.any(np.isclose(da["depth"].values, z, rtol=0, atol=1e-6))]
    if missing:
        raise SystemExit(f"GISS levels not present in the WOA23 file (refusing to interpolate): {missing}")
    sel = da.sel(depth=levels).astype("float32").load()

    # bit-identity check against the source at the same levels
    ref = da.sel(depth=levels).values
    if not np.array_equal(ref, sel.values, equal_nan=True):
        raise SystemExit("internal check failed: selected values differ from the source")

    mask = np.isfinite(sel.values).any(axis=0).astype("int8")
    out = xr.Dataset(
        {
            args.variable: sel.assign_attrs(
                {k: v for k, v in da.attrs.items() if k in ("standard_name", "long_name", "units", "cell_methods")}
            ),
            "ocean_mask": (("lat", "lon"), mask, {"long_name": "1 where the column has at least one finite level"}),
        }
    )
    out.attrs.update(
        product_id=PRODUCT_ID,
        period="annual",
        resolution_deg=float(abs(sel["lat"].values[1] - sel["lat"].values[0])),
        source_file=args.woa.name,
        source_title=str(src.attrs.get("title", "")),
        source_reference=str(src.attrs.get("references", ""))[:500],
        processing=(
            "Depth levels selected exactly at the GISS levels; values, horizontal grid and missing-value "
            "pattern unchanged; no vertical interpolation, extrapolation or filling. "
            f"Prepared by scripts/prepare_woa23_native.py v{SCRIPT_VERSION}."
        ),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / PRODUCT_NAME
    enc = {
        args.variable: dict(zlib=True, complevel=args.complevel, shuffle=True, dtype="float32",
                            chunksizes=(len(levels), min(90, sel.sizes["lat"]), min(90, sel.sizes["lon"])), _FillValue=np.float32(np.nan)),
        "ocean_mask": dict(zlib=True, complevel=args.complevel, dtype="int8"),
    }
    out.to_netcdf(path, encoding=enc)

    # re-open and verify bit identity after the round trip
    chk = xr.open_dataset(path)[args.variable].values
    if not np.array_equal(chk, ref.astype("float32"), equal_nan=True):
        raise SystemExit("round-trip check failed")

    manifest_path = args.out / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8")) if manifest_path.exists() else {"products": {}}
    manifest["products"][PRODUCT_NAME] = {
        "product_id": PRODUCT_ID,
        "variable": args.variable,
        "levels_m": [float(z) for z in levels],
        "n_levels": int(len(levels)),
        "grid": {"nlat": int(sel.sizes["lat"]), "nlon": int(sel.sizes["lon"])},
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "source_file": args.woa.name,
        "source_sha256": sha256(args.woa),
        "levels_source_file": Path(lev_src).name,
        "values_identical_to_source": True,
        "script": f"scripts/prepare_woa23_native.py v{SCRIPT_VERSION}",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB) and {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
