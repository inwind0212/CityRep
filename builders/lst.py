"""Mean daytime land surface temperature of 2024 on the native pixels of MOD11A2 v061.

    python -m builders.lst [--workers 24]

Reads the 46 eight-day composites of 2024 (``raw/modis/<date>/MOD11A2.A*.<tile>.*_LST_Day_1km.tif`` and ``..._QC_Day.tif``)
and writes ``raw/lst/<tile>.tif``: band 1 the mean in degrees Celsius, band 2 the number of composites in it. A composite
counts at a pixel if it has a value there and the two lowest bits of its quality flag are 0 or 1.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import rasterio

from .raw import RAW


def tile_mean(tile: str) -> str:
    latest = {}  # one composite of 2024 was produced twice; the file name ends in the production time, so the last one wins
    for f in sorted((RAW / "modis").glob(f"*/MOD11A2.A*.{tile}.*_LST_Day_1km.tif")):
        latest[f.parent.name] = f
    total = count = profile = None
    for _, f in sorted(latest.items()):
        with rasterio.open(f) as a, rasterio.open(str(f).replace("_LST_Day_1km.tif", "_QC_Day.tif")) as b:
            value, flag = a.read(1).astype(np.float64), b.read(1)
            if profile is None:
                profile, total, count = a.profile, np.zeros(value.shape), np.zeros(value.shape, np.uint8)
        good = (value > 0) & ((flag & 3) <= 1)
        total[good] += value[good]
        count += good.astype(np.uint8)
    mean = np.where(count > 0, total / np.maximum(count, 1) * 0.02 - 273.15, np.nan).astype(np.float32)
    profile.update(dtype="float32", count=2, nodata=None, compress="deflate", driver="GTiff")
    with rasterio.open(RAW / f"lst/{tile}.tif", "w", **profile) as out:
        out.write(mean, 1)
        out.write(count.astype(np.float32), 2)
    return f"{tile} {len(latest)} composites, {(count > 0).sum()} pixels"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    (RAW / "lst").mkdir(exist_ok=True)
    tiles = sorted({f.name.split(".")[2] for f in (RAW / "modis").glob("*/MOD11A2.*_LST_Day_1km.tif")})
    with ProcessPoolExecutor(a.workers) as pool:
        for line in pool.map(tile_mean, tiles):
            print(line, flush=True)


if __name__ == "__main__":
    main()
