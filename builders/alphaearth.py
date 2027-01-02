"""Download the AlphaEarth Foundations annual layer of 2024 for the eight cities, pixel by pixel as published.

    python -m builders.alphaearth <data folder> [--cities ...] [--workers 24]

The public GeoTIFFs hold 10 m pixels in UTM zones (int8, 64 bands). For each city and zone, the window around all task units
is written to raw/alphaearth/<city>_<epsg>.npy, rows from north to south, with its position and sources in a .json file.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cityrep.data import CITIES
from cityrep.splits import utm_zone

from .raw import RAW

BUCKET = "https://storage.googleapis.com/"
INDEX = BUCKET + "alphaearth_foundations/satellite_embedding/v1/annual/aef_index.parquet"
MARGIN = 0.04  # degrees around the outermost unit centres
BLOCK = 1024
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="8", GDAL_HTTP_RETRY_DELAY="2", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tiff,.tif")


def extent(root: Path, city: str):
    """Longitude and latitude range of all units of a city."""
    tables = [pd.read_parquet(f, columns=["lon", "lat"]) for f in sorted(root.glob(f"city/*/{city}.parquet"))]
    t = pd.concat(tables)
    return t.lon.min() - MARGIN, t.lat.min() - MARGIN, t.lon.max() + MARGIN, t.lat.max() + MARGIN


def windows(root: Path, city: str):
    """One window per UTM zone: its code and west, south, east and north edge on the 10 m lattice."""
    from pyproj import Transformer

    w, s, e, n = extent(root, city)
    for zone in range(int(utm_zone(w)), int(utm_zone(e)) + 1):
        lo, hi, t = max(w, 6 * zone - 186), min(e, 6 * zone - 180), np.linspace(0, 1, 200)
        lon = np.r_[lo + (hi - lo) * t, lo + (hi - lo) * t, np.full(200, lo), np.full(200, hi)]
        lat = np.r_[np.full(200, s), np.full(200, n), s + (n - s) * t, s + (n - s) * t]
        epsg = (32600 if n > 0 else 32700) + zone
        x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
        yield epsg, [math.floor(x.min() / 10) * 10, math.floor(y.min() / 10) * 10, math.ceil(x.max() / 10) * 10, math.ceil(y.max() / 10) * 10]


def files(epsg: int, box):
    """Published files that touch a window."""
    path = RAW / "alphaearth/aef_index.parquet"
    if not path.is_file():
        urllib.request.urlretrieve(INDEX, path)
    t = pd.read_parquet(path, columns=["path", "year", "utm_zone", "utm_west", "utm_south", "utm_east", "utm_north"], filters=[("year", "=", 2024)])
    name = f"{epsg % 100}{'N' if epsg < 32700 else 'S'}"
    w, s, e, n = box
    t = t[(t.utm_zone == name) & (t.utm_west < e) & (t.utm_east > w) & (t.utm_south < n) & (t.utm_north > s)]
    return [BUCKET + p.removeprefix("gs://") for p in sorted(t.path)]


def jobs(url: str, target: Path, epsg: int, box):
    """Blocks of one file that fall into the window."""
    import rasterio

    with rasterio.open("/vsicurl/" + url) as f:
        t, height, width = f.transform, f.height, f.width
        if f.crs.to_epsg() != epsg or f.dtypes[0] != "int8" or f.nodata != -128 or (t.a, abs(t.e)) != (10, 10):
            raise ValueError(f"Unexpected format: {url}")
    upwards = t.e > 0  # the published files store their rows from south to north
    west, north = t.c, t.f + (10 * height if upwards else 0)
    if (west - box[0]) % 10 or (box[3] - north) % 10:
        raise ValueError(f"Not on the 10 m lattice: {url}")
    down, right = int(box[3] - north) // 10, int(west - box[0]) // 10  # offset of the file in the window
    rows = max(0, int(north - box[3]) // 10), min(height, int(north - box[1]) // 10)
    cols = max(0, int(box[0] - west) // 10), min(width, int(box[2] - west) // 10)
    for r0, r1 in _cut(*rows):
        for c0, c1 in _cut(*cols):
            first = height - r1 if upwards else r0
            yield url, target, (first, c0, r1 - r0, c1 - c0), (r0 + down, c0 + right), upwards


def _cut(a, b):
    edge = [a, *range((a // BLOCK + 1) * BLOCK, b, BLOCK), b]
    return [(p, q) for p, q in zip(edge[:-1], edge[1:]) if q > p]


def copy(job) -> int:
    import rasterio
    from rasterio.windows import Window

    url, target, (row, col, height, width), (r, c), upwards = job
    for attempt in range(6):
        try:
            with rasterio.open("/vsicurl/" + url) as f:
                a = f.read(window=Window(col, row, width, height))
            break
        except rasterio.errors.RasterioError:
            if attempt == 5:
                raise
            time.sleep(3 * (attempt + 1))
    a = np.moveaxis(a[:, ::-1] if upwards else a, 0, -1)
    out = np.load(target, mmap_mode="r+")
    out[r : r + height, c : c + width] = a
    out.flush()
    return height * width


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--cities", nargs="*", default=list(CITIES))
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    folder = RAW / "alphaearth"
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for city in a.cities:
            for epsg, box in windows(a.data, city):
                target = folder / f"{city}_{epsg}.npy"
                if target.with_suffix(".json").is_file():
                    continue
                shape = (box[3] - box[1]) // 10, (box[2] - box[0]) // 10, 64
                out = np.lib.format.open_memmap(target, mode="w+", dtype=np.int8, shape=shape)
                out[:] = -128
                out.flush()
                del out
                urls = files(epsg, box)
                copied = sum(pool.map(copy, [j for u in urls for j in jobs(u, target, epsg, box)]))
                target.with_suffix(".json").write_text(json.dumps({"epsg": epsg, "utm": box, "files": urls}, indent=1))
                print(f"{target.name} {shape[0]} x {shape[1]} pixels, {copied} copied from {len(urls)} files", flush=True)


if __name__ == "__main__":
    main()
