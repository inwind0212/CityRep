"""Download the TESSERA layer of 2024 for the eight cities, pixel by pixel as published.

    python -m builders.tessera <data folder> [--cities ...] [--workers 32]

The global store (variant dclimate, the default of GeoTessera since release 0.11) is a Zarr group for each UTM zone with 10 m
pixels: 128 int8 values and one scale per pixel. The windows are those of builders/alphaearth.py, on the same 10 m lattice.
raw/tessera/<city>_<epsg>.npy holds the values, <city>_<epsg>_scale.npy the scales (NaN: no data) and the .json file the
position.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from cityrep.data import CITIES

from .alphaearth import windows
from .raw import RAW

STORE = "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/tessera/tessera/zarr/v1.1-dclimate"
YEAR = 2024
BLOCK = 512


@lru_cache
def zone(number: int):
    """Values, scales, west edge, north edge and index of the year of one UTM zone. Southern zones have negative northings."""
    import zarr
    from zarr.storage import FsspecStore

    group = zarr.open_group(FsspecStore.from_url(STORE, storage_options={"headers": {"User-Agent": "cityrep"}}, read_only=True), path=f"utm{number:02d}", mode="r")
    a, _, west, _, e, north = group.attrs["spatial:transform"]
    if (a, e, group.attrs["proj:code"]) != (10, -10, f"EPSG:{32600 + number}"):
        raise ValueError(f"Unexpected grid in zone {number}")
    return group["embeddings"], group["scales"], int(west), int(north), group["time"][:].tolist().index(YEAR)


def copy(job) -> int:
    target, number, (row, col), (r, c), (height, width) = job
    for attempt in range(6):
        try:
            values, scales, _, _, year = zone(number)
            s = scales[year, row : row + height, col : col + width]
            good = np.isfinite(s) & (s > 0) & (s < 1)  # validity rule of the GeoTessera reader
            q = np.moveaxis(values[year, :, row : row + height, col : col + width], 0, -1) if good.any() else 0
            break
        except Exception:  # a lost connection
            if attempt == 5:
                raise
            zone.cache_clear()
            time.sleep(3 * (attempt + 1))
    scale, out = np.load(target.with_name(target.stem + "_scale.npy"), mmap_mode="r+"), np.load(target, mmap_mode="r+")
    scale[r : r + height, c : c + width], out[r : r + height, c : c + width] = np.where(good, s, np.nan), q
    scale.flush(), out.flush()
    return int(good.sum())


def jobs(target: Path, epsg: int, box):
    """Blocks of the window, cut along the lattice of the store so that no part is read twice."""
    number, south = epsg % 100, epsg > 32700
    _, _, west, north, _ = zone(number)
    top, left = (north - (box[3] - (10_000_000 if south else 0))) // 10, (box[0] - west) // 10
    height, width = (box[3] - box[1]) // 10, (box[2] - box[0]) // 10
    for r in _cut(top, top + height):
        for c in _cut(left, left + width):
            yield target, number, (r[0], c[0]), (r[0] - top, c[0] - left), (r[1] - r[0], c[1] - c[0])


def _cut(a, b):
    edge = [a, *range((a // BLOCK + 1) * BLOCK, b, BLOCK), b]
    return list(zip(edge[:-1], edge[1:]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("--cities", nargs="*", default=list(CITIES))
    p.add_argument("--workers", type=int, default=32)
    a = p.parse_args()
    folder = RAW / "tessera"
    folder.mkdir(parents=True, exist_ok=True)
    for city in a.cities:
        for epsg, box in windows(a.data, city):
            target, start = folder / f"{city}_{epsg}.npy", time.time()
            if target.with_suffix(".json").is_file():
                continue
            shape = (box[3] - box[1]) // 10, (box[2] - box[0]) // 10
            for path, dtype, size in ((target, np.int8, (*shape, 128)), (target.with_name(target.stem + "_scale.npy"), np.float32, shape)):
                np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=size).flush()
            todo = list(jobs(target, epsg, box))
            with ProcessPoolExecutor(a.workers) as pool:
                valid = sum(pool.map(copy, todo))
            target.with_suffix(".json").write_text(json.dumps({"epsg": epsg, "utm": box, "store": STORE, "year": YEAR}, indent=1))
            print(f"{target.name} {shape[0]} x {shape[1]} pixels, {valid / (shape[0] * shape[1]):.1%} with data, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
