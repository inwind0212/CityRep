"""City age structure: shares of ten age groups in the census units behind WorldPop R2025A.

    python -m builders.age <output folder>

The cells of a city's population task are grouped by the administrative unit that contains their centre (WorldPop R2025A
boundaries). WorldPop spreads the age counts of a unit over its cells with one set of shares, so the unit is the sample.
Touching units with identical shares belong to one area of the source table and form one sample. Samples with fewer than
100 people are left out.
"""
from __future__ import annotations

import argparse
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from cityrep.data import AGE_BINS
from cityrep.grids import GRIDS

from .raw import RAW, read_cells

MIN_PEOPLE = 100
UNITS = {"london": ("gbr", "GBR/ENG/ENG_G2.gpkg"), "new_york": ("usa", "USA/USANY_G2.gpkg"), "sydney": ("aus", "AUS_G2.gpkg")}
AGE_CODES = (("00", "01"), ("05", "10"), ("15", "20"), ("25", "30"), ("35", "40"), ("45", "50"), ("55", "60"), ("65", "70"), ("75", "80"), ("85", "90"))


def people_by_age(country: str, row, col, block=(1 << 20, 1 << 20)) -> np.ndarray:
    """People of both sexes in the ten age groups; reads the needed window of the 20 national rasters (raw/worldpop_age).

    Small negative counts in the rasters count as 0.
    """
    out = np.zeros((len(row), len(AGE_CODES)))
    for k, codes in enumerate(AGE_CODES):
        for code in codes:
            path = RAW / f"worldpop_age/{country}_t_{code}_2024_CN_100m_R2025A_v1.tif"
            out[:, k] += np.maximum(np.nan_to_num(read_cells(path, row, col, GRIDS["worldpop_3arcsec"], block=block)), 0)
    return out


def boundaries(file: str, lon, lat):
    """Administrative units around the positions: a table with their number (IDX) and outline."""
    import pyogrio

    box = (lon.min() - 0.01, lat.min() - 0.01, lon.max() + 0.01, lat.max() + 0.01)
    with zipfile.ZipFile(RAW / "worldpop_units/boundaries.zip") as z, tempfile.TemporaryDirectory() as folder:
        return pyogrio.read_dataframe(z.extract(f"boundaries_G2_R2025A_v1/{file}", folder), bbox=box)


def unit_of_cells(shapes, lon, lat, part: int = 1 << 21) -> np.ndarray:
    """Index of the unit that contains each position, -1 for none."""
    import shapely

    out = np.full(len(lon), -1)
    for i in range(0, len(lon), part):
        unit, point = shapely.STRtree(shapely.points(lon[i : i + part], lat[i : i + part])).query(shapes, predicate="contains")
        out[i + point[::-1]] = unit[::-1]
    return out


def merge(people: np.ndarray, shapes) -> np.ndarray:
    """Number of the sample of every unit, -1 where nobody lives. Units that touch (within 0.0001 degree) and have the same shares are one sample."""
    import shapely
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n, total = len(shapes), np.nan_to_num(people.sum(1))
    shares = people / np.where(total > 0, total, np.nan)[:, None]
    box = shapely.box(*(shapely.bounds(shapes) + 1e-4 * np.array([-1, -1, 1, 1])).T)
    a, b = shapely.STRtree(box).query(box)
    k = np.flatnonzero((a < b) & (np.abs(shares[a] - shares[b]).max(1) < 1e-5))
    k = k[shapely.dwithin(shapes[a[k]], shapes[b[k]], 1e-4)]
    group = connected_components(coo_matrix((np.ones(len(k)), (a[k], b[k])), shape=(n, n)), directed=False)[1]
    sample = np.full(n, -1)
    sample[total > 0] = np.unique(group[total > 0], return_inverse=True)[1]
    return sample


def build(city: str, cells: pd.DataFrame):
    country, file = UNITS[city]
    row, col = cells.row.to_numpy(np.int64), cells.col.to_numpy(np.int64)
    lon, lat = GRIDS["worldpop_3arcsec"].centre(row, col)
    shapes = boundaries(file, lon, lat).geometry.to_numpy()
    unit, people = unit_of_cells(shapes, lon, lat), people_by_age(country, row, col)
    inside = unit >= 0
    total = pd.DataFrame(people[inside]).groupby(unit[inside]).sum().reindex(range(len(shapes))).to_numpy()
    sample = np.r_[merge(total, shapes), -1][unit]
    keep = sample >= 0
    n = int(sample.max()) + 1
    count = np.bincount(sample[keep], minlength=n)
    y = np.column_stack([np.bincount(sample[keep], people[keep, k], n) for k in range(10)])
    large = y.sum(1) >= MIN_PEOPLE
    small, n = int((~large).sum()), int(large.sum())
    sample = np.r_[np.where(large, np.cumsum(large) - 1, -1), -1][sample]
    y, count, keep = y[large], count[large], sample >= 0
    table = pd.DataFrame({"lon": np.bincount(sample[keep], lon[keep], n) / count, "lat": np.bincount(sample[keep], lat[keep], n) / count, "cells": count, "people": y.sum(1)})
    table[list(AGE_BINS)] = (y / y.sum(1, keepdims=True)).astype(np.float32)
    members = pd.DataFrame({"row": row[keep].astype(np.int32), "col": col[keep].astype(np.int32), "unit": sample[keep].astype(np.int32)})
    # spread of the shares inside the samples: zero if the raster really has one set of shares per unit
    each = people[keep] / np.maximum(people[keep].sum(1, keepdims=True), 1e-12)
    off = np.abs(each - y[members.unit] / y.sum(1)[members.unit][:, None]).max(1)[people[keep].sum(1) > 0]
    print(f"{city}: {len(cells)} cells, {inside.mean():.4f} in a unit, {(total.sum(1) > 0).sum()} units with people, {n} samples of at least {MIN_PEOPLE} people ({small} smaller), median {np.median(count):.0f} cells, "
          f"{table.duplicated(list(AGE_BINS), keep=False).sum()} share their label; largest difference between a cell and its sample: median {np.median(off):.2e}, 99th percentile {np.quantile(off, 0.99):.2e}", flush=True)
    return table, members


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cities", nargs="*", default=list(UNITS))
    a = p.parse_args()
    for city in a.cities:
        table, members = build(city, pd.read_parquet(a.out / "city/population" / f"{city}.parquet"))
        folder = a.out / "city/age"
        (folder / "cells").mkdir(parents=True, exist_ok=True)
        table.to_parquet(folder / f"{city}.parquet", index=False)
        members.to_parquet(folder / "cells" / f"{city}.parquet", index=False)


if __name__ == "__main__":
    main()
