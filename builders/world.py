"""Units and labels of the gridded tasks in the global evaluation.

    python -m builders.world <data folder> [--tasks ...] [--countries ...] [--workers 16]

A unit is a cell of the product's own grid whose centre lies in a settlement (GHS-SMOD R2023A for 2025, as in the city
evaluation) and in the country (adapted from Natural Earth 5.1.1, 1:10 million). A country takes part if it has at least 1,000 km2 of
settlements. Population and GDP are given per km2.
Road density covers the population cells that have a road.

Writes global/countries.csv and global/<task>/<code>.parquet with the columns row, col and y, sorted by row and column.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from cityrep.grids import GRIDS

from . import raw
from .city_labels import GRID_OF

BORDERS = "countries/ne_10m_admin_0_countries.zip"
AREAS = "countries/ne_10m_admin_0_disputed_areas.zip"
MOVED = [("Arunachal Pradesh", "IND", "CHN")]  # area in AREAS, its country in BORDERS, its country here
TOGETHER = {"HKG": "CHN", "MAC": "CHN", "TWN": "CHN"}  # areas that are evaluated together
MIN_KM2 = 1000
BLOCK = 1200


@lru_cache
def countries() -> pd.DataFrame:
    """Code, name and outline of every country; the code is ISO 3166-1 alpha-3, or that of Natural Earth where ISO has none."""
    import geopandas as gpd

    t = gpd.read_file(f"/vsizip/{raw.RAW / BORDERS}/ne_10m_admin_0_countries.shp")
    code = t.ISO_A3.where(t.ISO_A3 != "-99", t.ADM0_A3)
    out = pd.DataFrame({"code": code.map(TOGETHER).fillna(code), "name": t.ADMIN, "main": ~code.isin(TOGETHER), "outline": t.geometry.to_numpy()})
    out = out.sort_values(["code", "main"], ascending=[True, False]).groupby("code").agg({"name": "first", "outline": lambda s: shapely.union_all(s.to_numpy())})
    areas = gpd.read_file(raw.RAW / AREAS).set_index("BRK_NAME").geometry
    for name, old, new in MOVED:
        out.loc[old, "outline"], out.loc[new, "outline"] = shapely.difference(out.outline[old], areas[name]), shapely.union(out.outline[new], areas[name])
    return out.reset_index()


def settlement_area() -> pd.Series:
    """Settlement area of every country in km2: the number of 1 km cells of GHS-SMOD with their centre in the country."""
    import rasterio
    from pyproj import Transformer

    with rasterio.open(raw.RAW / raw.SMOD) as f:
        r, c = np.nonzero(np.isin(f.read(1), raw.SETTLEMENT))
        lon, lat = Transformer.from_crs(f.crs, 4326, always_xy=True).transform(*(f.transform @ (c + 0.5, r + 0.5)))
    t, area = countries(), {}
    for code, shape in zip(t.code, t.outline):
        w, s, e, n = shape.bounds
        near = np.flatnonzero((lon >= w) & (lon <= e) & (lat >= s) & (lat <= n))
        shapely.prepare(shape)
        area[code] = int(shapely.contains_xy(shape, lon[near], lat[near]).sum())
    return pd.Series(area)


def outline_of(grid, r0, r1, c0, c1):
    """Outline of a block of cells in longitude and latitude, slightly enlarged."""
    t = np.linspace(0, 1, 60)
    down = np.r_[np.zeros(60), t, np.ones(60), t[::-1]] * (r1 - r0)
    right = np.r_[t, np.ones(60), t[::-1], np.zeros(60)] * (c1 - c0)
    return shapely.make_valid(shapely.polygons(np.column_stack(grid.point(r0, c0, down, right)))).buffer(0.02)


def blocks(grid, shape):
    """Blocks of cells that touch a country, as (first row, end, first column, end, whether the block lies inside)."""
    r, c = grid.cell_of_lonlat(*shapely.get_coordinates(shape).T)
    shapely.prepare(shape)
    for r0 in range((r.min() - 5) // BLOCK * BLOCK, r.max() + 6, BLOCK):
        for c0 in range((c.min() - 5) // BLOCK * BLOCK, c.max() + 6, BLOCK):
            outline = outline_of(grid, r0, r0 + BLOCK, c0, c0 + BLOCK)
            if shapely.intersects(shape, outline):
                yield r0, r0 + BLOCK, c0, c0 + BLOCK, bool(shapely.contains(shape, outline))


def label(task: str, row, col, grid) -> np.ndarray:
    """Label of settlement cells, NaN where the product has no value."""
    if task == "population":  # people per km2 on land; cells without a building have none
        people = raw.population(row, col, raw.population_files(row, col))
        return np.where(raw.is_land(row, col), np.nan_to_num(people), np.nan) / grid.area_km2(row)
    if task == "gdp":
        return raw.gdp(row, col) / grid.area_km2(row)
    if task == "nightlight":
        return raw.nightlight(row, col, "nightlight/integer_copy.vrt")
    return getattr(raw, task)(row, col)


def cells(job):
    """Rows, columns and labels of the units of one country in one block."""
    task, code, r0, r1, c0, c1, inside = job
    grid = GRIDS[GRID_OF[task]]
    r, c = (v.ravel() for v in np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij"))
    lon, lat = grid.centre(r, c)
    keep = np.flatnonzero((np.abs(lon) <= 180) & (np.abs(lat) <= 90))
    keep = keep[raw.settlement(lon[keep], lat[keep])]
    if not inside and len(keep):
        t = countries()
        shape = t.outline[t.code == code].iloc[0]
        shapely.prepare(shape)
        keep = keep[shapely.contains_xy(shape, lon[keep], lat[keep])]
    r, c = r[keep], c[keep]
    y = label(task, r, c, grid) if len(r) else np.zeros(0)
    keep = np.isfinite(y)
    return r[keep].astype(np.int32), c[keep].astype(np.int32), y[keep].astype(np.float32)


def write(path: Path, table: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    table.to_parquet(temporary, index=False, compression="zstd")
    temporary.rename(path)


def gridded(task: str, code: str, shape, pool) -> pd.DataFrame:
    grid = GRIDS[GRID_OF[task]]
    parts = list(pool.map(cells, [(task, code, *b) for b in blocks(grid, shape)], chunksize=1))
    r, c, y = (np.concatenate([p[k] for p in parts]) for k in range(3))
    order = np.lexsort((c, r))
    return pd.DataFrame({"row": r[order], "col": c[order], "y": y[order]})


def _metres(job):
    return raw.road_length(*job)


def roads(folder: Path, code: str, pool) -> pd.DataFrame:
    """Metres of road per km2 in the population cells that have one, with the row of the cell in the population table."""
    t = pd.read_parquet(folder / "population" / f"{code}.parquet", columns=["row", "col"])
    r, c = t.row.to_numpy(), t.col.to_numpy()
    cut = np.unique(np.r_[0, np.searchsorted(r, np.arange(r[0] // 300 * 300 + 300, r[-1] + 1, 300)), len(r)])  # bands of 300 rows
    metres = np.concatenate(list(pool.map(_metres, [(r[a:b], c[a:b]) for a, b in zip(cut[:-1], cut[1:])])))
    k = np.flatnonzero(metres > 0)
    density = metres[k] / GRIDS["worldpop_3arcsec"].area_km2(r[k])
    return pd.DataFrame({"row": r[k], "col": c[k], "y": density.astype(np.float32), "population_unit": k.astype(np.int32)})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("--tasks", nargs="*", default=["population", "road_density", "gdp", "nightlight", "pm25", "lst"])
    p.add_argument("--countries", nargs="*")
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    folder, t = a.data / "global", countries()
    path = folder / "countries.csv"
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        area = settlement_area()
        t.assign(settlement_km2=t.code.map(area).fillna(0).astype(int)).query("settlement_km2 >= @MIN_KM2")[["code", "name", "settlement_km2"]].to_csv(path, index=False)
    chosen = pd.read_csv(path, keep_default_na=False).sort_values("settlement_km2").code
    shapes = t.set_index("code").outline
    with ProcessPoolExecutor(a.workers) as pool:
        for task in a.tasks:
            for code in chosen if not a.countries else a.countries:
                target, start = folder / task / f"{code}.parquet", time.time()
                if target.is_file():
                    continue
                table = roads(folder, code, pool) if task == "road_density" else gridded(task, code, shapes[code], pool)
                if table.y.min() < 0 and task != "lst":
                    raise ValueError(f"{task}/{code}: negative values")
                write(target, table)
                print(f"{task:13s} {code} {len(table):10d} units, mean {table.y.mean():.6g}, share of zeros {(table.y == 0).mean():.3f}, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
