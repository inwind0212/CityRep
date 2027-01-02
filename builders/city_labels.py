"""Units and labels of the gridded tasks in the eight cities.

    python -m builders.city_labels <output folder> [--cities ...] [--tasks ...]

A unit is a cell of the product's own grid whose centre lies inside the city boundary.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cityrep.data import CITIES
from cityrep.grids import GRIDS

from . import raw

COUNTRY = {"cape_town": "zaf", "jakarta": "idn", "london": "gbr", "mumbai": "ind", "nairobi": "ken", "new_york": "usa", "singapore": "sgp", "sydney": "aus"}
GRID_OF = {"population": "worldpop_3arcsec", "road_density": "worldpop_3arcsec", "gdp": "gdp_30arcsec", "nightlight": "nightlight_15arcsec", "pm25": "pm25_0p01deg", "lst": "modis_1km"}


def boundary(city: str):
    import geopandas as gpd

    return gpd.read_file(raw.RAW / f"boundaries/{city}.geojson").to_crs(4326).geometry.union_all()


def cells_inside(shape, grid):
    """Rows and columns of the cells whose centre lies inside a polygon given in longitude and latitude, in reading order."""
    import shapely

    w, s, e, n = shape.bounds
    corner = [grid.cell_of_lonlat(x, y) for x in (w, e) for y in (s, n)] + [grid.cell_of_lonlat((w + e) / 2, y) for y in (s, n)]
    rows, cols = [int(c[0]) for c in corner], [int(c[1]) for c in corner]
    r, c = (v.ravel() for v in np.meshgrid(np.arange(min(rows) - 1, max(rows) + 2), np.arange(min(cols) - 1, max(cols) + 2), indexing="ij"))
    shapely.prepare(shape)
    keep = shapely.contains_xy(shape, *grid.centre(r, c))
    return r[keep], c[keep]


def label(task: str, city: str, row, col, lon, lat, grid) -> np.ndarray:
    """Label of every cell, NaN for cells that are not part of the task."""
    if task == "population":  # people per cell; settlement land without a building counts as 0
        people = raw.population(row, col, [COUNTRY[city]])
        empty = np.isnan(people) & raw.settlement(lon, lat)
        empty[empty] = raw.is_land(row[empty], col[empty])
        return np.where(empty, 0.0, people)
    if task == "road_density":  # metres of road per km2, 0 in cells without a road
        return raw.road_length(row, col) / grid.area_km2(row)
    return getattr(raw, task)(row, col)


def build(task: str, city: str) -> pd.DataFrame:
    grid = GRIDS[GRID_OF[task]]
    row, col = cells_inside(boundary(city), grid)
    lon, lat = grid.centre(row, col)
    y = label(task, city, row, col, lon, lat, grid)
    keep = np.isfinite(y)
    return pd.DataFrame({"row": row[keep].astype(np.int32), "col": col[keep].astype(np.int32), "lon": lon[keep], "lat": lat[keep], "y": y[keep].astype(np.float32)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cities", nargs="*", default=list(CITIES))
    p.add_argument("--tasks", nargs="*", default=list(GRID_OF))
    a = p.parse_args()
    for task in a.tasks:
        for city in a.cities:
            table = build(task, city)
            path = a.out / "city" / task / f"{city}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(path, index=False)
            print(f"{task:13s} {city:10s} {len(table):7d} units, mean {table.y.mean():.6g}, share of zeros {(table.y == 0).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
