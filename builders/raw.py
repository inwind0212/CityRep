"""Reading the published files of the label products.

``CITYREP_RAW`` names the folder with the files; docs/BUILD.md lists where each comes from. Every function takes the rows
and columns of cells on the native grid of the product (``cityrep.grids``) and returns their values, NaN where the product
has none.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from cityrep.grids import GRIDS, Grid
from cityrep.pooling import pixel_of

RAW = Path(os.environ.get("CITYREP_RAW", "raw")).expanduser()
SMOD = "smod/GHS_SMOD_E2025_GLOBE_R2023A_54009_1000_V2_0.tif"
SETTLEMENT = (13, 21, 22, 23, 30)  # rural cluster, suburban, semi-dense and dense town, city


def read_cells(path, row, col, grid: Grid | None = None, band: int = 1, block=(4096, 4096)) -> np.ndarray:
    """Values of a raster at grid cells, read in blocks. The raster may cover a part of the grid, but must lie on it."""
    row, col = np.asarray(row, np.int64), np.asarray(col, np.int64)
    with rasterio.open(path) as f:
        r0, c0 = _offset(f, grid) if grid else (0, 0)
        r, c = row - r0, col - c0
        out = np.full(len(r), np.nan)
        inside = np.flatnonzero((r >= 0) & (r < f.height) & (c >= 0) & (c < f.width))
        for (br, bc), i in _groups(np.column_stack([r[inside] // block[0], c[inside] // block[1]])):
            i = inside[i]
            top, left = r[i].min(), c[i].min()
            a = f.read(band, window=Window(left, top, np.ptp(c[i]) + 1, np.ptp(r[i]) + 1)).astype(np.float64)
            if f.nodata is not None:
                a[a == f.nodata] = np.nan
            out[i] = a[r[i] - top, c[i] - left]
    return out


def _offset(f, grid):
    """Row and column on the grid of the raster's first cell."""
    t = f.transform
    r, c = (grid.y0 - t.f) / grid.dy, (t.c - grid.x0) / grid.dx
    end = (grid.y0 - (t.f + f.height * t.e)) / grid.dy, (t.c + f.width * t.a - grid.x0) / grid.dx
    off = max(abs(v - round(v)) for v in (r, c, *end))
    if off > 0.02 or t.b or t.d:
        raise ValueError(f"{f.name} does not lie on the expected grid (off by {off:.3f} cells)")
    return round(r), round(c)


def _groups(keys):
    """Index arrays of equal rows of ``keys``."""
    if not len(keys):
        return
    order = np.lexsort(keys.T[::-1])
    k = keys[order]
    cut = np.flatnonzero(np.r_[True, (k[1:] != k[:-1]).any(1), True])
    for a, b in zip(cut[:-1], cut[1:]):
        yield tuple(k[a]), order[a:b]


def gdp(row, col):
    """Kummu et al. v4: total GDP of a 30 arc-second cell in 2024, constant 2021 international dollars (PPP)."""
    return read_cells(RAW / "gdp/rast_gdpTot_1990_2024_30arcsec.tif", row, col, GRIDS["gdp_30arcsec"], band=8)


def nightlight(row, col, path="nightlight/VNL_v22_2024_average_masked.vrt"):
    """EOG VNL V2.2: masked annual average radiance of 2024, nW/cm2/sr. Negative values are invalid."""
    v = read_cells(RAW / path, row, col, GRIDS["nightlight_15arcsec"])
    return np.where(v >= 0, v, np.nan)


def pm25(row, col):
    """SatPM2.5 V5.GL.07.02: annual mean of 2024, ug/m3."""
    import h5py

    grid = GRIDS["pm25_0p01deg"]
    row, col = np.asarray(row), np.asarray(col)
    with h5py.File(RAW / "pm25/V5GL0702.HybridPM25.Global.202401-202412.nc") as f:
        lat, lon, v = f["lat"], f["lon"], f["GWRPM25"]
        first = grid.centre(len(lat) - 1, 0)  # the file runs from south to north
        if abs(lat[0] - first[1]) > 1e-3 or abs(lon[0] - first[0]) > 1e-3:
            raise ValueError("Unexpected grid of the PM2.5 file")
        i, out = len(lat) - 1 - row, np.full(len(row), np.nan)
        inside = np.flatnonzero((i >= 0) & (i < len(lat)) & (col >= 0) & (col < len(lon)))  # the product ends at 68 N and 55 S
        for _, k in _groups(np.column_stack([i[inside] // 1024, col[inside] // 1024])):
            k = inside[k]
            a = v[i[k].min() : i[k].max() + 1, col[k].min() : col[k].max() + 1]
            out[k] = a[i[k] - i[k].min(), col[k] - col[k].min()]
    return np.where(out > 0, out, np.nan)


def lst(row, col):
    """MOD11A2 v061: mean daytime land surface temperature of 2024 in degrees Celsius (tiles written by builders/lst.py)."""
    row, col, out = np.asarray(row), np.asarray(col), np.full(len(row), np.nan)
    for (v, h), k in _groups(np.column_stack([row // 1200, col // 1200])):
        path = RAW / f"lst/h{h:02d}v{v:02d}.tif"
        if path.is_file():
            mean, count = (read_cells(path, row[k], col[k], GRIDS["modis_1km"], band=b) for b in (1, 2))
            out[k] = np.where(count > 0, mean, np.nan)
    return out


def population(row, col, countries):
    """WorldPop R2025A, constrained: people in a 3 arc-second cell in 2024. Only cells with buildings have a value."""
    out = np.full(len(row), np.nan)
    for c in countries:
        v = read_cells(RAW / f"worldpop/{c}_pop_2024_CN_100m_R2025A_v1.tif", row, col, GRIDS["worldpop_3arcsec"])
        out = np.where(np.isnan(out), v, out)
    return out


@lru_cache
def population_rasters() -> dict:
    """Range of rows and columns of every country's raster."""
    out, grid = {}, GRIDS["worldpop_3arcsec"]
    for path in sorted((RAW / "worldpop").glob("*_pop_2024_CN_100m_R2025A_v1.tif")):
        with rasterio.open(path) as f:
            r, c = _offset(f, grid)
            out[path.name.split("_")[0]] = r, r + f.height, c, c + f.width
    return out


def population_files(row, col) -> list[str]:
    """Countries whose raster may hold some of the cells (for the global evaluation, where borders run through a block)."""
    if not len(row):
        return []
    a, b, c, d = np.min(row), np.max(row), np.min(col), np.max(col)
    return [k for k, (r0, r1, c0, c1) in population_rasters().items() if r0 <= b and r1 > a and c0 <= d and c1 > c]


def is_land(row, col):
    """Land cells of WorldPop: cells with a value in the unconstrained release R2024A."""
    return np.isfinite(read_cells(RAW / "worldpop/unconstrained_R2024A.vrt", row, col, GRIDS["worldpop_3arcsec"]))


def road_length(row, col):
    """Metres of drivable road in 3 arc-second cells (table written by builders/roads.py); 0 where there is none."""
    import duckdb
    import pandas as pd

    key, out = np.asarray(row, np.int64) * GRIDS["worldpop_3arcsec"].n_cols + np.asarray(col, np.int64), np.zeros(len(row))
    if not len(key):
        return out
    con = duckdb.connect(config={"threads": 4})
    con.register("cells", pd.DataFrame({"key": key, "i": np.arange(len(key))}))
    table = f"(SELECT * FROM read_parquet('{RAW / 'roads/cell_length.parquet'}') WHERE key BETWEEN {key.min()} AND {key.max()})"
    found = con.execute(f"SELECT i, length_m FROM {table} JOIN cells USING (key)").df()
    out[found.i.to_numpy()] = found.length_m.to_numpy()
    return out


def settlement(lon, lat) -> np.ndarray:
    """Whether a position lies in a settlement (a 1 km cell of GHS-SMOD R2023A for 2025 with one of the classes above)."""
    from pyproj import Transformer

    with rasterio.open(RAW / SMOD) as f:
        x, y = Transformer.from_crs(4326, f.crs, always_xy=True).transform(lon, lat)
        r, c = pixel_of(f.transform, x, y)
    return np.isin(read_cells(RAW / SMOD, r, c), SETTLEMENT)
