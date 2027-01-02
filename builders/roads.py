"""Length of drivable road in every 3 arc-second cell of the world, from Overture Maps 2024-12-18.0 (derived from OpenStreetMap).

    python -m builders.roads [--workers 16]

Reads ``raw/overture/segment/*.parquet`` and writes ``raw/roads/cell_length.parquet`` with the columns key (row * 432000 + col
on the WorldPop grid) and length_m. A road is cut into pieces of at most 0.0001 degree; the geodesic length of each piece
goes to the cell that contains its midpoint.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cityrep.grids import GRIDS

from .raw import RAW

CLASSES = ("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service")
GRID = GRIDS["worldpop_3arcsec"]
PARTS = RAW / "roads/parts"


def length_by_cell(wkb) -> pd.DataFrame:
    import shapely
    from pyproj import Geod

    lines = shapely.segmentize(shapely.from_wkb(wkb), 1e-4)
    xy, line = shapely.get_coordinates(lines, return_index=True)
    joined = line[1:] == line[:-1]
    a, b = xy[:-1][joined], xy[1:][joined]
    _, _, metres = Geod(ellps="WGS84").inv(a[:, 0], a[:, 1], b[:, 0], b[:, 1])
    row, col = GRID.cell(*((a + b) / 2).T)
    key, i = np.unique(row * GRID.n_cols + col, return_inverse=True)
    return pd.DataFrame({"key": key, "length_m": np.bincount(i, weights=metres)})


def one_file(path: Path) -> str:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    f, parts = pq.ParquetFile(path), []
    for g in range(f.num_row_groups):
        t = f.read_row_group(g, columns=["subtype", "class", "geometry"])
        t = t.filter(pc.and_(pc.equal(t["subtype"], "road"), pc.is_in(t["class"], pa.array(CLASSES))))
        if t.num_rows:
            parts.append(length_by_cell(t["geometry"].to_numpy(zero_copy_only=False)))
    out = pd.concat(parts).groupby("key", as_index=False).length_m.sum() if parts else pd.DataFrame({"key": pd.Series(dtype="int64"), "length_m": pd.Series(dtype="float64")})
    out.to_parquet(PARTS / f"{path.stem}.parquet", index=False)
    return f"{path.name} {out.length_m.sum() / 1000:.0f} km"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    import duckdb

    PARTS.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted((RAW / "overture/segment").glob("*.parquet")) if not (PARTS / f"{f.stem}.parquet").is_file()]
    with ProcessPoolExecutor(a.workers) as pool:
        for line in pool.map(one_file, files):
            print(line, flush=True)
    con = duckdb.connect()
    con.execute(f"SET threads={a.workers}; SET memory_limit='40GB'; SET temp_directory='{RAW / 'roads'}'; SET preserve_insertion_order=false")
    con.execute(f"COPY (SELECT key, sum(length_m) AS length_m FROM read_parquet('{PARTS}/*.parquet') GROUP BY key ORDER BY key) TO '{RAW / 'roads/cell_length.parquet'}' (FORMAT parquet)")
    print("cells", con.execute(f"SELECT count(*), sum(length_m) / 1000 FROM read_parquet('{RAW / 'roads/cell_length.parquet'}')").fetchone())


if __name__ == "__main__":
    main()
