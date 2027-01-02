"""Units and labels of the age structure in the global evaluation.

    python -m builders.world_age <data folder> [--countries ...] [--workers 8]

As in the city evaluation, a unit is an administrative unit behind WorldPop R2025A, and touching units with the same shares are
one unit. The shares come from the table that WorldPop publishes for these units (2024, both sexes). It agrees with the age
rasters with these exceptions: in Australia the numbers of the units are mixed up in the table, so the rasters are read; in
Peru and Yemen the units of a few cities share one structure in the rasters but not in the table (world_age_left_out.json,
differences above 0.01) and are left out; in Morocco this concerns a quarter of the units, so the country is left out.

The cells of a unit are the population cells (settlements) with their centre in it. Units with fewer than 100 people or more than
50 km2 of settlements are left out. A country takes part if at least half of its units remain and they have at least 200 different
age structures.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cityrep.data import AGE_BINS
from cityrep.grids import GRIDS

from .age import AGE_CODES, MIN_PEOPLE, boundaries, merge, people_by_age, unit_of_cells
from .raw import RAW
from .world import write

TABLES = RAW / "worldpop_units/population.zip"
MAX_KM2, MIN_LABELS = 50, 200
NO_COUNTRY = ("MAR",)
LEFT_OUT = json.loads((Path(__file__).parent / "world_age_left_out.json").read_text(encoding="utf-8"))


def parts(code: str) -> list[tuple[str, str]]:
    """Boundary file and table of a country; some are published in parts, and Kosovo is missing."""
    names = [n.removeprefix("population_G2_R2025A_v1/").removesuffix("_2010_2030_G2.csv") for n in zipfile.ZipFile(TABLES).namelist() if n.endswith(".csv")]
    if code in ("GBR", "USA"):
        return [(n.replace("USA/", "USA/USA"), n) for n in sorted(names) if n.startswith(code + "/")]
    return [(c, c) for c in (("CHN", "HKG", "MAC", "TWN") if code == "CHN" else (code,)) if c in names]


def number(v) -> str:
    return str(int(v)) if isinstance(v, (int, float)) and v == v else str(v)


def age_table(name: str) -> pd.DataFrame:
    """People in the ten age groups by unit, 2024. Small negative counts, which also occur in the rasters, count as 0."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as csv

    types, rows = {"Count": pa.float64(), "IDX": pa.string()}, []
    with zipfile.ZipFile(TABLES).open(f"population_G2_R2025A_v1/{name}_2010_2030_G2.csv") as f:
        for batch in csv.open_csv(f, read_options=csv.ReadOptions(block_size=1 << 26), convert_options=csv.ConvertOptions(include_columns=["Year", "Age", "Count", "IDX"], column_types=types)):
            rows.append(batch.filter(pc.equal(batch["Year"], 2024)).select(["IDX", "Age", "Count"]))
    t = pa.Table.from_batches(rows).to_pandas().groupby(["IDX", "Age"]).Count.sum().clip(lower=0).unstack(fill_value=0)
    return pd.DataFrame({k: t[[int(c) for c in codes]].sum(axis=1) for k, codes in enumerate(AGE_CODES)})


def units_of(boundary: str, table: str, row, col, lon, lat):
    """Sample of every cell (-1 for none), the shares of the samples and their people."""
    t = boundaries(f"{boundary}_G2.gpkg", lon, lat)
    shapes = t.geometry.to_numpy()
    unit = unit_of_cells(shapes, lon, lat)
    if table == "AUS":
        inside = unit >= 0
        people = pd.DataFrame(people_by_age("aus", row[inside], col[inside], (2048, 1 << 20))).groupby(unit[inside]).sum().reindex(range(len(t)))
    else:  # the table also has the units without settlements, which may connect others
        people = age_table(table).reindex(t.IDX.map(number))
        people[people.index.isin(LEFT_OUT.get(table, []))] = 0
    people = people.to_numpy()
    sample = merge(people, shapes)
    total = pd.DataFrame(people[sample >= 0]).groupby(sample[sample >= 0]).sum().to_numpy()
    return np.r_[sample, -1][unit], total / total.sum(1, keepdims=True), total.sum(1)


def build(job) -> str:
    data, code = job
    grid = GRIDS["worldpop_3arcsec"]
    cells = pd.read_parquet(data / "global/population" / f"{code}.parquet", columns=["row", "col"])
    row, col = cells.row.to_numpy(np.int64), cells.col.to_numpy(np.int64)
    lon, lat = grid.centre(row, col)
    unit, shares, people, n = np.full(len(row), -1), [], [], 0
    for boundary, table in parts(code):
        sample, s, p = units_of(boundary, table, row, col, lon, lat)
        new = (sample >= 0) & (unit < 0)
        unit[new] = sample[new] + n
        shares.append(s)
        people.append(p)
        n += len(s)
    inside = unit >= 0
    km2 = np.bincount(unit[inside], grid.area_km2(row[inside]), n)
    people = np.concatenate(people) if n else np.zeros(0)
    fits = (km2 > 0) & (km2 <= MAX_KM2)
    keep = np.flatnonzero(fits & (people >= MIN_PEOPLE))
    shares = np.vstack(shares)[keep].astype(np.float32) if n else np.zeros((0, 10), np.float32)
    labels = len(np.unique(shares, axis=0))
    text = f"{code} {len(row)} cells, {inside.mean():.4f} in a unit, {(km2 > 0).sum()} units with settlements, {fits.sum()} up to {MAX_KM2} km2, {len(keep)} of them with at least {MIN_PEOPLE} people and {labels} different labels"
    if labels < MIN_LABELS or 2 * fits.sum() < (km2 > 0).sum():
        return text + (": too few" if labels < MIN_LABELS else ": units too large")
    index = np.full(n + 1, -1)
    index[keep] = np.arange(len(keep))
    members = pd.DataFrame({"row": cells.row, "col": cells.col, "unit": index[unit].astype(np.int32)}).query("unit >= 0")
    count = np.bincount(members.unit)
    table = pd.DataFrame({k: np.bincount(members.unit, v[members.index]) / count for k, v in (("lon", lon), ("lat", lat))})
    table["cells"], table["km2"], table["people"] = count, km2[keep].astype(np.float32), people[keep]
    table[list(AGE_BINS)] = shares
    write(data / "global/age/cells" / f"{code}.parquet", members.reset_index(drop=True))
    write(data / "global/age" / f"{code}.parquet", table)
    return text + f", median {np.median(table.km2):.2f} km2"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("--countries", nargs="*")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    size = {f.stem: f.stat().st_size for f in (a.data / "global/population").glob("*.parquet")}
    codes = a.countries or [c for c in sorted(size, key=size.get) if c not in NO_COUNTRY and not (a.data / "global/age" / f"{c}.parquet").is_file()]
    with ProcessPoolExecutor(a.workers) as pool:
        for line in pool.map(build, [(a.data, c) for c in codes]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
