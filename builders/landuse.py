"""City land use: 100,000 points per city with the class of a land-use map.

    python -m builders.landuse <output folder> [--cities ...]

Cape Town, Nairobi, New York, Singapore and Sydney use the official land-use or zoning map. Polygons are drawn with a
probability equal to their share of the mapped area, then a position is drawn inside the polygon. The table
``landuse_classes.json`` translates the classes of each source into the twelve classes of the task.

Jakarta, London and Mumbai use OpenStreetMap of 1 January 2025. Positions are drawn evenly in the city and labelled as in the
global evaluation (``world_landuse.py``); positions without a label or with the class "Other" are not used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cityrep.data import CITIES

from .raw import RAW

TABLE = json.loads((Path(__file__).parent / "landuse_classes.json").read_text(encoding="utf-8"))
SEED = {"new_york": 43, "singapore": 42, "sydney": 42, "nairobi": 47, "cape_town": 44}
OSM = {"jakarta": ("indonesia", 1_500_000), "london": ("united-kingdom", 400_000), "mumbai": ("india", 1_500_000)}  # extract, positions to draw


def source(city: str):
    """The polygons of a city's map with the column ``source_class``. New York is read from the tax lots of MapPLUTO, without
    the lots that have no land use."""
    import geopandas as gpd

    folder = RAW / "landuse" / city
    if city == "new_york":
        lots = gpd.read_file(folder / "MapPLUTO.shp", columns=["LandUse"]).dropna(subset=["LandUse"])
        return lots.assign(source_class=lots.LandUse.map(TABLE["new_york_codes"]))
    return gpd.read_file(folder / "official_landuse.gpkg", layer="landuse")


def classes(city: str, table: pd.DataFrame) -> pd.Series:
    out = table["source_class"].astype("string").map(TABLE["source_classes"][city]).fillna("Other")
    if city != "sydney" or "PURPOSE" not in table:
        return out
    # the zones "Infrastructure" and "Special Activities" of New South Wales name their use in the field PURPOSE
    zone, purpose = table["source_class"].isin(["Infrastructure", "Special Activities"]), table["PURPOSE"].fillna("").astype(str).str.strip().str.lower()
    use = pd.Series(pd.NA, index=table.index, dtype="string")
    for name, words in TABLE["sydney_purpose_words"]:
        use[zone & use.isna() & purpose.str.contains("|".join(words), regex=True, na=False)] = name
    exact = purpose.map(TABLE["sydney_purpose_exact"])
    out[zone] = "Other"
    out[use.notna()] = use[use.notna()]
    out[zone & exact.notna()] = exact[zone & exact.notna()]
    return out.fillna("Other")


def polygons_only(shape):
    import shapely

    if shape is None or shape.is_empty:
        return None
    shape = shapely.make_valid(shape)
    if shape.geom_type in ("Polygon", "MultiPolygon"):
        return shape
    parts = [g for g in getattr(shape, "geoms", ()) if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty]
    merged = shapely.union_all(parts) if parts else None
    return merged if merged is not None and merged.geom_type in ("Polygon", "MultiPolygon") and not merged.is_empty else None


def positions_in(shape, n: int, rng) -> np.ndarray:
    import shapely

    x0, y0, x1, y1 = shape.bounds
    out, tries = np.empty((0, 2)), 0
    while len(out) < n and tries < 1000 and x0 < x1 and y0 < y1:
        m = max(64, (n - len(out)) * 4)
        x, y = rng.uniform(x0, x1, m), rng.uniform(y0, y1, m)
        inside = shapely.contains(shape, shapely.points(x, y))
        out = np.vstack([out, np.column_stack([x, y])[inside][: n - len(out)]])
        tries += 1
    return out


def from_osm(city: str, n: int) -> pd.DataFrame:
    import shapely
    from pyproj import Transformer

    from .city_labels import boundary
    from .world_landuse import EXTRACTS, OTHER, Labeller, read_extract

    (extract, draws), shape, rng = OSM[city], boundary(city), np.random.default_rng(42)
    w, s, e, north = shape.bounds
    equal_area = Transformer.from_crs(4326, 6933, always_xy=True)
    x, y = equal_area.transform([w, e], [s, north])
    lon, lat = equal_area.transform(rng.uniform(*x, draws), rng.uniform(*y, draws), direction="INVERSE")
    shapely.prepare(shape)
    inside = shapely.contains_xy(shape, lon, lat)
    lon, lat = lon[inside], lat[inside]
    label, _ = Labeller(*read_extract(RAW / "osm" / EXTRACTS[extract]["file"]))(lon, lat)
    used = np.flatnonzero((label >= 0) & (label != OTHER))[:n]
    return pd.DataFrame({"lon": lon[used], "lat": lat[used], "y": label[used].astype(np.int64)})


def build(city: str, n: int = 100_000) -> pd.DataFrame:
    from pyproj import Transformer

    if city in OSM:
        return from_osm(city, n)
    table, rng = source(city), np.random.default_rng(SEED[city])
    table["name"] = classes(city, table)
    table["geometry"] = table.geometry.apply(polygons_only)
    table = table.dropna(subset=["geometry"]).to_crs(6933)  # equal-area projection
    area = table.geometry.area.to_numpy(float)
    table, area = table[area > 0], area[area > 0]
    drawn = pd.Series(rng.choice(len(table), size=n, replace=True, p=area / area.sum())).value_counts(sort=False)
    xy, name = [], []
    for i, k in drawn.items():
        p = positions_in(table.geometry.iloc[int(i)], int(k), rng)
        xy.append(p)
        name += [table["name"].iloc[int(i)]] * len(p)
    lon, lat = Transformer.from_crs(6933, 4326, always_xy=True).transform(*np.vstack(xy).T)
    return pd.DataFrame({"lon": lon, "lat": lat, "y": pd.Categorical(name, categories=TABLE["classes"]).codes.astype(np.int64)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cities", nargs="*", default=list(CITIES))
    a = p.parse_args()
    for city in a.cities:
        t = build(city)
        path = a.out / "city/landuse" / f"{city}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        t.to_parquet(path, index=False)
        print(city, len(t), "points", dict(zip(TABLE["classes"], np.bincount(t.y, minlength=12).tolist())), flush=True)


if __name__ == "__main__":
    main()
