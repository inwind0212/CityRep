"""Units and labels of global land use: points in settlements with the class of the OpenStreetMap object around them.

    python -m builders.world_landuse extracts <data folder> [--extracts ...] [--workers 6]
    python -m builders.world_landuse countries <data folder>

Sources are the Geofabrik extracts of 1 January 2025 listed in world_landuse_extracts.json (raw/osm) and the outlines of
the extracts (raw/osm/index.json). Every 1 km settlement cell of GHS-SMOD gets 100 random positions, which depend on
nothing but the position of the cell. A point is labelled from the first extract of the list that contains it:

1. within 12 m of the centre line of a railway or a motorway, trunk or primary road: Transportation
2. otherwise the smallest area around the point whose tag is in the table world_landuse_classes.json gives the class
3. otherwise, inside an area with a landuse, amenity, leisure or tourism tag that is not in the table: Other
4. otherwise the point has no label and is not used

The first command writes raw/landuse_osm/<extract>.parquet, the second global/landuse/<code>.parquet with the points of the
classes that have at least 1,000 points in the country; a country needs six such classes. "Other" is never used. Points at the
edge of the settlements (0.2%) are left out if the 10 m pixel that holds them has its centre outside.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from . import raw
from .world import countries, write

HERE = Path(__file__).parent
TABLE = json.loads((HERE / "world_landuse_classes.json").read_text(encoding="utf-8"))
CLASSES, TAGS, NO_CLASS = TABLE["classes"], TABLE["tags"], set(TABLE["no_class"])
EXTRACTS = json.loads((HERE / "world_landuse_extracts.json").read_text(encoding="utf-8"))
OTHER, TRANSPORT = CLASSES.index("Other"), CLASSES.index("Transportation")
PER_CELL, HALF_WIDTH, MAX_KM2, MIN_POINTS, MIN_CLASSES = 100, 12.0, 10, 1000, 6

# If an object has several tags, the first of these keys with an entry in the table decides: facilities, then landuse, then natural, then the type of a building.
KEYS = ("amenity", "leisure", "tourism", "aeroway", "railway", "public_transport", "highway", "power", "man_made", "telecom", "healthcare", "military",
        "industrial", "shop", "office", "craft", "landuse", "waterway", "water", "natural", "building")
USE = ("landuse", "amenity", "leisure", "tourism")
AREAS_ONLY = {"highway": {"services", "rest_area"}, "railway": {"station", "platform", "yard", "depot"}, "waterway": {"riverbank", "dock", "canal", "dam"}}  # other closed ways with these keys are lines
OPEN_VEGETATION = {"landuse=grass", "natural=grassland", "natural=scrub", "natural=heath", "natural=shrubbery", "natural=fell"}
ROADS = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link"}
RAILWAYS = {"rail", "light_rail", "subway", "narrow_gauge", "monorail"}


def decide(tags):
    """Deciding tag and class of an area, None if no tag tells what the ground is used for."""
    other = None
    for key in KEYS:
        value = tags.get(key)
        if value in (None, "no") or (key in AREAS_ONLY and value not in AREAS_ONLY[key]):
            continue
        tag = f"{key}={value}"
        entry = tag if tag in TAGS or tag in NO_CLASS else f"{key}=*"
        if entry in TAGS:
            return tag, TAGS[entry]
        if entry not in NO_CLASS and key in USE and other is None:
            other = tag, "Other"
    return other


def below_ground(value) -> bool:
    try:
        return bool(value) and all(float(v) < 0 for v in value.split(";"))
    except ValueError:
        return False


def underground(tags, key=None) -> bool:
    """Whether an object cannot be seen from above. ``key`` is the deciding key of an area, None for a road or railway.

    Subways count although they are below ground. The layer of land use, water and nature only sets the drawing order.
    """
    subway = "subway" in (tags.get("railway"), tags.get("station")) or tags.get("subway") == "yes"
    if subway and key in (None, "railway", "public_transport"):
        return False
    if tags.get("tunnel") not in (None, "no") or tags.get("location") in ("underground", "underwater") or tags.get("parking") == "underground":
        return True
    return key not in ("landuse", "leisure", "waterway", "water", "natural") and (below_ground(tags.get("layer")) or below_ground(tags.get("level")))


def read_extract(path: Path):
    """Areas (outline, tag, class) and centre lines of an extract."""
    import osmium

    shape, tag, name, line = [], [], [], []
    wkb = osmium.geom.WKBFactory()

    class Reader(osmium.SimpleHandler):
        def area(self, a):
            found = decide(a.tags)
            if found is None or (found[1] == "Other" and a.tags.get("building") not in (None, "no")) or underground(a.tags, found[0].split("=")[0]):
                return
            try:
                outline = wkb.create_multipolygon(a)
            except RuntimeError:  # broken geometry
                return
            shape.append(outline)
            tag.append(found[0])
            name.append(found[1])

        def way(self, w):
            t = w.tags
            if (t.get("highway") in ROADS or t.get("railway") in RAILWAYS) and not underground(t) and len(w.nodes) > 1 and t.get("area") != "yes":
                try:
                    line.append(wkb.create_linestring(w))
                except RuntimeError:
                    pass

    Reader().apply_file(str(path), locations=True, idx="flex_mem")
    load = lambda v: shapely.from_wkb(np.array(v, dtype=object))
    return load(shape), np.array(tag, dtype=object), np.array([CLASSES.index(c) for c in name], np.int8), load(line)


class Labeller:
    """Class and deciding tag at positions."""

    def __init__(self, shape, tag, name, line):
        from pyproj import Transformer

        box = shapely.bounds(shape).reshape(-1, 4)
        km2 = shapely.area(shape) * np.cos(np.radians((box[:, 1] + box[:, 3]) / 2)) * 111.32**2
        # facilities and open vegetation above 10 km2 are left out: districts and reserves with a wrong tag, and whole deserts
        large = np.array([t in OPEN_VEGETATION or t.split("=")[0] in ("amenity", "leisure", "tourism") for t in tag], bool) & (km2 > MAX_KM2)
        self.shape, self.tag, self.name, self.km2, self.box = shape[~large], tag[~large], name[~large], km2[~large], box[~large]
        self.metres = Transformer.from_crs(4326, 3857, always_xy=True)
        if len(line):
            line = shapely.set_coordinates(line, np.column_stack(self.metres.transform(*shapely.get_coordinates(line).T)))
        self.lines = shapely.STRtree(line)

    def __call__(self, lon, lat):
        w, s, e, n = self.box.T
        near = np.flatnonzero((w <= lon.max(initial=-180)) & (e >= lon.min(initial=180)) & (s <= lat.max(initial=-90)) & (n >= lat.min(initial=90)))
        area, point = shapely.STRtree(shapely.points(lon, lat)).query(self.shape[near], predicate="contains")
        area = near[area]
        order = np.lexsort((area, self.km2[area], self.name[area] == OTHER, point))  # smallest area first, Other last
        area, point = area[order], point[order]
        first = np.r_[True, point[1:] != point[:-1]] if len(point) else np.zeros(0, bool)
        y, tag = np.full(len(lon), -1, np.int8), np.full(len(lon), "", object)
        y[point[first]], tag[point[first]] = self.name[area[first]], self.tag[area[first]]
        # Web Mercator stretches distances by 1 / cos(latitude)
        on = self.lines.query(shapely.points(*self.metres.transform(lon, lat)), predicate="dwithin", distance=HALF_WIDTH / np.cos(np.radians(lat)))[0]
        y[on], tag[on] = TRANSPORT, "road or railway"
        return y, tag


def settlement_cells() -> pd.DataFrame:
    """Lower left corner (km, Mollweide) and country of every settlement cell."""
    import rasterio
    from pyproj import Transformer

    path = raw.RAW / "landuse_osm/cells.parquet"
    if not path.is_file():
        with rasterio.open(raw.RAW / raw.SMOD) as f:
            r, c = np.nonzero(np.isin(f.read(1), raw.SETTLEMENT))
            x, y = f.transform @ (c + 0.5, r + 0.5)
            lon, lat = Transformer.from_crs(f.crs, 4326, always_xy=True).transform(x, y)
        code, t = np.full(len(x), "", object), countries()
        for name, shape in zip(t.code, t.outline):
            w, s, e, n = shape.bounds
            near = np.flatnonzero((lon >= w) & (lon <= e) & (lat >= s) & (lat <= n))
            shapely.prepare(shape)
            code[near[shapely.contains_xy(shape, lon[near], lat[near])]] = name
        table = pd.DataFrame({"x": np.floor(x / 1000).astype(np.int32), "y": np.floor(y / 1000).astype(np.int32), "lon": lon, "lat": lat, "code": code})
        write(path, table[table.code != ""].reset_index(drop=True))
    return pd.read_parquet(path)


def positions(x, y):
    """100 positions in every cell, seeded by the cell: cell, number in the cell, longitude and latitude."""
    from pyproj import Transformer

    inside = np.concatenate([np.random.default_rng((a + 20000, b + 20000)).uniform(0, 1000, (PER_CELL, 2)) for a, b in zip(x.tolist(), y.tolist())])
    cell = np.repeat(np.arange(len(x)), PER_CELL)
    lon, lat = Transformer.from_crs("ESRI:54009", 4326, always_xy=True).transform(x[cell] * 1000 + inside[:, 0], y[cell] * 1000 + inside[:, 1])
    return cell, np.tile(np.arange(PER_CELL, dtype=np.int8), len(x)), lon, lat


def outlines() -> dict:
    index = json.loads((raw.RAW / "osm/index.json").read_text(encoding="utf-8"))["features"]
    return {f["properties"]["id"]: json.dumps(f["geometry"]) for f in index}


def label_extract(name: str) -> str:
    """Label the points of one extract."""
    target = raw.RAW / "landuse_osm" / f"{name.replace('/', '__')}.parquet"
    if target.is_file():
        return f"{name}: already there"
    names, shapes = list(EXTRACTS), outlines()
    here = shapely.from_geojson(shapes[name])
    before = [g for g in (shapely.from_geojson(shapes[n]) for n in names[: names.index(name)]) if g.intersects(here)]
    for g in (here, *before):
        shapely.prepare(g)
    labeller = Labeller(*read_extract(raw.RAW / "osm" / EXTRACTS[name]["file"]))
    cells = settlement_cells()
    w, s, e, n = here.bounds
    cells = cells[(cells.lon > w - 0.05) & (cells.lon < e + 0.05) & (cells.lat > s - 0.05) & (cells.lat < n + 0.05)]
    rows, tried = [], 0
    for i in range(0, len(cells), 20_000):
        part = cells.iloc[i : i + 20_000]
        cell, number, lon, lat = positions(part.x.to_numpy(np.int64), part.y.to_numpy(np.int64))
        mine = shapely.contains_xy(here, lon, lat)
        for g in before:
            mine[mine] = ~shapely.contains_xy(g, lon[mine], lat[mine])
        tried += mine.sum()
        y, tag = labeller(lon[mine], lat[mine])
        k = np.flatnonzero(mine)[y >= 0]
        c = cell[k]
        rows.append(pd.DataFrame({"code": part.code.to_numpy()[c], "x": part.x.to_numpy()[c], "y": part.y.to_numpy()[c], "number": number[k], "lon": lon[k], "lat": lat[k], "class": y[y >= 0], "tag": tag[y >= 0]}))
    table = pd.concat(rows, ignore_index=True).astype({"code": "category", "tag": "category"}) if rows else pd.DataFrame(columns=["code", "class"])
    write(target, table)
    return f"{name}: {len(labeller.shape)} areas, {tried} points, {len(table)} with a label"


@lru_cache(1)
def settlement_mask():
    import rasterio

    with rasterio.open(raw.RAW / raw.SMOD) as f:
        return np.isin(f.read(1), raw.SETTLEMENT), ~f.transform, f.crs.to_wkt()


def pixel_inside(point) -> np.ndarray:
    """Whether the 10 m UTM pixel around a point has its centre in the settlements and in the zone of the point."""
    from pyproj import Transformer

    (lon, lat), (mask, to_cell, crs) = point, settlement_mask()
    zone, out = np.floor(lon / 6 + 30).astype(int) % 60 + 1, np.zeros(len(lon), bool)
    for z in np.unique(zone):
        i = np.flatnonzero(zone == z)
        x, y = Transformer.from_crs(4326, 32600 + int(z), always_xy=True).transform(lon[i], lat[i])
        x, y = np.floor(x / 10) * 10 + 5, np.floor(y / 10) * 10 + 5
        centre = Transformer.from_crs(32600 + int(z), 4326, always_xy=True).transform(x, y)[0]
        col, row = to_cell @ Transformer.from_crs(32600 + int(z), crs, always_xy=True).transform(x, y)
        out[i] = mask[np.floor(row).astype(int), np.floor(col).astype(int)] & (np.floor(centre / 6 + 30) % 60 + 1 == z)
    return out


def country_tables(data: Path, workers: int) -> None:
    """Collect the points of every country and keep the classes with enough points."""
    files = [raw.RAW / "landuse_osm" / f"{n.replace('/', '__')}.parquet" for n in EXTRACTS]
    table = pd.concat([t for t in (pd.read_parquet(f).astype({"code": str}) for f in files) if len(t)], ignore_index=True)
    table = table.astype({"code": "category", "tag": "category"}).sort_values(["code", "x", "y", "number"], ignore_index=True)
    lon, lat = table.lon.to_numpy(), table.lat.to_numpy()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        inside = np.concatenate(list(pool.map(pixel_inside, ((lon[i : i + 1_000_000], lat[i : i + 1_000_000]) for i in range(0, len(lon), 1_000_000)))))
    print(f"{len(table)} points with a label, {(~inside).sum()} at the edge of the settlements left out", flush=True)
    table = table[inside]
    chosen = set(pd.read_csv(data / "global/countries.csv", keep_default_na=False).code)
    for code, t in table.groupby("code", observed=True):
        n = np.bincount(t["class"], minlength=len(CLASSES))
        n[OTHER] = 0
        used = np.flatnonzero(n >= MIN_POINTS)
        if code in chosen and len(used) >= MIN_CLASSES:
            t = t[t["class"].isin(used)]
            write(data / "global/landuse" / f"{code}.parquet", pd.DataFrame({"lon": t.lon, "lat": t.lat, "y": t["class"].astype(np.int8), "tag": t.tag.cat.remove_unused_categories()}).reset_index(drop=True))
            print(f"{code} {len(t)} points, {len(used)} classes", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("extracts", "countries"))
    p.add_argument("data", type=Path)
    p.add_argument("--extracts", nargs="*")
    p.add_argument("--workers", type=int, default=6, help="an extract needs about 3 GB plus 8 times the size of its file")
    a = p.parse_args()
    if a.step == "countries":
        return country_tables(a.data, a.workers)
    settlement_cells()
    names = a.extracts or sorted(EXTRACTS, key=lambda n: -EXTRACTS[n]["gb"])
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        for line in pool.map(label_extract, names):
            print(line, flush=True)


if __name__ == "__main__":
    main()
