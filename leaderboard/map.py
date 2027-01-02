"""Outlines of the countries for the map on the leaderboard page, in the Equal Earth projection.

    PYTHONPATH=. python leaderboard/map.py        writes map.json; needs the country outlines of docs/BUILD.md
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

from builders.world import countries

HERE = Path(__file__).parent
UNIT = 12_000  # metres
DETAIL = 22_000  # corners that change the area by less than this squared are left out
SMALL = 1.2e9  # m2; smaller parts are left out unless they are the largest of a country
CITIES = {"cape_town": (18.42, -33.92), "jakarta": (106.83, -6.18), "london": (-0.13, 51.51), "mumbai": (72.88, 19.08), "nairobi": (36.82, -1.29), "new_york": (-74.01, 40.71), "singapore": (103.82, 1.35), "sydney": (151.21, -33.87)}


def path(shape, left, top) -> str:
    """The outline as an SVG path with relative steps in whole units."""
    out = []
    for part in shapely.get_parts(shape):
        for ring in (part.exterior, *part.interiors):
            xy = np.round((np.asarray(ring.coords) - [left, top]) / [UNIT, -UNIT]).astype(int)
            steps = np.diff(xy, axis=0)[:-1]
            steps = steps[steps.any(1)]
            if len(steps) > 1 or ring is part.exterior:
                out.append(f"M{xy[0][0]} {xy[0][1]}l" + " ".join(f"{a} {b}" for a, b in (steps if len(steps) > 1 else [(1, 0), (0, 1)])) + "z")
    return "".join(out)


def main():
    forth = Transformer.from_crs(4326, 8857, always_xy=True).transform
    table = countries()
    table = table[table.code != "ATA"].reset_index(drop=True)
    shapes = shapely.make_valid(shapely.transform(shapely.segmentize(table.outline.to_numpy(), 1), lambda p: np.column_stack(forth(*p.T))))
    kept = []
    for shape in shapes:
        parts = [p for p in shapely.get_parts(shape) if p.geom_type == "Polygon"]
        size = shapely.area(parts)
        kept.append(shapely.multipolygons([p for p, a in zip(parts, size) if a >= min(SMALL, max(size))]))
    kept = shapely.coverage_simplify(np.array(kept), DETAIL)  # neighbours keep a common border
    west, south, east, north = shapely.total_bounds(kept)
    part = set(pd.read_csv(HERE / "countries.csv").code)
    paths = {code: path(shape, west, north) for code, shape in zip(table.code, kept)}
    assert part <= set(paths) and all(paths[c] for c in part)
    place = {k: [round((x - west) / UNIT), round((north - y) / UNIT)] for k, (x, y) in ((k, forth(*v)) for k, v in CITIES.items())}
    out = {"width": round((east - west) / UNIT), "height": round((north - south) / UNIT), "countries": {c: paths[c] for c in sorted(part)}, "rest": "".join(p for c, p in paths.items() if c not in part), "cities": place}
    (HERE / "map.json").write_text(json.dumps(out, separators=(",", ":")))
    print(out["width"], out["height"], len(part), "countries,", len(paths) - len(part), "others,", (HERE / "map.json").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
