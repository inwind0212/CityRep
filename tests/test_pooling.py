"""The pooling rules against slow, independent computations on made-up data."""
import h3
import numpy as np
import pandas as pd
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from shapely.geometry import Point, Polygon, box

from cityrep.data import Units
from cityrep.grids import GRIDS
from cityrep.pooling import _extent, encode, pool_h3, pool_nearest, pool_raster, positions


def grid_units(name, lon, lat, rows, cols, keep=None):
    """A block of rows x cols cells of a product grid around a position, optionally with only some of the cells."""
    grid = GRIDS[name]
    r, c = grid.cell_of_lonlat(lon, lat)
    row, col = (v.ravel() for v in np.meshgrid(np.arange(rows) + r, np.arange(cols) + c, indexing="ij"))
    if keep is not None:
        row, col = row[keep], col[keep]
    x, y = grid.centre(row, col)
    return Units("t", "c", "regression", "grid", pd.DataFrame({"row": row, "col": col, "lon": x, "lat": y, "y": 0.0}), grid)


def point_units(lon, lat):
    return Units("p", "c", "regression", "points", pd.DataFrame({"lon": lon, "lat": lat, "y": 0.0}))


@pytest.fixture(scope="module")
def raster(tmp_path_factory):
    """A 3-band UTM raster of 10 m pixels over central London with a hole in one band."""
    rng = np.random.default_rng(0)
    x0, y0 = Transformer.from_crs(4326, 32630, always_xy=True).transform(-0.14, 51.53)
    a = rng.normal(size=(3, 420, 380)).astype(np.float32)
    a[1, 100:140, 50:90] = np.nan
    path = tmp_path_factory.mktemp("r") / "a.tif"
    with rasterio.open(path, "w", driver="GTiff", height=420, width=380, count=3, dtype="float32", crs=32630, transform=from_origin(x0, y0, 10, 10), nodata=np.nan) as f:
        f.write(a)
    return path


def brute_force(path, units, how):
    """Pixel by pixel: which cell polygon contains the pixel centre?"""
    with rasterio.open(path) as f:
        a, t, crs = f.read(), f.transform, f.crs
    back = Transformer.from_crs(crs, 4326, always_xy=True)
    grid, lookup = units.grid, {}
    for r, c, u in zip(*units.members()):
        lookup[(int(r), int(c))] = int(u)
    bag = [[] for _ in range(len(units))]
    for i in range(a.shape[1]):
        for j in range(a.shape[2]):
            v = a[:, i, j]
            if np.isnan(v).any():
                continue
            lon, lat = back.transform(t.c + (j + 0.5) * t.a, t.f + (i + 0.5) * t.e)
            r, c = grid.cell_of_lonlat(lon, lat)
            u = lookup.get((int(r), int(c)))
            if u is not None:
                bag[u].append(v)
    X = np.array([getattr(np.array(b, np.float64), how)(0) if b else np.zeros(a.shape[0]) for b in bag])
    return X, np.array([len(b) > 0 for b in bag])


@pytest.mark.parametrize("name,rows,cols", [("worldpop_3arcsec", 30, 40), ("gdp_30arcsec", 4, 5), ("nightlight_15arcsec", 7, 8), ("pm25_0p01deg", 3, 4), ("modis_1km", 4, 4)])
@pytest.mark.parametrize("stat", ["mean", "max"])
def test_raster(raster, name, rows, cols, stat):
    units = grid_units(name, -0.14, 51.53, rows, cols)
    X, covered = pool_raster(raster, units, stat=stat, block=128)
    ref, ref_covered = brute_force(raster, units, stat)
    assert covered.any() and (covered == ref_covered).all()
    np.testing.assert_allclose(X, ref, atol=1e-6)


def test_raster_zones_and_points(raster):
    cells = grid_units("worldpop_3arcsec", -0.135, 51.525, 20, 20)
    zone = np.arange(400) // 7 % 5
    table = pd.DataFrame({"lon": [np.mean(cells.lon[zone == k]) for k in range(5)], "lat": [np.mean(cells.lat[zone == k]) for k in range(5)], "y": 0.0})
    zones = Units("z", "c", "regression", "zones", table, cells.grid, cells.table[["row", "col"]].assign(unit=zone))
    rng = np.random.default_rng(1)
    points = point_units(rng.uniform(-0.14, -0.09, 300), rng.uniform(51.50, 51.53, 300))
    (Z, zc), (P, pc) = pool_raster(raster, [zones, points], block=150)
    ref, ref_covered = brute_force(raster, zones, "mean")
    np.testing.assert_allclose(Z, ref, atol=1e-6)
    assert (zc == ref_covered).all()
    with rasterio.open(raster) as f:
        x, y = Transformer.from_crs(4326, f.crs, always_xy=True).transform(points.lon, points.lat)
        v = np.array(list(f.sample(zip(x, y))))
        inside = (x >= f.bounds.left) & (x < f.bounds.right) & (y > f.bounds.bottom) & (y <= f.bounds.top)
    good = inside & np.isfinite(v).all(1)
    assert (pc == good).all() and good.sum() > 50 and (~good).sum() > 5
    np.testing.assert_allclose(P[good], v[good])
    assert (P[~good] == 0).all()


def test_extent_covers_every_cell_of_a_zone():
    """A zone may reach much further than its centre; the raster is read around all of its cells."""
    cells = grid_units("worldpop_3arcsec", 150.0, -33.5, 400, 2)
    zone = Units("z", "c", "regression", "zones", pd.DataFrame({"lon": [150.0], "lat": [-33.6], "y": 0.0}), cells.grid, cells.table[["row", "col"]].assign(unit=0))
    west, south, east, north = _extent([zone])
    assert west < cells.lon.min() and east > cells.lon.max() and south < cells.lat.min() and north > cells.lat.max()


def test_overlapping_tiles_are_counted_once(raster):
    """Two copies of one raster, each owning one side of a meridian, give the same result as the raster alone."""
    from cityrep.pooling import GeoTiff

    units = grid_units("worldpop_3arcsec", -0.14, 51.53, 20, 30)
    west, east = GeoTiff(raster), GeoTiff(raster)
    west.owns, east.owns = lambda lon, lat: lon < -0.12, lambda lon, lat: lon >= -0.12
    np.testing.assert_allclose(pool_raster([west, east], units)[0], pool_raster(raster, units)[0], atol=1e-7)


@pytest.mark.parametrize("name,rows,cols", [("gdp_30arcsec", 5, 6), ("nightlight_15arcsec", 8, 9), ("worldpop_3arcsec", 25, 25)])
def test_h3_area_mean(name, rows, cols):
    """Regular positions against the exact overlap of cell and hexagon polygons, for unrelated vectors in neighbouring hexagons."""
    units = grid_units(name, 28.2, -26.1, rows, cols)
    lon, lat, _ = positions(units, 10)
    cells = sorted({h3.latlng_to_cell(a, o, 8) for a, o in zip(lat, lon)})
    cells = cells[: len(cells) - 3]  # three hexagons have no vector
    V = np.random.default_rng(2).normal(size=(len(cells), 4)).astype(np.float32)
    X, covered = pool_h3(units, cells, V)
    hexagons = [Polygon([(o, a) for a, o in h3.cell_to_boundary(c)]) for c in cells]
    grid, ref, seen = units.grid, np.zeros((len(units), 4)), np.zeros(len(units))
    for i, (r, c) in enumerate(zip(units.table.row, units.table.col)):
        (w, n), (e, s) = grid.point(r, c, 0, 0), grid.point(r, c, 1, 1)
        area = np.array([h.intersection(box(w, s, e, n)).area for h in hexagons])
        seen[i] = area.sum() / ((e - w) * (n - s))
        ref[i] = area @ V / max(area.sum(), 1e-30)
    full = seen > 0.999
    assert full.sum() > 10 and covered[seen > 0.25].all() and not covered[seen < 1e-9].any()
    error = np.abs(X[full] - ref[full])
    assert error.mean() < 0.02 and error.max() < 0.3


def test_h3_points_and_encode():
    points = point_units(np.array([28.2, 28.21, 100.0]), np.array([-26.1, -26.12, 10.0]))
    cells = [h3.latlng_to_cell(-26.1, 28.2, 8), h3.latlng_to_cell(-26.12, 28.21, 8)]
    X, covered = pool_h3(points, cells, np.eye(2, dtype=np.float32))
    assert covered.tolist() == [True, True, False] and X.tolist() == [[1, 0], [0, 1], [0, 0]]
    f = lambda lon, lat: np.column_stack([lon, lat])
    units = grid_units("gdp_30arcsec", 28.2, -26.1, 3, 3)
    np.testing.assert_allclose(encode(units, f)[0], np.column_stack([units.lon, units.lat]).astype(np.float32))
    np.testing.assert_allclose(encode(units, f, per_axis=4)[0], np.column_stack([units.lon, units.lat]), atol=1e-5)


def test_nearest():
    rng = np.random.default_rng(3)
    units = grid_units("worldpop_3arcsec", 103.8, 1.3, 6, 6)
    lon, lat, V = rng.uniform(103.79, 103.82, 400), rng.uniform(1.28, 1.31, 400), rng.normal(size=(400, 3)).astype(np.float32)
    X, _ = pool_nearest(units, lon, lat, V, k=7)
    to_utm = Transformer.from_crs(4326, 32648, always_xy=True)
    a, b = np.column_stack(to_utm.transform(units.lon, units.lat)), np.column_stack(to_utm.transform(lon, lat))
    ref = np.array([V[np.argsort(np.hypot(*(b - p).T))[:7]].mean(0) for p in a])
    np.testing.assert_allclose(X, ref, atol=1e-5)
