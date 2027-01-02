"""From an embedding product to one vector per task unit.

There is one rule for each kind of input, whatever the task:

``pool_raster``  mean of the pixels whose centre lies in the unit; pixels without data are left out. A point takes the
                 pixel that contains it.
``pool_h3``      mean over the H3 cells that overlap the unit, weighted by the overlap; cells without a vector are left out.
``encode``       the value of a function of longitude and latitude at the centre of the unit.
``pool_nearest`` mean of the k nearest embedded objects (for example places) to the centre of the unit.

Every function returns ``(X, covered)``: a float32 array with one row per unit and a mask of the units that got a vector.
The rows of uncovered units are zero; they stay in the evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch

from .data import Units


class GeoTiff:
    """A raster with one band per dimension. Pixels that are NaN or equal to the nodata value in any band count as empty."""

    owns = None  # overlapping tiles set this to a function (lon, lat) -> mask, so that no place is counted twice

    def __init__(self, path):
        import rasterio

        self.file = rasterio.open(path)
        self.crs, self.transform, self.height, self.width, self.dim = self.file.crs, self.file.transform, self.file.height, self.file.width, self.file.count

    def read(self, rows: slice, cols: slice) -> np.ndarray:
        """Pixels (rows, cols, bands) as float32, NaN where there are no data."""
        from rasterio.windows import Window

        a = self.file.read(window=Window(cols.start, rows.start, cols.stop - cols.start, rows.stop - rows.start)).astype(np.float32)
        if self.file.nodata is not None and not np.isnan(self.file.nodata):
            a[:, (a == self.file.nodata).any(0)] = np.nan
        return np.moveaxis(a, 0, -1)


@dataclass
class _Target:
    units: Units
    total: torch.Tensor
    count: torch.Tensor
    top: torch.Tensor | None


def pool_raster(sources, units: Units | list[Units], stat: str = "mean", function: Callable | None = None, device: str = "cpu", block: int = 1024):
    """Pool one raster, or a set of tiles, to the units of one or more tasks.

    ``sources``   path(s) of GeoTIFFs in any projection, or objects with the interface of ``GeoTiff``.
    ``stat``      "mean" or "max"; points always take the pixel that contains them.
    ``function``  applied to the pixel vectors before pooling (tensor in, tensor out), for models that refine a product.

    Returns ``(X, covered)``, or a list of such pairs if a list of units is given.
    """
    many = isinstance(units, (list, tuple))
    units = list(units) if many else [units]
    sources = [sources] if isinstance(sources, (str, Path)) or hasattr(sources, "read") else sources
    targets: list[_Target] | None = None
    west, south, east, north = _extent(units)
    for source in sources:
        source = GeoTiff(source) if isinstance(source, (str, Path)) else source
        to_lonlat, points = _georeference(source, units)
        top, bottom, left, right = _window(source, west, south, east, north)
        for r0 in range(top, bottom, block):
            for c0 in range(left, right, block):
                rows, cols = slice(r0, min(r0 + block, bottom)), slice(c0, min(c0 + block, right))
                lon, lat = to_lonlat(rows, cols)
                if lon.max() < west or lon.min() > east or lat.max() < south or lat.min() > north:
                    continue
                index = [None if u.geometry == "points" else u.unit_at(lon, lat) for u in units]
                if source.owns is not None:
                    mine = source.owns(lon, lat)
                    index = [None if i is None else np.where(mine, i, -1) for i in index]
                here = [None if p is None else np.flatnonzero((p[0] >= r0) & (p[0] < rows.stop) & (p[1] >= c0) & (p[1] < cols.stop)) for p in points]
                if not any((i is not None and (i >= 0).any()) or (h is not None and len(h)) for i, h in zip(index, here)):
                    continue
                pixels = torch.from_numpy(source.read(rows, cols)).to(device).reshape(lon.size, -1)
                valid = torch.isfinite(pixels).all(1)
                for k, u in enumerate(units):
                    if u.geometry == "points":
                        place = (points[k][0][here[k]] - r0) * lon.shape[1] + points[k][1][here[k]] - c0
                        pixel, unit = torch.from_numpy(place).to(device), torch.from_numpy(points[k][2][here[k]]).to(device)
                    else:
                        unit = torch.from_numpy(index[k].reshape(-1)).to(device)
                        pixel = (unit >= 0).nonzero()[:, 0]
                        unit = unit[pixel]
                    keep = valid[pixel]
                    pixel, unit = pixel[keep], unit[keep]
                    for part in range(0, len(pixel), 1 << 20):
                        values = pixels[pixel[part : part + (1 << 20)]]
                        if function is not None:
                            with torch.no_grad():
                                values = function(values)
                        if targets is None:
                            targets = [_new_target(v, values.shape[1], stat, device) for v in units]
                        _add(targets[k], unit[part : part + (1 << 20)], values)
    if targets is None:
        raise ValueError("No pixel with data lies in any unit; check the projection and extent of the raster.")
    out = [_finish(t) for t in targets]
    return out if many else out[0]


def _extent(units, margin: float = 0.05):
    """Range of longitude and latitude of all units, with a margin wider than half a cell of any grid."""
    lon, lat = zip(*(u.grid.centre(*u.members()[:2]) if u.geometry == "zones" else (u.lon, u.lat) for u in units))
    return min(map(np.min, lon)) - margin, min(map(np.min, lat)) - margin, max(map(np.max, lon)) + margin, max(map(np.max, lat)) + margin


def _new_target(units, dim, stat, device):
    if stat not in ("mean", "max"):
        raise ValueError(f"Unknown statistic: {stat}")
    top = torch.full((len(units), dim), -torch.inf, device=device) if stat == "max" and units.geometry != "points" else None
    return _Target(units, torch.zeros((len(units), dim), dtype=torch.float64, device=device), torch.zeros(len(units), dtype=torch.int64, device=device), top)


def _add(target, unit, values):
    target.count.index_add_(0, unit, torch.ones_like(unit))
    if target.top is None:
        target.total.index_add_(0, unit, values.double())
    else:
        target.top.scatter_reduce_(0, unit[:, None].expand(-1, values.shape[1]), values.float(), "amax")


def _finish(target):
    covered = target.count > 0
    X = target.total / target.count.clamp(min=1)[:, None] if target.top is None else torch.where(covered[:, None], target.top, 0.0)
    return X.float().cpu().numpy(), covered.cpu().numpy()


def _georeference(source, units):
    """Function that gives the longitude and latitude of the pixel centres of a block, and the pixels that hold the point units."""
    from pyproj import CRS, Transformer

    crs = CRS.from_user_input(source.crs)
    geographic = crs.is_geographic
    back = None if geographic else Transformer.from_crs(crs, 4326, always_xy=True)
    t = source.transform

    def to_lonlat(rows, cols):
        c, r = np.meshgrid(np.arange(cols.start, cols.stop) + 0.5, np.arange(rows.start, rows.stop) + 0.5)
        x, y = t.a * c + t.b * r + t.c, t.d * c + t.e * r + t.f
        return (x, y) if geographic else back.transform(x, y)

    points = []
    for u in units:
        if u.geometry != "points":
            points.append(None)
            continue
        i = np.arange(len(u)) if source.owns is None else np.flatnonzero(source.owns(u.lon, u.lat))
        x, y = (u.lon[i], u.lat[i]) if geographic else Transformer.from_crs(4326, crs, always_xy=True).transform(u.lon[i], u.lat[i])
        r, c = pixel_of(t, x, y)
        points.append((r, c, i))
    return to_lonlat, points


def _window(source, west, south, east, north):
    """First and last row and column of the raster within a range of longitude and latitude."""
    from pyproj import CRS, Transformer

    t = np.linspace(0, 1, 100)
    x = np.r_[west + (east - west) * t, west + (east - west) * t, np.full(100, west), np.full(100, east)]
    y = np.r_[np.full(100, south), np.full(100, north), south + (north - south) * t, south + (north - south) * t]
    if not CRS.from_user_input(source.crs).is_geographic:
        x, y = Transformer.from_crs(4326, source.crs, always_xy=True).transform(x, y)
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return 0, 0, 0, 0
    r, c = pixel_of(source.transform, x[ok], y[ok])
    return max(int(r.min()), 0), min(int(r.max()) + 1, source.height), max(int(c.min()), 0), min(int(c.max()) + 1, source.width)


def pixel_of(transform, x, y):
    """Row and column of the pixel that contains a position given in the projection of the raster."""
    t, x, y = ~transform, np.asarray(x, np.float64), np.asarray(y, np.float64)
    return np.floor(t.d * x + t.e * y + t.f).astype(np.int64), np.floor(t.a * x + t.b * y + t.c).astype(np.int64)


def positions(units: Units, per_axis: int = 1):
    """Regularly spaced positions inside the units: longitude, latitude and unit index. Points have one position, zones those of all their cells."""
    if units.geometry == "points":
        return units.lon, units.lat, np.arange(len(units))
    row, col, unit = units.members()
    offset = (np.arange(per_axis) + 0.5) / per_axis
    right, down = (v.ravel() for v in np.meshgrid(offset, offset))
    lon, lat = units.grid.point(row[:, None], col[:, None], down[None], right[None])
    return lon.ravel(), lat.ravel(), np.repeat(unit, per_axis**2)


def pool_h3(units: Units, cells: Iterable[str], vectors: np.ndarray, per_axis: int | None = None):
    """``vectors`` holds one row per H3 cell in ``cells`` (all of one resolution).

    The overlap is measured with regularly spaced positions, about 100 m apart (3 to 10 per axis and grid cell).
    ``per_axis=1`` gives the vector of the hexagon at the unit centre instead.
    """
    import h3
    import pandas as pd
    from scipy.sparse import csr_array

    cells = pd.Index([str(c) for c in cells])
    if not cells.is_unique:
        raise ValueError("The H3 table lists a cell more than once")
    resolution = h3.get_resolution(cells[0])
    if per_axis is None:
        per_axis = 1 if units.geometry == "points" else int(np.clip(np.ceil(units.grid.size_m() / 100.0), 3, 10))
    lon, lat, unit = positions(units, per_axis)
    row = cells.get_indexer([h3.latlng_to_cell(a, o, resolution) for a, o in zip(lat.tolist(), lon.tolist())])
    found = row >= 0
    hits = csr_array((np.ones(found.sum()), (unit[found], row[found])), shape=(len(units), len(cells)))  # positions of a unit in each hexagon
    count, vectors = hits.sum(axis=1), np.asarray(vectors, np.float64)
    X = np.zeros((len(units), vectors.shape[1]), np.float32)
    for i in range(0, len(units), 1 << 16):
        X[i : i + (1 << 16)] = hits[i : i + (1 << 16)] @ vectors / np.maximum(count[i : i + (1 << 16)], 1)[:, None]
    return X, count > 0


def encode(units: Units, function: Callable, per_axis: int = 1, batch: int = 1 << 18):
    """``function(lon, lat)`` takes two float64 arrays and returns one vector per position (array or tensor)."""
    lon, lat, unit = positions(units, per_axis)
    total = None
    for i in range(0, len(lon), batch):
        v = torch.as_tensor(function(lon[i : i + batch], lat[i : i + batch])).detach().cpu().double()
        total = torch.zeros((len(units), v.shape[1]), dtype=torch.float64) if total is None else total
        total.index_add_(0, torch.from_numpy(unit[i : i + batch]), v)
    count = np.bincount(unit, minlength=len(units))
    return (total / torch.from_numpy(count)[:, None]).float().numpy(), np.ones(len(units), bool)


def pool_nearest(units: Units, lon, lat, vectors: np.ndarray, k: int = 51, batch: int = 20000):
    """Mean vector of the ``k`` nearest objects to the unit centre (great-circle distance)."""
    from scipy.spatial import cKDTree

    def xyz(lon, lat):
        lon, lat = np.radians(lon), np.radians(lat)
        return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])

    tree, vectors = cKDTree(xyz(np.asarray(lon), np.asarray(lat))), np.asarray(vectors, np.float32)
    centre, X = xyz(units.lon, units.lat), np.empty((len(units), vectors.shape[1]), np.float32)
    for i in range(0, len(centre), batch):
        _, near = tree.query(centre[i : i + batch], k=np.arange(1, k + 1), workers=-1)
        X[i : i + batch] = vectors[near].mean(1)
    return X, np.ones(len(units), bool)
