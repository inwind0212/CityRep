"""Train / validation / test partitions.

Whole groups of neighbouring units go to one side: 20% of the groups are test groups, 10% of the rest are validation
groups. The official partitions (protocol "main": 10 x 10 blocks in a city, 5 km squares in a country; five seeds) are
stored with the units, in the columns ``split_<seed>`` (0 train, 1 validation, 2 test).
"""
from __future__ import annotations

import numpy as np

TRAIN, VAL, TEST = 0, 1, 2


def make_split(units, split: dict, seed: int) -> np.ndarray:
    """Partition of the units under one protocol: an array of 0 (train), 1 (validation), 2 (test) and -1 (left out)."""
    if split["kind"] == "random":
        return random_split(units, seed)
    out = group_split(blocks_of(units, split), seed)
    if split.get("buffer_m"):
        out = drop_near_test(out, metric_xy(units.lon, units.lat), split["buffer_m"])
    return out


def blocks_of(units, split: dict) -> np.ndarray:
    """Block of every unit."""
    if split["kind"] == "blocks":
        return city_blocks(units, split["n"])
    if split["kind"] == "fixed_blocks":
        return metric_blocks(units.lon, units.lat, split["size_m"])
    if split["kind"] == "utm_blocks":
        return utm_blocks(units.lon, units.lat, split["size_m"])
    raise ValueError(f"Unknown split: {split['kind']}")


def group_split(group: np.ndarray, seed: int, test: float = 0.2, val: float = 0.1) -> np.ndarray:
    """Draw test and validation groups (same draw as two calls of scikit-learn's ``train_test_split`` on the group ids)."""
    groups = np.unique(group)
    if len(groups) < 3:
        raise ValueError(f"A split needs at least 3 groups of units, got {len(groups)}")
    rest, test_groups = _draw(groups, test, seed)
    _, val_groups = _draw(rest, val, seed)
    out = np.full(len(group), TRAIN, np.int8)
    out[np.isin(group, val_groups)] = VAL
    out[np.isin(group, test_groups)] = TEST
    return out


def _draw(items, share, seed):
    order = np.random.RandomState(seed).permutation(len(items))
    n = int(np.ceil(share * len(items)))
    return items[order[n:]], items[order[:n]]


def random_split(units, seed: int, test: float = 0.2, val: float = 0.1) -> np.ndarray:
    """Single units at random, stratified by class for land use."""
    from sklearn.model_selection import train_test_split

    y = units.y if units.kind == "classification" else None
    rest, test_idx = train_test_split(np.arange(len(units)), test_size=test, random_state=seed, stratify=y)
    _, val_idx = train_test_split(rest, test_size=val, random_state=seed, stratify=None if y is None else y[rest])
    out = np.full(len(units), TRAIN, np.int8)
    out[val_idx], out[test_idx] = VAL, TEST
    return out


def city_blocks(units, n: int = 10) -> np.ndarray:
    """Block of every unit when the extent of the units is cut into n x n equal rectangles.

    The extent is measured in rows and columns for tasks on a longitude-latitude grid, otherwise in degrees.
    """
    if units.geometry == "grid" and units.grid.crs != "sinusoidal":
        x, y = units.table["col"].to_numpy(np.float64), units.table["row"].to_numpy(np.float64)
    else:
        x, y = units.lon, units.lat
    cut = lambda v: np.minimum(np.floor((v - v.min()) / max(np.ptp(v), 1e-12) * n).astype(np.int64), n - 1)
    return cut(y) * n + cut(x)


def utm_zone(lon):
    return np.clip(np.floor((np.asarray(lon, np.float64) + 180) / 6).astype(np.int64) + 1, 1, 60)


def metric_xy(lon, lat) -> np.ndarray:
    """Easting and northing of a city's units in the UTM zone of their mean position."""
    from pyproj import Transformer

    epsg = (32600 if np.mean(lat) >= 0 else 32700) + int(utm_zone(np.mean(lon)))
    return np.column_stack(Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat))


def metric_blocks(lon, lat, size_m: float) -> np.ndarray:
    """Squares with a fixed side length in metres."""
    xy = metric_xy(lon, lat)
    ij = np.floor((xy - xy.min(0)) / size_m).astype(np.int64)
    return ij[:, 1] * (ij[:, 0].max() + 1) + ij[:, 0]


def drop_near_test(split: np.ndarray, xy: np.ndarray, buffer_m: float) -> np.ndarray:
    """Leave out training and validation units within ``buffer_m`` metres of a test unit; the test units stay the same."""
    from scipy.spatial import cKDTree

    other = np.flatnonzero(split != TEST)
    distance, _ = cKDTree(xy[split == TEST]).query(xy[other], distance_upper_bound=buffer_m)
    out = split.copy()
    out[other[distance <= buffer_m]] = -1
    return out


def utm_blocks(lon, lat, size_m: float) -> np.ndarray:
    """Squares of ``size_m`` in the UTM zone of every unit (global evaluation)."""
    from pyproj import Transformer

    lon, lat = np.asarray(lon, np.float64), np.asarray(lat, np.float64)
    zone = utm_zone(lon) * 2 + (lat < 0)
    block = np.empty(len(lon), np.int64)
    for z in np.unique(zone):
        i = np.flatnonzero(zone == z)
        x, y = Transformer.from_crs(4326, (32700 if z % 2 else 32600) + int(z // 2), always_xy=True).transform(lon[i], lat[i])
        block[i] = (z * 10**4 + np.floor(x / size_m).astype(np.int64)) * 10**5 + np.floor(y / size_m).astype(np.int64)
    return block
