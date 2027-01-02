"""The published pixels of AlphaEarth and TESSERA (10 m, UTM), readable by ``cityrep.pooling.pool_raster``."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from affine import Affine

from cityrep.splits import utm_zone

from .raw import RAW


class _Window:
    """Part of an annual layer in one UTM zone, with a .json file for its position. Where two zones meet, a place belongs to the zone of its longitude."""

    def __init__(self, path: Path):
        info = json.loads(path.with_suffix(".json").read_text())
        west, _, _, north = info["utm"]
        self.pixels = np.load(path, mmap_mode="r")
        self.height, self.width = self.pixels.shape[:2]
        self.crs, self.zone, self.transform = info["epsg"], info["epsg"] % 100, Affine(10, 0, west, 0, -10, north)

    def owns(self, lon, lat):
        return utm_zone(lon) == self.zone


class AlphaEarthWindow(_Window):
    """Written by builders/alphaearth.py. The int8 values q stand for sign(q) (q / 127.5)^2; -128 means no data."""

    dim = 64
    VALUE = np.array([np.sign(q) * (q / 127.5) ** 2 if q > -128 else np.nan for q in range(-128, 128)], np.float32)

    def read(self, rows: slice, cols: slice):
        return self.VALUE[self.pixels[rows, cols].astype(np.int64) + 128]


class TesseraWindow(_Window):
    """TESSERA, written by builders/tessera.py: int8 values times one scale per pixel; the scale is NaN where there are no data."""

    dim = 128

    def __init__(self, path: Path):
        super().__init__(path)
        self.scales = np.load(path.with_name(path.stem + "_scale.npy"), mmap_mode="r")

    def read(self, rows: slice, cols: slice):
        return self.pixels[rows, cols].astype(np.float32) * self.scales[rows, cols][..., None]
