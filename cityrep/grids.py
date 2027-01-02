"""Native grids of the label products.

A unit of a gridded task is one cell of the grid on which its product is published, named by the row and column of that
grid.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SPHERE_RADIUS = 6371007.181  # m, sphere of the MODIS sinusoidal projection
WGS84_A, WGS84_F = 6378137.0, 1 / 298.257223563


@dataclass(frozen=True)
class Grid:
    """Rows run southwards from the top edge ``y0``, columns eastwards from the left edge ``x0``."""

    crs: str  # "EPSG:4326" (degrees) or "sinusoidal" (metres)
    x0: float
    y0: float
    dx: float
    dy: float
    n_cols: int

    def cell(self, x, y):
        """Row and column of the cell that contains (x, y), in the units of the grid."""
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        return np.floor((self.y0 - y) / self.dy).astype(np.int64), np.floor((x - self.x0) / self.dx).astype(np.int64)

    def cell_of_lonlat(self, lon, lat):
        return self.cell(*(lonlat_to_sinusoidal(lon, lat) if self.crs == "sinusoidal" else (lon, lat)))

    def centre(self, row, col):
        """Longitude and latitude of cell centres."""
        return self.point(row, col, 0.5, 0.5)

    def point(self, row, col, down, right):
        """Longitude and latitude of a position inside cells, given as fractions of the cell size from its upper left corner."""
        x = self.x0 + (np.asarray(col, np.float64) + right) * self.dx
        y = self.y0 - (np.asarray(row, np.float64) + down) * self.dy
        return sinusoidal_to_lonlat(x, y) if self.crs == "sinusoidal" else (x, y)

    def area_km2(self, row):
        """Area of the cells of the given rows (WGS84 ellipsoid; constant on the equal-area sinusoidal grid)."""
        row = np.asarray(row, np.float64)
        if self.crs == "sinusoidal":
            return np.full(row.shape, self.dx * self.dy / 1e6)
        top, bottom = self.y0 - row * self.dy, self.y0 - (row + 1) * self.dy
        return np.radians(self.dx) * (_zone(top) - _zone(bottom)) / 1e6

    def size_m(self) -> float:
        """Nominal north-south size of a cell in metres."""
        return self.dy if self.crs == "sinusoidal" else self.dy * 111_320.0


def _zone(lat):
    """Area between the equator and a latitude per radian of longitude, in m2."""
    e2 = WGS84_F * (2 - WGS84_F)
    e, s = np.sqrt(e2), np.sin(np.radians(lat))
    b2 = (WGS84_A * (1 - WGS84_F)) ** 2
    return b2 / 2 * (s / (1 - e2 * s * s) + np.log((1 + e * s) / (1 - e * s)) / (2 * e))


def lonlat_to_sinusoidal(lon, lat):
    phi = np.radians(np.asarray(lat, np.float64))
    return SPHERE_RADIUS * np.radians(np.asarray(lon, np.float64)) * np.cos(phi), SPHERE_RADIUS * phi


def sinusoidal_to_lonlat(x, y):
    phi = np.asarray(y, np.float64) / SPHERE_RADIUS
    return np.degrees(np.asarray(x, np.float64) / (SPHERE_RADIUS * np.cos(phi))), np.degrees(phi)


GRIDS = {
    # WorldPop 3 arc-seconds (about 100 m): population, age, road density
    "worldpop_3arcsec": Grid("EPSG:4326", -180.0, 90.0, 1 / 1200, 1 / 1200, 432000),
    # Kummu et al. GDP, 30 arc-seconds; origin and cell size as written in the published file
    "gdp_30arcsec": Grid("EPSG:4326", -180.00791593130032, 89.0995831776456, 0.008333333300326923, 0.00833333329979504, 43202),
    # EOG VNL night lights, 15 arc-seconds; pixel centres lie on multiples of 1/240 degree
    "nightlight_15arcsec": Grid("EPSG:4326", -180.0 - 1 / 480, 75.0 + 1 / 480, 1 / 240, 1 / 240, 86400),
    # SatPM2.5, 0.01 degree
    "pm25_0p01deg": Grid("EPSG:4326", -180.0, 68.0, 0.01, 0.01, 36000),
    # MODIS 1 km sinusoidal
    "modis_1km": Grid("sinusoidal", -20015109.355798, 10007554.677899, 926.625433055833, 926.625433055833, 43200),
}
