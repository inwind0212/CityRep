"""Tasks and their units.

The benchmark has two scopes, ``city`` (eight cities) and ``global`` (countries). A place is a city or a country code.
``<root>/tasks.json`` describes the tasks of both. ``<root>/<scope>/<task>/<place>.parquet`` holds one row per unit: position,
label and the official partitions. ``<root>/<scope>/age/cells/<place>.parquet`` lists the 100 m cells of the age units.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from .grids import GRIDS, Grid

CITIES = ("cape_town", "jakarta", "london", "mumbai", "nairobi", "new_york", "singapore", "sydney")
TASKS = ("landuse", "road_density", "population", "age", "gdp", "nightlight", "pm25", "lst")
SEEDS = (42, 24, 7, 0, 100)
AGE_BINS = ("age_00_04", "age_05_14", "age_15_24", "age_25_34", "age_35_44", "age_45_54", "age_55_64", "age_65_74", "age_75_84", "age_85_plus")


def data_root(root: str | Path | None = None) -> Path:
    root = Path(root or os.environ.get("CITYREP_DATA", "data")).expanduser()
    if not (root / "tasks.json").is_file():
        raise FileNotFoundError(f"No CityRep data in {root.resolve()}. Run `cityrep download` or set CITYREP_DATA.")
    return root


def task_cards(root=None, scope: str = "city") -> dict:
    return json.loads((data_root(root) / "tasks.json").read_text(encoding="utf-8"))[scope]


def places_of(task: str, root=None, scope: str = "city") -> list[str]:
    """Places with this task, among those whose unit table is present."""
    folder = data_root(root) / scope / task
    return [p for p in task_cards(root, scope)[task]["places"] if (folder / f"{p}.parquet").is_file()]


@dataclass
class Units:
    """The units of one task in one place, in the fixed order of the released table.

    ``grid``   cells of a product grid (``row``, ``col``)
    ``points`` positions (``lon``, ``lat``)
    ``zones``  groups of grid cells, listed in ``cells`` with the columns row, col, unit
    """

    task: str
    place: str
    kind: str  # regression, classification or distribution
    geometry: str  # grid, points or zones
    table: pd.DataFrame
    grid: Grid | None = None
    cells: pd.DataFrame | None = None
    card: dict = field(default_factory=dict)
    scope: str = "city"

    def __len__(self) -> int:
        return len(self.table)

    @cached_property
    def _centre(self):
        if "lon" in self.table:
            return self.table["lon"].to_numpy(np.float64), self.table["lat"].to_numpy(np.float64)
        return self.grid.centre(*self.members()[:2])

    @property
    def lon(self) -> np.ndarray:
        return self._centre[0]

    @property
    def lat(self) -> np.ndarray:
        return self._centre[1]

    @cached_property
    def y(self) -> np.ndarray:
        if self.kind == "distribution":
            y = self.table[list(AGE_BINS)].to_numpy(np.float64)
            return (y / y.sum(1, keepdims=True)).astype(np.float32)
        return self.table["y"].to_numpy(np.int64 if self.kind == "classification" else np.float32)

    @property
    def n_out(self) -> int:
        """Size of the head's output."""
        return {"regression": 1, "distribution": len(AGE_BINS), "classification": len(self.card.get("classes", ())) or int(self.y.max()) + 1}[self.kind]

    def members(self):
        """Grid cells and the index of the unit they belong to."""
        if self.geometry == "zones":
            return self.cells["row"].to_numpy(np.int64), self.cells["col"].to_numpy(np.int64), self.cells["unit"].to_numpy(np.int64)
        return self.table["row"].to_numpy(np.int64), self.table["col"].to_numpy(np.int64), np.arange(len(self))

    @cached_property
    def fingerprint(self) -> str:
        """Identifies the units and their order (not their labels)."""
        parts = (self.lon, self.lat) if self.geometry == "points" else self.members()
        h = hashlib.sha256()
        for p in parts:
            h.update(np.ascontiguousarray(p))
        return h.hexdigest()[:16]

    @cached_property
    def window(self):
        """First row, first column and a dense array with the unit index of every grid cell around the units (-1: no unit)."""
        row, col, unit = self.members()
        dense = np.full((np.ptp(row) + 1, np.ptp(col) + 1), -1, np.int64)
        dense[row - row.min(), col - col.min()] = unit
        return int(row.min()), int(col.min()), dense

    def unit_at(self, lon, lat) -> np.ndarray:
        """Index of the unit that contains each position, -1 where there is none."""
        row, col = self.grid.cell_of_lonlat(lon, lat)
        r0, c0, dense = self.window
        row, col = row - r0, col - c0
        inside = (row >= 0) & (row < dense.shape[0]) & (col >= 0) & (col < dense.shape[1])
        out = np.full(row.shape, -1, np.int64)
        out[inside] = dense[row[inside], col[inside]]
        return out


def load_units(task: str, place: str, root=None, scope: str = "city") -> Units:
    root = data_root(root)
    card = task_cards(root, scope)[task]
    folder = root / scope / task
    cells = pd.read_parquet(folder / "cells" / f"{place}.parquet") if card["geometry"] == "zones" else None
    return Units(task, place, card["kind"], card["geometry"], pd.read_parquet(folder / f"{place}.parquet"), GRIDS.get(card.get("grid")), cells, card, scope)
