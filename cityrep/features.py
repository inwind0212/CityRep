"""Embeddings of a model for the units of a task.

A model is a folder ``<root>/embeddings/<scope>/<model>`` with a ``model.json`` and one of three layouts:

``"format": "units"``     ``<task>/<place>.npy``: one row per unit, in the order of the unit table. ``"units"`` in model.json
                          holds the fingerprint of each table.
``"format": "h3"``        ``<place>.parquet``: the column ``h3`` and one column per dimension; pooled to the units when loaded.
``"format": "function"``  no features: ``"function": "module:name"`` names a Python function that is called with this folder and
                          a device and returns an encoder. The encoder has an attribute ``dim`` and turns longitude and
                          latitude (two float64 tensors) into vectors; it is evaluated at the centre of the units.

A row of zeros means that the model has no value for the unit.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import Units, data_root, load_units
from .pooling import pool_h3

SHARE = float(os.environ.get("CITYREP_GPU_SHARE", 0.85))  # part of the memory of a GPU that all jobs together may use


def capacity(device) -> float:
    """Bytes that all jobs together may use on a device."""
    return SHARE * torch.cuda.get_device_properties(device).total_memory if str(device).startswith("cuda") else 64e9


def fits(n_units: int, dim: int, device) -> bool:
    """Whether the vectors of a place are kept on the device; where they are too many, an encoder is evaluated batch by batch."""
    return n_units * dim * 2 <= 0.8 * capacity(device)


def model_folder(model: str | Path, root=None, scope: str = "city") -> Path:
    """A reference model by name, or any folder with a model.json."""
    for folder in (Path(model), data_root(root) / "embeddings" / scope / str(model)):
        if (folder / "model.json").is_file():
            return folder
    raise FileNotFoundError(f"No model.json for {model!r} in the {scope} evaluation")


def model_card(folder: Path) -> dict:
    return json.loads((folder / "model.json").read_text(encoding="utf-8"))


class Located:
    """Features of an encoder, computed when they are read."""

    def __init__(self, encoder, units: Units, device):
        self.encoder, self.shape = encoder, (len(units), encoder.dim)
        self.lon, self.lat = (torch.from_numpy(np.array(v)).to(device) for v in (units.lon, units.lat))

    def __getitem__(self, i) -> torch.Tensor:
        with torch.no_grad():
            return torch.as_tensor(self.encoder(self.lon[i], self.lat[i])).half()


def load_features(model: str | Path, units: Units, root=None, device: str = "cpu"):
    """The features of all units in half precision on the device, and a checksum that identifies them."""
    folder = model_folder(model, root, units.scope)
    card = model_card(folder)
    if card["format"] == "function":
        module, name = card["function"].split(":")
        module = importlib.import_module(module)
        encoder = getattr(module, name)(folder, device)
        h = hashlib.sha256(json.dumps(card, sort_keys=True).encode())
        for f in (Path(module.__file__), *sorted(p for p in folder.iterdir() if p.is_file() and p.name != "model.json")):
            h.update(f.read_bytes())
        L, identity = Located(encoder, units, device), h.hexdigest()[:16]
        if not fits(len(units), encoder.dim, device):
            return L, identity
        X = torch.empty(L.shape, dtype=torch.float16, device=device)
        for i in range(0, len(units), 1 << 18):
            X[i : i + (1 << 18)] = L[slice(i, i + (1 << 18))]
        return X, identity
    rows = pooled(folder, card, units) if card["format"] == "h3" else stored(folder, card, units, root)
    X, h, i = torch.empty((len(units), card["dim"]), dtype=torch.float16, device=device), hashlib.sha256(), 0
    for part in rows:
        part = np.ascontiguousarray(part, np.float16)
        if not np.isfinite(part).all():
            raise ValueError(f"{folder.name} has NaN, infinite or very large values for {units.task}/{units.place}")
        h.update(part)
        X[i : i + len(part)] = torch.from_numpy(part)
        i += len(part)
    return X, h.hexdigest()[:16]


def pooled(folder: Path, card: dict, units: Units):
    table = pd.read_parquet(folder.parent / card.get("table", folder.name) / f"{units.place}.parquet")
    yield pool_h3(units, table["h3"], table.drop(columns="h3").to_numpy(np.float32), card.get("positions"))[0]


def stored(folder: Path, card: dict, units: Units, root=None, size: int = 1 << 20):
    """Rows of a feature file in parts. Units that are some of the units of another task use its features."""
    task = units.card.get("part_of", units.task)
    owner = units if task == units.task else load_units(task, units.place, root, units.scope)
    key = f"{task}/{units.place}"
    X = np.load(folder / f"{key}.npy", mmap_mode="r")
    if len(X) != len(owner) or card["units"].get(key) != owner.fingerprint:
        raise ValueError(f"The features of {folder.name} for {key} belong to other units; build them again.")
    index = np.arange(len(units)) if owner is units else units.table[f"{task}_unit"].to_numpy()
    for i in range(0, len(index), size):
        k = index[i : i + size]
        yield np.array(X[k.min() : k.max() + 1])[k - k.min()]


def save_features(folder: Path, card: dict, units: Units, X: np.ndarray) -> None:
    """Write the features of one task and place in half precision and note the units they belong to."""
    if X.shape != (len(units), card["dim"]):
        raise ValueError(f"Expected {(len(units), card['dim'])} values, got {X.shape}")
    X = np.asarray(X).astype(np.float16) + np.float16(0)  # turns -0 into 0
    if not np.isfinite(X).all():
        raise ValueError("NaN, infinite or very large values (above 65504)")
    path = folder / units.task / f"{units.place}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, X)
    old = model_card(folder) if (folder / "model.json").is_file() else {}
    done = {**old.get("units", {}), f"{units.task}/{units.place}": units.fingerprint}
    (folder / "model.json").write_text(json.dumps({**card, "format": "units", "units": dict(sorted(done.items()))}, indent=1), encoding="utf-8")
