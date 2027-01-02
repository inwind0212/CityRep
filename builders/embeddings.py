"""Vectors of the twelve reference models for every task unit.

    python -m builders.embeddings <data folder> [--models ...] [--cities ...] [--device cuda:0]

Everything starts from the published pixels, the weights or the H3 tables in ``raw``:

  raster models      alphaearth, tessera, aether                 mean of the native 10 m pixels of a unit
  location encoders  geoclip, satclip, calliper, space2vec, pe   value at the unit centre
  region models      cityfm, musecl, urban2vec, place2vec        a vector for each H3 cell (resolution 8), pooled when loaded

A suffix names a variant. Four are other alignments, used in the robustness analysis: ``_max`` (maximum of the pixels),
``_4x4`` (mean of 4 x 4 positions), ``_centre`` (hexagon at the unit centre) and ``_nearest51`` (mean of the 51 nearest
places). ``_joint`` marks the version of a city-trained model that was trained on all eight cities, used for the transfer
between cities.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cityrep import encoders
from cityrep.data import CITIES, TASKS, load_units, places_of
from cityrep.features import save_features
from cityrep.pooling import encode, pool_nearest, pool_raster

from .products import AlphaEarthWindow, TesseraWindow
from .raw import RAW

MODELS = json.loads((Path(__file__).parent / "models.json").read_text(encoding="utf-8"))
ALIGNMENT = {"raster": "max", "location": "4x4", "h3": "centre"}
MEANING = {"max": "maximum of the pixels", "4x4": "mean of 4 x 4 positions", "centre": "hexagon at the unit centre", "nearest51": "mean of the 51 nearest places", "joint": "trained on all eight cities"}
VARIANTS = [f"{m}_{'nearest51' if m == 'place2vec' else ALIGNMENT[c['input']]}" for m, c in MODELS.items()]
VARIANTS += [f"{m}_joint" for m, c in MODELS.items() if c["trained_on"] == "city"]


def pixels(model: str, city: str):
    """The published pixels a raster model is based on."""
    folder, window = ("tessera", TesseraWindow) if model == "tessera" else ("alphaearth", AlphaEarthWindow)
    return (window(p) for p in sorted((RAW / folder).glob(f"{city}_?????.npy")))


def encoder(name: str, city: str, device: str):
    """A location encoder; ``name`` is the folder of the weights for the two city-trained models."""
    import torch

    w = RAW / "weights"
    if name == "pe":
        return encoders.SinusoidalPosition(device)
    if name == "geoclip":
        return encoders.GeoCLIP(w / "geoclip_location_encoder.pth", device)
    if name == "satclip":
        return encoders.SatCLIP(w / "satclip-vit16-l40.ckpt", device)
    network = encoders.Space2Vec if name.startswith("space2vec") else encoders.GridNetwork
    return network(**torch.load(w / name / f"{city}.pth", weights_only=True), device=device)


def features(model: str, variant: str, city: str, units: list, device: str):
    """(X, covered) for every task of a city."""
    source = f"{model}_joint" if variant == "joint" else model
    if variant == "nearest51":
        folder = RAW / "place2vec" / city
        places, vectors = pd.read_csv(folder / "poi_points.csv", usecols=["class_id", "longitude", "latitude"]), np.load(folder / "category_embedding.npy")
        return [pool_nearest(u, places.longitude, places.latitude, vectors[places.class_id]) for u in units]
    if MODELS[model]["input"] == "location":
        function = encoder(source, city, device)
        return [encode(u, function, per_axis=4 if variant == "4x4" else 1) for u in units]
    head = encoders.Aether(RAW / "weights" / source / f"{city}.pth", device) if model == "aether" else None
    return pool_raster(pixels(model, city), units, stat="max" if variant == "max" else "mean", function=head, device=device)


def h3_table(name: str, city: str, dim: int) -> pd.DataFrame:
    """The table of a region model with clean column names, in the order of the cell ids."""
    t = pd.read_parquet(RAW / "h3" / name / f"{city}.parquet")
    values = t.drop(columns="h3_id").to_numpy(np.float32)
    if values.shape[1] != dim or not np.isfinite(values).all() or t.h3_id.duplicated().any():
        raise ValueError(f"Unexpected table: {name}, {city}")
    out = pd.DataFrame(values, columns=[f"e{i}" for i in range(values.shape[1])])
    out.insert(0, "h3", t.h3_id.astype(str).to_numpy())
    return out.sort_values("h3", ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("--models", nargs="*", default=[*MODELS, *VARIANTS])
    p.add_argument("--cities", nargs="*", default=list(CITIES))
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    for name in a.models:
        model, _, variant = name.partition("_")
        card, folder = dict(MODELS[model]), a.data / "embeddings/city" / name
        if variant:
            card["title"] = f"{card['title']}, {MEANING[variant]}"
        folder.mkdir(parents=True, exist_ok=True)
        if card["input"] == "h3" and variant != "nearest51":
            card = {**card, "format": "h3"} | ({"table": model, "positions": 1} if variant == "centre" else {})
            (folder / "model.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
            for city in a.cities if variant != "centre" else ():
                t = h3_table(name, city, card["dim"])
                t.to_parquet(folder / f"{city}.parquet", index=False)
                print(f"{name:20s} {city:10s} {len(t)} cells", flush=True)
            continue
        for city in a.cities:
            start = time.time()
            units = [load_units(t, city, a.data) for t in TASKS if city in places_of(t, a.data)]
            result = features(model, variant, city, units, a.device)
            for u, (X, covered) in zip(units, result):
                save_features(folder, card, u, X)
            print(f"{name:20s} {city:10s} {time.time() - start:6.1f} s, units without a vector: " + ", ".join(f"{u.task} {(~c).sum()}" for u, (_, c) in zip(units, result)), flush=True)


if __name__ == "__main__":
    main()
