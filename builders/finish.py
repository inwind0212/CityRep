"""Last step for the labels: check them, add the official partitions to every unit table and write tasks.json.

    python -m builders.finish <data folder> [--scope city global] [--workers 8]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from cityrep import __version__
from cityrep.data import CITIES, SEEDS, load_units
from cityrep.evaluate import PROTOCOLS
from cityrep.splits import blocks_of, group_split

HERE = Path(__file__).parent
CARDS = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))
CLASSES = {"city": "landuse_classes.json", "global": "world_landuse_classes.json"}


def check_labels(units) -> None:
    """Stop if a label cannot be right: missing values, negative amounts or shares, unknown classes."""
    y, name = units.y, f"{units.task}/{units.place}"
    if not np.isfinite(y).all():
        raise ValueError(f"{name}: missing or infinite labels")
    if units.kind == "distribution" and ((y < 0).any() or np.abs(y.sum(1) - 1).max() > 1e-5):
        raise ValueError(f"{name}: shares that are negative or do not add up to 1")
    if units.kind == "classification" and not np.isin(y, np.arange(units.n_out)).all():
        raise ValueError(f"{name}: unknown classes")
    if units.kind == "regression" and units.task != "lst" and y.min() < 0:
        raise ValueError(f"{name}: negative values")


def finish(job) -> str:
    data, scope, task, place = job
    units = load_units(task, place, data, scope)
    check_labels(units)
    table = units.table[[c for c in units.table if not c.startswith("split_")]].copy()
    group = blocks_of(units, PROTOCOLS[scope]["main"]["split"])
    for seed in SEEDS:
        table[f"split_{seed}"] = group_split(group, seed)
    path = data / scope / task / f"{place}.parquet"
    table.to_parquet(path.with_suffix(".part"), index=False, compression="zstd")
    path.with_suffix(".part").rename(path)
    share = np.mean([np.bincount(table[f"split_{s}"], minlength=3) / len(table) for s in SEEDS], axis=0)
    return f"{scope} {task:13s} {place:10s} {len(table):9d} units in {len(np.unique(group))} blocks, mean shares train {share[0]:.2f}, validation {share[1]:.2f}, test {share[2]:.2f}"


def run(data: Path, scopes, workers: int) -> None:
    path = data / "tasks.json"
    cards = {"version": __version__, "city": {}, "global": {}} | (json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {})
    todo = []
    for scope in scopes:
        cards[scope] = {}
        for task, card in CARDS[scope].items():
            files = {f.stem: f.stat().st_size for f in (data / scope / task).glob("*.parquet")}
            places = [c for c in CITIES if c in files] if scope == "city" else sorted(files)
            if places:
                classes = {"classes": json.loads((HERE / CLASSES[scope]).read_text(encoding="utf-8"))["classes"]} if task == "landuse" else {}
                cards[scope][task] = {**card, **classes, "places": places}
                todo += [(-files[c], (data, scope, task, c)) for c in places]
    path.with_suffix(".part").write_text(json.dumps(cards, indent=1), encoding="utf-8")
    path.with_suffix(".part").rename(path)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for line in pool.map(finish, [job for _, job in sorted(todo)]):
            print(line, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("--scope", nargs="*", default=["city", "global"])
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    run(a.data, a.scope, a.workers)


if __name__ == "__main__":
    main()
