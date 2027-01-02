"""Command line: ``cityrep <command> --help`` explains each step."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path

from .data import data_root, load_units, places_of, task_cards
from .download import URL
from .metrics import OTHERS


def download(a):
    """Get the labels of the city or global evaluation, and the vectors of the reference models if wanted."""
    from .download import download as get

    files, size = get(Path(a.data or os.environ.get("CITYREP_DATA", "data")).expanduser(), a.scopes, a.tasks, a.models, a.raw, a.url)
    print(f"{files} files, {size / 1e9:.1f} GB, complete")


def show(a):
    """List tasks, protocols and models."""
    from .evaluate import PROTOCOLS

    root = data_root(a.data)
    for scope, protocols in PROTOCOLS.items():
        tasks = task_cards(root, scope)
        if not tasks:
            continue
        print(f"--- {scope} evaluation ---")
        for name, card in tasks.items():
            here, n = len(places_of(name, root, scope)), len(card["places"])
            print(f"{name:13s} {card['label']}; {n if here == n else f'{here} of {n}'} {'cities' if scope == 'city' else 'countries'}")
        print()
        for name, p in protocols.items():
            print(f"{name:13s} {p['title']}")
        print()
        for f in sorted((root / "embeddings" / scope).glob("*/model.json")):
            card = json.loads(f.read_text(encoding="utf-8"))
            print(f"{f.parent.name:22s} {card['title']}, {card['dim']} values")
        print()


def overlapping(paths) -> list[tuple]:
    """Pairs of raster files in the same projection that share more than an edge."""
    import numpy as np
    import rasterio

    groups, pairs = {}, []
    for path in paths:
        with rasterio.open(path) as f:
            groups.setdefault(f.crs, []).append((path, *f.bounds, *f.res))
    for tiles in groups.values():
        left, bottom, right, top, width, height = np.array([t[1:] for t in tiles], float).T
        for i in range(len(tiles) - 1):
            wide = np.minimum(right[i], right[i + 1 :]) - np.maximum(left[i], left[i + 1 :]) > width[i] / 2
            high = np.minimum(top[i], top[i + 1 :]) - np.maximum(bottom[i], bottom[i + 1 :]) > height[i] / 2
            pairs += [(tiles[i][0], tiles[i + 1 + j][0]) for j in np.flatnonzero(wide & high)]
    return pairs


def embed(a):
    """Turn an embedding product into one vector per task unit."""
    import pandas as pd

    from .features import save_features
    from .pooling import encode, pool_h3, pool_raster

    if a.raster and (pairs := overlapping(a.raster)):
        print(f"Warning: {len(pairs)} pairs of files overlap, for example {pairs[0][0]} and {pairs[0][1]}. Their common pixels count twice; join the files first, for example with gdalbuildvrt.")
    root = data_root(a.data)
    folder, tasks = Path(a.out or root / "embeddings" / a.scope) / a.name, a.tasks or list(task_cards(root, a.scope))
    for place in a.places or sorted({p for t in tasks for p in places_of(t, root, a.scope)}):
        units = [load_units(t, place, root, a.scope) for t in tasks if place in places_of(t, root, a.scope)]
        if a.raster:
            result = pool_raster(a.raster, units, stat=a.stat, device=a.device)
        elif a.h3:
            path = Path(a.h3) / f"{place}.parquet" if Path(a.h3).is_dir() else Path(a.h3)
            table = pd.read_parquet(path).rename(columns={"h3_id": "h3"})
            if "h3" not in table:
                raise SystemExit(f"{path} has no column h3 (or h3_id) with the ids of the cells")
            result = [pool_h3(u, table["h3"], table.drop(columns="h3").to_numpy("float32")) for u in units]
        else:
            module, name = a.function.split(":")
            function = getattr(importlib.import_module(module), name)
            result = [encode(u, function) for u in units]
        for u, (X, covered) in zip(units, result):
            save_features(folder, {"title": a.name, "dim": X.shape[1]}, u, X)
            print(f"{u.task:13s} {place:10s} {len(u):7d} units, {X.shape[1]} values, {covered.mean():.1%} covered", flush=True)


def devices(a):
    """The devices to use: by default the first GPU, or the CPU if there is none."""
    import torch

    return a.devices or ["cuda:0" if torch.cuda.is_available() else "cpu"]


def evaluate(a):
    """Train and score the heads."""
    from .evaluate import evaluate_many
    from .features import model_folder

    for model in a.models:
        model_folder(model, a.data, a.scope)
    report(evaluate_many(a.models, a.out, a.protocols, a.tasks, a.places, a.data, devices(a), a.jobs, a.scope), a.out, a.scope, a.protocols)


def transfer(a):
    """Train heads on all other cities and apply them to each city."""
    from .features import model_folder
    from .transfer import transfer_many

    for model in a.models:
        model_folder(model, a.data)
    report(transfer_many(a.models, a.out, a.tasks, a.data, devices(a), a.jobs), a.out, "city", ["transfer"])


def report(lines, out, scope, protocols):
    """Print the progress, then the scores."""
    from .results import by_task, load_results

    failed = 0
    for line in lines:
        print(line, flush=True)
        failed += "FAILED" in line
    if failed:
        raise SystemExit(f"{failed} evaluations failed")
    for protocol in protocols:
        print(f"\n{scope}, {protocol}\n" + by_task(load_results(Path(out) / scope / protocol)).T.round(3).to_string())


def compare(a):
    """Leaderboard with the reference models and your own results."""
    import pandas as pd

    from .results import by_place, leaderboard, load_results, with_metrics

    tables = [t[(t.protocol == a.protocol) & (t.scope == a.scope) & t.model.isin(a.models or t.model)] for t in map(load_results, a.results)]
    if tables[-1].empty:
        raise SystemExit(f"No results of the {a.scope} evaluation with the protocol {a.protocol} in {a.results[-1]}")
    table = pd.concat(tables).drop_duplicates(["model", "task", "place", "seed"], keep="last")
    table = table.merge(tables[-1][["task", "place"]].drop_duplicates(), on=["task", "place"])  # only what your own results cover
    there = by_place(table).notna()
    if not there.all(axis=None):
        for model in there.columns[~there.all()]:
            gap = there.index[~there[model]]
            print(f"{model} has no score for {', '.join(gap.unique('task'))} ({len(gap)} of {len(there)} combinations of task and place)")
        shared = there.index[there.all(axis=1)]
        if shared.empty:
            raise SystemExit("There is no task and place that every model covers; choose the models with --models")
        print(f"All models are compared on the {len(shared)} combinations that every model covers\n")
        table = table.merge(shared.to_frame(index=False), on=["task", "place"])
    print(leaderboard(with_metrics(table, a.metrics)).round(3).to_string())


def main():
    p = argparse.ArgumentParser(prog="cityrep", description="CityRep: a benchmark for urban representations.")
    sub = p.add_subparsers(dest="command", required=True)

    def command(function, scope=False):
        c = sub.add_parser(function.__name__, help=function.__doc__, description=function.__doc__)
        c.set_defaults(run=function)
        c.add_argument("--data", help="data folder (default: $CITYREP_DATA or ./data)")
        if scope:
            c.add_argument("--scope", choices=("city", "global"), default="city")
        return c

    c = command(download)
    c.add_argument("--scopes", nargs="+", choices=("city", "global"), default=["city"])
    c.add_argument("--tasks", nargs="*")
    c.add_argument("--models", nargs="*", default=[], help="names of reference models, or all")
    c.add_argument("--raw", action="store_true", help="also the weights and tables from which the vectors of the reference models are computed")
    c.add_argument("--url", default=URL, help="address of the data repository (default: $CITYREP_URL or the repository on Hugging Face)")
    command(show)
    c = command(embed, scope=True)
    c.add_argument("name", help="name of the model")
    kind = c.add_mutually_exclusive_group(required=True)
    kind.add_argument("--raster", nargs="+", help="GeoTIFF files, one band per dimension")
    kind.add_argument("--h3", help="parquet table with the column h3 or h3_id, or a folder with <place>.parquet")
    kind.add_argument("--function", help="module:function that takes longitude and latitude arrays and returns the vectors")
    c.add_argument("--stat", choices=("mean", "max"), default="mean")
    c.add_argument("--tasks", nargs="*")
    c.add_argument("--places", nargs="*", help="cities or country codes (default: all)")
    c.add_argument("--device", default="cpu")
    c.add_argument("--out", help="folder for the model (default: <data>/embeddings/<scope>)")
    for function in (evaluate, transfer):
        c = command(function, scope=function is evaluate)
        c.add_argument("models", nargs="+", help="names of models in <data>/embeddings/<scope>, or folders")
        c.add_argument("--tasks", nargs="*")
        c.add_argument("--out", default="results")
        c.add_argument("--devices", nargs="*", help="for example cuda:0 cuda:1 (default: the first GPU, or the CPU if there is none)")
        c.add_argument("--jobs", type=int, default=1, help="number of processes")
        if function is evaluate:
            c.add_argument("--protocols", nargs="*", default=["main"])
            c.add_argument("--places", nargs="*", help="cities or country codes (default: all)")
    c = command(compare, scope=True)
    c.add_argument("results", nargs="+", help="result folders or tables; the last one is your own and replaces the scores of the same model in the others")
    c.add_argument("--models", nargs="*", help="models to compare (default: all)")
    c.add_argument("--protocol", default="main")
    c.add_argument("--metrics", nargs="*", default=[], choices=OTHERS, metavar="METRIC", help=f"score with these in place of R2, F1_macro and L1: {', '.join(OTHERS)}")
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
