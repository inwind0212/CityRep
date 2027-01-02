"""Transfer between cities.

For every target city, one head is trained on all other cities together and applied to all units of the target city. The
labels of the target city are used for the score only.

- Every source city has the same weight. In each epoch it gives the same number of units, the average number of units of a
  city in the task: the units of a small city are repeated, those of a large city are drawn again in every epoch.
- Nothing is held out for a test in the source cities. The validation units of the main protocol select the state of the head,
  with the mean of the losses in the source cities; all other units are training units.
- Regression targets are standardised in each city, and the task is scored with the Pearson correlation: the head does not
  know the level of the target city.

Models that are trained city by city need the version trained on all cities together (``<model>_joint``).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, stack_module_state, vmap

from .data import SEEDS, load_units, places_of, task_cards
from .evaluate import PROTOCOLS, checksum, memory, number_of_units, partition, record_path, run_jobs, software, write_record
from .features import load_features, model_folder
from .metrics import classification, distribution, pearson
from .splits import VAL
from .train import EVAL_BATCH, LOSS, Features, Head, predict, repeatable

METRIC = {"regression": "r", "classification": "F1_macro", "distribution": "L1"}


def transfer(model: str | Path, task: str, root=None, device: str = "cuda:0", seeds=SEEDS):
    """Evaluate one model on one task; yields one record per target city."""
    repeatable()
    start, name, cities = time.time(), model_folder(model, root).name, places_of(task, root)
    units = [load_units(task, c, root) for c in cities]
    kind, metric, first = units[0].kind, METRIC[units[0].kind], np.cumsum([0, *map(len, units)])
    X, identity = None, []
    for u, i in zip(units, first):
        part, features = load_features(model, u, root, device)
        X = part.new_empty((int(first[-1]), part.shape[1])) if X is None else X
        X[i : i + len(u)] = part
        identity.append(features)
    X = Features(X, device)
    covered = np.split(X.covered(), first[1:-1])
    y = torch.from_numpy(np.concatenate([targets(u) for u in units])).to(device)
    validation = [[partition(u, "main", seed) == VAL for u in units] for seed in seeds]
    train, val = ([[torch.from_numpy(i + np.flatnonzero(v == part)) for i, v in zip(first, of_seed)] for of_seed in validation] for part in (False, True))
    heads, losses = fit_side_by_side(X, y, kind, units[0].n_out, train, val, seeds, **{**units[0].card.get("head", {}), **PROTOCOLS["city"]["main"]["head"]})
    for t, target in enumerate(units):
        everything, others, runs = torch.arange(first[t], first[t + 1], device=device), [c for c in range(len(units)) if c != t], []
        for j, seed in enumerate(seeds):
            out = predict(heads[j][t], X, everything).double()
            scores = scores_of(kind, target.y, (out if kind == "regression" else F.softmax(out, dim=1)).cpu().numpy())
            shares = None if kind == "regression" else np.mean([label_shares(units[c], ~validation[j][c]) for c in others], 0)
            blind = 0.0 if kind == "regression" else scores_of(kind, target.y, np.tile(shares, (len(target), 1)))[metric]
            sizes = {f"n_{part}": sum(len(rows[j][c]) for c in others) for part, rows in (("train", train), ("val", val))}
            runs.append({"seed": int(seed), **scores, "reference": blind, "covered_test": float(covered[t].mean()), "val_loss": losses[j][t], **sizes, "n_test": len(target)})
        yield {
            "scope": "city", "protocol": "transfer", "model": name, "task": task, "place": target.place, "metric": metric, "score": float(np.mean([r[metric] for r in runs])),
            "runs": runs, "inputs": {"units": target.fingerprint, "labels": checksum(target.y), "features": identity[t]}, "software": software(device), "seconds": round(time.time() - start, 1),
        }


def targets(units) -> np.ndarray:
    """What the head learns; the values of a regression task are standardised in the city."""
    if units.kind != "regression":
        return units.y
    y = units.y.astype(np.float64).reshape(-1, 1)
    return ((y - y.mean()) / max(y.std(), 1e-6)).astype(np.float32)


def draw(units: torch.Tensor, n: int, rng: torch.Generator) -> torch.Tensor:
    """``n`` units in random order. If there are fewer, all of them are used before one is used again."""
    return torch.cat([units[torch.randperm(len(units), generator=rng)] for _ in range(math.ceil(n / len(units)))])[:n]


def fit_side_by_side(X, y, kind: str, n_out: int, train, val, seeds, *, hidden=1024, lr=1e-3, batch=512, epochs=100, patience=None):
    """Train one head for every seed j and target city t on all cities but t, with the settings of ``cityrep.train.fit``.

    ``train[j][c]`` and ``val[j][c]`` are the units of city c. All heads are trained at the same time: their weights are stacked,
    and every head has its own batches, best state and early stopping. The heads of a seed start from the same weights and share
    the units drawn from a city. Returns ``heads[j][t]`` and their validation losses.
    """
    n_cities, device = len(train[0]), y.device
    others = [[c for c in range(n_cities) if c != t] for t in range(n_cities)]
    n = round(sum(map(len, (*train[0], *val[0]))) / n_cities)  # units that a city gives in one epoch
    start, order = [], [torch.Generator().manual_seed(seed) for seed in seeds]
    for seed in seeds:
        torch.manual_seed(seed)
        start += [Head(X.dim, n_out, hidden).to(device)] * n_cities
    weights = {k: v.detach().requires_grad_() for k, v in stack_module_state(start)[0].items()}
    kept, best = {k: v.detach().clone() for k, v in weights.items()}, torch.full((len(start),), math.inf, dtype=torch.float64, device=device)
    waited = torch.zeros(len(start), dtype=torch.long, device=device)  # epochs without a better validation loss
    optimizer = torch.optim.Adam(weights.values(), lr=lr, fused=True)
    # validation units of a city, with the heads that have it among their source cities
    checks = [(torch.tensor([j * n_cities + t for t in others[c]], device=device), u.to(device)) for j, units in enumerate(val) for c, u in enumerate(units)]

    def loss(w, x, y):
        return LOSS[kind](functional_call(start[0], w, (x,)), y)

    for _ in range(epochs):
        drawn = torch.stack([torch.stack([draw(u, n, rng) for u in units]) for units, rng in zip(train, order)]).to(device)
        mixed = torch.stack([torch.randperm((n_cities - 1) * n, generator=rng) for rng in order]).to(device)
        rows = torch.stack([drawn[:, others[t]].flatten(1).gather(1, mixed) for t in range(n_cities)], dim=1).flatten(0, 1)
        for i in rows.split(batch, dim=1):
            total = vmap(loss)(weights, X[i.flatten()].view(*i.shape, -1), y[i]).sum()
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
        with torch.no_grad():
            current = torch.zeros_like(best)
            for heads, units in checks:
                w = {k: v[heads] for k, v in weights.items()}
                for i in units.split(EVAL_BATCH // 8):
                    current[heads] += vmap(loss, in_dims=(0, None, None))(w, X[i], y[i]).double() * len(i) / len(units) / len(heads)
            running = torch.ones_like(waited, dtype=torch.bool) if patience is None else waited < patience
            better = running & (current + 1e-8 < best)
            waited = torch.where(better, 0, waited + running)
            best = torch.where(better, current, best)
            kept = {k: torch.where(better.view(-1, *[1] * (v.dim() - 1)), v, kept[k]) for k, v in weights.items()}
        if patience is not None and bool((waited >= patience).all()):
            break
    if not torch.isfinite(best).all():
        raise FloatingPointError("The validation loss was never finite; check the features and the labels.")
    heads = [Head(X.dim, n_out, hidden).to(device) for _ in start]
    for h, head in enumerate(heads):
        head.load_state_dict({k: v[h] for k, v in kept.items()})
    by_seed = lambda v: [v[i : i + n_cities] for i in range(0, len(start), n_cities)]
    return by_seed(heads), by_seed(best.tolist())


def label_shares(units, rows) -> np.ndarray:
    """Class or age shares of the selected units, the prediction that needs no embedding."""
    if units.kind == "classification":
        return np.bincount(units.y[rows], minlength=units.n_out) / rows.sum()
    return units.y[rows].mean(0, dtype=np.float64)


def scores_of(kind, y, out) -> dict:
    if kind == "regression":
        return {"r": pearson(y, out)}
    return classification(y, out) if kind == "classification" else distribution(y, np.log(np.maximum(out, 1e-12)))


def _worker(model, task, out, root, device):
    if all(record_path(out, "city", "transfer", Path(model).name, task, c).is_file() for c in places_of(task, root)):
        return "already there"
    for record in transfer(model, task, root, device):
        write_record(record, out)
    return "done"


def transfer_many(models, out: str | Path, tasks=None, root=None, devices=("cuda:0",), jobs: int = 1):
    """Evaluate models on all tasks; yields one line per combination."""
    todo = []
    for task in tasks or task_cards(root):
        n = sum(number_of_units(task, c, root, "city") for c in places_of(task, root))
        todo += [(2 + memory(m, n, root, "city", devices[0]), (str(m), task, Path(out), root)) for m in models]
    yield from run_jobs(_worker, todo, devices, jobs)
