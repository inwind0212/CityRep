"""Scores of a model under a protocol: five heads per task and place, one for each official seed.

Every combination of scope, protocol, model, task and place gives one file
``<out>/<scope>/<protocol>/<model>/<task>/<place>.json`` with the scores of the five runs and everything needed to trace them:
the settings of the protocol, checksums of the units, labels, features and code, the version of PyTorch and the GPU. Files
that are already there are kept, so an interrupted run can be continued.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .data import SEEDS, load_units, places_of, task_cards
from .features import capacity, fits, load_features, model_card, model_folder
from .metrics import METRIC, reference_score
from .splits import TEST, TRAIN, make_split
from .train import Features, batch_size, repeatable, run_seed

PROTOCOLS = json.loads((Path(__file__).parent / "protocols.json").read_text(encoding="utf-8"))
SCORING = ("data.py", "evaluate.py", "features.py", "grids.py", "metrics.py", "pooling.py", "splits.py", "train.py", "transfer.py")


@lru_cache
def code_checksum() -> str:
    """Checksum of the files that determine a score."""
    h = hashlib.sha256()
    for name in SCORING:
        h.update(name.encode() + b"\0" + (Path(__file__).parent / name).read_bytes())
    return h.hexdigest()[:16]


def checksum(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()[:16]


def software(device: str) -> dict:
    gpu = torch.cuda.get_device_name(device) if device.startswith("cuda") else platform.processor() or "CPU"
    return {"cityrep": __version__, "code": code_checksum(), "torch": torch.__version__, "numpy": np.__version__, "device": gpu}


def partition(units, protocol: str, seed: int) -> np.ndarray:
    """The stored partition for the main protocol, otherwise a new one."""
    if protocol == "main" and f"split_{seed}" in units.table:
        return units.table[f"split_{seed}"].to_numpy()
    return make_split(units, PROTOCOLS[units.scope][protocol]["split"], seed)


def evaluate(model: str | Path, task: str, place: str, protocols=("main",), root=None, device: str = "cuda:0", seeds=SEEDS, scope: str = "city"):
    """Evaluate one model on one task in one place; yields one record per protocol."""
    repeatable()
    units, name = load_units(task, place, root, scope), model_folder(model, root, scope).name
    X, identity = load_features(model, units, root, device)
    inputs = {"units": units.fingerprint, "labels": checksum(units.y), "features": identity}
    covered, metric = Features(X, device).covered(), METRIC[units.kind]
    for protocol in protocols:
        p, runs, start = PROTOCOLS[scope][protocol], [], time.time()
        head, scaled = {**units.card.get("head", {}), **p.get("head", {})}, p.get("unit_length", True)
        usual = head.get("batch", 512)
        head["batch"] = batch_size(len(units), usual) if scope == "global" else usual
        for seed in seeds:
            split = partition(units, protocol, seed)
            scores, _, _ = run_seed(Features(X, device, scaled), units.y, units.kind, units.n_out, split, seed, device, **head)
            reference = reference_score(units.kind, units.y, np.flatnonzero(split == TRAIN), np.flatnonzero(split == TEST))
            runs.append({**scores, "reference": reference, "covered_test": float(covered[split == TEST].mean())})
        yield {
            "scope": scope, "protocol": protocol, "model": name, "task": task, "place": place, "metric": metric, "score": float(np.mean([r[metric] for r in runs])),
            "coverage": float(covered.mean()), "runs": runs, "settings": {"split": p["split"], "head": head, "unit_length": scaled}, "inputs": inputs,
            "software": software(device), "seconds": round(time.time() - start, 1),
        }


def write_record(record: dict, out: Path) -> None:
    """Write a result file in one step, so that no half-written file is left behind."""
    path = record_path(out, *(record[k] for k in ("scope", "protocol", "model", "task", "place")))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".part").write_text(json.dumps(record, indent=1), encoding="utf-8")
    path.with_suffix(".part").rename(path)


def record_path(out: Path, scope: str, protocol: str, model: str, task: str, place: str) -> Path:
    return out / scope / protocol / model / task / f"{place}.json"


def _worker(model, task, place, protocols, out, root, scope, device):
    missing = [p for p in protocols if not record_path(out, scope, p, Path(model).name, task, place).is_file()]
    if not missing:
        return "already there"
    for record in evaluate(model, task, place, missing, root, device, scope=scope):
        write_record(record, out)
    return "done"


def evaluate_many(models, out: str | Path, protocols=("main",), tasks=None, places=None, root=None, devices=("cuda:0",), jobs: int = 1, scope: str = "city"):
    """Evaluate models on all tasks and places; yields one line per combination."""
    todo = []
    for task in tasks or task_cards(root, scope):
        for place in places_of(task, root, scope):
            if not places or place in places:
                n = number_of_units(task, place, root, scope)
                todo += [(memory(m, n, root, scope, devices[0]), (str(m), task, place, tuple(protocols), Path(out), root, scope)) for m in models]
    yield from run_jobs(_worker, todo, devices, jobs)


def number_of_units(task: str, place: str, root, scope: str) -> int:
    import pyarrow.parquet as pq

    from .data import data_root

    return pq.ParquetFile(data_root(root) / scope / task / f"{place}.parquet").metadata.num_rows


def memory(model, n_units: int, root, scope: str, device: str) -> int:
    """Memory on the device for one evaluation in GB: half-precision features, labels and indices, and 1 GB for the head."""
    card = model_card(model_folder(model, root, scope))
    kept = card["format"] != "function" or fits(n_units, card["dim"], device)
    return 1 + math.ceil((kept * n_units * card["dim"] * 2 + n_units * 60) / 1e9)


def run_jobs(worker, todo, devices, jobs: int):
    """Run ``worker(*arguments, device)`` for a list of (GB, arguments) in ``jobs`` processes that share the devices, large jobs
    first, and never more on a device than its memory holds. Yields one line per job; errors are reported, not raised."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    context = get_context("spawn")
    with context.Manager() as manager:
        size = {d: int(capacity(d) / 1e9) for d in devices}
        room = {d: (manager.Lock(), manager.Semaphore(size[d]), size[d]) for d in devices}
        places = manager.Queue()  # every process takes one device and keeps it
        for i in range(jobs):
            places.put(devices[i % len(devices)])
        with ProcessPoolExecutor(jobs, mp_context=context, initializer=_start, initargs=(places, room)) as pool:
            futures = [pool.submit(_run, worker, gb, arguments) for gb, arguments in sorted(todo, key=lambda t: -t[0])]
            for f in as_completed(futures):
                yield f.result()


def _start(places, room):
    global DEVICE, ROOM
    DEVICE = places.get()
    ROOM = room[DEVICE]
    torch.set_num_threads(4)
    if DEVICE.startswith("cuda"):
        torch.cuda.set_device(DEVICE)


def _run(worker, gb, arguments):
    lock, tokens, capacity = ROOM
    gb, label = min(gb, capacity), " ".join(str(Path(a).name) for a in arguments[:3] if isinstance(a, str))
    with lock:
        for _ in range(gb):
            tokens.acquire()
    try:
        return f"{label}: {worker(*arguments, DEVICE)}"
    except Exception as error:
        return f"{label}: FAILED, {type(error).__name__}: {error}"
    finally:
        torch.cuda.empty_cache()
        for _ in range(gb):
            tokens.release()
