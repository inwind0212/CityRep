"""Tables from result files.

``score``  R2, macro F1 or, for the age structure, the L1 distance between the observed and the predicted shares. Higher is
           better for R2 and F1, lower for L1.
``rank``   the models are ranked in every place, the ranks are averaged over the places and ranked again within the task; the
           mean of the task ranks orders the leaderboard

Scores are averaged over the seeds of a place, then over the cities or countries. In the global evaluation a run below -1
counts as -1.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import HIGHER_IS_BETTER, METRIC, OTHERS

KEYS = ["scope", "protocol", "model", "task", "place"]
LOWEST = -1.0  # a run of the global evaluation counts as this value in the mean if it is lower


def load_results(path: str | Path) -> pd.DataFrame:
    """One row per run, from a folder with result files or a table written by ``save_table``."""
    path = Path(path)
    if path.is_file():
        return pd.read_csv(path)
    rows = []
    for f in sorted(path.rglob("*.json")):
        record = json.loads(f.read_text(encoding="utf-8"))
        metric = record["metric"]
        for run in record["runs"]:
            rows.append({k: record[k] for k in KEYS} | {"seed": run["seed"], "metric": metric, "score": run[metric], "reference": run["reference"], "covered_test": run["covered_test"]} | {m: run[m] for m in OTHERS if m in run})
    if not rows:
        raise FileNotFoundError(f"No results in {path}")
    table = pd.DataFrame(rows)
    if other := set(table.metric) - {*METRIC.values(), "r"}:
        raise ValueError(f"Results scored with {', '.join(sorted(other))} were written by another version of the code; evaluate again")
    return table


def with_metrics(results: pd.DataFrame, names) -> pd.DataFrame:
    """The same runs scored with other metrics, e.g. ("MAE", "accuracy"). Tasks without them keep their score."""
    results = results.reset_index(drop=True)
    for m in names:
        there = results[m].notna() if m in results else pd.Series(False, results.index)
        if m not in OTHERS or not there.any():
            raise ValueError(f"No scores for the metric {m}; there are {', '.join(OTHERS)}")
        if not there[results.task.isin(results.task[there])].all():
            raise ValueError(f"Some of the results have no {m}")
        results.loc[there, "score"], results.loc[there, "metric"] = results[m], m
    return results


def by_place(results: pd.DataFrame) -> pd.DataFrame:
    """Mean over the seeds; rows are tasks and places, columns are models."""
    return results.pivot_table(index=["task", "place"], columns="model", values="score", aggfunc="mean", sort=False)


def by_task(results: pd.DataFrame) -> pd.DataFrame:
    """Mean over the cities or countries; rows are tasks, columns are models."""
    if (results.scope == "global").all():
        results = results.assign(score=results.score.clip(lower=LOWEST))
    return by_place(results).groupby(level="task", sort=False).mean()


def higher_is_better(results: pd.DataFrame) -> pd.Series:
    """The direction of the score of every task."""
    return results.groupby("task", sort=False).metric.first().map(HIGHER_IS_BETTER).astype(bool)


def task_ranks(results: pd.DataFrame) -> pd.DataFrame:
    """Rank of every model in every task."""
    scores = by_place(results)
    if scores.isna().any(axis=None):
        gap = scores.columns[scores.isna().any()].tolist()
        raise ValueError(f"Ranks need every model on the same tasks and places; incomplete: {gap}")
    sign = np.where(higher_is_better(results).loc[scores.index.get_level_values("task")], 1, -1)
    in_place = scores.mul(sign, axis=0).rank(axis=1, ascending=False)
    return in_place.groupby(level="task", sort=False).mean().rank(axis=1, method="min").T


def leaderboard(results: pd.DataFrame) -> pd.DataFrame:
    """One row per model: mean rank and the mean score of every task, best model first. Models with the same mean rank stand in the order of their names."""
    ranks = task_ranks(results).mean(axis=1).rename("mean rank")
    return pd.concat([ranks, by_task(results).T], axis=1).sort_index().sort_values("mean rank", kind="stable")


def save_table(results: pd.DataFrame, path: str | Path) -> None:
    results.sort_values([*KEYS, "seed"]).to_csv(path, index=False, float_format="%.6f")
