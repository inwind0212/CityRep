"""Partitions, metrics and the training of the heads."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn import metrics as sk
from sklearn.model_selection import train_test_split

from cityrep.data import SEEDS, Units
from cityrep.evaluate import write_record
from cityrep.metrics import classification, distribution, reference_score, regression
from cityrep.splits import TEST, TRAIN, VAL, city_blocks, drop_near_test, group_split, make_split, metric_blocks, metric_xy, utm_blocks
from cityrep.results import leaderboard, load_results, save_table
from cityrep.train import Features, repeatable, run_seed
from cityrep.transfer import draw, fit_side_by_side


@pytest.fixture(scope="module")
def points():
    rng = np.random.default_rng(0)
    lon, lat = rng.uniform(28.1, 28.4, 6000), rng.uniform(-26.3, -26.0, 6000)
    y = np.floor((lon - 28.1) / 0.1).astype(int) + 3 * (rng.random(6000) < 0.1)
    return Units("p", "c", "classification", "points", pd.DataFrame({"lon": lon, "lat": lat, "y": y}), card={"classes": list("abcdef")})


@pytest.mark.parametrize("seed", SEEDS)
def test_group_split_is_the_scikit_learn_draw(points, seed):
    group = city_blocks(points, 10)
    rest, test = train_test_split(np.unique(group), test_size=0.2, random_state=seed)
    train, val = train_test_split(rest, test_size=0.1, random_state=seed)
    split = group_split(group, seed)
    for part, ids in ((TRAIN, train), (VAL, val), (TEST, test)):
        assert set(group[split == part]) == set(ids)


def test_blocks_and_buffer(points):
    group = city_blocks(points, 10)
    assert len(np.unique(group)) == 100
    split = group_split(group, 42)
    xy = metric_xy(points.lon, points.lat)
    cut = drop_near_test(split, xy, 1000)
    test = xy[split == TEST]
    nearest = np.array([np.hypot(*(test - p).T).min() for p in xy])
    assert ((cut == -1) == ((split != TEST) & (nearest <= 1000))).all() and (cut[split == TEST] == TEST).all()
    for g in np.unique(metric_blocks(points.lon, points.lat, 2000))[:50]:
        assert np.ptp(xy[metric_blocks(points.lon, points.lat, 2000) == g], axis=0).max() <= 2000
    assert (make_split(points, {"kind": "blocks", "n": 10, "buffer_m": 1000}, 42) == cut).all()


def test_utm_blocks_are_squares_in_every_zone():
    rng = np.random.default_rng(1)
    lon, lat = rng.uniform(5.7, 6.3, 20000), rng.uniform(-0.3, 0.3, 20000)
    group = utm_blocks(lon, lat, 5000)
    for g in rng.choice(np.unique(group), 60, replace=False):
        i = group == g
        assert len(np.unique(np.floor((lon[i] + 180) / 6))) == 1 and len(np.unique(lat[i] < 0)) == 1
        assert np.ptp(metric_xy(lon[i], lat[i]), axis=0).max() <= 5000.01


def test_metrics_against_scikit_learn():
    rng = np.random.default_rng(2)
    y, p = rng.normal(size=500), rng.normal(size=500)
    m = regression(y, p)
    assert np.isclose(m["R2"], sk.r2_score(y, p)) and np.isclose(m["MAE"], sk.mean_absolute_error(y, p)) and np.isclose(m["RMSE"] ** 2, sk.mean_squared_error(y, p))
    c, z = rng.integers(0, 5, 500), rng.normal(size=(500, 7))
    m, k = classification(c, z), dict(labels=np.unique(c), average="macro", zero_division=0)
    assert np.isclose(m["F1_macro"], sk.f1_score(c, z.argmax(1), **k)) and np.isclose(m["accuracy"], sk.accuracy_score(c, z.argmax(1)))
    assert np.isclose(m["precision_macro"], sk.precision_score(c, z.argmax(1), **k)) and np.isclose(m["recall_macro"], sk.recall_score(c, z.argmax(1), **k))
    a = rng.dirichlet(np.ones(10), 300)
    m, q = distribution(a, z[:300, :1] * np.linspace(-1, 1, 10)), torch.softmax(torch.tensor(z[:300, :1] * np.linspace(-1, 1, 10)), 1).numpy()
    assert np.isclose(m["KL"], np.mean([sum(x * np.log(x / v) for x, v in zip(r, s)) for r, s in zip(a, q)]))
    assert np.isclose(m["L1"], np.mean([sum(abs(x - v) for x, v in zip(r, s)) for r, s in zip(a, q)]))


def test_reference_scores():
    y = np.r_[np.zeros(50), np.ones(50)]
    assert reference_score("regression", y, np.arange(100), np.arange(100)) == 0
    c = np.r_[np.zeros(60, int), np.ones(40, int)]
    assert np.isclose(reference_score("classification", c, np.arange(100), np.arange(100)), 0.375)
    p = np.tile([0.2, 0.8], (10, 1))
    assert abs(reference_score("distribution", p, np.arange(5), np.arange(5, 10))) < 1e-12
    p[5:] = [0.3, 0.7]
    assert np.isclose(reference_score("distribution", p, np.arange(5), np.arange(5, 10)), 0.2)


class Lazy:
    """Features that are computed when they are read, as in the global evaluation."""

    def __init__(self, X):
        self.X, self.dim = torch.as_tensor(X), X.shape[1]

    def __getitem__(self, i):
        return self.X[i].half().float()


@pytest.mark.parametrize("kind", ["regression", "classification", "distribution"])
def test_heads_learn_and_repeat(points, kind):
    """The head finds a simple relation, two runs are identical, and any object with the interface of Features can be used."""
    repeatable()
    rng = np.random.default_rng(3)
    X = rng.normal(size=(len(points), 8)).astype(np.float32)
    y = {"regression": 40 + 7 * X[:, 0], "classification": (X[:, 0] > 0).astype(int) + (X[:, 1] > 0), "distribution": np.exp(X[:, :3]) / np.exp(X[:, :3]).sum(1, keepdims=True)}[kind]
    n_out = 3 if kind != "regression" else 1
    split = group_split(city_blocks(points), 42)
    a, out, _ = run_seed(Features(X, unit_length=False), y, kind, n_out, split, 42, "cpu", hidden=64, batch=64, epochs=30)
    b, again, _ = run_seed(Lazy(X), y, kind, n_out, split, 42, "cpu", hidden=64, batch=64, epochs=30)
    assert torch.equal(out, again) and a == b
    score, least = {"regression": (a.get("R2"), 0.98), "classification": (a.get("F1_macro"), 0.9), "distribution": (-a.get("KL", 1), -0.01)}[kind]
    assert score > least
    assert (a["n_train"], a["n_val"], a["n_test"]) == tuple(np.bincount(split, minlength=3))


def test_length_of_the_training(points):
    """Early stopping, and all epochs without it."""
    rng = np.random.default_rng(4)
    X, y, split = rng.normal(size=(len(points), 4)).astype(np.float32), rng.normal(size=len(points)), group_split(city_blocks(points), 42)
    run = lambda **k: run_seed(Features(X), y, "regression", 1, split, 42, "cpu", hidden=16, epochs=30, **k)[0]["epochs"]
    assert run(patience=3) < 30 and run(patience=None) == run() == 30


def test_transfer_draws():
    """Units of a small city are repeated equally often, those of a large city are used at most once in an epoch."""
    rng = torch.Generator().manual_seed(0)
    assert sorted(np.bincount(draw(torch.arange(10), 25, rng))) == [2] * 5 + [3] * 5
    assert len(set(draw(torch.arange(100), 25, rng).tolist())) == 25


def test_transfer_does_not_see_the_target():
    """Other vectors and labels in a city change the heads for the other targets, but not the head for this city."""
    repeatable()
    rng, sizes = np.random.default_rng(5), (200, 700, 400)
    first, X = np.cumsum([0, *sizes]), rng.normal(size=(sum(sizes), 4)).astype(np.float32)
    y, held_out = X[:, :1] - X[:, 1:2], [rng.random(n) < 0.1 for n in sizes]
    train, val = ([[torch.from_numpy(i + np.flatnonzero(v == part)) for i, v in zip(first, held_out)]] for part in (False, True))
    fit = lambda X, y: fit_side_by_side(Features(X), torch.from_numpy(y), "regression", 1, train, val, (42,), hidden=16, epochs=5)[0][0]
    before = fit(X, y)
    X[:200], y[:200] = X[:200] + 1, -y[:200]
    assert [all(map(torch.equal, a.parameters(), b.parameters())) for a, b in zip(before, fit(X, y))] == [True, False, False]


def test_transfer_stops_early():
    """Every head stops for itself, after the given number of epochs without a better validation loss."""
    repeatable()
    rng, sizes = np.random.default_rng(6), (200, 300, 250)
    first, X = np.cumsum([0, *sizes]), rng.normal(size=(sum(sizes), 4)).astype(np.float32)
    y, held_out = X[:, :1] + rng.normal(size=(sum(sizes), 1)).astype(np.float32), [rng.random(n) < 0.2 for n in sizes]
    train, val = ([[torch.from_numpy(i + np.flatnonzero(v == part)) for i, v in zip(first, held_out)]] for part in (False, True))
    fit = lambda **k: fit_side_by_side(Features(X), torch.from_numpy(y), "regression", 1, train, val, (42,), hidden=16, lr=0.03, batch=16, **k)[1][0]
    best, stopped = np.array([fit(epochs=e) for e in range(1, 41)]), fit(epochs=40, patience=2)
    for curve, loss in zip(best.T, stopped):  # lowest loss after every epoch
        end = next((e for e in range(2, 40) if curve[e] == curve[e - 2]), 39)
        assert loss == curve[end]
    assert any(loss > curve[-1] for curve, loss in zip(best.T, stopped))


def test_features_are_scaled():
    f = Features(np.array([[3.0, 4.0], [0.0, 0.0]], np.float32))
    np.testing.assert_allclose(f[torch.tensor([0, 1])].numpy(), [[0.6, 0.8], [0, 0]], atol=1e-3)


def test_leaderboard(tmp_path):
    """Two tasks in two cities with known ranks."""
    rows = []
    for task, metric, reference, scores in (("gdp", "R2", 0.0, {"a": 0.6, "b": 0.5}), ("age", "L1", 0.2, {"a": 0.1, "b": 0.05})):
        for city in ("x", "y"):
            for m, v in scores.items():
                record = dict(scope="city", protocol="main", model=m, task=task, place=city, metric=metric, runs=[{"seed": 0, metric: v, "reference": reference, "covered_test": 1.0}])
                write_record(record, tmp_path)
    save_table(load_results(tmp_path), tmp_path / "table.csv")
    for table in (load_results(tmp_path / "city/main"), load_results(tmp_path / "table.csv")):
        t = leaderboard(table)
        assert t["mean rank"].to_dict() == {"a": 1.5, "b": 1.5}
        np.testing.assert_allclose(t["age"].loc[["a", "b"]], [0.1, 0.05], atol=1e-6)  # lower is better: b is first here and a in the other task
        assert list(t.index) == ["a", "b"]  # the same mean rank


def test_mean_over_the_countries():
    """A run below -1 counts as -1, in the global evaluation only; ranks use the values themselves."""
    rows = [dict(protocol="main", model=m, task="gdp", place=p, seed=s, metric="R2", score=v) for m, scores in {"a": (0.5, -9.0), "b": (0.4, -5.0)}.items() for p, v0 in zip("xy", scores) for s, v in ((0, v0 - 0.1), (1, v0 + 0.1 if p == "x" else 0.0))]
    for scope, expected in (("global", {"a": 0.0, "b": -0.05}), ("city", {"a": -2.025, "b": -1.075})):
        t = leaderboard(pd.DataFrame(rows).assign(scope=scope))
        np.testing.assert_allclose(t.gdp[["a", "b"]], list(expected.values()))
        assert (t["mean rank"] == 1).all()


def test_the_leaderboard_describes_the_reference_models():
    built, shown = (json.loads((Path(__file__).parents[1] / f / "models.json").read_text(encoding="utf-8")) for f in ("builders", "leaderboard"))
    assert {m: (c["title"], c["dim"]) for m, c in built.items()} == {m: (c["title"], c["dim"]) for m, c in shown.items()}
