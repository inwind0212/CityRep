"""The global evaluation: 5 km squares, roads on the population units, and models that are computed when they are read."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from builders import finish
from cityrep import features
from cityrep.data import SEEDS, load_units, task_cards
from cityrep.evaluate import evaluate, write_record
from cityrep.grids import GRIDS
from cityrep.results import by_task, load_results
from cityrep.splits import TEST, utm_blocks

PLACES = {"AAA": (5.9, 45.1), "BBB": (30.0, -20.1)}  # AAA lies in two UTM zones


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Two countries with 90,000 population cells each; a third of the cells have a road."""
    root, grid = tmp_path_factory.mktemp("world"), GRIDS["worldpop_3arcsec"]
    for n, (code, (lon, lat)) in enumerate(PLACES.items()):
        rng = np.random.default_rng(n)
        r0, c0 = (int(v[0]) for v in grid.cell_of_lonlat(np.array([lon]), np.array([lat])))
        row, col = (a.ravel() for a in np.indices((300, 300)))
        lon, lat = grid.centre(r0 + row, c0 + col)
        wave = np.sin(40 * lon) + np.cos(40 * lat)
        with_road = np.flatnonzero(rng.random(len(row)) < 1 / 3)
        people = pd.DataFrame({"row": r0 + row, "col": c0 + col, "y": (5 + wave).astype(np.float32)})
        roads = people.iloc[with_road].assign(population_unit=with_road.astype(np.int32), y=(9 - wave[with_road]).astype(np.float32))
        for task, table in (("population", people), ("road_density", roads)):
            (root / "global" / task).mkdir(parents=True, exist_ok=True)
            table.to_parquet(root / "global" / task / f"{code}.parquet", index=False)
    finish.run(root, ["global"], 2)
    folder = root / "embeddings/global/stored"
    for code in PLACES:
        units = load_units("population", code, root, "global")
        X = np.column_stack([np.sin(40 * units.lon), np.cos(40 * units.lat), np.ones(len(units))])
        X[:100] = 0
        features.save_features(folder, {"title": "stored", "dim": 3}, units, X)
    computed = root / "embeddings/global/computed"
    computed.mkdir()
    (computed / "model.json").write_text(json.dumps({"title": "computed", "dim": 192, "format": "function", "function": "cityrep.encoders:pe"}))
    return root


def test_partitions_are_whole_squares(data):
    assert list(task_cards(data, "global")) == ["road_density", "population"]
    for task in ("population", "road_density"):
        units = load_units(task, "AAA", data, "global")
        group = utm_blocks(units.lon, units.lat, 5000)
        for seed in SEEDS:
            split = units.table[f"split_{seed}"].to_numpy()
            assert (pd.Series(split).groupby(group).nunique() == 1).all() and 0.1 < (split == TEST).mean() < 0.3


def test_roads_use_the_population_features(data):
    people, roads = (load_units(t, "BBB", data, "global") for t in ("population", "road_density"))
    X, _ = features.load_features("stored", people, data)
    Y, _ = features.load_features("stored", roads, data)
    keys = pd.MultiIndex.from_frame(people.table[["row", "col"]])
    assert torch.equal(Y, X[keys.get_indexer(pd.MultiIndex.from_frame(roads.table[["row", "col"]]))])


def test_computed_features(data, monkeypatch):
    """Vectors computed once for all units and vectors computed batch by batch are the same."""
    units = load_units("road_density", "AAA", data, "global")
    X, identity = features.load_features("computed", units, data)
    monkeypatch.setattr(features, "fits", lambda *_: False)
    L, again = features.load_features("computed", units, data)
    i = torch.randperm(len(units))[:1000]
    assert isinstance(L, features.Located) and identity == again and torch.equal(X[i], L[i])


def test_scores(data, tmp_path):
    for code in PLACES:
        for record in evaluate("stored", "road_density", code, root=data, device="cpu", seeds=SEEDS[:1], scope="global"):
            write_record(record, tmp_path)
            assert record["runs"][0]["covered_test"] <= 1 and record["coverage"] > 0.99
    table = by_task(load_results(tmp_path / "global/main"))
    assert table.loc["road_density", "stored"] > 0.9, table
