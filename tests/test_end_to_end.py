"""A tiny data folder, two models, and the commands a user runs: embed, evaluate, transfer, compare."""
import json
import sys

import h3
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from cityrep import cli
from cityrep.data import AGE_BINS, load_units
from cityrep.features import load_features, save_features
from cityrep.grids import GRIDS
from cityrep.results import leaderboard, load_results

CITIES = {"london": (-0.2, 51.4), "nairobi": (36.7, -1.4), "sydney": (150.9, -33.9)}
SIZE = 40


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Population on a 40 x 40 grid, land use at points and age shares of 2 x 2 cell zones, all made from three hidden maps."""
    root = tmp_path_factory.mktemp("data")
    grid = GRIDS["worldpop_3arcsec"]
    tasks = {
        "population": {"label": "people", "kind": "regression", "geometry": "grid", "grid": "worldpop_3arcsec"},
        "landuse": {"label": "land use", "kind": "classification", "geometry": "points", "classes": ["a", "b", "c"]},
        "age": {"label": "age", "kind": "distribution", "geometry": "zones", "grid": "worldpop_3arcsec"},
    }
    (root / "tasks.json").write_text(json.dumps({"city": {t: {**card, "places": list(CITIES)} for t, card in tasks.items()}, "global": {}}))
    for n, (city, (lon, lat)) in enumerate(CITIES.items()):
        rng = np.random.default_rng(n)
        r0, c0 = (int(v[0]) for v in grid.cell_of_lonlat(np.array([lon]), np.array([lat])))
        row, col = (a.ravel() for a in np.indices((SIZE, SIZE)))
        lon, lat = grid.centre(r0 + row, c0 + col)
        hidden = rng.normal(size=(SIZE * SIZE, 3))
        zone = (row // 2) * (SIZE // 2) + col // 2
        shares = np.exp(np.repeat(hidden[(row % 2 == 0) & (col % 2 == 0)], [4, 4, 2], axis=1))
        tables = {
            "population": pd.DataFrame({"row": r0 + row, "col": c0 + col, "lon": lon, "lat": lat, "y": 100 * (n + 1) + 10 * hidden[:, 0]}),
            "landuse": pd.DataFrame({"lon": lon, "lat": lat, "y": hidden.argmax(1)}),
            "age": pd.DataFrame(shares / shares.sum(1, keepdims=True), columns=list(AGE_BINS)).assign(lon=pd.Series(lon).groupby(zone).mean(), lat=pd.Series(lat).groupby(zone).mean()),
        }
        for task, table in tables.items():
            (root / "city" / task / "cells").mkdir(parents=True, exist_ok=True)
            table.to_parquet(root / "city" / task / f"{city}.parquet")
        pd.DataFrame({"row": r0 + row, "col": c0 + col, "unit": zone}).to_parquet(root / "city" / "age" / "cells" / f"{city}.parquet")
        for name, strength in (("good", 1.0), ("noise", 0.0)):
            for task in tables:
                X = hidden[(row % 2 == 0) & (col % 2 == 0)] if task == "age" else hidden
                X = strength * X + 0.05 * rng.normal(size=X.shape)
                save_features(root / "embeddings" / "city" / name, {"title": name, "dim": 3}, load_units(task, city, root), X)
    return root


def run(monkeypatch, capsys, *arguments):
    monkeypatch.setattr(sys, "argv", ["cityrep", *map(str, arguments)])
    cli.main()
    return capsys.readouterr().out


def test_commands(data, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CITYREP_DATA", str(data))
    assert "good" in run(monkeypatch, capsys, "show")
    common = ("good", "noise", "--out", tmp_path, "--devices", "cpu", "--jobs", 3)
    text = run(monkeypatch, capsys, "evaluate", *common, "--protocols", "main", "random")
    assert text.count(": done") == 2 * 3 * 3
    assert run(monkeypatch, capsys, "evaluate", *common).count("already there") == 18
    assert run(monkeypatch, capsys, "transfer", *common).count(": done") == 2 * 3
    for protocol in ("main", "random", "transfer"):
        table = leaderboard(load_results(tmp_path / "city" / protocol))
        assert list(table.index) == ["good", "noise"] and table.loc["good", "mean rank"] == 1
        assert (table.loc["good", ["population", "landuse"]] > 0.7).all() and table.loc["noise", "population"] < 0.1 and table.loc["good", "age"] < 0.5 * table.loc["noise", "age"], table
    record = json.loads((tmp_path / "city" / "transfer" / "good" / "population" / "london.json").read_text())
    assert record["metric"] == "r" and record["score"] > 0.7 and len(record["runs"]) == 5
    assert "good" in run(monkeypatch, capsys, "compare", tmp_path / "city" / "main")


def runs(model, tasks, score, cities=tuple(CITIES)):
    """Five runs for every task and city, as in a table of published results."""
    return pd.DataFrame([{"scope": "city", "protocol": "main", "model": model, "task": t, "place": c, "seed": s, "metric": "R2", "score": score, "reference": 0.0, "covered_test": 1.0}
                         for t in tasks for c in cities for s in range(5)])


def test_compare_with_partial_results(tmp_path, monkeypatch, capsys):
    """Models are ranked on what all of them cover; the own scores of a published model replace the published ones."""
    published, own = tmp_path / "published.csv", tmp_path / "own.csv"
    pd.concat([runs("a", ["gdp", "lst", "pm25"], 0.5), runs("b", ["gdp", "lst", "pm25"], 0.4)]).to_csv(published, index=False)
    runs("mine", ["gdp", "lst"], 0.6, ["london", "nairobi"]).to_csv(own, index=False)
    text = run(monkeypatch, capsys, "compare", published, own)
    assert "no score" not in text and "pm25" not in text and [line.split()[0] for line in text.splitlines()[2:]] == ["mine", "a", "b"]

    pd.concat([runs("mine", ["gdp"], 0.6), runs("b", ["lst"], 0.9)]).to_csv(own, index=False)
    text = run(monkeypatch, capsys, "compare", published, own)
    assert "mine has no score for lst (3 of 6" in text and "on the 3 combinations" in text
    text = run(monkeypatch, capsys, "compare", published, own, "--models", "a", "b")
    assert "no score" not in text and "0.9" in text and "mine" not in text

    pd.concat([runs("mine", ["gdp"], 0.6), runs("other", ["lst"], 0.9)]).to_csv(own, index=False)
    with pytest.raises(SystemExit, match="no task and place"):
        run(monkeypatch, capsys, "compare", published, own)
    with pytest.raises(SystemExit, match="No results"):
        run(monkeypatch, capsys, "compare", published, own, "--protocol", "random")


def test_embed(data, tmp_path, monkeypatch, capsys):
    """A function of longitude and latitude becomes a model; its features cannot be used with other units."""
    monkeypatch.setenv("CITYREP_DATA", str(data))
    (tmp_path / "my_model.py").write_text("import numpy as np\ndef vectors(lon, lat):\n    return np.stack([lon, lat], 1)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    text = run(monkeypatch, capsys, "embed", "mine", "--function", "my_model:vectors", "--places", *CITIES, "--out", tmp_path / "models")
    assert text.count("100.0% covered") == 9
    units = load_units("population", "london")
    np.testing.assert_allclose(load_features(tmp_path / "models" / "mine", units)[0][:, 1], units.lat, atol=0.05)
    units.table = units.table[::-1]
    with pytest.raises(ValueError, match="other units"):
        load_features(tmp_path / "models" / "mine", type(units)(**{f: getattr(units, f) for f in ("task", "place", "kind", "geometry", "table", "grid", "cells", "card")}))


def test_embed_hexagons(data, tmp_path, monkeypatch, capsys):
    """Tables with the column h3 or h3_id give the same vectors; other tables are refused."""
    monkeypatch.setenv("CITYREP_DATA", str(data))
    units = load_units("population", "london")
    cells = sorted({h3.latlng_to_cell(lat, lon, 8) for lat, lon in zip(units.lat, units.lon)})
    table = pd.DataFrame(np.random.default_rng(0).normal(size=(len(cells), 4)).astype("float32"), columns=list("abcd"))
    vectors = {}
    for column in ("h3", "h3_id", "cell"):
        table.assign(**{column: cells}).to_parquet(tmp_path / f"{column}.parquet")
        command = ("embed", column, "--h3", tmp_path / f"{column}.parquet", "--places", "london", "--tasks", "population", "--out", tmp_path / "models")
        if column == "cell":
            with pytest.raises(SystemExit, match="no column h3"):
                run(monkeypatch, capsys, *command)
        else:
            run(monkeypatch, capsys, *command)
            vectors[column] = load_features(tmp_path / "models" / column, units)[0]
    np.testing.assert_array_equal(vectors["h3"], vectors["h3_id"])
    assert (np.asarray(vectors["h3"]) != 0).any(axis=1).mean() > 0.9


def test_embed_raster(data, tmp_path, monkeypatch, capsys):
    """Tiles side by side give the vectors of the whole raster; overlapping tiles bring a warning."""
    monkeypatch.setenv("CITYREP_DATA", str(data))
    pixels, (west, north), size = np.random.default_rng(0).normal(size=(2, 90, 120)).astype("float32"), (-0.21, 51.41), 0.0005
    for name, cols in {"whole": (0, 120), "left": (0, 60), "right": (60, 120), "more": (50, 120)}.items():
        with rasterio.open(tmp_path / f"{name}.tif", "w", driver="GTiff", height=90, width=cols[1] - cols[0], count=2, dtype="float32", crs="EPSG:4326", transform=from_origin(west + cols[0] * size, north, size, size)) as f:
            f.write(pixels[:, :, slice(*cols)])
    vectors = {}
    for name, files in {"whole": ["whole"], "tiles": ["left", "right"], "overlap": ["left", "more"]}.items():
        text = run(monkeypatch, capsys, "embed", name, "--raster", *(tmp_path / f"{f}.tif" for f in files), "--places", "london", "--tasks", "population", "landuse", "--out", tmp_path / "models")
        assert ("overlap" in text.splitlines()[0]) == (name == "overlap"), text
        vectors[name] = [np.asarray(load_features(tmp_path / "models" / name, load_units(t, "london"))[0]) for t in ("population", "landuse")]
    for whole, tiles in zip(vectors["whole"], vectors["tiles"]):
        assert (whole != 0).any() and np.array_equal(whole, tiles)
