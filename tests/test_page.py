"""The leaderboard page computes the same means and ranks as cityrep.results, also with results opened in the browser."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cityrep.metrics import METRICS, OTHERS
from cityrep.results import leaderboard, load_results, with_metrics

HERE = Path(__file__).parents[1] / "leaderboard"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


def page(tmp_path, tables=(), chosen=None, pick=None) -> dict:
    """The boards of every setting for the chosen places (default: all) and metrics (default: the main ones), after the given tables were opened."""
    code = (HERE / "index.html").read_text(encoding="utf-8").split("<script>")[1].split("// ---- end of calculation")[0]
    code += f"\nconst chosen = {json.dumps(chosen)}, pick = {json.dumps(pick or {})};" + """
for (const f of process.argv.slice(2)) addRuns(fromTable(require("fs").readFileSync(f, "utf8")));
const out = {};
for (const s in DATA.scopes) for (const p in DATA.scopes[s].results) { const b = board(s, p, chosen && new Set(chosen), pick); out[s + "/" + p] = {n: b.used.length, rows: b.models.map(m => ({model: m.id + (m.own ? " (own)" : ""), "mean rank": m.rank, ...Object.fromEntries(b.tasks.map(k => [k, m.tasks[k].score]))}))}; }
console.log(JSON.stringify(out));
"""
    (tmp_path / "page.js").write_text(code, encoding="utf-8")
    return json.loads(subprocess.run(["node", tmp_path / "page.js", *tables], capture_output=True, text=True, check=True).stdout)


def published() -> pd.DataFrame:
    t = pd.concat([load_results(HERE / f"{f}.csv") for f in ("city", "global", "robustness")], ignore_index=True)
    t.loc[t.protocol == "transfer", "model"] = t.model.str.removesuffix("_joint")
    return t


def same(shown: dict, t: pd.DataFrame) -> None:
    a, b = pd.DataFrame(shown["rows"]).set_index("model"), leaderboard(t)
    assert list(a.index) == list(b.index)
    np.testing.assert_allclose(a.astype(float), b[a.columns].astype(float), atol=2e-6)


def test_published_scores(tmp_path):
    shown, t = page(tmp_path), published()
    models = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
    assert len(shown) == 11
    for key, s in shown.items():
        scope, protocol = key.split("/")
        same(s, t[(t.scope == scope) & (t.protocol == protocol) & t.model.isin(models)])


def test_own_results(tmp_path):
    """An own model that lacks one place: all models are compared on the others."""
    t = published()
    models = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
    for key, source, gap in (("city/main", "tessera_max", ("landuse", "london")), ("city/random", "aether", ("landuse", "london")), ("global/main", "geoclip", ("gdp", "JAM"))):
        scope, protocol = key.split("/")
        t_ = t[(t.scope == scope) & (t.protocol == protocol)]
        t_ = t_[~((t_.task == gap[0]) & (t_.place == gap[1]))]
        own = t_[t_.model == source].copy()
        own["score"] += np.random.default_rng(0).normal(0, 0.02, len(own))
        own["model"] = "mine"
        own.round(6).to_csv(tmp_path / "own.csv", index=False)
        own = pd.read_csv(tmp_path / "own.csv")
        shown = page(tmp_path, [tmp_path / "own.csv"])[key]
        assert shown["n"] == len(own) / 5
        same(shown, pd.concat([t_[t_.model.isin(models)], own.assign(model="mine (own)")]))


def test_some_places(tmp_path):
    t = published()
    models = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
    chosen = ["nairobi", "jakarta", "london", "KEN", "JAM", "FRA"]
    for key, s in page(tmp_path, chosen=chosen).items():
        scope, protocol = key.split("/")
        same(s, t[(t.scope == scope) & (t.protocol == protocol) & t.model.isin(models) & t.place.isin(chosen)])


@pytest.mark.parametrize("pick", [{"regression": 1, "classification": 1, "distribution": 1}, {"regression": 2, "classification": 2, "distribution": 2}, {"classification": 3}])
def test_other_metrics(tmp_path, pick):
    t = published()
    models = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
    own = t[(t.scope == "city") & (t.protocol == "random") & (t.model == "aether")].assign(model="mine")
    own[["score", *OTHERS]] *= np.random.default_rng(0).normal(1, 0.02, (len(own), 1))
    own.round(6).to_csv(tmp_path / "own.csv", index=False)
    own = pd.read_csv(tmp_path / "own.csv")
    t = pd.concat([t[t.model.isin(models)], own.assign(model="mine (own)")])
    for key, s in page(tmp_path, [tmp_path / "own.csv"], pick=pick).items():
        scope, protocol = key.split("/")
        same(s, with_metrics(t[(t.scope == scope) & (t.protocol == protocol)], [METRICS[k][n] for k, n in pick.items() if not (k == "regression" and protocol == "transfer")]))
