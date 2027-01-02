"""Build the leaderboard page from tables of results.

    python leaderboard/build.py leaderboard/{city,global,robustness}.csv     writes index.html and the tables of leaderboard/README.md

A table is written by ``cityrep.results.save_table``; models.json describes the models, countries.csv names the countries,
map.json holds the outlines for the map (map.py).
The page is one file without external resources. It holds the scores of every place and computes means and ranks itself, so
that results opened in the browser can be ranked together with the published ones.
"""
import json
import sys
from pathlib import Path

import pandas as pd

from cityrep.data import TASKS
from cityrep.metrics import HIGHER_IS_BETTER, METRICS
from cityrep.results import LOWEST, higher_is_better, leaderboard, load_results

HERE = Path(__file__).parent
SHORT = {"landuse": "Land use", "road_density": "Roads", "population": "Population", "age": "Age", "gdp": "GDP", "nightlight": "Night lights", "pm25": "PM2.5", "lst": "Temperature"}
CODE = {"landuse": "LUC", "road_density": "RDE", "population": "POP", "age": "AGE", "gdp": "GDP", "nightlight": "NTL", "pm25": "PM2.5", "lst": "LST"}
METRIC = {"R2": "R²", "MAE": "MAE ↓", "RMSE": "RMSE ↓", "r": "r", "F1_macro": "macro F1", "precision_macro": "macro precision", "recall_macro": "macro recall", "accuracy": "accuracy", "L1": "L1 ↓", "KL": "KL ↓", "Chebyshev": "Chebyshev ↓"}
KIND = {k: {"landuse": "classification", "age": "distribution"}.get(k, "regression") for k in TASKS}

# protocol, name on the page, what is tested
SPLITS = {
    "city": [
        ("main", "10 × 10 blocks", "The city is cut into 10 × 10 blocks; 20% of the blocks are tested."),
        ("blocks20", "20 × 20 blocks", "The city is cut into 20 × 20 blocks; 20% of the blocks are tested."),
        ("fixed2km", "2 km squares", "The city is cut into squares of 2 km; 20% of the squares are tested."),
        ("buffer1km", "1 km buffer", "10 × 10 blocks; training and validation units within 1 km of a test unit are left out."),
        ("buffer2km", "2 km buffer", "10 × 10 blocks; training and validation units within 2 km of a test unit are left out."),
        ("random", "Random units", "Single units are drawn at random; 20% of the units are tested."),
        ("transfer", "Other cities", "One task head is trained on all other cities together, each with the same weight, and applied to the whole city. Models trained city by city are replaced by versions trained on all cities. Regression tasks are scored with the Pearson correlation r."),
    ],
    "global": [("main", "5 km squares", "Every country is cut into squares of 5 km; 20% of the squares are tested.")],
}
HEADS = {
    "city": [("main", "1024-d MLP"), ("mlp512", "512-d MLP"), ("mlp256", "256-d MLP"), ("linear", "Linear")],
    "global": [("main", "1024-d MLP")],
}


def rounded(values) -> list:
    return [[None if pd.isna(x) else round(float(x), 7) for x in column] for column in values]


def numbers(t: pd.DataFrame, places: pd.DataFrame, low: bool) -> dict:
    """Mean over the seeds for every model and place; with ``low`` also the means where a run below -1 counts as -1."""
    def table(value, floor=None):
        t_ = t.assign(v=t[value] if floor is None else t[value].clip(lower=floor))
        return t_.pivot_table(index=["task", "place"], columns="model", values="v", aggfunc="mean", dropna=False).reindex(places)

    score = table("score")
    out = {"models": list(score.columns), "metric": t.groupby("task").metric.first().to_dict(), "score": rounded(score.T.to_numpy())}
    kind = t.task.map(KIND)
    for i in range(1, max(map(len, METRICS.values()))):  # the second, third and fourth metric of each kind of task
        t = t.assign(other=float("nan"))
        for name, metrics in METRICS.items():
            if i < len(metrics):
                t.loc[kind == name, "other"] = t[metrics[i]]
        out.setdefault("others", []).append(rounded(table("other").T.to_numpy()))
    return out | ({"floored": rounded(table("score", LOWEST).T.to_numpy())} if low else {})


def markdown(t: pd.DataFrame, models: dict) -> str:
    """The table of an evaluation for README.md, best values in bold."""
    b, metric = leaderboard(t), t.groupby("task").metric.first()
    b = b[["mean rank", *(k for k in TASKS if k in b)]]
    up = higher_is_better(t)
    low = [c for c in b if c == "mean rank" or not up.get(c, True)]
    text = pd.DataFrame({c: (b[c] + 1e-9).map(("{:.2f}" if c == "mean rank" else "{:.3f}").format) for c in b})  # 0.125 becomes 0.13
    text = text.where(b.ne(b.max().where(~b.columns.isin(low), b.min())), "**" + text + "**")
    head = ["Model", "Mean rank", *(f"{CODE[k]}<br>{METRIC[metric[k]].replace('macro ', '')}" for k in b.columns[1:])]
    lines = [head, ["---"] + ["---:"] * len(b.columns), *([models[m]["title"], *row] for m, row in zip(b.index, text.to_numpy()))]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def main(paths):
    models, readme = json.loads((HERE / "models.json").read_text(encoding="utf-8")), HERE / "README.md"
    table = pd.concat(map(load_results, paths), ignore_index=True)
    transfer = table.protocol == "transfer"
    table.loc[transfer, "model"] = table.model[transfer].str.removesuffix("_joint")
    table = table[table.model.isin(models)].drop_duplicates(["scope", "protocol", "model", "task", "place", "seed"])
    scopes = {}
    for scope, t in table.groupby("scope"):
        main_ = t[t.protocol == "main"]
        places = main_[["task", "place"]].drop_duplicates()
        places = places.assign(task=pd.Categorical(places.task, list(TASKS), ordered=True)).sort_values(["task", "place"]).astype(str)
        index = pd.MultiIndex.from_frame(places)
        listed = [p for p, *_ in SPLITS[scope] + HEADS[scope]]
        scopes[scope] = {"places": places.to_numpy().tolist(), "splits": SPLITS[scope], "heads": HEADS[scope], "results": {p: numbers(t[t.protocol == p], index, scope == "global") for p in dict.fromkeys(listed)}}
        before, _, rest = readme.read_text(encoding="utf-8").partition(f"<!-- {scope} -->")
        after = rest.partition(f"<!-- end of {scope} -->")[2]
        readme.write_text(f"{before}<!-- {scope} -->\n{markdown(main_, models)}\n<!-- end of {scope} -->{after}", encoding="utf-8")
    countries = pd.read_csv(HERE / "countries.csv").set_index("code").name.to_dict()
    data = {"scopes": scopes, "models": models, "short": SHORT, "kind": KIND, "metrics": METRICS, "metric": METRIC, "higher": HIGHER_IS_BETTER, "lowest": LOWEST, "countries": countries, "map": json.loads((HERE / "map.json").read_text())}
    content = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (HERE / "index.html").write_text((HERE / "page.html").read_text(encoding="utf-8").replace("/*DATA*/null", content), encoding="utf-8")
    print({k: list(v["results"]) for k, v in scopes.items()}, f"{len(content) / 1e3:.0f} kB")


if __name__ == "__main__":
    main(sys.argv[1:])
