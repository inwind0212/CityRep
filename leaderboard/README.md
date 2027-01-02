# Leaderboard

The interactive page is on [Hugging Face](https://huggingface.co/spaces/Junyuan-0212/CityRep-leaderboard).

The mean rank averages the ranks over the tasks. LUC is scored by macro F1, AGE by the L1 distance (lower is better) and the other
tasks by R².

## City evaluation

Mean over the cities. The land use of Jakarta, London and Mumbai comes from OpenStreetMap here and from other maps in the paper, so
land-use scores and mean ranks differ slightly from the paper.

<!-- city -->
| Model | Mean rank | LUC<br>F1 | RDE<br>R² | POP<br>R² | AGE<br>L1 ↓ | GDP<br>R² | NTL<br>R² | PM2.5<br>R² | LST<br>R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AETHER | **1.63** | 0.383 | 0.566 | **0.697** | **0.189** | **0.772** | **0.752** | 0.718 | **0.741** |
| AlphaEarth | 2.75 | **0.394** | 0.599 | 0.688 | 0.203 | 0.677 | 0.732 | 0.579 | 0.656 |
| TESSERA | 2.88 | 0.373 | **0.630** | 0.670 | 0.202 | 0.690 | 0.696 | 0.579 | 0.642 |
| CityFM | 4.88 | 0.186 | 0.234 | 0.357 | 0.211 | 0.541 | 0.560 | 0.693 | 0.522 |
| CaLLiPer | 5.88 | 0.237 | 0.153 | 0.304 | 0.198 | 0.346 | 0.465 | 0.598 | 0.361 |
| GeoCLIP | 5.88 | 0.185 | 0.175 | 0.203 | 0.209 | 0.396 | 0.508 | **0.873** | 0.709 |
| Place2Vec | 8.00 | 0.191 | 0.220 | 0.292 | 0.207 | 0.321 | 0.399 | 0.177 | 0.203 |
| MuseCL | 8.13 | 0.162 | 0.233 | 0.300 | 0.222 | 0.427 | 0.424 | 0.201 | 0.233 |
| Urban2Vec | 8.13 | 0.162 | 0.224 | 0.293 | 0.215 | 0.448 | 0.418 | 0.251 | 0.257 |
| PE | 8.63 | 0.147 | 0.147 | 0.175 | 0.218 | 0.194 | 0.334 | 0.774 | 0.370 |
| Space2Vec | 8.63 | 0.202 | 0.108 | 0.196 | 0.201 | 0.226 | 0.344 | 0.353 | 0.247 |
| SatCLIP | 11.50 | 0.117 | 0.068 | 0.077 | 0.235 | 0.015 | 0.186 | 0.470 | 0.154 |
<!-- end of city -->

## Global evaluation

Mean over the countries, where a run below -1 counts as -1.

<!-- global -->
| Model | Mean rank | LUC<br>F1 | RDE<br>R² | POP<br>R² | AGE<br>L1 ↓ | GDP<br>R² | NTL<br>R² | PM2.5<br>R² | LST<br>R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AlphaEarth | **1.50** | **0.537** | 0.363 | **0.778** | **0.110** | **0.668** | **0.631** | 0.842 | **0.864** |
| TESSERA | 2.25 | 0.523 | **0.394** | 0.741 | 0.110 | 0.667 | 0.605 | 0.837 | 0.829 |
| GeoCLIP | 2.88 | 0.228 | 0.070 | 0.295 | 0.113 | 0.393 | 0.416 | **0.958** | 0.812 |
| PE | 3.63 | 0.223 | 0.064 | 0.270 | 0.115 | 0.291 | 0.355 | 0.958 | 0.780 |
| SatCLIP | 4.75 | 0.175 | 0.044 | 0.172 | 0.120 | 0.119 | 0.209 | 0.889 | 0.635 |
<!-- end of global -->

## Files

`city.csv` and `global.csv` hold the published scores, one row per run (scope, protocol, model, task, place, seed).
`score` is the metric of the tables above; the other metrics of the run have their own columns. `reference` is the score of a
prediction without vectors (mean of the training units, most frequent class or mean shares), `covered_test` the share of the test
units with a vector.
`robustness.csv` has the same columns and holds the city evaluation under other protocols of [docs/PROTOCOL.md](../docs/PROTOCOL.md),
the transfer between cities (`transfer`) and, as models with a suffix, other ways to bring the vectors to the units (`main`).

`index.html` is the page. It shows the scores for every split, task head and metric, by task, city and country, with a map, charts of
the splits and buttons to copy or download the table. Your own result files can be opened in it and are ranked together with the
published scores; they stay in the browser. The page is one file without external resources and also works locally. `build.py` makes
it from the tables, `page.html` and `map.json`, the outlines written by `map.py`. They are those of
the evaluation, adapted from Natural Earth 5.1.1.

```bash
cityrep compare leaderboard/city.csv results                              # published scores and your own
cityrep compare leaderboard/robustness.csv results --protocol random      # the same under another protocol
cityrep compare leaderboard/city.csv results --metrics RMSE accuracy KL   # ranked by other metrics
python leaderboard/build.py leaderboard/{city,global,robustness}.csv     # builds the page again
```

## Adding a model

1. Evaluate it: `cityrep evaluate mymodel --jobs 8`, with the data and the code of the current release.
2. Send the folder `results/<scope>/<protocol>/mymodel` and an entry for `models.json` (name, kind, number of values, training
   data, paper) in a pull request.

A model takes part in the table if it covers all tasks and places of an evaluation; units without a vector are allowed and count as
zeros. Please say which data the model was trained on, in particular products behind the labels.
