<p align="center">
  <img src="assets/framework.png" alt="The CityRep framework: representations of four types, 8 cities and 143 countries and territories, eight tasks; spatial alignment, spatial split and downstream evaluation" width="100%">
</p>

<h1 align="center">CityRep</h1>

<h3 align="center">A Unified Benchmark for Urban Representations Across Cities, Tasks, and Modalities</h3>

<p align="center">
  Junyuan Liu<sup>1</sup>, Xinglei Wang<sup>1</sup>, Zichao Zeng<sup>1</sup>, Jiazhuang Feng<sup>1</sup>,<br>
  Quan Qin<sup>2</sup>, Ilya Ilyankou<sup>1</sup>, Guangsheng Dong<sup>2</sup>, Tao Cheng<sup>1</sup>
</p>

<p align="center"><sup>1</sup>University College London &nbsp;&nbsp; <sup>2</sup>Wuhan University</p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.26036"><img src="https://img.shields.io/badge/arXiv-2605.26036-b31b1b" alt="arXiv 2605.26036"></a>
  <img src="https://img.shields.io/badge/release-2.0-3b5fb5" alt="Release 2.0">
  <img src="https://img.shields.io/badge/python-3.12+-3b5fb5" alt="Python 3.12 or newer">
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-2a9d8f" alt="Code under the MIT licence"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.26036">Paper</a> |
  <a href="https://huggingface.co/spaces/Junyuan-0212/CityRep-leaderboard">Leaderboard</a> |
  <a href="https://huggingface.co/datasets/Junyuan-0212/CityRep">Data</a> |
  <a href="#getting-started">Getting started</a> |
  <a href="#evaluate-your-own-model">Evaluate your own model</a> |
  <a href="#documentation">Documentation</a> |
  <a href="#citation">Citation</a>
</p>

## Overview

CityRep measures how much urban information a representation holds. A small network is trained on frozen vectors to predict eight
urban variables and is tested in parts of a city or country that it has not seen.

- **Any type of representation.** Rasters, regions, map entities and functions of longitude and latitude are aligned to the same
  task units by one set of rules.
- **Spatial splits.** Whole blocks are held out for testing, with five fixed seeds. Random splits, buffers and other block sizes are
  available as further protocols.
- **Two evaluations.** Eight cities on five continents, and the settlements of 143 countries and territories.
- **Twelve reference models**, evaluated with the same task heads, splits and metrics.

| Evaluation | Places | Units | Reference models |
| --- | --- | ---: | ---: |
| **City** | Cape Town, Jakarta, London, Mumbai, Nairobi, New York, Singapore, Sydney | 3.9 million | 12 |
| **Global** | settlements of 143 countries and territories | 861 million | 5 |

## Tasks

| Domain | Task | Label | Type | Main metric |
| --- | --- | --- | --- | --- |
| Morphology | Land use (LUC) | land-use class at a point | classification | macro F1 |
| | Road density (RDE) | metres of drivable road per km² | regression | R² |
| Demographics | Population (POP) | residents in a cell | regression | R² |
| | Age structure (AGE) | shares of ten age groups | distribution | L1 distance |
| Economy | GDP | gross domestic product of a cell | regression | R² |
| | Night-time lights (NTL) | mean radiance | regression | R² |
| Environment | PM2.5 | annual mean concentration | regression | R² |
| | Land surface temperature (LST) | mean daytime temperature | regression | R² |

The labels describe 2024. [docs/DATA.md](docs/DATA.md) gives the units, sources and dates of every task.

## Leaderboard

The [leaderboard](https://huggingface.co/spaces/Junyuan-0212/CityRep-leaderboard) shows the scores of the reference models for every split, task head and metric, by city and
country, and ranks your own result files with them. [leaderboard/](leaderboard/README.md) holds the tables behind it and explains how
to add a model.

## Getting started

### Installation

```bash
git clone https://github.com/inwind0212/CityRep.git && cd CityRep
pip install -e .                       # Python 3.12 or newer
pip install -r requirements.lock.txt   # optional: the exact versions behind the published scores
```

One GPU is enough for the whole city evaluation. The quick start also runs without a GPU.

### Data

The [data on Hugging Face](https://huggingface.co/datasets/Junyuan-0212/CityRep) hold the labels, the partitions and the vectors of the
reference models. `cityrep download` gets the parts that are needed and checks every file. A copy at another address is used with
`--url` or `CITYREP_URL`.

The labels and vectors can also be built from the published sources with the scripts in `builders/` ([docs/BUILD.md](docs/BUILD.md)).

### Quick start

```bash
cityrep download --models alphaearth pe        # labels of the city evaluation (30 MB) and the vectors of two models
cityrep show                                   # tasks, protocols, models
cityrep evaluate alphaearth pe --tasks gdp lst --jobs 4
cityrep compare results                        # table with ranks and scores
```

## Evaluate your own model

**1. Turn it into one vector per unit.** `cityrep embed` does this for the three common forms and applies the same rules to
every model.

```bash
cityrep embed mymodel --raster tiles/*.tif                 # GeoTIFF, one band per dimension
cityrep embed mymodel --h3 tables/                         # one parquet file per city with the column h3
cityrep embed mymodel --function mypackage.model:encode    # function of longitude and latitude
```

Raster files may have any projection but must not overlap (`gdalbuildvrt` joins them).

Anything else can be written directly: `embeddings/city/mymodel/<task>/<city>.npy` with one row per unit in the order of the
unit table, through `cityrep.features.save_features`:

```python
from cityrep.data import CITIES, load_units
from cityrep.features import save_features

for city in CITIES:
    units = load_units("gdp", city)                       # units.lon, units.lat, units.members() ...
    X = my_vectors(units.lon, units.lat)                  # one row per unit; zeros where the model has no value
    save_features("data/embeddings/city/mymodel", {"title": "My model", "dim": X.shape[1]}, units, X)
```

**2. Evaluate and compare.**

```bash
cityrep evaluate mymodel --jobs 8                          # every city and task, 5 seeds
cityrep compare leaderboard/city.csv results               # published scores and your own
```

Many jobs fit on one GPU (`--jobs`). On NVIDIA cards start `nvidia-cuda-mps-control -d` first, so that they run side by side. The
jobs use up to 85% of the memory of a GPU; `CITYREP_GPU_SHARE` sets another share. Finished results are kept, so an interrupted
command can be run again.

A model that covers only some tasks or cities is compared on those, and `--models` picks the models to compare. `--scope global` does
the same for the countries, and `--places KEN PER` restricts it to some of them.

## Documentation

| | |
| --- | --- |
| [docs/PROTOCOL.md](docs/PROTOCOL.md) | units, vectors, partitions, heads, scores |
| [docs/DATA.md](docs/DATA.md) | folders, tasks, notes on the labels |
| [docs/BASELINES.md](docs/BASELINES.md) | the reference models |
| [docs/BUILD.md](docs/BUILD.md) | how to build the data from the published sources |
| [DATA_LICENSES.md](DATA_LICENSES.md) | sources, citations and terms of the data |

```text
cityrep/       evaluation: alignment, partitions, heads, metrics, command line
builders/      labels and vectors from the published sources
leaderboard/   published scores and the page that shows them
docs/          protocol, data, reference models
tests/         tests of the evaluation and of the label rules
```

## Citation

```bibtex
@misc{liu2026cityrep,
  title         = {CITYREP: A Unified Benchmark for Urban Representations Across Cities, Tasks, and Modalities},
  author        = {Junyuan Liu and Xinglei Wang and Zichao Zeng and Jiazhuang Feng and Quan Qin and Ilya Ilyankou and Guangsheng Dong and Tao Cheng},
  year          = {2026},
  eprint        = {2605.26036},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2605.26036}
}
```

## License

The code is released under the [MIT licence](LICENSE). The data keep the terms of their sources, see
[DATA_LICENSES.md](DATA_LICENSES.md).
