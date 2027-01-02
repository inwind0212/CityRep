# Data

The data are on [Hugging Face](https://huggingface.co/datasets/Junyuan-0212/CityRep); `cityrep download` brings the parts that are needed.

## Folder

```text
data/
  tasks.json                              description of the tasks of both evaluations
  files.json                              size and SHA-256 checksum of every file
  city/<task>/<city>.parquet              units of a task: position, label, partitions
  city/age/cells/<city>.parquet           grid cells of the census units
  global/countries.csv                    settlement area of every country
  global/<task>/<country>.parquet         the same for countries (ISO 3166-1 alpha-3 codes)
  embeddings/<scope>/<model>/model.json   description of a model
  embeddings/<scope>/<model>/...          its vectors
  raw/                                    weights and tables of the reference models, only with `cityrep download --raw`
```

The vectors of AlphaEarth and TESSERA for the global evaluation (259 GB) are not part of the download; [BUILD.md](BUILD.md) says how
they were made.

A unit table has one row per unit. Grid tasks have the columns `row` and `col` (cell on the grid of the source product), land
use has `lon` and `lat`, the census units have their mean position (`lon`, `lat`), the number of cells and the number of people
(`people`); in the global evaluation also the settlement area in km2 (`km2`). `y` is the label; the age task has ten columns with shares instead. `split_42` ... `split_100` hold the partitions (0 train, 1
validation, 2 test). The order of the rows is fixed: row *i* of `embeddings/city/<model>/<task>/<city>.npy` belongs to row *i*
of the table. `cityrep.data.load_units` reads a table and gives positions and labels in one form for all tasks.

## Tasks

| Task | Unit | Label in the city evaluation | Label in the global evaluation |
| --- | --- | --- | --- |
| Land use (LUC) | point | class of the land-use map of the city, 12 classes | class of the OpenStreetMap object at the point, 1 January 2025 |
| Road density (RDE) | WorldPop cell, 3 arc-seconds | metres of drivable road per km2, December 2024; cells without a road count as 0 | the same, only cells with a road |
| Population (POP) | WorldPop cell, 3 arc-seconds | residents in the cell, 2024 | residents per km2, 2024 |
| Age structure (AGE) | census unit | shares of ten age groups, 2024 | the same |
| GDP | 30 arc-seconds | GDP of the cell in 2024, constant 2021 international dollars (PPP) | GDP per km2 |
| Night-time lights (NTL) | 15 arc-seconds | average radiance of 2024, nW/cm2/sr | the same, rounded to integers |
| PM2.5 | 0.01 degrees | annual mean of 2024, ug/m3 | the same |
| Land surface temperature (LST) | MODIS cell, 926.6 m sinusoidal | mean daytime temperature of 2024, degrees Celsius | the same |

**City evaluation.** Cape Town, Jakarta, London, Mumbai, Nairobi, New York, Singapore and Sydney. Units are the cells with their
centre inside the city boundary. Seven tasks cover all eight cities; the age structure covers London, New York and Sydney,
where the census units are small.

**Global evaluation.** Units are the cells with their centre in a settlement (classes 13, 21, 22, 23 and 30 of GHS-SMOD R2023A for
2025) and in the country (outlines adapted from Natural Earth 5.1.1). A country takes part if it has at least 1,000 km2 of settlements: 143 countries
and territories, called countries here for short. Population and GDP are given per km2.

- Land use: 100 random positions in every 1 km settlement cell; a point takes the class of the OpenStreetMap object around
  it (`builders/world_landuse_classes.json`). Points without a mapped object are not used. A country needs six classes with
  1,000 points: 127 countries.
- Age structure: census units with at most 50 km2 of settlements, in countries where at least half of the units remain and
  have at least 200 different age structures: 51 countries. Touching units with the same shares are one unit. In both evaluations
  units with fewer than 100 people are left out.

| Task | City evaluation, units | Global evaluation, units | Global evaluation, countries |
| --- | ---: | ---: | ---: |
| Land use | 800,000 | 103,743,192 | 127 |
| Road density | 1,739,243 | 185,911,030 | 143 |
| Population | 1,252,154 | 535,573,622 | 143 |
| Age structure | 17,825 | 274,366 | 51 |
| GDP | 17,284 | 5,446,579 | 143 |
| Night-time lights | 69,568 | 21,793,824 | 143 |
| PM2.5 | 11,774 | 3,778,010 | 143 |
| Land surface temperature | 13,259 | 4,678,198 | 143 |

## Notes on the labels

- **Population, age and GDP** are model outputs: WorldPop distributes census counts over the cells with buildings, the GDP product
  distributes regional accounts. Population is the constrained version of R2025A (alpha release).
- **PM2.5** is a smooth field on cells of 1 km, and its pattern inside a city is approximate. It has a correlation with
  local maps of 0.77 in London (Defra model, 2024) and 0.71 in New York (Community Air Survey).
- **Land use** comes from the official map in Cape Town, Nairobi, New York, Singapore and Sydney, with harmonised classes
  (`builders/landuse_classes.json`). Zoning maps show the permitted use, land-use maps the actual use. Jakarta, London and Mumbai
  use OpenStreetMap with the classes of the global evaluation; the paper has other maps there, so its land-use scores differ.
- **Global land use** covers what has been mapped in OpenStreetMap.
- **Age structure** is as fine as the census units that a country publishes.

## Sources

See `DATA_LICENSES.md` for terms and citations and `BUILD.md` for the files.
