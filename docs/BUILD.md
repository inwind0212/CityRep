# Building the data from the sources

`cityrep download` brings the finished tables and vectors. The scripts in `builders/` make them from the published files.

```bash
pip install -r requirements.txt
export CITYREP_RAW=/path/to/raw          # published files, laid out as below
export CITYREP_DATA=/path/to/data        # result
```

## Published files

`cityrep download --raw` brings the files that are part of this release to `data/raw`; the others come from their publishers.

| Folder in `raw/` | Content | From |
| --- | --- | --- |
| `boundaries/` | outlines of the eight cities, `<city>.geojson` | part of this release |
| `countries/` | Natural Earth 5.1.1, `ne_10m_admin_0_countries.zip` and `ne_10m_admin_0_disputed_areas.zip` | naturalearthdata.com |
| `smod/` | `GHS_SMOD_E2025_GLOBE_R2023A_54009_1000_V2_0.tif` | GHSL, Joint Research Centre |
| `worldpop/` | `<iso>_pop_2024_CN_100m_R2025A_v1.tif` of all countries (constrained); a virtual raster of the unconstrained R2024A rasters, which mark the land cells of the cities | data.worldpop.org, `GIS/Population/Global_2015_2030/R2025A/2024/` |
| `worldpop_age/` | 20 rasters `<iso>_t_<age>_2024_CN_100m_R2025A_v1.tif` for Australia, the United Kingdom and the United States | data.worldpop.org, `GIS/AgeSex_structures/Global_2015_2030/R2025A/2024/` |
| `worldpop_units/` | `population.zip` and `boundaries.zip`: tables and outlines of the census units, R2025A | data.worldpop.org |
| `gdp/` | `rast_gdpTot_1990_2024_30arcsec.tif` | doi:10.5281/zenodo.18429133 |
| `nightlight/` | VNL V2.2, `average_masked`, 2024 (login needed) | eogdata.mines.edu |
| `pm25/` | `V5GL0702.HybridPM25.Global.202401-202412.nc` | Washington University in St. Louis, ACAG |
| `modis/<date>/` | MOD11A2 v061, `LST_Day_1km` and `QC_Day` of the 46 composites of 2024 | NASA LP DAAC |
| `overture/segment/` | Overture Maps 2024-12-18.0, theme transportation, type segment | overturemaps.org |
| `osm/` | the 302 Geofabrik extracts in `builders/world_landuse_extracts.json`, and Geofabrik's `index-v1.json` as `index.json` | download.geofabrik.de |
| `landuse/<city>/` | official land-use or zoning maps of Cape Town, Nairobi, New York, Singapore and Sydney, for New York the shapefile `MapPLUTO` 26v3 (tax lots, clipped to the shoreline) | see `DATA_LICENSES.md` |
| `weights/`, `h3/`, `place2vec/` | weights and tables of the reference models | part of this release |

## Labels

```bash
python -m builders.lst                                     # yearly mean of MOD11A2 per tile
python -m builders.roads                                   # road length per 3 arc-second cell, worldwide

python -m builders.city_labels $CITYREP_DATA               # six gridded tasks, eight cities
python -m builders.landuse     $CITYREP_DATA               # city land use
python -m builders.age         $CITYREP_DATA               # city census units

python -m builders.world       $CITYREP_DATA               # six gridded tasks, all countries
python -m builders.world_age   $CITYREP_DATA               # census units, all countries
python -m builders.world_landuse extracts  $CITYREP_DATA   # labels every extract (69 GB of OpenStreetMap files)
python -m builders.world_landuse countries $CITYREP_DATA

python -m builders.finish      $CITYREP_DATA               # checks, partitions, tasks.json
```

## Vectors of the city evaluation

```bash
python -m builders.alphaearth $CITYREP_DATA                # published pixels of 2024 around the eight cities
python -m builders.tessera    $CITYREP_DATA
python -m builders.embeddings $CITYREP_DATA --device cuda:0
```

## Vectors of the global evaluation

GeoCLIP, SatCLIP and PE are functions of the position; their vectors are computed during the evaluation. For AlphaEarth and
TESSERA the 10 m pixels of all settlements were averaged over every unit; the means (259 GB)
are not part of the download.

## Checks

`pytest` runs the unit tests; those of the location encoders need `$CITYREP_RAW/weights`. `builders.finish` stops if a label is missing, negative or of an unknown class, and
`cityrep evaluate` refuses vectors that were made for another version of the units.
