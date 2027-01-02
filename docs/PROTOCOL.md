# Evaluation protocol

A small network predicts eight urban variables from frozen vectors, in parts of a city or country that it has not seen.

## 1. One vector per unit

Every task has units: grid cells, points or census units. A model provides one vector for each unit.

| Kind of model | Vector of a grid cell or census unit | Vector of a point (land use) |
| --- | --- | --- |
| raster (AlphaEarth, TESSERA, AETHER) | mean of the native pixels whose centre lies in the unit | the pixel that contains the point |
| hexagons or regions (CityFM, MuseCL, Urban2Vec, Place2Vec) | mean of the hexagons, weighted by the area that the unit shares with them | the hexagon that contains the point |
| function of longitude and latitude (GeoCLIP, SatCLIP, CaLLiPer, Space2Vec, PE) | value at the centre of the unit; for a census unit the mean over its cells | value at the point |

- Pixels are read on their published grid, without resampling.
- Pixels without data are skipped. A unit without any data gets a row of zeros and stays in the evaluation.
- The area weights are computed from regular positions in the unit, one for each 100 m of its side, at least 3 x 3 and at
  most 10 x 10.
- In the global evaluation the raster models are averaged over the settlement pixels of a unit.
- Vectors are stored in half precision and scaled to length one when they are read.

`cityrep embed` applies these rules to GeoTIFF files, H3 tables and Python functions.

## 2. Partitions

Units are assigned to train, validation and test in whole blocks: 20% of the blocks are test, 10% of the others validation.

- City evaluation: the extent of a city is cut into 10 x 10 blocks.
- Global evaluation: 5 km x 5 km squares in the UTM zone of the unit, separately for each country.
- Five seeds (42, 24, 7, 0, 100). The partitions are stored with the units in the columns `split_<seed>` (0 train, 1
  validation, 2 test).

## 3. Head

A network with one hidden layer (1,024 values, ReLU), trained with Adam (learning rate 0.001) for up to 100 epochs. The state
with the lowest validation loss is used, and training ends when the validation loss has not improved for 10 epochs.

| Kind of task | Loss | Score |
| --- | --- | --- |
| regression (road density, population, GDP, night-time lights, PM2.5, land surface temperature) | squared error; targets are standardised with the mean and deviation of the training units | R2 |
| classification (land use) | cross-entropy | macro F1 over the classes that occur in the test units |
| distribution (age structure) | KL divergence | L1 distance between the observed and the predicted shares |

Higher is better for R2 and macro F1, lower for the L1 distance. Result files also hold MAE and RMSE, macro precision and recall, and the KL divergence and Chebyshev distance.

In the cities the batch size depends on the task: 32 where a city has fewer than 20,000 units on average (age structure, GDP,
night-time lights, PM2.5 and land surface temperature), otherwise 512. Transfer heads use the same values. In the global evaluation
it is 32 where a country has fewer than 20,000 units, otherwise 512; population and road density use 8,192 because of their number
of units.

## 4. Summary

- **Score**: mean over the five seeds, then mean over the cities or countries. In the global evaluation a run below -1 counts as
  -1 (67 of the 25,900 published runs, all of them GDP or night-time lights); the ranks use the scores as they are.
- **Mean rank**: the models are ranked in every city or country, the ranks are averaged and ranked again within the task;
  the mean over the tasks orders the table.

Every result file holds the scores of all seeds together with checksums of the units, the labels, the vectors and the code,
the settings and the versions of the software.

## 5. Other protocols

`cityrep evaluate <model> --protocols <name>`

| Name | Difference to `main` |
| --- | --- |
| `buffer1km`, `buffer2km` | training and validation units within 1 or 2 km of a test unit are left out |
| `blocks20` | 20 x 20 blocks |
| `fixed2km` | squares of 2 km |
| `random` | single units at random |
| `linear`, `mlp256`, `mlp512` | linear head, or 256 or 512 hidden values |
| `unscaled` | vectors not scaled to length one |

**Transfer** (`cityrep transfer`): for every target city, one head is trained on all other cities together and applied to
all units of the target city. The labels of the target city are used for the score only.

- Every source city has the same weight: in each epoch it gives the same number of units, the average number of units of a
  city in the task. The units of a small city are repeated, those of a large city are drawn again in every epoch.
- The source cities have no test units. Their validation units select the state of the head, with the mean of the losses in
  the cities; all other units are training units.
- Regression targets are standardised in each city, and the score is the Pearson correlation. The other tasks keep their score.
- Models that are trained city by city need the version trained on all cities (`<model>_joint`).

## 6. Repeatability

All random numbers of a run follow from its seed and are drawn on the CPU, and PyTorch runs in its deterministic mode. With
the versions in `requirements.lock.txt` a run repeats bit by bit on the same type of GPU. Other GPUs or versions can change
single scores slightly.
