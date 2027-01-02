# Reference models

Twelve embeddings, all of them for 2024 or without a date, brought to the task units by the same rules (`PROTOCOL.md`).
`builders/embeddings.py` computes the vectors of the city evaluation from the published pixels, the weights and the H3 tables.

| Model | What it is | Values | Trained on | Vector |
| --- | --- | ---: | --- | --- |
| AlphaEarth | annual satellite embedding, 10 m | 64 | the world | published pixels, UTM grid |
| TESSERA | annual satellite embedding, 10 m | 128 | the world | published pixels, UTM grid |
| AETHER | AlphaEarth refined with places, 10 m | 128 | each city | AlphaEarth pixels through the trained network |
| GeoCLIP | location encoder, image-GPS contrast | 512 | the world | published weights |
| SatCLIP | location encoder (ViT16-L40), Sentinel-2 contrast | 256 | the world | published weights |
| CaLLiPer | location encoder, contrast with place descriptions | 128 | each city | own training |
| Space2Vec | location encoder, trained to predict place types | 64 | each city | own training |
| PE | sines and cosines of the position, 64 scales | 192 | nothing | formula |
| CityFM | map entities: position, geometry, text | 1,792 | each city | authors' weights for New York and Singapore, own training with the authors' code elsewhere; H3 cells |
| MuseCL | street view, satellite image and places | 128 | each city | own training, H3 cells |
| Urban2Vec | street view and places | 200 | each city | own training, H3 cells |
| Place2Vec | place types from their spatial context | 350 | each city | own training, H3 cells |

In the global evaluation five models take part: AlphaEarth, TESSERA, GeoCLIP, SatCLIP and PE. The published layer of TESSERA
has no data in some places. In Ecuador 22% of the population cells and 34% of the land-use points have no vector, in the Republic of
the Congo and Liberia 15% of the cells with a road, and in every other country less than 10% in every task.

Code and weights of the authors: [GeoTessera](https://github.com/ucam-eo/geotessera), [GeoCLIP](https://github.com/VicenteVivan/geo-clip)
(package 1.2.3), [SatCLIP](https://github.com/microsoft/satclip), [CaLLiPer](https://github.com/xlwang233/CaLLiPer),
[Space2Vec](https://github.com/gengchenmai/space2vec), [Sphere2Vec](https://github.com/gengchenmai/sphere2vec) (position code of PE),
[CityFM](https://github.com/PasqualeTurin/CityFM), [MuseCL](https://github.com/XixianYong/MuseCL) and
[Urban2Vec](https://github.com/wangzhecheng/urban2vec_).

## Models trained on a city

One model per city, trained without any task labels, as its paper describes and, where the paper is silent, as in the code of its
authors. The trained weights and tables are part of the data (`cityrep download --raw`). These inputs differ from the papers:

| Model | Input of the paper | Input here |
| --- | --- | --- |
| CaLLiPer | places of the Ordnance Survey | Foursquare places |
| Space2Vec | places of Yelp | Foursquare places |
| Place2Vec | places of Yelp, weighted with their check-ins | Foursquare places, all with the same weight |
| Urban2Vec | Google Street View; categories, prices, ratings and reviews of Yelp | Mapillary; categories of the Foursquare places |
| MuseCL | street view of Baidu and Google, satellite images, places, movements of people between regions, reviews | Mapillary, satellite tiles of Google, Foursquare places; the similarity of the places also stands for that of the movements, the words of the names for those of the reviews |
| CityFM | OpenStreetMap | the same, of 1 January 2025 |

The Foursquare places are those of the release of 6 February 2025 inside the city outlines, without places that have closed and
without places that have no category (28,639 in Nairobi to 647,138 in Jakarta). A category is a path of up to six levels. Regions
are H3 cells of resolution 8. There are at most ten street-view images per cell, squeezed to the square input of the
networks.

- **CaLLiPer** ([Wang et al. 2025](https://arxiv.org/abs/2411.06229)): sines and cosines of the projected position at 32 scales
  between 100 m and 10 km and a network with four residual layers, trained against the descriptions of the places, encoded with
  all-MiniLM-L6-v2. Batch size 1,024, 100 epochs, state with the lowest loss on a tenth of the places. The descriptions are those
  of the extension [CaLLiPer+](https://arxiv.org/abs/2506.02744), which adds the names: "A place of Hotel, a type of Travel and
  Transportation, named Karen Gables Lodge."
- **Space2Vec** ([Mai et al. 2020](https://arxiv.org/abs/2003.00824)): the location model "theory" of the paper, sines
  and cosines in three directions at 64 scales between 50 m and 40 km, trained to tell the types of a place from those of ten
  others. At most 73 epochs, as many as the authors' 2,500 batches are for their data; the state with the lowest loss on a tenth of
  the places is kept. The last layer cuts off negative values, as in the authors' code; the units where nothing is left (0.4% in
  Jakarta) have no vector.
- **Place2Vec** ([Yan et al. 2017](https://doi.org/10.1145/3139958.3140054)): the "information theoretic, distance lagged"
  contexts, the best variant of the paper. The surroundings of a place are divided into rings of 100 m, whose number follows from
  the data (8 in Singapore to 56 in Sydney). Every ring gives a skip-gram model with 70 values; those of the five best rings are
  joined. The paper does not give the settings of the skip-gram models; those of TensorFlow's word2vec example are
  used. A cell is the mean of its places.
- **Urban2Vec** ([Wang et al. 2020](https://arxiv.org/abs/2001.11101)): first Inception v3 on pairs of an image and one of its
  five nearest images, then the cells against the words of their places. Epochs, batch sizes and learning rates are those of the
  authors' code. At most 100,000 pairs per epoch.
- **MuseCL** ([Yong and Zhou 2024](https://arxiv.org/abs/2407.09523)): Inception v3 for the street view, ResNet-18 for
  the satellite tiles, both trained with 10,000 triplets; word vectors of the places; a fusion of the image vectors that is
  trained to agree with the text vector. The encoders are trained one after the other and are fixed in the fusion, which follows
  equations 8 to 11 of the paper. Sampling, epochs and batch sizes are those of the authors' code. The street-view encoder learns
  with 5e-5 instead of 5e-4. Cells with places but without images take the text vector.
- **CityFM** ([Balsebre et al. 2024](https://doi.org/10.1145/3627673.3679662)): authors' code and settings, for the six cities without
  published weights. The map elements come from Geofabrik files instead of the Overpass service. In the last stage a group of 1,024
  elements with fewer than two related pairs is skipped. London uses batches of 64 instead of 256 in the first stage.
- **AETHER**: two projection networks (AlphaEarth pixels, place descriptions encoded with Qwen3-Embedding-8B), contrastive losses
  with weights 0.2 (image and image) and 0.8 (image and text), temperature 0.07, AdamW, 100 epochs, batch size 512. The training
  windows are cut from the native 10 m pixels.

## Variants

| Suffix | Meaning |
| --- | --- |
| `_max`, `_4x4`, `_centre`, `_nearest51` | other ways to bring the vectors to the units (maximum of the pixels, mean of 4 x 4 positions, hexagon at the centre, mean of the 51 nearest places) |
| `_joint` | city model trained on all eight cities, for the transfer between cities |
