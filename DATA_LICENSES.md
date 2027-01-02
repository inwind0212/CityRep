# Licences and sources of the data

The code is released under the MIT licence (`LICENSE`). The data combine products with different terms. Each layer keeps the
terms of its source; partitions, tables of positions and other material made for CityRep are released under CC BY 4.0.

## Labels

| Layer | Source | Terms |
| --- | --- | --- |
| Population, age structure (both evaluations) | WorldPop Global2 R2025A, constrained, 2024. doi:10.5258/SOTON/WP00839 (counts) | CC BY 4.0 |
| GDP (both evaluations) | Kummu, Kosonen and Masoumzadeh Sayyar (2025), Scientific Data 12:178, doi:10.1038/s41597-025-04487-x; data version 4, doi:10.5281/zenodo.18429133 | CC BY 4.0 |
| Night-time lights (both evaluations) | VIIRS annual composite VNL V2.2, Earth Observation Group, Payne Institute for Public Policy; Elvidge et al. (2021), Remote Sensing 13(5):922, doi:10.3390/rs13050922 | CC BY 4.0 |
| PM2.5 (both evaluations) | SatPM2.5 V5.GL.07.02, Atmospheric Composition Analysis Group, Washington University in St. Louis; van Donkelaar et al. (2021), Environmental Science & Technology, doi:10.1021/acs.est.1c05309 | CC BY 4.0 |
| Land surface temperature (both evaluations) | MODIS/Terra MOD11A2 v061, NASA LP DAAC, doi:10.5067/MODIS/MOD11A2.061 | free use, please cite |
| Road density (both evaluations) | Overture Maps, transportation theme, release 2024-12-18.0; (c) OpenStreetMap contributors | **ODbL 1.0** |
| Global land use | OpenStreetMap, Geofabrik extracts of 1 January 2025; (c) OpenStreetMap contributors | **ODbL 1.0** |
| Settlement area | GHS-SMOD R2023A, European Commission, Joint Research Centre, doi:10.2905/A0DF7A6F-49DE-46EA-9BDE-563437A6E2BA | reuse with acknowledgement of the source |
| Country borders | Natural Earth 5.1.1 | public domain |
| City boundaries | OpenStreetMap relations, (c) OpenStreetMap contributors; Singapore: planning areas of the Urban Redevelopment Authority, 2025 | ODbL 1.0; Singapore Open Data Licence |

City land use:

| City | Source | Terms |
| --- | --- | --- |
| Cape Town | City of Cape Town, Open Data Portal, zoning | [open data terms of use](https://www.capetown.gov.za/General/Terms-of-use-open-data) of the City |
| Jakarta, London, Mumbai | OpenStreetMap, Geofabrik extracts of 1 January 2025; (c) OpenStreetMap contributors | **ODbL 1.0** |
| Nairobi | Columbia University, Center for Sustainable Urban Development, land use 2010, via the [World Bank Data Catalog](https://datacatalog.worldbank.org/search/dataset/0041743/nairobi-kenya-land-use-2010) | CC BY 4.0 |
| New York | NYC Department of City Planning, MapPLUTO 26v3 | NYC Open Data, no licence requirement or restriction on use ([Administrative Code § 23-502](https://codelibrary.amlegal.com/codes/newyorkcity/latest/NYCadmin/0-0-0-204578)); points sampled, classes merged |
| Singapore | Urban Redevelopment Authority, Master Plan land use, via data.gov.sg | [Singapore Open Data Licence 1.0](https://data.gov.sg/open-data-licence) |
| Sydney | NSW Department of Planning, Housing and Infrastructure, Environmental Planning Instrument, land zoning | CC BY 4.0 |

## Vectors of the reference models

| Model | Source | Terms |
| --- | --- | --- |
| AlphaEarth | "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind." Annual version of 2024 | CC BY 4.0 |
| TESSERA | University of Cambridge, arXiv:2506.20380 | CC0 according to the authors' repository (the AWS registry lists CC BY-SA) |
| AETHER | trained on AlphaEarth and Foursquare OS Places | as AlphaEarth |
| GeoCLIP | Vivanco Cepeda et al. (2023), published weights | MIT |
| SatCLIP | Klemmer et al. (2025), published weights | MIT |
| CaLLiPer, Space2Vec, Place2Vec | trained on Foursquare OS Places | Apache 2.0 (places) |
| CityFM | trained on OpenStreetMap | ODbL 1.0 (map data) |
| Urban2Vec | trained on Mapillary images and Foursquare OS Places | CC BY-SA 4.0 (images), Apache 2.0 (places) |
| MuseCL | trained on Mapillary images, Google Maps Static satellite tiles and Foursquare OS Places | see the terms of the sources; no images are redistributed |
