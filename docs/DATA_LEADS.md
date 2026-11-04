# Missing data and where to look (leads only; none verified unless stated)

| Missing | Why it matters | Leads |
|---|---|---|
| Per-taxi / per-trip coordinates (Apr-Jun 2016) | positions for A_p, A_d, 100 m range; real trip graph | Original TLC CSVs had pickup/dropoff lat-lon. Search: "yellow_tripdata_2016-04.csv pickup_longitude" (Kaggle, Academic Torrents, Internet Archive). Google BigQuery public dataset `new_york_taxi_trips` (2016 yellow trips): we believe it has lat/lon - NOT verified. |
| Taxi identity | 'node = taxi' | Not in 2016 data. The 2013 NYC FOIL data has hashed medallion + coordinates (different year; needs TA approval). |
| Road connectivity (A_c) | Eq. (1) | OpenStreetMap via OSMnx (free) - build Manhattan road graph and snap stations/trips. |
| thp, thd, taxis-per-region counts, node lists of the 255 / 1916-node graphs, delay scripts | paper's experiments | Ask the authors (emails are on the paper's first page). |
| Station definition of the 266 virtual stations | validate our recovered coordinates | Ask the CCRNN authors (Ye et al., AAAI 2021). |
