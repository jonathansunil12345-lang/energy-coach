# External Data

Place optional enrichment data sources here. For weather fusion, add an hourly CSV named `weather_hourly.csv` with a schema like:

```
timestamp,temperature_c,humidity_pct,wind_speed_mps,solar_irradiance_wm2
2010-10-31 00:00:00,25.1,82,1.6,0.0
2010-10-31 01:00:00,24.8,83,1.4,0.0
...
```

Then rerun the preprocessing script with:

```
source ../../.venv/bin/activate
python ../scripts/prepare_dataset.py --weather-csv data/external/weather_hourly.csv
```

The pipeline will aggregate and merge these features into the train/validation/test parquet files.
