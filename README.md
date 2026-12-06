# Rainfall prediction across Singapore with Spark

A Spark pipeline for the 5-minute station rainfall of Singapore from 2017 to 2024 (48,538,713 readings from 91 stations). Task 1 describes how rainfall changes within a year and across the years. Task 2 trains a Spark MLlib model that gives the probability that a station collects more than T mm of rain in the next 30 minutes, for any T from 0.2 to 20 mm. The write-up is [`report/report.pdf`](report/report.pdf) (9 pages), and the trained model is in [`model/`](model/).

## Results

### Task 1: rainfall patterns

- Within a year, the monsoon season and the hour of the day set how often it rains. In the northeast monsoon, 8.4% of the slots of the peak hour, 16:00, are wet. The southwest monsoon peaks in the morning, at 10:00.
- Across years, 2019 had 1.9% of slots wet, against 2.9% to 3.2% in the other years. The station anomalies show that it rained less often in 2019, at about the usual intensity.

![Share of wet slots (a) and rain per wet slot (b) by hour of day and monsoon season](report/figures/task1_daily_cycle.png)

### Task 2: probability of rain above T in the next 30 minutes

The final model is a gradient-boosted tree classifier (GBT) of Spark MLlib on 23 features with ln T as one more input, calibrated with isotonic maps fitted on earlier years. Validation was walk-forward on 2021, 2022 and 2023. The 2024 test year (6,357,921 rows with a complete label at each threshold) was scored once.

Brier score is the mean squared error of the predicted probability against the 0/1 outcome. Skill against the lookup table is 1 minus the Brier score of the model divided by that of the lookup table.

| 2024 test year | 0.2 mm | 1 mm | 5 mm | 10 mm | 20 mm |
|---|---|---|---|---|---|
| Rows with label 1 | 280,709 | 161,541 | 53,215 | 24,339 | 6,550 |
| Brier score x 10^3, calibrated GBT | 22.607 | 15.475 | 6.690 | 3.386 | 0.990 |
| Brier score x 10^3, lookup table of recent rain | 26.732 | 18.310 | 7.463 | 3.622 | 1.015 |
| Brier score x 10^3, climatology | 41.311 | 24.477 | 8.270 | 3.810 | 1.030 |
| Skill against the lookup table, calibrated GBT | 0.154 | 0.155 | 0.104 | 0.065 | 0.024 |
| ROC AUC, calibrated GBT | 0.959 | 0.958 | 0.957 | 0.961 | 0.969 |
| ROC AUC, lookup table | 0.941 | 0.936 | 0.930 | 0.932 | 0.937 |

The 95% range of the Brier difference between the GBT and the lookup table, from 1,000 resamples of the days, lies below zero at each threshold. The mean skill over the 5 thresholds is 0.1004 on 2024 and 0.1059 on the validation years 2022 and 2023. Most of the gain comes from rows where rain already falls at the station.

![Skill against the lookup table by threshold](report/figures/task2_skill_by_threshold.png)

![Reliability of the predicted probabilities on 2024](report/figures/task2_reliability.png)

All figures are also in [`report/figures/`](report/figures/) as vector PDFs.

## Dataset

[Historical Rainfall across Singapore](https://data.gov.sg/collections/2279), National Environment Agency, data.gov.sg collection 2279: one CSV file per year, rainfall in mm per 5-minute slot per station, 8.05 GB for 2017 to 2024. The step `readings-download` fetches the files, so the repository holds no data. [`docs/data.md`](docs/data.md) is the datasheet, and [`docs/glossary.md`](docs/glossary.md) defines the terms of the code and the report.

## Methods

- **Cleaning.** The readings go onto a full 5-minute grid per station, so a missing slot stays apart from a dry slot. Cleaning removes faulty station-days (a daily total above 100 mm and above 3 times the highest total of any other station within 10 km) and the 90 station-weeks of blocked gauges in `data/approved_blocked_weeks.csv`.
- **Task 1.** Rates of wet slots and heavy windows by year, month, hour, monsoon season and station, station anomaly maps and rain events.
- **Task 2 features.** The station's own rain over 5 minutes to 24 hours, the share of present slots in each window, the time since rain, the mean rain within 5, 10 and 15 km, the island-wide wet share, the hour, the month and the station coordinates.
- **Models.** Climatology by station, month and hour, a lookup table of recent rain, logistic regression and GBT. Logistic regression and GBT each run with and without isotonic calibration. Each training row is copied for the 7 training thresholds from 0.2 to 20 mm, so one model serves any T.

## Code layout

Each step under `src/` is one subcommand of `run_rainfall.py`, in pipeline order.

```text
.
├── run_rainfall.py                entry script, its docstring lists the steps in pipeline order
├── config.toml                    run parameters: Spark settings, thresholds, model settings
├── pyproject.toml, uv.lock        Python packages, installed by uv sync
├── .python-version                Python 3.12
├── data/
│   └── approved_blocked_weeks.csv the 90 station-weeks of blocked gauges that cleaning sets to missing
├── docs/                          datasheet and glossary
├── report/
│   ├── report.pdf                 the write-up
│   ├── figures/                   report figures as PDF and PNG
│   └── tables/                    the numbers of the report, written by report-assets
├── src/
│   ├── config.py                  data root, file names and the loader of config.toml
│   ├── readings_download/         download of the 8 yearly CSV files from data.gov.sg
│   ├── readings_cleaning/         5-minute grid, faulty gauge days and blocked weeks
│   ├── pattern_analysis/          Task 1 tables: rates by year, month, hour, season and station, events
│   ├── feature_building/          Task 2 labels and the 23 features of each prediction time
│   ├── model_training/            walk-forward folds, model fits and the final model bundle
│   ├── model_evaluation/          Brier score, ROC AUC and skill against the lookup table
│   ├── rain_prediction/           probability for (station, time, threshold) requests
│   ├── report_assets/             report figures and the number macros of the report
│   └── rainfall_records/          code that the steps share: file schemas, station features,
│                                  threshold blend, baselines, run records
└── model/                         the trained model bundle
    ├── model/                     Spark PipelineModel: VectorAssembler and GBTClassifier
    ├── isotonic_maps/0 to 6/      one isotonic map per training threshold (0.2 to 20 mm)
    ├── climatology.parquet        share of rain above each threshold by station, month and hour
    ├── stations.parquet           station table with coordinates
    ├── feature_settings.json      feature columns in model order and the 7 training thresholds
    └── bundle.json                SHA-256 of every bundle file
```

This README then gives the setup and two parts:

- **Part A** reproduces the study: download, cleaning, Task 1, the model fits, the 2024 test and the report figures.
- **Part B** runs the trained model on a new CSV file with the columns of the data.gov.sg files.

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/). `uv sync` installs PySpark 4.2.0 and the other packages of `uv.lock`.
- Java 17 or later for Spark. The pipeline was run with OpenJDK 25, which needs Spark 4.2.
- Spark runs in local mode with the settings in `config.toml`: `local[*]` uses every CPU core, and `driver_memory = "auto"` takes 70% of the physical memory, at most 200 GB. The study ran on 64 cores with 200 GB. Part B runs on a laptop. The full Part A needs a large machine, because the GBT fits hold 7 copies of the feature table.
- Disk: the 8 downloaded CSV files take 7.5 GB, the cleaned grid 0.5 GB, the feature table 0.7 GB and each walk-forward GBT run 2.5 GB.

## Data root

Every step reads and writes under one data root folder. The default is `data_root/` in this folder, which the first step makes. Set another folder with `--data-root <folder>` before the step name, or with the environment variable `RAINFALL_DATA_ROOT`.

- `bronze/`: the 8 yearly CSV files as downloaded.
- `silver/<run name>/`: the cleaned 5-minute grid.
- `gold/<run name>/`: the Task 1 tables and the Task 2 feature table.
- `runs/<run name>/`: training, evaluation, prediction and report runs.
- `models/<run name>/`: the model bundle of a final fit.

Each run writes a new folder with `summary.json` last, and a step refuses a run name that exists.

## Install

Install the packages once. Add `--data-root <folder>` after `run_rainfall.py` to use another data root. `uv run run_rainfall.py <step> --help` lists the options of a step.

```bash
uv sync
```

## Part A: reproduce the study

Run the steps of A1, A2 and A3 in this order. On 64 cores, one GBT fit on six training years took 2,192 s.

### A1. Data and Task 1

```bash
uv run run_rainfall.py readings-download --years 2017-2024 --run-name readings-download
uv run run_rainfall.py readings-cleaning --run-name cleaning-full-blocked --apply-blocked-weeks data/approved_blocked_weeks.csv
uv run run_rainfall.py pattern-analysis --input-run silver/cleaning-full-blocked --run-name patterns-full-blocked
```

The download sends at most 2 requests per 10 seconds to data.gov.sg and skips a file that is already in `bronze/`. If a year fails, the step stops and names the manual download page. A file saved by hand into `bronze/` with its original name works the same way.

### A2. Task 2: features and walk-forward validation

The validation trains on the years before each validation year (2021, 2022 and 2023). The calibrated forms fit isotonic maps for year Y on the folds before Y.

```bash
uv run run_rainfall.py feature-building --input-run silver/cleaning-full-blocked --run-name features-full
for model in climatology lookup_table logistic_regression; do
  uv run run_rainfall.py model-training --input-run gold/features-full --model $model --folds 2021,2022,2023 \
    --negative-fraction 1.0 --seed 1 --change "walk-forward folds, $model" --prediction "see the report" \
    --run-name folds-$model
done
uv run run_rainfall.py model-training --input-run gold/features-full --model gbt --folds 2021,2022,2023 \
  --negative-fraction 1.0 --seed 1 --change "walk-forward folds, gbt" --prediction "see the report" \
  --run-name folds-gbt-capped
uv run run_rainfall.py model-training --input-run gold/features-full --model gbt --folds 2021,2022,2023 \
  --negative-fraction 1.0 --seed 1 --calibration-run runs/folds-gbt-capped \
  --change "isotonic maps from earlier folds, gbt" --prediction "see the report" --run-name folds-gbt_calibrated
uv run run_rainfall.py model-training --input-run gold/features-full --model logistic_regression \
  --folds 2021,2022,2023 --negative-fraction 1.0 --seed 1 --calibration-run runs/folds-logistic_regression \
  --change "isotonic maps from earlier folds, logistic_regression" --prediction "see the report" \
  --run-name folds-logistic_regression_calibrated
uv run run_rainfall.py model-evaluation \
  --prediction-runs runs/folds-gbt-capped,runs/folds-gbt_calibrated,runs/folds-logistic_regression,runs/folds-logistic_regression_calibrated,runs/folds-climatology,runs/folds-lookup_table \
  --split validation --change "validation of the core models" --prediction "see the report" \
  --run-name evaluation-validation
```

### A3. Task 2: final fit, test year and report assets

The final fit trains on 2017 to 2023, uses the isotonic maps of all three folds, and scores the 2024 test year once (`--score-test`).

```bash
uv run run_rainfall.py model-training --input-run gold/features-full --model gbt --fold final --score-test \
  --calibration-run runs/folds-gbt-capped --negative-fraction 1.0 --seed 1 \
  --change "final calibrated gbt" --prediction "see the report" --run-name final-gbt_calibrated
for model in climatology lookup_table; do
  uv run run_rainfall.py model-training --input-run gold/features-full --model $model --fold final --score-test \
    --change "final $model" --prediction "see the report" --run-name final-$model
done
uv run run_rainfall.py model-evaluation \
  --prediction-runs runs/final-gbt_calibrated,runs/final-climatology,runs/final-lookup_table \
  --split test --seed 1 --change "test year 2024" --prediction "see the report" --run-name evaluation-test
uv run run_rainfall.py report-assets --pattern-run gold/patterns-full-blocked \
  --evaluation-run runs/evaluation-validation --test-evaluation-run runs/evaluation-test \
  --model-run models/final-gbt_calibrated --run-name report-assets-final --output-directory report
```

`report-assets` writes the figures and the number macros of the report into `report/figures/` and `report/tables/`.

## Part B: predict on a new CSV file

Part B uses the trained model in `model/` and needs no step of Part A. It takes two commands: clean the new readings, then predict.

### B1. Prepare the CSV file

The file must have the same 12 columns as the data.gov.sg files, with this header line in this order:

```text
date,timestamp,update_timestamp,station_id,station_name,station_device_id,location_longitude,location_latitude,reading_update_timestamp,reading_value,reading_type,reading_unit
```

- `timestamp` is the reading time in ISO 8601 with its offset, for example `2025-01-05T15:00:00+08:00`. `reading_value` is the rain in mm over 5 minutes.
- Every row must have a value in `station_id`, `station_name`, `timestamp`, `reading_value`, `location_latitude` and `location_longitude`. The cleaning reads `update_timestamp` to keep the latest of two readings of one slot. The other 5 columns can be empty.
- Name the file `HistoricalRainfallacrossSingapore<year>.csv`, for example `HistoricalRainfallacrossSingapore2025.csv`. Every reading must fall in that year, Singapore time. Put the readings of several years in one file per year.
- Any year from 2017 on works. Put the file or files in a new folder, for example `new_data/`.

### B2. Clean the readings

```bash
uv run run_rainfall.py readings-cleaning --bronze-directory new_data --run-name new-data-cleaning
```

This writes the 5-minute grid to `silver/new-data-cleaning/` under the data root. A missing reading stays missing, and the faulty-day rule removes days far above every neighbour.

### B3. Predict

Write a request file with one row per prediction: a station, a prediction time with its offset, and a threshold from 0.2 to 20 mm.

```bash
cat > requests.csv <<'CSV'
station_id,prediction_time,threshold_mm
S77,2025-01-05T15:00:00+08:00,1.0
S24,2025-01-06T12:00:00+08:00,0.3
CSV
uv run run_rainfall.py rain-prediction --model-run model --readings-run silver/new-data-cleaning \
  --requests requests.csv --run-name new-data-prediction
```

The step checks each file of `model/` against `model/bundle.json`, builds the 23 features of each request from the readings of the 24 hours before the prediction time, and writes `runs/new-data-prediction/response.csv`:

```text
station_id,prediction_time,threshold_mm,probability,source,model_name
S77,2025-01-05T15:00:00+08:00,1.0,0.0096,model,gbt_calibrated
```

- `probability` is the probability of more than `threshold_mm` mm of rain at the station in the 30 minutes after the prediction time.
- `source` is `model`, or `climatology` when no station has a reading in one of the feature windows. A `climatology` row takes its probability from the station, month and hour table of the model.
- A request stops the step, before it writes anything, when its station is not one of the 91 stations of `model/stations.parquet`, its threshold lies outside 0.2 to 20 mm, or its time has no offset.

## Code checks

```bash
uvx ruff check .
uvx ruff format --check .
uvx mypy
```
