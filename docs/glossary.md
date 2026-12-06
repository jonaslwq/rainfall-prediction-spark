# Glossary

The terms of the code and the report. Each term has one name and one meaning. The last column lists the synonyms that the code and the report do not use.

## Terms

| Term | Meaning | Example | In code | Rejected synonyms |
|---|---|---|---|---|
| **smoke run** | A run of a step on the sample of the `[smoke]` section of `config.toml`. | `readings-cleaning --sample smoke`: 10 stations, days 1 to 3 of each month | `<data root>/<layer>/smoke/`, with `<layer>` one of `silver`, `gold` or `runs` | quick run, dry run |
| **run summary** | The JSON file that each run writes with its command, config, commit, seeds, data version and results. | | `summary.json` | manifest |
| **Task 1, Task 2** | The two parts of the study: rainfall patterns within a year and across years (Task 1), and the probability of rain above a threshold in the next 30 minutes (Task 2). | | | part, question |
| **slot** | A 5-minute interval of one station, indexed by round(epoch seconds / 300). A missing reading is a missing slot. | 2024-01-01 15:00 at S109 | `slot` | interval, tick |
| **prediction time** | The time t at which the model gives a probability. Features use readings stamped up to t - 5 min. | | `prediction_time` | forecast time |
| **threshold** | The amount T in mm that the next-30-minute rain must exceed, any value from 0.2 to 20 mm. The training thresholds, success thresholds and evaluation grid are separate terms. | 5 mm | `threshold_mm` | cutoff, level |
| **label** | 1 when the rain in readings stamped t + 5 to t + 30 min exceeds T + 0.01 mm, else 0. Kept only when all 6 slots are present. | 3.0 mm against T = 1 gives 1 | `label` | target, outcome |
| **Brier score** | The MSE of the predicted probability against the 0/1 label. Lower is better. | predict 0.3, rain: 0.49 | `mse` | probability error |
| **lookup-table baseline** | P(label) by 4 bins of past-30-minute rain at the station and 4 bins of the share of other stations that were wet, fitted on the training years. | | `lookup_table` | persistence model |
| **climatology baseline** | P(label) by station, month and hour, fitted on the training years: the positive rows divided by all rows of the cell. A station with fewer than 105,120 training slots (1 year) uses the rows of the stations within 10 km, and an empty cell uses the training rate. | S50, November, 16:00, T = 1 mm: 176 / 2,370 = 0.074 | `climatology` | climate model |
| **training thresholds** | The 7 values of T that each training row is copied for: 0.2, 0.5, 1, 2, 5, 10 and 20 mm. | | `training_thresholds_mm` | |
| **success thresholds** | The 5 values of T at which success is judged: 0.2, 1, 5, 10 and 20 mm. The report calls them the main thresholds. | | `success_thresholds_mm` | |
| **skill against the lookup table** | 1 - Brier / Brier of the lookup-table baseline at one threshold: 0 is as good as the table, above 0 is better. | Brier 15 against 20 (x 10^-3) gives 0.25 | `skill_vs_lookup` | lift, gain |
| **mean skill** | The mean of the skill against the lookup table over the 5 success thresholds and the validation years 2022 and 2023, 10 values. The primary Task 2 metric: the model with the highest mean skill became the final model. | 0.1059 for the calibrated GBT | `skill_summary.csv`, fold `mean` | selection score |
| **final model** | The calibrated GBT trained on 2017 to 2023, scored once on 2024 and shipped as `model/`. | | `gbt_calibrated`, `models/final-gbt` | shipped model |
| **station anomaly map** | A map of each station's value divided by the unweighted mean over the stations in the same season. | 1.2 means 20% wetter than the island | `task1_station_maps` | |
| **walk-forward validation** | Train on all years before a validation year, validate on that year, for 2021, 2022 and 2023. | | `walk_forward` | time-series cross-validation |
| **threshold classifier** | Framing A of Task 2: one row per moment and threshold, label = amount > T + 0.01 mm, log T as a feature column. | the row (S50, 15:00, T = 5) with label 0 | `threshold_classifier` | stacked model |
| **hurdle regression** | Framing B of Task 2: P(amount > T) = P(wet) x P(amount > T given wet), with a gamma distribution of the amount when wet. Serves any T. | P(wet) = 0.2, P(> 5 given wet) = 0.3 gives 0.06 | `hurdle_regression` | Bernoulli-gamma model, two-part model |
| **faulty station-day** | A station-day whose total is above 100 mm and above 3 times the highest total of any other station within 10 km that day. A day is never flagged when no other station within 10 km has a reading that day. Cleaning treats its slots as missing. | S107 on 21 Aug 2022, 786.6 mm | `faulty_station_day` | bad day, outlier day |
| **present-slot share** | The share of a feature window's slots that have a reading. | 4 of 6 slots gives 0.67 | `present_share_<window>` | coverage, completeness |
| **station anomaly** | A station's rate in a period divided by its own long-run rate. Task 1 averages anomalies over stations to compare years. | 0.8 means 20% below the station's normal | `anomaly` | relative rate |
| **fold table** | A table fitted on the training years of one fold: climatology or the lookup table. Folds are 2021, 2022, 2023 and final. | the climatology table of fold 2023, fitted inside `model-training` | `fold_tables` | |
| **evaluation grid** | The 29 thresholds at which predictions are scored: 25 on a log scale from 0.2 to 20 mm (2.0 mm is one of them) plus 0.5, 1, 5 and 10 mm. | | `evaluation_thresholds` | |
| **model bundle** | The folder that the final fit writes, shipped in this repository as `model/`: the Spark `PipelineModel`, the isotonic maps when the final fit names a calibration run, the climatology table, the station list and the feature settings, with the SHA-256 of each file in `bundle.json`. | `models/<run name>/` | `model_bundle` | model package |
| **wet slot** | A present slot with more than 0 mm of rain. | 0.2 mm at S77 at 15:00 | `wet_slots` | rainy slot |
| **monsoon season** | The season of a slot, from its month: northeast (December to March), first inter-monsoon (April and May), southwest (June to September), second inter-monsoon (October and November). | 5 January is in the northeast season | `season` | |
| **rain event** | A run of wet slots at one station that ends at 6 dry slots in a row (30 minutes). A missing slot counts as dry for the boundaries. An event is excluded when a missing slot, or the first or last slot of a station-year, lies from the slot before its first wet slot to the 6th slot after its last wet slot. | 10:00 to 10:15, then dry until 10:50 | `rain_events` | spell |
| **complete-station panel** | The stations with present slots in at least 75% of the slots of each year from 2017 to 2024. Task 1 repeats the years table on them. | | `complete_75` | |
| **duplicate slot** | A second row for one station and slot after rounding. Cleaning keeps the row with the latest update time. | 86 slots of 25 Apr 2017 | `duplicate_slot` | |
| **bronze layer** | The folder `bronze/` with the 8 CSV files as downloaded from data.gov.sg. No step changes them. | `bronze/HistoricalRainfallacrossSingapore2024.csv` | `bronze_directory` | raw layer, landing |
| **silver layer** | Run folders that hold the cleaned 5-minute grid, the station list and the flagged lists, written by `readings-cleaning`. | `silver/cleaning-full/readings.parquet` | `silver` | clean layer |
| **gold layer** | Run folders that hold tables built for one use: the Task 1 tables and the Task 2 feature table. | `gold/patterns-full/task1/years.csv` | `gold` | mart |

## Technical verbs

These verbs keep their ML meaning. The plain-words table does not replace them.

| Verb | Meaning here |
|---|---|
| train | fit model weights on the training split |
| evaluate | calculate metrics of a model on a named split |
| run | execute a script, a step or an experiment |
| fit | estimate the parameters of a model |
| test, check | execute code to see whether it behaves as specified |
| infer, predict | produce model outputs for inputs |
| sample | draw items or values at random with a recorded seed |
| export | write a model in its deployment format |
