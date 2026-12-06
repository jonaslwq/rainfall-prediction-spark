# Datasheet

The dataset that the pipeline reads.

## Historical Rainfall across Singapore (data.gov.sg collection 2279)

| Field | Value |
|---|---|
| Source | National Environment Agency, published on data.gov.sg, collection 2279. One CSV per year. The step `readings-download` stores them in `<data root>/bronze/` as `HistoricalRainfallacrossSingapore<year>.csv`. The study used the files downloaded on 2026-10-12. A scripted download needs a browser-like User-Agent (HTTP 403 otherwise) |
| Size | 2017 to 2024: 8 CSV files, 8.05 GB, 48,538,713 rows. The row counts equal the metadata. The bytes differ from the metadata sizes |
| Collection | Tipping-bucket gauges, rainfall in mm per 5-minute slot, timestamps in SGT (+08:00). No climate quality control |
| Population | 91 station IDs, 54 to 80 per year, 38 in all 8 years. S201 to S229 start on 15 Jun 2020 |
| Labels | None in the data. Task 2 derives the label: rain in the next 30 minutes above a threshold |
| Unit of independence | Time. Rows 5 minutes apart share most of their 30-minute label, so splits go by time |
| Splits | By year: walk-forward validation on 2021, 2022 and 2023, test 2024 |
| Known gaps and problems | Missing slots are absent rows. 0 duplicates on (station, timestamp). After rounding to the slot, 86 station-slots of 25 Apr 2017 hold 2 rows with equal values. 2017 lacks 1 Jan 00:00 to 08:00, and 1,775,327 of its rows are stamped 1 s early. Outages: August 2018 (about 7% of a month) and 30 Jul to 7 Aug 2020. S107 is faulty on 20 and 21 Aug 2022 (786.6 mm in a day). 19 stations report off-grid values (0.201, 0.203 mm). |
| Licence and consent | Singapore Open Data Licence (to confirm on data.gov.sg) |
| Version | SHA-256 of each CSV in `bronze/SHA256SUMS` |
