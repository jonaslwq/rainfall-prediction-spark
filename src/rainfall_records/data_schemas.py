"""Column names of the bronze files, pandera schemas of the silver and gold files, and their readers.

Files and columns:
    HistoricalRainfallacrossSingapore<year>.csv (bronze): a header line of the 12 names of BRONZE_COLUMNS, in that
        order, then one text row per reading.
    readings.parquet (silver, partitioned by year): station_id string, slot int64, slot_time timestamp (UTC
        instant), year int32, rain_mm double (null when missing), missing_reason string (null when present, else
        absent, faulty_day or blocked_week). One row per station and slot.
    stations.parquet (silver): station_id, station_name, latitude_deg, longitude_deg, first_slot, last_slot,
        years (list of int32).
    flagged_station_days.csv (silver): station_id, date (ISO date), station_total_mm, neighbour_max_total_mm,
        flagged_at_50mm, flagged_at_100mm, applied. One row per station-day flagged by at least one cut-off.
    blocked_station_weeks.csv (silver): station_id, week_start (ISO date of a Monday), present_slots,
        station_total_mm, neighbour_median_total_mm, neighbours_within_10km, applied.
    approved blocked weeks CSV (from the user): station_id, week_start (ISO date of a Monday).
    task1 rate tables (gold): key columns, then the measure columns of MEASURE_COLUMNS: present_slots, wet_slots,
        wet_slot_share, rain_per_wet_slot_mm, mean_rain_mm_per_day, frequency_anomaly, intensity_anomaly, stations,
        anomaly_stations, intensity_anomaly_stations.
        years.csv: panel (all or complete_75), year, the measure columns, equivalent_annual_total_mm.
        month_by_year.csv: year, month, the measure columns.
        daily_cycle_by_season.csv: season, hour, the measure columns.
        station_maps_by_season.csv: station_id, latitude_deg, longitude_deg, season (a monsoon season or all), the
            measure columns, equivalent_annual_total_mm.
    task1 event and window tables (gold):
        windows_over_20mm.csv: year, month, windows, station_days_with_window, present_station_days,
            days_per_1000_station_days.
        rain_events.csv: year, season, onset_hour, events, median_duration_minutes, median_peak_mm,
            median_total_mm, excluded_events. The medians are null when events is 0.
        exceedance_by_season.csv: season, amount_index (0 to 39), amount_30min_mm, windows, exceeding_windows,
            exceedance_share.
    feature_table.parquet (gold, partitioned by year): station_id, slot, prediction_time (UTC instant of the slot),
        year, month, hour (int32, Singapore time), season, amount_next_30min_mm (null when incomplete), then the 23
        features of FEATURE_COLUMNS in station_features. One row per station and slot.
    predictions.parquet (runs): model_name, fold (2021, 2022, 2023 or final, as text), split (validation or test),
        station_id, slot, season, dry_now, full_inputs, threshold_mm (one of the 29 evaluation thresholds),
        probability (0 to 1, after the isotonic maps when used, the log-T blend and the running minimum), label
        (int32, 0 or 1). One row per station-slot with a label and evaluation threshold. A model name with the suffix
        _calibrated holds the scores of logistic_regression or gbt after the isotonic maps.
    training_threshold_predictions.parquet (runs, logistic_regression and gbt fold runs): model_name, fold (2021,
        2022 or 2023, as text), station_id, slot, season, dry_now, full_inputs, amount_next_30min_mm, then the
        probability at each of the 7 training thresholds (training_probability_column), before the isotonic maps,
        the blend and the running minimum. One row per validation label row.
    metrics.csv (runs, model-evaluation): model_name, fold, split, slice_name (all, dry_now, season or
        full_inputs), slice_value (all, true, false or a season), threshold_mm, brier, roc_auc (empty when the slice
        holds one class), rows, positives. One row per model, fold, slice value and threshold.
    reliability.csv (runs, model-evaluation): model_name, fold, threshold_mm (a success threshold), bin (0 to 9),
        mean_probability, observed_share, rows. One row per bin that holds a row.
    skill_summary.csv (runs, model-evaluation): model_name, fold (a fold, or mean over the validation folds),
        skill_vs_lookup.
    brier_difference_ranges.csv (runs, model-evaluation on the test split): model_name, threshold_mm,
        brier_difference, low_2_5, high_97_5.
    task1_numbers.csv (report assets): macro (letters only, unique), source_file (path under the data root),
        row_key, column, aggregation (cell, sum, ratio_sum:<numerator column>/<denominator column>,
        argmax:<column> or argmin:<column>), value (empty when the value does not exist), format (one of
        NUMBER_FORMATS) and formatted (the macro text, n/a when value is empty).

`read_task1_table` reads and validates one Task 1 CSV table. `read_stations_parquet` reads and validates
stations.parquet. `validate_readings_parquet` and `validate_feature_table_parquet` read their file one year partition
at a time, so a check of the full grid holds one year of rows in memory. `validate_predictions_parquet`
and `validate_training_threshold_predictions_parquet` read their file in batches of at most PREDICTION_BATCH_ROWS rows.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas
import pandera.pandas as pandera
import pyarrow
import pyarrow.dataset
import pyarrow.parquet

from src.rainfall_records.slot_arithmetic import MONSOON_SEASONS, SLOT_SECONDS
from src.rainfall_records.station_features import (
    AMOUNT_COLUMN,
    FEATURE_COLUMNS,
    FEATURE_TABLE_COLUMNS,
    NO_RECENT_RAIN_MINUTES,
)
from src.rainfall_records.threshold_blend import (
    EVALUATION_THRESHOLDS_MM,
    SUCCESS_THRESHOLDS_MM,
    TRAINING_THRESHOLDS_MM,
    training_probability_column,
)

BRONZE_COLUMNS = (
    "date",
    "timestamp",
    "update_timestamp",
    "station_id",
    "station_name",
    "station_device_id",
    "location_longitude",
    "location_latitude",
    "reading_update_timestamp",
    "reading_value",
    "reading_type",
    "reading_unit",
)
MISSING_REASONS = ("absent", "faulty_day", "blocked_week")
# The study (Task 1 tables and the model folds) covers 2017 to 2024. The readings and station schemas accept any
# year from FIRST_YEAR on, so that cleaning and rain-prediction also run on files of later years.
FIRST_YEAR = 2017
LAST_YEAR = 2024
PANELS = ("all", "complete_75")
# The station maps add a season that holds every slot of the station.
ALL_SEASONS = "all"
# The year of a slot is its year in Singapore time, the Spark session time zone of config.toml.
SESSION_TIME_ZONE = "Asia/Singapore"
UNIX_EPOCH = pandas.Timestamp("1970-01-01", tz="UTC")


def missing_reason_matches_missing_value(readings: pandas.DataFrame) -> pandas.Series:
    """Return True for rows where rain_mm is null exactly when missing_reason is set."""
    return readings["rain_mm"].isna() == readings["missing_reason"].notna()


def slot_matches_slot_time(readings: pandas.DataFrame) -> pandas.Series:
    """Return True for rows where slot x 300 equals the epoch seconds of slot_time."""
    epoch_seconds = (readings["slot_time"] - UNIX_EPOCH).dt.total_seconds().round().astype("int64")
    return readings["slot"] * SLOT_SECONDS == epoch_seconds


def year_matches_slot_time(readings: pandas.DataFrame) -> pandas.Series:
    """Return True for rows whose year equals the year of slot_time in Singapore time."""
    return readings["slot_time"].dt.tz_convert(SESSION_TIME_ZONE).dt.year == readings["year"]


READINGS_SCHEMA = pandera.DataFrameSchema(
    {
        "station_id": pandera.Column(str),
        "slot": pandera.Column("int64", pandera.Check.ge(0)),
        "slot_time": pandera.Column(pandas.DatetimeTZDtype("ns", "UTC"), coerce=True),
        "year": pandera.Column("int32", pandera.Check.ge(FIRST_YEAR), coerce=True),
        "rain_mm": pandera.Column(float, pandera.Check.ge(0.0), nullable=True),
        "missing_reason": pandera.Column(str, pandera.Check.isin(MISSING_REASONS), nullable=True),
    },
    checks=[
        pandera.Check(missing_reason_matches_missing_value, error="rain_mm is null exactly when missing_reason is set"),
        pandera.Check(slot_matches_slot_time, error="slot x 300 equals the epoch seconds of slot_time"),
        pandera.Check(year_matches_slot_time, error="year equals the Singapore-time year of slot_time"),
    ],
    unique=["station_id", "slot"],
    strict=True,
    name="readings",
)

STATIONS_SCHEMA = pandera.DataFrameSchema(
    {
        "station_id": pandera.Column(str, unique=True),
        "station_name": pandera.Column(str),
        "latitude_deg": pandera.Column(float, pandera.Check.in_range(1.1, 1.5)),
        "longitude_deg": pandera.Column(float, pandera.Check.in_range(103.5, 104.1)),
        "first_slot": pandera.Column("int64", pandera.Check.ge(0)),
        "last_slot": pandera.Column("int64", pandera.Check.ge(0)),
        "years": pandera.Column(
            object,
            pandera.Check(
                lambda years: years.map(
                    lambda values: len(values) > 0 and all(value >= FIRST_YEAR for value in values)
                ),
                error="years is a non-empty list of years from 2017 on",
            ),
        ),
    },
    checks=[pandera.Check(lambda stations: stations["first_slot"] <= stations["last_slot"], error="first <= last")],
    strict=True,
    name="stations",
)


def finite_or_null(values: pandas.Series) -> pandas.Series:
    """Return True for null values and for finite numbers."""
    return values.isna() | (values.abs() < math.inf)


def measure_columns() -> dict[str, pandera.Column]:
    """Return the pandera columns of MEASURE_COLUMNS, in that order."""
    return {
        "present_slots": pandera.Column("int64", pandera.Check.gt(0), coerce=True),
        "wet_slots": pandera.Column("int64", pandera.Check.ge(0), coerce=True),
        "wet_slot_share": pandera.Column(float, pandera.Check.in_range(0.0, 1.0)),
        "rain_per_wet_slot_mm": pandera.Column(float, pandera.Check.gt(0.0), nullable=True),
        "mean_rain_mm_per_day": pandera.Column(float, pandera.Check.ge(0.0)),
        "frequency_anomaly": pandera.Column(
            float, [pandera.Check.ge(0.0), pandera.Check(finite_or_null, element_wise=False)], nullable=True
        ),
        "intensity_anomaly": pandera.Column(
            float, [pandera.Check.gt(0.0), pandera.Check(finite_or_null, element_wise=False)], nullable=True
        ),
        "stations": pandera.Column("int32", pandera.Check.gt(0), coerce=True),
        "anomaly_stations": pandera.Column("int32", pandera.Check.ge(0), coerce=True),
        "intensity_anomaly_stations": pandera.Column("int32", pandera.Check.ge(0), coerce=True),
    }


MEASURE_COLUMNS = tuple(measure_columns())
MEASURE_TABLE_CHECKS = [
    pandera.Check(lambda table: table["wet_slots"] <= table["present_slots"], error="wet <= present"),
    pandera.Check(
        lambda table: table["rain_per_wet_slot_mm"].isna() == (table["wet_slots"] == 0),
        error="rain_per_wet_slot_mm is null exactly when wet_slots is 0",
    ),
    pandera.Check(
        lambda table: table["frequency_anomaly"].isna() == (table["anomaly_stations"] == 0),
        error="frequency_anomaly is null exactly when anomaly_stations is 0",
    ),
    pandera.Check(
        lambda table: table["intensity_anomaly"].isna() == (table["intensity_anomaly_stations"] == 0),
        error="intensity_anomaly is null exactly when intensity_anomaly_stations is 0",
    ),
    pandera.Check(
        lambda table: (
            (table["intensity_anomaly_stations"] <= table["anomaly_stations"])
            & (table["anomaly_stations"] <= table["stations"])
        ),
        error="intensity_anomaly_stations <= anomaly_stations <= stations",
    ),
]


def measure_table_schema(
    name: str,
    key_columns: dict[str, pandera.Column],
    trailing_columns: dict[str, pandera.Column] | None = None,
    unique: list[str] | None = None,
) -> pandera.DataFrameSchema:
    """Return the schema of a Task 1 rate table: key columns, the measure columns, then trailing columns.

    Args:
        name: The schema name.
        key_columns: The columns before the measure columns.
        trailing_columns: The columns after the measure columns.
        unique: The columns that identify a row (default: the key columns).

    Returns:
        A strict, ordered schema.
    """
    return pandera.DataFrameSchema(
        {**key_columns, **measure_columns(), **(trailing_columns or {})},
        checks=MEASURE_TABLE_CHECKS,
        unique=unique or list(key_columns),
        strict=True,
        ordered=True,
        name=name,
    )


def year_column() -> pandera.Column:
    """Return the pandera column of a study year, 2017 to 2024."""
    return pandera.Column("int64", pandera.Check.in_range(FIRST_YEAR, LAST_YEAR), coerce=True)


def equivalent_annual_total_column() -> dict[str, pandera.Column]:
    """Return the trailing column equivalent_annual_total_mm."""
    return {"equivalent_annual_total_mm": pandera.Column(float, pandera.Check.ge(0.0))}


YEARS_TABLE_SCHEMA = measure_table_schema(
    "years",
    {"panel": pandera.Column(str, pandera.Check.isin(PANELS)), "year": year_column()},
    equivalent_annual_total_column(),
)
MONTH_BY_YEAR_TABLE_SCHEMA = measure_table_schema(
    "month_by_year",
    {"year": year_column(), "month": pandera.Column("int64", pandera.Check.in_range(1, 12), coerce=True)},
)
DAILY_CYCLE_BY_SEASON_TABLE_SCHEMA = measure_table_schema(
    "daily_cycle_by_season",
    {
        "season": pandera.Column(str, pandera.Check.isin(MONSOON_SEASONS)),
        "hour": pandera.Column("int64", pandera.Check.in_range(0, 23), coerce=True),
    },
)
STATION_MAPS_BY_SEASON_TABLE_SCHEMA = measure_table_schema(
    "station_maps_by_season",
    {
        "station_id": pandera.Column(str),
        "latitude_deg": pandera.Column(float, pandera.Check.in_range(1.1, 1.5)),
        "longitude_deg": pandera.Column(float, pandera.Check.in_range(103.5, 104.1)),
        "season": pandera.Column(str, pandera.Check.isin((*MONSOON_SEASONS, ALL_SEASONS))),
    },
    equivalent_annual_total_column(),
    unique=["station_id", "season"],
)
# Each station map row is one station, so a station enters its own anomaly at most once.
STATION_MAPS_BY_SEASON_TABLE_SCHEMA = STATION_MAPS_BY_SEASON_TABLE_SCHEMA.update_columns(
    {"stations": {"checks": [pandera.Check.eq(1)]}}
)


def count_column(minimum: int = 0) -> pandera.Column:
    """Return the pandera column of a count, int64, at least the minimum."""
    return pandera.Column("int64", pandera.Check.ge(minimum), coerce=True)


def season_column() -> pandera.Column:
    """Return the pandera column of a monsoon season name."""
    return pandera.Column(str, pandera.Check.isin(MONSOON_SEASONS))


WINDOWS_OVER_20MM_TABLE_SCHEMA = pandera.DataFrameSchema(
    {
        "year": year_column(),
        "month": pandera.Column("int64", pandera.Check.in_range(1, 12), coerce=True),
        "windows": count_column(),
        "station_days_with_window": count_column(),
        "present_station_days": count_column(1),
        "days_per_1000_station_days": pandera.Column(float, pandera.Check.in_range(0.0, 1000.0)),
    },
    checks=[
        pandera.Check(
            lambda table: table["station_days_with_window"] <= table["present_station_days"],
            error="station_days_with_window <= present_station_days",
        ),
        pandera.Check(
            lambda table: table["station_days_with_window"] <= table["windows"],
            error="station_days_with_window <= windows",
        ),
        pandera.Check(
            lambda table: (table["windows"] == 0) == (table["station_days_with_window"] == 0),
            error="windows is 0 exactly when station_days_with_window is 0",
        ),
    ],
    unique=["year", "month"],
    strict=True,
    ordered=True,
    name="windows_over_20mm",
)

RAIN_EVENTS_TABLE_SCHEMA = pandera.DataFrameSchema(
    {
        "year": year_column(),
        "season": season_column(),
        "onset_hour": pandera.Column("int64", pandera.Check.in_range(0, 23), coerce=True),
        "events": count_column(),
        "median_duration_minutes": pandera.Column(float, pandera.Check.ge(5.0), nullable=True),
        "median_peak_mm": pandera.Column(float, pandera.Check.gt(0.0), nullable=True),
        "median_total_mm": pandera.Column(float, pandera.Check.gt(0.0), nullable=True),
        "excluded_events": count_column(),
    },
    checks=[
        pandera.Check(
            lambda table: (table["events"] + table["excluded_events"]) > 0,
            error="each row holds at least 1 event, counted or excluded",
        ),
        pandera.Check(
            lambda table: (
                table[["median_duration_minutes", "median_peak_mm", "median_total_mm"]]
                .isna()
                .all(axis=1)
                .eq(table["events"] == 0)
            ),
            error="the medians are null exactly when events is 0",
        ),
        # Each event's total is at least its peak, so the median total is at least the median peak.
        pandera.Check(
            lambda table: (
                table["median_total_mm"].isna() | (table["median_total_mm"] >= table["median_peak_mm"] - 1e-9)
            ),
            error="median_total_mm >= median_peak_mm",
        ),
    ],
    unique=["year", "season", "onset_hour"],
    strict=True,
    ordered=True,
    name="rain_events",
)


def exceedance_never_rises(table: pandas.DataFrame) -> bool:
    """Return True when exceeding_windows never rises with amount_index within a season."""
    ordered = table.sort_values(["season", "amount_index"])
    return bool((ordered.groupby("season")["exceeding_windows"].diff().fillna(0) <= 0).all())


EXCEEDANCE_BY_SEASON_TABLE_SCHEMA = pandera.DataFrameSchema(
    {
        "season": season_column(),
        "amount_index": pandera.Column("int32", pandera.Check.in_range(0, 39), coerce=True),
        "amount_30min_mm": pandera.Column(float, pandera.Check.in_range(0.2 - 1e-9, 100.0 + 1e-9)),
        "windows": count_column(1),
        "exceeding_windows": count_column(),
        "exceedance_share": pandera.Column(float, pandera.Check.in_range(0.0, 1.0)),
    },
    checks=[
        pandera.Check(lambda table: table["exceeding_windows"] <= table["windows"], error="exceeding <= windows"),
        pandera.Check(exceedance_never_rises, error="exceeding_windows never rises as the amount rises"),
    ],
    unique=["season", "amount_index"],
    strict=True,
    ordered=True,
    name="exceedance_by_season",
)


NUMBER_FORMATS = (
    "percent_1dp",
    "decimal_2dp",
    "decimal_3dp",
    "decimal_4dp",
    "decimal_1dp",
    "times_1000_1dp",
    "times_1000_3dp",
    "integer",
    "integer_thousands",
    "millimetres_0dp",
    "text",
)
# The macro text of a value that does not exist, for example a null anomaly.
NOT_AVAILABLE_TEXT = "n/a"
NUMBER_MACROS_SCHEMA = pandera.DataFrameSchema(
    {
        "macro": pandera.Column(str, pandera.Check.str_matches(r"^[A-Za-z]+$"), unique=True),
        "source_file": pandera.Column(str, pandera.Check.str_length(min_value=1)),
        "row_key": pandera.Column(str),
        "column": pandera.Column(str),
        "aggregation": pandera.Column(
            str, pandera.Check.str_matches(r"^(cell|sum|ratio_sum:\w+/\w+|argmax:\w+|argmin:\w+)$")
        ),
        "value": pandera.Column(str),
        "format": pandera.Column(str, pandera.Check.isin(NUMBER_FORMATS)),
        "formatted": pandera.Column(str, pandera.Check.str_length(min_value=1)),
    },
    checks=[
        pandera.Check(
            lambda table: (table["value"] == "") == (table["formatted"] == NOT_AVAILABLE_TEXT),
            error="value is empty exactly when formatted is n/a",
        ),
    ],
    strict=True,
    ordered=True,
    name="number_macros",
)


def is_iso_date(values: pandas.Series) -> pandas.Series:
    """Return True for values written as an ISO date, YYYY-MM-DD."""
    return values.str.fullmatch(r"\d{4}-\d{2}-\d{2}") & pandas.to_datetime(values, errors="coerce").notna()


def is_iso_monday(values: pandas.Series) -> pandas.Series:
    """Return True for values written as the ISO date of a Monday."""
    return is_iso_date(values) & (pandas.to_datetime(values, errors="coerce").dt.dayofweek == 0)


FLAGGED_STATION_DAYS_SCHEMA = pandera.DataFrameSchema(
    {
        "station_id": pandera.Column(str),
        "date": pandera.Column(str, pandera.Check(is_iso_date, error="date is an ISO date")),
        "station_total_mm": pandera.Column(float, pandera.Check.gt(0.0)),
        "neighbour_max_total_mm": pandera.Column(float, pandera.Check.ge(0.0)),
        "flagged_at_50mm": pandera.Column(bool),
        "flagged_at_100mm": pandera.Column(bool),
        "applied": pandera.Column(bool),
    },
    checks=[
        pandera.Check(lambda days: days["flagged_at_50mm"] | days["flagged_at_100mm"], error="flagged by a cut-off"),
        pandera.Check(lambda days: days["applied"] == days["flagged_at_100mm"], error="applied equals the 100 mm flag"),
    ],
    unique=["station_id", "date"],
    strict=True,
    ordered=True,
    name="flagged_station_days",
)

BLOCKED_STATION_WEEKS_SCHEMA = pandera.DataFrameSchema(
    {
        "station_id": pandera.Column(str),
        "week_start": pandera.Column(str, pandera.Check(is_iso_monday, error="week_start is the date of a Monday")),
        "present_slots": pandera.Column("int64", pandera.Check.in_range(1, 2016), coerce=True),
        "station_total_mm": pandera.Column(float, pandera.Check.eq(0.0)),
        "neighbour_median_total_mm": pandera.Column(float, pandera.Check.ge(0.0)),
        "neighbours_within_10km": pandera.Column("int64", pandera.Check.ge(1), coerce=True),
        "applied": pandera.Column(bool),
    },
    unique=["station_id", "week_start"],
    strict=True,
    ordered=True,
    name="blocked_station_weeks",
)

APPROVED_BLOCKED_WEEKS_SCHEMA = pandera.DataFrameSchema(
    {
        "station_id": pandera.Column(str),
        "week_start": pandera.Column(str, pandera.Check(is_iso_monday, error="week_start is the date of a Monday")),
    },
    unique=["station_id", "week_start"],
    strict=True,
    name="approved_blocked_weeks",
)


def partition_years(path: Path, writing_step: str) -> list[int]:
    """Return the years of the `year=<year>` partition folders of a Parquet folder, in order.

    Args:
        path: readings.parquet or feature_table.parquet.
        writing_step: The step that writes the folder, named in the error message.

    Raises:
        FileNotFoundError: When the folder does not exist or holds no year partition.
    """
    years = sorted(int(child.name.split("=", 1)[1]) for child in path.glob("year=*") if child.is_dir())
    if not years:
        raise FileNotFoundError(f"{path} holds no year=<year> partition; run {writing_step} first")
    return years


def read_readings_year(path: Path, year: int) -> pandas.DataFrame:
    """Read the rows of one year of readings.parquet into pandas, with year as int32."""
    partitioning = pyarrow.dataset.partitioning(pyarrow.schema([("year", pyarrow.int32())]), flavor="hive")
    dataset = pyarrow.dataset.dataset(path, format="parquet", partitioning=partitioning)
    table = dataset.to_table(filter=pyarrow.dataset.field("year") == year)
    columns = ["station_id", "slot", "slot_time", "year", "rain_mm", "missing_reason"]
    return table.to_pandas()[columns]


def read_task1_table(path: Path, schema: pandera.DataFrameSchema) -> pandas.DataFrame:
    """Read one Task 1 CSV table into pandas and validate it against its schema.

    Text key columns (panel, season, station_id) stay text, so a station ID such as S08 keeps its leading zero.

    Raises:
        FileNotFoundError: When the file does not exist.
        pandera.errors.SchemaErrors: When the file breaks the schema.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; run pattern-analysis first")
    # round_trip parses each decimal to the float that wrote it, so a number read back equals its source text.
    table = pandas.read_csv(path, dtype={"panel": str, "season": str, "station_id": str}, float_precision="round_trip")
    return schema.validate(table, lazy=True)


def read_stations_parquet(path: Path) -> pandas.DataFrame:
    """Read stations.parquet into pandas and validate it against STATIONS_SCHEMA.

    Raises:
        FileNotFoundError: When the file does not exist.
        pandera.errors.SchemaErrors: When the file breaks the schema.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; run readings-cleaning first")
    stations = pyarrow.parquet.read_table(path).to_pandas()
    stations["years"] = stations["years"].map(list)
    return STATIONS_SCHEMA.validate(stations, lazy=True)


def validate_readings_parquet(path: Path) -> int:
    """Validate readings.parquet against READINGS_SCHEMA, one year at a time, and return the rows checked.

    Raises:
        FileNotFoundError: When the folder holds no year partition.
        pandera.errors.SchemaErrors: When a year partition breaks the schema.
    """
    rows_checked = 0
    for year in partition_years(path, "readings-cleaning"):
        readings = read_readings_year(path, year)
        READINGS_SCHEMA.validate(readings, lazy=True)
        rows_checked += len(readings)
    return rows_checked


def nullable_finite_column(*checks: pandera.Check) -> pandera.Column:
    """Return a nullable float column whose values are finite or null and pass the checks."""
    return pandera.Column(
        float, [*checks, pandera.Check(finite_or_null, element_wise=False, error="finite or null")], nullable=True
    )


def feature_table_columns() -> dict[str, pandera.Column]:
    """Return the pandera columns of feature_table.parquet, in the order of FEATURE_TABLE_COLUMNS."""
    columns: dict[str, pandera.Column] = {
        "station_id": pandera.Column(str),
        "slot": pandera.Column("int64", pandera.Check.ge(0)),
        "prediction_time": pandera.Column(pandas.DatetimeTZDtype("ns", "UTC"), coerce=True),
        "year": pandera.Column("int32", pandera.Check.in_range(FIRST_YEAR, LAST_YEAR), coerce=True),
        "month": pandera.Column("int32", pandera.Check.in_range(1, 12), coerce=True),
        "hour": pandera.Column("int32", pandera.Check.in_range(0, 23), coerce=True),
        "season": season_column(),
        AMOUNT_COLUMN: nullable_finite_column(pandera.Check.ge(0.0)),
    }
    for name in FEATURE_COLUMNS:
        if name.startswith("present_share_"):
            columns[name] = pandera.Column(float, pandera.Check.in_range(0.0, 1.0))
        elif name == "island_wet_share_30min":
            columns[name] = nullable_finite_column(pandera.Check.in_range(0.0, 1.0))
        elif name.endswith("_mm"):
            columns[name] = nullable_finite_column(pandera.Check.ge(0.0))
        elif name == "minutes_since_rain_station":
            columns[name] = pandera.Column(
                float, pandera.Check.in_range(float(SLOT_SECONDS // 60), NO_RECENT_RAIN_MINUTES)
            )
        elif name in ("hour_sin", "hour_cos", "month_sin", "month_cos"):
            columns[name] = pandera.Column(float, pandera.Check.in_range(-1.0, 1.0))
        elif name == "latitude_deg":
            columns[name] = pandera.Column(float, pandera.Check.in_range(1.1, 1.5))
        elif name == "longitude_deg":
            columns[name] = pandera.Column(float, pandera.Check.in_range(103.5, 104.1))
        else:
            raise ValueError(f"feature column {name} has no schema rule; add one to feature_table_columns")
    if tuple(columns) != FEATURE_TABLE_COLUMNS:
        raise ValueError("the feature table schema columns differ from FEATURE_TABLE_COLUMNS")
    return columns


def prediction_time_matches_slot(features: pandas.DataFrame) -> pandas.Series:
    """Return True for rows where slot x 300 equals the epoch seconds of prediction_time."""
    epoch_seconds = (features["prediction_time"] - UNIX_EPOCH).dt.total_seconds().round().astype("int64")
    return features["slot"] * SLOT_SECONDS == epoch_seconds


def calendar_matches_prediction_time(features: pandas.DataFrame) -> pandas.Series:
    """Return True for rows whose year, month and hour equal those of prediction_time in Singapore time."""
    local_time = features["prediction_time"].dt.tz_convert(SESSION_TIME_ZONE)
    return (
        (local_time.dt.year == features["year"])
        & (local_time.dt.month == features["month"])
        & (local_time.dt.hour == features["hour"])
    )


FEATURE_TABLE_SCHEMA = pandera.DataFrameSchema(
    feature_table_columns(),
    checks=[
        pandera.Check(prediction_time_matches_slot, error="slot x 300 equals the epoch seconds of prediction_time"),
        pandera.Check(calendar_matches_prediction_time, error="year, month and hour come from prediction_time"),
    ],
    unique=["station_id", "slot"],
    strict=True,
    ordered=True,
    name="feature_table",
)


def read_feature_table_year(path: Path, year: int) -> pandas.DataFrame:
    """Read the rows of one year of feature_table.parquet into pandas, in the columns of FEATURE_TABLE_COLUMNS."""
    partitioning = pyarrow.dataset.partitioning(pyarrow.schema([("year", pyarrow.int32())]), flavor="hive")
    dataset = pyarrow.dataset.dataset(path, format="parquet", partitioning=partitioning)
    table = dataset.to_table(filter=pyarrow.dataset.field("year") == year)
    return table.to_pandas()[list(FEATURE_TABLE_COLUMNS)]


def validate_feature_table_parquet(path: Path) -> int:
    """Validate feature_table.parquet against FEATURE_TABLE_SCHEMA, one year at a time, and return the rows checked.

    Raises:
        FileNotFoundError: When the folder holds no year partition.
        pandera.errors.SchemaErrors: When a year partition breaks the schema.
    """
    rows_checked = 0
    for year in partition_years(path, "feature-building"):
        features = read_feature_table_year(path, year)
        FEATURE_TABLE_SCHEMA.validate(features, lazy=True)
        rows_checked += len(features)
    return rows_checked


# A fitted model with the suffix _calibrated holds the scores of that model after the isotonic maps.
CALIBRATED_MODEL_SUFFIX = "_calibrated"
CALIBRATED_MODEL_SOURCES = ("logistic_regression", "gbt")
PREDICTION_MODEL_NAMES = (
    "climatology",
    "lookup_table",
    *CALIBRATED_MODEL_SOURCES,
    *(f"{model_name}{CALIBRATED_MODEL_SUFFIX}" for model_name in CALIBRATED_MODEL_SOURCES),
)
PREDICTION_FOLDS = ("2021", "2022", "2023", "final")
PREDICTION_SPLITS = ("validation", "test")
PREDICTION_COLUMNS = (
    "model_name",
    "fold",
    "split",
    "station_id",
    "slot",
    "season",
    "dry_now",
    "full_inputs",
    "threshold_mm",
    "probability",
    "label",
)
PREDICTION_BATCH_ROWS = 2_000_000
PREDICTIONS_SCHEMA = pandera.DataFrameSchema(
    {
        "model_name": pandera.Column(str, pandera.Check.isin(PREDICTION_MODEL_NAMES)),
        "fold": pandera.Column(str, pandera.Check.isin(PREDICTION_FOLDS)),
        "split": pandera.Column(str, pandera.Check.isin(PREDICTION_SPLITS)),
        "station_id": pandera.Column(str),
        "slot": pandera.Column("int64", pandera.Check.ge(0)),
        "season": season_column(),
        "dry_now": pandera.Column(bool),
        "full_inputs": pandera.Column(bool),
        "threshold_mm": pandera.Column(float, pandera.Check.isin(EVALUATION_THRESHOLDS_MM)),
        "probability": pandera.Column(float, pandera.Check.in_range(0.0, 1.0)),
        "label": pandera.Column("int32", pandera.Check.isin([0, 1])),
    },
    strict=True,
    ordered=True,
    name="predictions",
)


def validate_predictions_parquet(path: Path) -> int:
    """Validate predictions.parquet against PREDICTIONS_SCHEMA in batches and return the rows checked.

    Raises:
        FileNotFoundError: When the folder does not exist.
        pandera.errors.SchemaErrors: When a batch breaks the schema.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; run model-training first")
    dataset = pyarrow.dataset.dataset(path, format="parquet")
    rows_checked = 0
    for batch in dataset.to_batches(columns=list(PREDICTION_COLUMNS), batch_size=PREDICTION_BATCH_ROWS):
        PREDICTIONS_SCHEMA.validate(batch.to_pandas(), lazy=True)
        rows_checked += batch.num_rows
    return rows_checked


TRAINING_THRESHOLD_PREDICTION_COLUMNS = (
    "model_name",
    "fold",
    "station_id",
    "slot",
    "season",
    "dry_now",
    "full_inputs",
    AMOUNT_COLUMN,
    *(training_probability_column(index) for index in range(len(TRAINING_THRESHOLDS_MM))),
)
TRAINING_THRESHOLD_PREDICTIONS_SCHEMA = pandera.DataFrameSchema(
    {
        "model_name": pandera.Column(str, pandera.Check.isin(CALIBRATED_MODEL_SOURCES)),
        "fold": pandera.Column(str, pandera.Check.isin(PREDICTION_FOLDS[:-1])),
        "station_id": pandera.Column(str),
        "slot": pandera.Column("int64", pandera.Check.ge(0)),
        "season": season_column(),
        "dry_now": pandera.Column(bool),
        "full_inputs": pandera.Column(bool),
        AMOUNT_COLUMN: pandera.Column(float, pandera.Check.ge(0.0)),
        **{
            training_probability_column(index): pandera.Column(float, pandera.Check.in_range(0.0, 1.0))
            for index in range(len(TRAINING_THRESHOLDS_MM))
        },
    },
    unique=["fold", "station_id", "slot"],
    strict=True,
    ordered=True,
    name="training_threshold_predictions",
)


def validate_training_threshold_predictions_parquet(path: Path) -> int:
    """Validate training_threshold_predictions.parquet against its schema in batches and return the rows checked.

    The unique check of fold, station_id and slot holds within each batch.

    Raises:
        FileNotFoundError: When the folder does not exist.
        pandera.errors.SchemaErrors: When a batch breaks the schema.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; run model-training with --model logistic_regression or gbt")
    dataset = pyarrow.dataset.dataset(path, format="parquet")
    rows_checked = 0
    for batch in dataset.to_batches(
        columns=list(TRAINING_THRESHOLD_PREDICTION_COLUMNS), batch_size=PREDICTION_BATCH_ROWS
    ):
        TRAINING_THRESHOLD_PREDICTIONS_SCHEMA.validate(batch.to_pandas(), lazy=True)
        rows_checked += batch.num_rows
    return rows_checked


EVALUATION_SLICE_NAMES = ("all", "dry_now", "season", "full_inputs")
EVALUATION_SLICE_VALUES = ("all", "true", "false", *MONSOON_SEASONS)
# The fold value of the skill summary row that averages the validation folds.
MEAN_FOLD = "mean"
RELIABILITY_BINS = 10


def evaluation_fold_column(*extra_values: str) -> pandera.Column:
    """Return the pandera column of a fold as text: a validation year or final, and the extra values."""
    return pandera.Column(str, pandera.Check.isin((*PREDICTION_FOLDS, *extra_values)))


def model_name_column() -> pandera.Column:
    """Return the pandera column of a model name."""
    return pandera.Column(str, pandera.Check.isin(PREDICTION_MODEL_NAMES))


def threshold_column(thresholds_mm: tuple[float, ...] = EVALUATION_THRESHOLDS_MM) -> pandera.Column:
    """Return the pandera column of a threshold in mm, one of the given values."""
    return pandera.Column(float, pandera.Check.isin(thresholds_mm))


def share_column(*, nullable: bool = False) -> pandera.Column:
    """Return the pandera column of a value from 0 to 1."""
    return pandera.Column(float, pandera.Check.in_range(0.0, 1.0), nullable=nullable)


EVALUATION_METRICS_SCHEMA = pandera.DataFrameSchema(
    {
        "model_name": model_name_column(),
        "fold": evaluation_fold_column(),
        "split": pandera.Column(str, pandera.Check.isin(PREDICTION_SPLITS)),
        "slice_name": pandera.Column(str, pandera.Check.isin(EVALUATION_SLICE_NAMES)),
        "slice_value": pandera.Column(str, pandera.Check.isin(EVALUATION_SLICE_VALUES)),
        "threshold_mm": threshold_column(),
        "brier": share_column(),
        "roc_auc": share_column(nullable=True),
        "rows": count_column(1),
        "positives": count_column(),
    },
    checks=[
        pandera.Check(lambda table: table["positives"] <= table["rows"], error="positives <= rows"),
        pandera.Check(
            lambda table: (
                table["roc_auc"].isna() == ((table["positives"] == 0) | (table["positives"] == table["rows"]))
            ),
            error="roc_auc is empty exactly when the slice holds one class",
        ),
    ],
    unique=["model_name", "fold", "split", "slice_name", "slice_value", "threshold_mm"],
    strict=True,
    ordered=True,
    name="evaluation_metrics",
)

RELIABILITY_SCHEMA = pandera.DataFrameSchema(
    {
        "model_name": model_name_column(),
        "fold": evaluation_fold_column(),
        "threshold_mm": threshold_column(SUCCESS_THRESHOLDS_MM),
        "bin": pandera.Column("int64", pandera.Check.in_range(0, RELIABILITY_BINS - 1), coerce=True),
        "mean_probability": share_column(),
        "observed_share": share_column(),
        "rows": count_column(1),
    },
    checks=[
        pandera.Check(
            lambda table: (
                (table["mean_probability"] * RELIABILITY_BINS >= table["bin"] - 1e-9)
                & (
                    (table["mean_probability"] * RELIABILITY_BINS < table["bin"] + 1)
                    | (table["bin"] == RELIABILITY_BINS - 1)
                )
            ),
            error="mean_probability lies inside its bin",
        ),
    ],
    unique=["model_name", "fold", "threshold_mm", "bin"],
    strict=True,
    ordered=True,
    name="reliability",
)

SKILL_SUMMARY_SCHEMA = pandera.DataFrameSchema(
    {
        "model_name": model_name_column(),
        "fold": evaluation_fold_column(MEAN_FOLD),
        "skill_vs_lookup": pandera.Column(float, pandera.Check(lambda values: values.apply(math.isfinite))),
    },
    unique=["model_name", "fold"],
    strict=True,
    ordered=True,
    name="skill_summary",
)

BRIER_DIFFERENCE_RANGES_SCHEMA = pandera.DataFrameSchema(
    {
        "model_name": model_name_column(),
        "threshold_mm": threshold_column(),
        "brier_difference": pandera.Column(float, pandera.Check.in_range(-1.0, 1.0)),
        "low_2_5": pandera.Column(float, pandera.Check.in_range(-1.0, 1.0)),
        "high_97_5": pandera.Column(float, pandera.Check.in_range(-1.0, 1.0)),
    },
    checks=[
        pandera.Check(lambda table: table["low_2_5"] <= table["high_97_5"], error="low_2_5 <= high_97_5"),
    ],
    unique=["model_name", "threshold_mm"],
    strict=True,
    ordered=True,
    name="brier_difference_ranges",
)
