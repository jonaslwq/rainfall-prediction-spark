"""Faulty-day and blocked-week rules for station readings after slot rounding and the collision rule.

Faulty day: a station-day whose total is above a cut-off and above the ratio times the neighbour maximum. The
neighbour maximum is the highest daily total of the other stations within the radius that have at least 1 reading
that day. A station-day without such a neighbour is never flagged. Cleaning applies the rule at the 100 mm cut-off,
so every slot of a flagged day becomes missing. It only lists the station-days of the 50 mm cut-off.

Blocked week: a station-week (Monday start, Singapore time) with at least 1,008 of its 2,016 slots present and
0 mm. In addition, the neighbour median must be at least 20 mm. The neighbour median is the median weekly total of
the other stations within the radius that have at least 1 reading that week, the lower middle value for an even
count. The rule reads the readings after the faulty-day rule. The list changes no reading until the user approves it and
cleaning runs with `--apply-blocked-weeks`.

Inputs: readings with station_id, slot_time and rain_mm, and the neighbour pairs (station_id, neighbour_id). Outputs:
the flagged station-days (station_id, day, station_total_mm, neighbour_max_total_mm, flagged_at_50mm,
flagged_at_100mm, applied, readings) and the blocked station-weeks (station_id, week_start, present_slots,
station_total_mm, neighbour_median_total_mm, neighbours_within_10km).
"""

from __future__ import annotations

from pathlib import Path

import pandas
import pandera.errors
from pyspark.sql import DataFrame
from pyspark.sql import functions as spark_functions

from src.config import CleaningSettings
from src.rainfall_records.data_schemas import (
    APPROVED_BLOCKED_WEEKS_SCHEMA,
    BLOCKED_STATION_WEEKS_SCHEMA,
    FLAGGED_STATION_DAYS_SCHEMA,
)
from src.rainfall_records.run_records import write_text_atomically

FLAGGED_DAY_COLUMNS = [
    "station_id",
    "date",
    "station_total_mm",
    "neighbour_max_total_mm",
    "flagged_at_50mm",
    "flagged_at_100mm",
    "applied",
]
BLOCKED_WEEK_COLUMNS = [
    "station_id",
    "week_start",
    "present_slots",
    "station_total_mm",
    "neighbour_median_total_mm",
    "neighbours_within_10km",
    "applied",
]


def add_calendar_columns(readings: DataFrame) -> DataFrame:
    """Add day (date of slot_time) and week_start (date of the Monday of its week), both in the session time zone."""
    return readings.withColumn("day", spark_functions.to_date("slot_time")).withColumn(
        "week_start", spark_functions.date_trunc("week", "slot_time").cast("date")
    )


def flag_station_days(readings: DataFrame, pairs: DataFrame, settings: CleaningSettings) -> DataFrame:
    """Return the station-days flagged at the list cut-off or at the applied cut-off.

    Args:
        readings: One reading per station and slot, with station_id, day and rain_mm.
        pairs: Neighbour pairs with station_id and neighbour_id.
        settings: The cut-offs and the neighbour ratio.

    Returns:
        One row per flagged station-day with station_id, day, station_total_mm, neighbour_max_total_mm,
        flagged_at_50mm, flagged_at_100mm, applied (equal to flagged_at_100mm) and readings (present slots).
    """
    daily = readings.groupBy("station_id", "day").agg(
        spark_functions.sum("rain_mm").alias("station_total_mm"),
        spark_functions.count(spark_functions.lit(1)).alias("readings"),
    )
    neighbour_daily = daily.select(
        spark_functions.col("station_id").alias("neighbour_id"),
        "day",
        spark_functions.col("station_total_mm").alias("neighbour_total_mm"),
    )
    neighbour_maximum = (
        pairs.select("station_id", "neighbour_id")
        .join(neighbour_daily, on="neighbour_id")
        .groupBy("station_id", "day")
        .agg(spark_functions.max("neighbour_total_mm").alias("neighbour_max_total_mm"))
    )
    total = spark_functions.col("station_total_mm")
    above_ratio = total > settings.faulty_day_neighbour_ratio * spark_functions.col("neighbour_max_total_mm")
    flagged = (
        daily.join(neighbour_maximum, on=["station_id", "day"])
        .withColumn("flagged_at_50mm", (total > settings.faulty_day_list_cutoff_mm) & above_ratio)
        .withColumn("flagged_at_100mm", (total > settings.faulty_day_cutoff_mm) & above_ratio)
        .filter(spark_functions.col("flagged_at_50mm") | spark_functions.col("flagged_at_100mm"))
        .withColumn("applied", spark_functions.col("flagged_at_100mm"))
    )
    return flagged.select(
        "station_id",
        "day",
        "station_total_mm",
        "neighbour_max_total_mm",
        "flagged_at_50mm",
        "flagged_at_100mm",
        "applied",
        "readings",
    )


def list_blocked_weeks(readings: DataFrame, pairs: DataFrame, settings: CleaningSettings) -> DataFrame:
    """Return the station-weeks that meet the blocked-gauge rule, with the weekly totals of every station.

    Args:
        readings: The readings after the faulty-day rule, with station_id, week_start and rain_mm.
        pairs: Neighbour pairs with station_id and neighbour_id.
        settings: The minimum present slots and the neighbour median cut-off.

    Returns:
        A table with station_id, week_start, present_slots, station_total_mm, neighbour_median_total_mm
        and neighbours_within_10km, one row per blocked station-week.
    """
    weekly = readings.groupBy("station_id", "week_start").agg(
        spark_functions.count(spark_functions.lit(1)).alias("present_slots"),
        spark_functions.sum("rain_mm").alias("station_total_mm"),
    )
    neighbour_weekly = weekly.select(
        spark_functions.col("station_id").alias("neighbour_id"),
        "week_start",
        spark_functions.col("station_total_mm").alias("neighbour_total_mm"),
    )
    sorted_totals = spark_functions.array_sort(spark_functions.collect_list("neighbour_total_mm"))
    neighbour_median = (
        pairs.select("station_id", "neighbour_id")
        .join(neighbour_weekly, on="neighbour_id")
        .groupBy("station_id", "week_start")
        .agg(sorted_totals.alias("neighbour_totals"))
        .select(
            "station_id",
            "week_start",
            # element_at counts from 1, so floor((n - 1) / 2) + 1 is the lower middle value.
            spark_functions.element_at(
                "neighbour_totals",
                (spark_functions.floor((spark_functions.size("neighbour_totals") - 1) / 2) + 1).cast("int"),
            ).alias("neighbour_median_total_mm"),
            spark_functions.size("neighbour_totals").cast("long").alias("neighbours_within_10km"),
        )
    )
    blocked = weekly.join(neighbour_median, on=["station_id", "week_start"]).filter(
        (spark_functions.col("present_slots") >= settings.blocked_week_minimum_present_slots)
        & (spark_functions.col("station_total_mm") == 0.0)
        & (spark_functions.col("neighbour_median_total_mm") >= settings.blocked_week_neighbour_median_mm)
    )
    return blocked.select(
        "station_id",
        "week_start",
        "present_slots",
        "station_total_mm",
        "neighbour_median_total_mm",
        "neighbours_within_10km",
    )


def read_approved_blocked_weeks(path: Path) -> pandas.DataFrame:
    """Read and validate the user's CSV of approved station-weeks.

    Raises:
        FileNotFoundError: When the file does not exist.
        ValueError: When a column is missing or extra, a week_start is not the date of a Monday, or the file holds
            a row twice.
    """
    if not path.is_file():
        raise FileNotFoundError(f"approved blocked weeks file {path} does not exist; pass a copy of rows of the list")
    approved = pandas.read_csv(path, dtype=str, keep_default_na=False)
    try:
        return APPROVED_BLOCKED_WEEKS_SCHEMA.validate(approved, lazy=True)
    except pandera.errors.SchemaErrors as error:
        failures = error.failure_cases[["column", "check", "failure_case"]].head(3).to_dict("records")
        raise ValueError(
            f"approved blocked weeks file {path} breaks its schema (station_id, week_start of a Monday), "
            f"first failures {failures}"
        ) from error


def mark_applied_weeks(blocked: pandas.DataFrame, approved: pandas.DataFrame | None) -> pandas.DataFrame:
    """Return the blocked weeks with `applied` true for each approved station-week.

    Args:
        blocked: The blocked station-weeks with station_id and week_start as ISO date text.
        approved: The approved station-weeks, or None when cleaning applies no week.

    Returns:
        A copy of the blocked weeks with the column applied.

    Raises:
        ValueError: When an approved station-week is not a row of the blocked list.
    """
    listed = set(zip(blocked["station_id"], blocked["week_start"], strict=True))
    approved_keys = set() if approved is None else set(zip(approved["station_id"], approved["week_start"], strict=True))
    unlisted = sorted(approved_keys - listed)
    if unlisted:
        raise ValueError(
            f"{len(unlisted)} approved station-weeks are not in the blocked list, first {unlisted[0]}; "
            "approve only rows of blocked_station_weeks.csv"
        )
    marked = blocked.copy()
    marked["applied"] = pandas.Series(
        [
            (station_id, week_start) in approved_keys
            for station_id, week_start in zip(marked["station_id"], marked["week_start"], strict=True)
        ],
        dtype=bool,
        index=marked.index,
    )
    return marked


def flagged_days_table(rows: pandas.DataFrame) -> pandas.DataFrame:
    """Return the flagged station-days collected from Spark with date as ISO text and the columns of the CSV file."""
    table = pandas.DataFrame(
        {
            "station_id": rows["station_id"].astype(str),
            "date": pandas.Series([day.isoformat() for day in rows["day"]], dtype=object, index=rows.index),
            "station_total_mm": rows["station_total_mm"].astype(float),
            "neighbour_max_total_mm": rows["neighbour_max_total_mm"].astype(float),
            "flagged_at_50mm": rows["flagged_at_50mm"].astype(bool),
            "flagged_at_100mm": rows["flagged_at_100mm"].astype(bool),
            "applied": rows["applied"].astype(bool),
        },
        columns=FLAGGED_DAY_COLUMNS,
    )
    return FLAGGED_STATION_DAYS_SCHEMA.validate(table, lazy=True)


def blocked_weeks_table(rows: pandas.DataFrame, approved: pandas.DataFrame | None) -> pandas.DataFrame:
    """Return the blocked station-weeks collected from Spark with week_start as ISO text and the approved ones marked.

    Raises:
        ValueError: When an approved station-week is not a row of the blocked list.
    """
    table = pandas.DataFrame(
        {
            "station_id": rows["station_id"].astype(str),
            "week_start": pandas.Series(
                [week_start.isoformat() for week_start in rows["week_start"]], dtype=object, index=rows.index
            ),
            "present_slots": rows["present_slots"].astype("int64"),
            "station_total_mm": rows["station_total_mm"].astype(float),
            "neighbour_median_total_mm": rows["neighbour_median_total_mm"].astype(float),
            "neighbours_within_10km": rows["neighbours_within_10km"].astype("int64"),
        }
    )
    marked = mark_applied_weeks(table, approved)[BLOCKED_WEEK_COLUMNS]
    return BLOCKED_STATION_WEEKS_SCHEMA.validate(marked, lazy=True)


def write_flag_table(table: pandas.DataFrame, path: Path) -> None:
    """Write a flagged list as CSV through a temporary sibling, with booleans as true and false."""
    written = table.copy()
    for column in written.columns:
        if written[column].dtype == bool:
            written[column] = written[column].map({True: "true", False: "false"})
    write_text_atomically(path, written.to_csv(index=False))
