"""Task 1 event and window tables: rain events, 30-minute windows above 20 mm and exceedance curves.

Input: the silver grid (station_id, slot, slot_time, year, rain_mm null when missing). A present slot has a rain_mm
value, and a wet slot is a present slot with rain_mm > 0. A slot without a grid row (outside the days of the input
run or outside a station-year) counts as missing. Windows and event spans use slot numbers, never row order. Month,
day and hour come from slot_time in the Spark session time zone (Singapore time).

30-minute window: the 6 slots s to s + 5 of one station, one window per start slot s. A window is kept only when
all 6 slots are present. It belongs to the year, month, day and monsoon season of its start slot. Each comparison
with an amount adds 0.01 mm, so a floating-point sum a few 1e-15 mm above an amount is not counted above it.

Rain event: a run of wet slots of one station that ends at 6 dry slots in a row (30 minutes). Fewer than 6 dry slots
in a row inside the run keep the event going. A missing slot counts as dry for the boundaries. Duration =
(last wet slot - first wet slot + 1) x 5 minutes, peak = the largest wet slot, total = the sum of the wet slots.
The span of an event runs from the slot before its first wet slot to the 6th slot after its last wet slot. An event
is excluded when its span holds a missing slot or the first or last slot of a station-year. A gap can hide the start
or the end of such an event.

Tables (columns in the order of the schemas in data_schemas, rows sorted by their key columns):
    windows_over_20mm: one row per year and month with a present station-day. windows (windows above 20.01 mm),
        station_days_with_window, present_station_days (station-days with at least 1 present slot) and
        days_per_1000_station_days (station_days_with_window / present_station_days x 1000).
    rain_events: one row per onset year, monsoon season and onset hour with at least 1 event, counted or excluded.
        Columns: events (counted events), the medians of duration, peak and total over the counted events (null when
        events is 0), and excluded_events.
    exceedance_by_season: one row per monsoon season with a window and per amount of the grid. The grid amounts are
        0.2 x 500^(k / 39) mm, k = 0 to 39. Columns: windows, exceeding_windows (window sum above the amount
        + 0.01 mm) and exceedance_share (exceeding_windows / windows).
"""

from __future__ import annotations

import dataclasses

import pandas
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as spark_functions

from src.rainfall_records.slot_arithmetic import MONSOON_SEASON_BY_MONTH, SLOT_SECONDS

WINDOW_SLOTS = 6
EVENT_END_DRY_SLOTS = 6
HEAVY_WINDOW_MM = 20.0
# A floating-point sum of 6 readings can land a few 1e-15 mm above its exact value.
AMOUNT_TOLERANCE_MM = 0.01
AMOUNT_GRID_SIZE = 40
AMOUNT_GRID_LOWEST_MM = 0.2
AMOUNT_GRID_HIGHEST_MM = 100.0
STATION_DAYS_PER_RATE = 1000.0
MINUTES_PER_SLOT = SLOT_SECONDS // 60


@dataclasses.dataclass(frozen=True)
class EventTables:
    """The 3 Task 1 event and window tables and their counts.

    counts holds wet_slots (wet slots of the grid), event_wet_slots (wet slots of all events, counted or excluded),
    events, excluded_events, complete_windows (windows of 6 present slots) and heavy_windows (windows above
    20.01 mm).
    """

    windows_over_20mm: pandas.DataFrame
    rain_events: pandas.DataFrame
    exceedance_by_season: pandas.DataFrame
    counts: dict[str, int]


def exceedance_amounts_mm() -> list[float]:
    """Return the 40 amounts of the exceedance grid, 0.2 x 500^(k / 39) mm for k = 0 to 39."""
    ratio = AMOUNT_GRID_HIGHEST_MM / AMOUNT_GRID_LOWEST_MM
    return [AMOUNT_GRID_LOWEST_MM * ratio ** (index / (AMOUNT_GRID_SIZE - 1)) for index in range(AMOUNT_GRID_SIZE)]


def find_complete_windows(present: DataFrame) -> DataFrame:
    """Return the 30-minute windows of 6 present slots, one row per start slot.

    Args:
        present: The present grid rows: station_id, slot, slot_time, year and rain_mm.

    Returns:
        station_id, year, month, day_date and window_mm of each window, keyed by its start slot.
    """
    # A range frame over slot numbers counts the present rows of slots s to s + 5. Absent rows and slots without a
    # grid row are not in the frame, so 6 rows means 6 present slots.
    following_slots = Window.partitionBy("station_id").orderBy("slot").rangeBetween(0, WINDOW_SLOTS - 1)
    return (
        present.select(
            "station_id",
            "year",
            spark_functions.month("slot_time").alias("month"),
            spark_functions.to_date("slot_time").alias("day_date"),
            spark_functions.count("rain_mm").over(following_slots).alias("present_in_window"),
            spark_functions.sum("rain_mm").over(following_slots).alias("window_mm"),
        )
        .filter(spark_functions.col("present_in_window") == WINDOW_SLOTS)
        .drop("present_in_window")
    )


def build_windows_over_20mm_table(present: DataFrame, windows: DataFrame) -> pandas.DataFrame:
    """Return the windows above 20.01 mm and the station-days with one, per year and month."""
    heavy_by_month = (
        windows.filter(spark_functions.col("window_mm") > HEAVY_WINDOW_MM + AMOUNT_TOLERANCE_MM)
        .groupBy("year", "month")
        .agg(
            spark_functions.count(spark_functions.lit(1)).alias("windows"),
            spark_functions.countDistinct("station_id", "day_date").alias("station_days_with_window"),
        )
        .toPandas()
    )
    present_days: pandas.DataFrame = (
        present.groupBy("year", spark_functions.month("slot_time").alias("month"))
        .agg(
            spark_functions.countDistinct("station_id", spark_functions.to_date("slot_time")).alias(
                "present_station_days"
            )
        )
        .toPandas()
    )
    table = present_days.merge(heavy_by_month, on=["year", "month"], how="left", validate="one_to_one")
    for column in ("windows", "station_days_with_window"):
        table[column] = table[column].fillna(0).astype("int64")
    for column in ("year", "month", "present_station_days"):
        table[column] = table[column].astype("int64")
    table["days_per_1000_station_days"] = (
        table["station_days_with_window"] / table["present_station_days"] * STATION_DAYS_PER_RATE
    )
    table = table.sort_values(["year", "month"]).reset_index(drop=True)
    return table[
        ["year", "month", "windows", "station_days_with_window", "present_station_days", "days_per_1000_station_days"]
    ]


def build_exceedance_table(windows: DataFrame) -> pandas.DataFrame:
    """Return the windows and the windows above each grid amount + 0.01 mm, per monsoon season."""
    amounts_mm = exceedance_amounts_mm()
    exceeding_columns = [f"exceeding_{index}" for index in range(AMOUNT_GRID_SIZE)]
    by_month: pandas.DataFrame = (
        windows.groupBy("month")
        .agg(
            spark_functions.count(spark_functions.lit(1)).alias("windows"),
            *[
                spark_functions.sum(
                    (spark_functions.col("window_mm") > amount_mm + AMOUNT_TOLERANCE_MM).cast("long")
                ).alias(column)
                for amount_mm, column in zip(amounts_mm, exceeding_columns, strict=True)
            ],
        )
        .toPandas()
    )
    by_month["season"] = by_month["month"].astype("int64").map(MONSOON_SEASON_BY_MONTH)
    by_season = by_month.groupby("season")[["windows", *exceeding_columns]].sum()
    rows = []
    for season, season_counts in by_season.iterrows():
        for index, amount_mm in enumerate(amounts_mm):
            rows.append((season, index, amount_mm, season_counts["windows"], season_counts[exceeding_columns[index]]))
    table = pandas.DataFrame(
        rows, columns=["season", "amount_index", "amount_30min_mm", "windows", "exceeding_windows"]
    ).astype({"amount_index": "int32", "amount_30min_mm": "float64", "windows": "int64", "exceeding_windows": "int64"})
    table["exceedance_share"] = table["exceeding_windows"] / table["windows"]
    return table.sort_values(["season", "amount_index"]).reset_index(drop=True)


def mark_clean_slots(readings: DataFrame) -> DataFrame:
    """Return each grid row with clean (1 or 0) and clean_through, the clean rows of the station up to this slot.

    A clean slot is present and is neither the first nor the last slot of its station-year.
    """
    year_bounds = readings.groupBy("station_id", "year").agg(
        spark_functions.min("slot").alias("year_first_slot"),
        spark_functions.max("slot").alias("year_last_slot"),
    )
    clean = (
        spark_functions.col("rain_mm").isNotNull()
        & (spark_functions.col("slot") != spark_functions.col("year_first_slot"))
        & (spark_functions.col("slot") != spark_functions.col("year_last_slot"))
    ).cast("long")
    up_to_slot = (
        Window.partitionBy("station_id").orderBy("slot").rowsBetween(Window.unboundedPreceding, Window.currentRow)
    )
    return (
        readings.join(spark_functions.broadcast(year_bounds), ["station_id", "year"])
        .withColumn("clean", clean)
        .select("station_id", "slot", "clean", spark_functions.sum("clean").over(up_to_slot).alias("clean_through"))
    )


def find_rain_events(readings: DataFrame) -> DataFrame:
    """Return one row per rain event: its onset, duration, peak, total, wet slots and an excluded flag.

    Args:
        readings: The silver grid.

    Returns:
        year, month and onset_hour of the first wet slot, duration_minutes, peak_mm, total_mm, wet_slots and
        excluded (boolean).
    """
    wet = readings.filter(spark_functions.col("rain_mm") > 0)
    by_station = Window.partitionBy("station_id").orderBy("slot")
    previous_wet_slot = spark_functions.lag("slot").over(by_station)
    # Consecutive wet slots s1 < s2 are in one event when fewer than 6 slots lie between them, that is s2 - s1 <= 6.
    starts_event = (
        previous_wet_slot.isNull() | (spark_functions.col("slot") - previous_wet_slot > EVENT_END_DRY_SLOTS)
    ).cast("long")
    event_number = spark_functions.sum("starts_event").over(
        by_station.rowsBetween(Window.unboundedPreceding, Window.currentRow)
    )
    events = (
        wet.withColumn("starts_event", starts_event)
        .withColumn("event_number", event_number)
        .groupBy("station_id", "event_number")
        .agg(
            spark_functions.min("slot").alias("first_wet_slot"),
            spark_functions.max("slot").alias("last_wet_slot"),
            spark_functions.min_by("year", "slot").alias("year"),
            spark_functions.min_by("slot_time", "slot").alias("onset_time"),
            spark_functions.max("rain_mm").alias("peak_mm"),
            spark_functions.sum("rain_mm").alias("total_mm"),
            spark_functions.count(spark_functions.lit(1)).alias("wet_slots"),
        )
        .withColumn("span_start_slot", spark_functions.col("first_wet_slot") - 1)
        .withColumn("span_end_slot", spark_functions.col("last_wet_slot") + EVENT_END_DRY_SLOTS)
    )

    clean_slots = mark_clean_slots(readings)
    span_start = clean_slots.select(
        "station_id",
        spark_functions.col("slot").alias("span_start_slot"),
        spark_functions.col("clean").alias("span_start_clean"),
        spark_functions.col("clean_through").alias("span_start_clean_through"),
    )
    span_end = clean_slots.select(
        "station_id",
        spark_functions.col("slot").alias("span_end_slot"),
        spark_functions.col("clean_through").alias("span_end_clean_through"),
    )
    # Clean slots from span start to span end = clean_through(end) - clean_through(start) + clean(start). The event
    # is counted only when both ends have a grid row and every slot of the span is clean.
    clean_in_span = (
        spark_functions.col("span_end_clean_through")
        - spark_functions.col("span_start_clean_through")
        + spark_functions.col("span_start_clean")
    )
    span_slots = spark_functions.col("span_end_slot") - spark_functions.col("span_start_slot") + 1
    excluded = spark_functions.coalesce(clean_in_span != span_slots, spark_functions.lit(True))
    return (
        events.join(span_start, ["station_id", "span_start_slot"], "left")
        .join(span_end, ["station_id", "span_end_slot"], "left")
        .select(
            "year",
            spark_functions.month("onset_time").alias("month"),
            spark_functions.hour("onset_time").alias("onset_hour"),
            ((spark_functions.col("last_wet_slot") - spark_functions.col("first_wet_slot") + 1) * MINUTES_PER_SLOT)
            .cast("double")
            .alias("duration_minutes"),
            "peak_mm",
            "total_mm",
            "wet_slots",
            excluded.alias("excluded"),
        )
    )


def build_rain_events_table(events: pandas.DataFrame) -> pandas.DataFrame:
    """Return the counted events, their medians and the excluded events per onset year, season and hour.

    Args:
        events: The output of find_rain_events, in pandas.
    """
    keys = ["year", "season", "onset_hour"]
    events = events.assign(season=events["month"].map(MONSOON_SEASON_BY_MONTH))
    counted = (
        events[~events["excluded"]]
        .groupby(keys)
        .agg(
            events=("duration_minutes", "size"),
            median_duration_minutes=("duration_minutes", "median"),
            median_peak_mm=("peak_mm", "median"),
            median_total_mm=("total_mm", "median"),
        )
    )
    excluded = events[events["excluded"]].groupby(keys).size().rename("excluded_events")
    table = counted.join(excluded, how="outer").reset_index()
    for column in ("events", "excluded_events"):
        table[column] = table[column].fillna(0).astype("int64")
    for column in ("year", "onset_hour"):
        table[column] = table[column].astype("int64")
    for column in ("median_duration_minutes", "median_peak_mm", "median_total_mm"):
        table[column] = table[column].astype("float64")
    table = table.sort_values(keys).reset_index(drop=True)
    return table[[*keys, "events", "median_duration_minutes", "median_peak_mm", "median_total_mm", "excluded_events"]]


def build_event_tables(readings: DataFrame) -> EventTables:
    """Return the 3 Task 1 event and window tables of a silver grid.

    Args:
        readings: The silver grid.

    Returns:
        The tables and their counts.
    """
    present = readings.filter(spark_functions.col("rain_mm").isNotNull()).select(
        "station_id", "slot", "slot_time", "year", "rain_mm"
    )
    windows = find_complete_windows(present).cache()
    events: pandas.DataFrame = find_rain_events(readings).toPandas()
    events["excluded"] = events["excluded"].astype(bool)
    events["month"] = events["month"].astype("int64")
    windows_over_20mm = build_windows_over_20mm_table(present, windows)
    exceedance = build_exceedance_table(windows)
    counts = {
        "wet_slots": int(present.filter(spark_functions.col("rain_mm") > 0).count()),
        "event_wet_slots": int(events["wet_slots"].sum()),
        "events": int((~events["excluded"]).sum()),
        "excluded_events": int(events["excluded"].sum()),
        "complete_windows": int(windows.count()),
        "heavy_windows": int(windows_over_20mm["windows"].sum()),
    }
    windows.unpersist()
    return EventTables(
        windows_over_20mm=windows_over_20mm,
        rain_events=build_rain_events_table(events),
        exceedance_by_season=exceedance,
        counts=counts,
    )
