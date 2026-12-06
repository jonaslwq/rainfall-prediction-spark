"""Keep one reading per station-slot and reindex each station-year on a full 5-minute grid.

Collision rule: when 2 or more rows of a station round to one slot, the row with the latest update_time stays, and
the others count as `duplicate_slot`. Grid rule: each station gets every slot from its first to its last reading
of each year. Every slot of an applied faulty day has rain_mm null and missing_reason `faulty_day`, and every
slot of an applied blocked week, outside faulty days, has `blocked_week`. Any other grid slot without a reading has
rain_mm null and missing_reason `absent`. A present slot with 0.0 mm keeps 0.0. With a sample, cleaning keeps the
sample stations and days before it builds the grid, and the grid keeps only the sample days.

Output columns of the grid: station_id, slot, slot_time, year, rain_mm, missing_reason. Output columns of the
station table: station_id, station_name, latitude_deg, longitude_deg (the most frequent name and location of the
ID), first_slot, last_slot, years.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as spark_functions
from pyspark.sql.types import StringType

from src.rainfall_records.slot_arithmetic import slot_time_from_slot


def restrict_to_sample(readings: DataFrame, stations: tuple[str, ...], days_of_month: tuple[int, ...]) -> DataFrame:
    """Keep the readings of the sample stations on the sample days of month of their slot time."""
    return readings.filter(
        spark_functions.col("station_id").isin(list(stations))
        & spark_functions.dayofmonth("slot_time").isin(list(days_of_month))
    )


def keep_latest_reading_per_slot(readings: DataFrame) -> DataFrame:
    """Return one reading per station and slot, the one with the latest update_time.

    Ties in update time go to the latest reading time, then the highest value, so the choice does not depend on
    the partitioning.
    """
    order = Window.partitionBy("station_id", "slot").orderBy(
        spark_functions.col("update_time").desc_nulls_last(),
        spark_functions.col("reading_time").desc(),
        spark_functions.col("rain_mm").desc(),
    )
    ranked = readings.withColumn("rank_in_slot", spark_functions.row_number().over(order))
    return ranked.filter(spark_functions.col("rank_in_slot") == 1).drop("rank_in_slot")


def build_station_grid(
    readings: DataFrame,
    days_of_month: tuple[int, ...] | None,
    faulty_days: DataFrame | None = None,
    blocked_weeks: DataFrame | None = None,
) -> DataFrame:
    """Reindex each station-year on every slot from its first to its last reading, and mark the missing slots.

    Args:
        readings: One reading per station and slot, with station_id, slot, year and rain_mm.
        days_of_month: The sample days to keep in the grid, or None to keep every day.
        faulty_days: The applied faulty station-days (station_id, day), or None.
        blocked_weeks: The applied blocked station-weeks (station_id, week_start), or None.

    Returns:
        The grid with station_id, slot, slot_time, year, rain_mm and missing_reason, one row per station and slot.
    """
    bounds = readings.groupBy("station_id", "year").agg(
        spark_functions.min("slot").alias("first_slot"), spark_functions.max("slot").alias("last_slot")
    )
    grid = bounds.select(
        "station_id",
        "year",
        spark_functions.explode(spark_functions.sequence("first_slot", "last_slot")).alias("slot"),
    ).withColumn("slot_time", slot_time_from_slot(spark_functions.col("slot")))
    if days_of_month is not None:
        grid = grid.filter(spark_functions.dayofmonth("slot_time").isin(list(days_of_month)))
    joined = grid.join(readings.select("station_id", "slot", "rain_mm"), on=["station_id", "slot"], how="left")
    faulty = mark_listed_slots(joined, faulty_days, "day", spark_functions.to_date("slot_time"))
    blocked = mark_listed_slots(
        faulty, blocked_weeks, "week_start", spark_functions.date_trunc("week", "slot_time").cast("date")
    )
    reason = (
        spark_functions.when(spark_functions.col("listed_day"), spark_functions.lit("faulty_day"))
        .when(spark_functions.col("listed_week_start"), spark_functions.lit("blocked_week"))
        .when(spark_functions.col("rain_mm").isNull(), spark_functions.lit("absent"))
        .otherwise(spark_functions.lit(None).cast(StringType()))
    )
    with_reason = blocked.withColumn("missing_reason", reason).withColumn(
        "rain_mm",
        spark_functions.when(spark_functions.col("missing_reason").isNull(), spark_functions.col("rain_mm")),
    )
    return with_reason.select(
        spark_functions.col("station_id"),
        spark_functions.col("slot").cast("long"),
        spark_functions.col("slot_time"),
        spark_functions.col("year").cast("int"),
        spark_functions.col("rain_mm").cast("double"),
        spark_functions.col("missing_reason"),
    )


def mark_listed_slots(grid: DataFrame, listed: DataFrame | None, key: str, key_of_slot: Column) -> DataFrame:
    """Add the boolean column `listed_<key>`, true for grid slots whose station and key are in the list.

    Args:
        grid: Grid rows with station_id and slot_time.
        listed: A small table of station_id and the key column, or None for an empty list.
        key: `day` or `week_start`.
        key_of_slot: The Spark column expression that gives the key of a slot.

    Returns:
        The grid with the column `listed_<key>`.
    """
    flag = f"listed_{key}"
    if listed is None:
        return grid.withColumn(flag, spark_functions.lit(False))
    keyed = grid.withColumn(key, key_of_slot)
    marks = listed.select("station_id", key).distinct().withColumn(flag, spark_functions.lit(True))
    joined = keyed.join(spark_functions.broadcast(marks), on=["station_id", key], how="left")
    return joined.withColumn(
        flag, spark_functions.coalesce(spark_functions.col(flag), spark_functions.lit(False))
    ).drop(key)


def most_frequent_value(readings: DataFrame, columns: list[str]) -> DataFrame:
    """Return, per station, the most frequent combination of the columns, ties to the smallest values."""
    counted = readings.groupBy("station_id", *columns).count()
    order = Window.partitionBy("station_id").orderBy(
        spark_functions.col("count").desc(), *[spark_functions.col(column).asc() for column in columns]
    )
    ranked = counted.withColumn("rank_in_station", spark_functions.row_number().over(order))
    return ranked.filter(spark_functions.col("rank_in_station") == 1).select("station_id", *columns)


def build_station_table(readings: DataFrame) -> DataFrame:
    """Return one row per station with its most frequent name and location, slot range and years.

    Args:
        readings: One reading per station and slot, with station_name, latitude_deg and longitude_deg.

    Returns:
        The station table, sorted by station_id.
    """
    names = most_frequent_value(readings, ["station_name"])
    locations = most_frequent_value(readings, ["latitude_deg", "longitude_deg"])
    ranges = readings.groupBy("station_id").agg(
        spark_functions.min("slot").cast("long").alias("first_slot"),
        spark_functions.max("slot").cast("long").alias("last_slot"),
        spark_functions.array_sort(spark_functions.collect_set(spark_functions.col("year").cast("int"))).alias("years"),
    )
    return (
        names.join(locations, on="station_id")
        .join(ranges, on="station_id")
        .select("station_id", "station_name", "latitude_deg", "longitude_deg", "first_slot", "last_slot", "years")
        .orderBy("station_id")
    )
