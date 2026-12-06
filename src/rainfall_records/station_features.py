"""The 23 station features and the next-30-minute amount of a prediction slot, from the silver grid.

Input: the silver grid (station_id, slot, rain_mm null when missing), the station table (station_id, latitude_deg,
longitude_deg, first_slot, last_slot) and the prediction rows (station_id, slot). A present slot has
a rain_mm value. A slot without a grid row counts as missing.

For prediction slot s, a window of w slots is s - w to s - 1, so no feature reads slot s or a later slot. A station's
scaled sum of a window is the rain over its present slots x w / (present slots). Only stations with at least 1
present slot in a window enter the fill, the radius means and the wet share of that window.

Features, in the order of FEATURE_COLUMNS:
    rain_sum_<window>_station_mm for the windows 5, 15, 30, 60, 180 and 1440 min (w = 1, 3, 6, 12, 36, 288): the
        station's scaled sum. With 0 present slots: the inverse-distance mean (weight 1 / km squared) of the scaled
        sums of the other stations within the fill radius, else the mean of all stations, else null.
    present_share_<window>_station: present slots / w. A share of 0 marks a sum filled from other stations.
    minutes_since_rain_station: 5 x (s - the last present slot with rain above 0 in s - 72 to s - 1), 360 when
        there is none.
    rain_mean_30min_within_<radius>km_mm for the radii 5, 10 and 15 km: the mean scaled 30-minute sum of the other
        stations within the radius. With no such station: the value of the next larger radius, then the mean of all
        other stations, else null.
    island_wet_share_30min: the share of the other stations with a scaled 30-minute sum above 0. It is null when
        no other station has a present slot in the window.
    hour_sin, hour_cos of 2 pi (hour + minute / 60) / 24, and month_sin, month_cos of 2 pi (month - 1) / 12.
    latitude_deg, longitude_deg of the station.

A station feature is null only when no station has a present slot in its window. A neighbour feature is null only
when no other station has one.

Keys: station_id, slot, prediction_time (the slot time), year, month, hour and season (the monsoon season of the
month). Year, month and hour are in Singapore time, the Spark session time zone. amount_next_30min_mm is the sum of
slots s + 1 to s + 6 of the station. It is null when one of them is missing or when s + 6 lies in the next year.
"""

from __future__ import annotations

import math

import pandas
from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as spark_functions

from src.rainfall_records.slot_arithmetic import MONSOON_SEASON_BY_MONTH, SLOT_SECONDS
from src.rainfall_records.station_distances import neighbour_pairs_table

MINUTES_PER_SLOT = SLOT_SECONDS // 60
# Window name and its length in slots, from the shortest to the longest.
STATION_WINDOWS = (("5min", 1), ("15min", 3), ("30min", 6), ("60min", 12), ("180min", 36), ("1440min", 288))
LONGEST_WINDOW_SLOTS = STATION_WINDOWS[-1][1]
NEIGHBOUR_WINDOW = "30min"
# Radii of the neighbour means, in km, from the smallest to the largest.
NEIGHBOUR_RADII_KM = (5, 10, 15)
RAIN_LOOKBACK_SLOTS = 72
NO_RECENT_RAIN_MINUTES = RAIN_LOOKBACK_SLOTS * MINUTES_PER_SLOT
AMOUNT_SLOTS = 6
AMOUNT_COLUMN = "amount_next_30min_mm"
KEY_COLUMNS = ("station_id", "slot", "prediction_time", "year", "month", "hour", "season")


def rain_sum_column(window_name: str) -> str:
    """Return the name of a station's scaled sum feature, for example rain_sum_30min_station_mm."""
    return f"rain_sum_{window_name}_station_mm"


def present_share_column(window_name: str) -> str:
    """Return the name of a station's present share feature, for example present_share_30min_station."""
    return f"present_share_{window_name}_station"


def neighbour_mean_column(radius_km: int) -> str:
    """Return the name of a neighbour mean feature, for example rain_mean_30min_within_5km_mm."""
    return f"rain_mean_{NEIGHBOUR_WINDOW}_within_{radius_km}km_mm"


FEATURE_COLUMNS = (
    *(rain_sum_column(window_name) for window_name, _ in STATION_WINDOWS),
    *(present_share_column(window_name) for window_name, _ in STATION_WINDOWS),
    "minutes_since_rain_station",
    *(neighbour_mean_column(radius_km) for radius_km in NEIGHBOUR_RADII_KM),
    "island_wet_share_30min",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "latitude_deg",
    "longitude_deg",
)
FEATURE_TABLE_COLUMNS = (*KEY_COLUMNS, AMOUNT_COLUMN, *FEATURE_COLUMNS)


def add_probe_rows(readings: DataFrame, stations: DataFrame, prediction_slots: DataFrame) -> DataFrame:
    """Return the grid rows plus a probe row at each prediction slot where a station has no grid row.

    A station can have present slots in the window of a slot where it has no grid row, for example the first slots of
    a year after its last reading. A probe row (rain_mm null) holds the window values of the station at that slot. It
    is added only from first_slot + 1 to last_slot + 288 of the station, where a window can hold its present slots.

    Returns:
        station_id, slot and rain_mm.
    """
    grid = readings.select("station_id", "slot", "rain_mm")
    slot = spark_functions.col("slot")
    probes = (
        prediction_slots.select("slot")
        .distinct()
        .crossJoin(spark_functions.broadcast(stations.select("station_id", "first_slot", "last_slot")))
        .filter(
            (slot > spark_functions.col("first_slot"))
            & (slot <= spark_functions.col("last_slot") + LONGEST_WINDOW_SLOTS)
        )
        .select("station_id", "slot")
        .join(grid.select("station_id", "slot"), on=["station_id", "slot"], how="left_anti")
        .withColumn("rain_mm", spark_functions.lit(None).cast("double"))
    )
    return grid.unionByName(probes)


def window_statistics(rows: DataFrame) -> DataFrame:
    """Return the window values of each station at each row of add_probe_rows.

    Returns:
        station_id, slot, present_<window> (present slots in the window) and scaled_<window> (the scaled sum, null
        with 0 present slots) for each station window, last_wet_slot (the last present slot with rain above 0 in
        s - 72 to s - 1, null when none), amount_present (present slots in s + 1 to s + 6) and amount_mm (their sum).
    """
    by_station = Window.partitionBy("station_id").orderBy("slot")
    rain = spark_functions.col("rain_mm")
    columns: list[Column] = [spark_functions.col("station_id"), spark_functions.col("slot")]
    for window_name, window_slots in STATION_WINDOWS:
        frame = by_station.rangeBetween(-window_slots, -1)
        present = spark_functions.count(rain).over(frame)
        scaled = spark_functions.sum(rain).over(frame) * window_slots / present
        columns.append(present.alias(f"present_{window_name}"))
        columns.append(spark_functions.when(present > 0, scaled).alias(f"scaled_{window_name}"))
    wet_slot = spark_functions.when(rain > 0, spark_functions.col("slot"))
    columns.append(
        spark_functions.max(wet_slot).over(by_station.rangeBetween(-RAIN_LOOKBACK_SLOTS, -1)).alias("last_wet_slot")
    )
    following = by_station.rangeBetween(1, AMOUNT_SLOTS)
    columns.append(spark_functions.count(rain).over(following).alias("amount_present"))
    columns.append(spark_functions.sum(rain).over(following).alias("amount_mm"))
    return rows.select(*columns)


def neighbour_aggregates(statistics: DataFrame, pairs: DataFrame, fill_radius_km: float) -> DataFrame:
    """Return, per station and slot, the sums over the other stations for the fill and the radius means.

    Args:
        statistics: The window values of window_statistics, one row per station and slot.
        pairs: station_id, neighbour_id and distance_km of every ordered pair within the largest radius.
        fill_radius_km: The radius of the inverse-distance fill.

    Returns:
        station_id, slot, inverse_distance_weighted_sum_<window> (the sum of scaled sum / km squared) and
        inverse_distance_weight_<window> (the sum of 1 / km squared) over the other stations within the fill radius
        with a present slot in the window, and within_<radius>_total and within_<radius>_stations (the sum and the
        count of the scaled 30-minute sums of the other stations within the radius with a present slot in the window).
    """
    distance = spark_functions.col("distance_km")
    inverse_square = 1.0 / (distance * distance)
    in_fill_radius = distance <= fill_radius_km
    aggregates: list[Column] = []
    for window_name, _ in STATION_WINDOWS:
        scaled = spark_functions.col(f"scaled_{window_name}")
        counted = in_fill_radius & scaled.isNotNull()
        aggregates.append(
            spark_functions.sum(spark_functions.when(counted, scaled * inverse_square)).alias(
                f"inverse_distance_weighted_sum_{window_name}"
            )
        )
        aggregates.append(
            spark_functions.sum(spark_functions.when(counted, inverse_square)).alias(
                f"inverse_distance_weight_{window_name}"
            )
        )
    scaled_neighbour = spark_functions.col(f"scaled_{NEIGHBOUR_WINDOW}")
    for radius_km in NEIGHBOUR_RADII_KM:
        counted = (distance <= radius_km) & scaled_neighbour.isNotNull()
        aggregates.append(
            spark_functions.sum(spark_functions.when(counted, scaled_neighbour)).alias(f"within_{radius_km}_total")
        )
        aggregates.append(spark_functions.count(spark_functions.when(counted, 1)).alias(f"within_{radius_km}_stations"))
    neighbour_values = statistics.filter(
        spark_functions.col(f"present_{STATION_WINDOWS[-1][0]}") > 0
    ).withColumnRenamed("station_id", "neighbour_id")
    # Rows of one slot share a partition, so the partial aggregation sums each station-slot before the shuffle.
    return (
        neighbour_values.repartition("slot")
        .join(spark_functions.broadcast(pairs), on="neighbour_id")
        .groupBy("station_id", "slot")
        .agg(*aggregates)
    )


def slot_aggregates(statistics: DataFrame) -> DataFrame:
    """Return, per slot, the sum and the count of the scaled sums of all stations with a present slot in each window.

    Returns:
        slot, total_<window>, stations_<window> for each station window, and wet_stations (stations with a scaled
        30-minute sum above 0).
    """
    aggregates: list[Column] = []
    for window_name, _ in STATION_WINDOWS:
        scaled = spark_functions.col(f"scaled_{window_name}")
        aggregates.append(spark_functions.sum(scaled).alias(f"total_{window_name}"))
        aggregates.append(spark_functions.count(scaled).alias(f"stations_{window_name}"))
    scaled_neighbour = spark_functions.col(f"scaled_{NEIGHBOUR_WINDOW}")
    aggregates.append(spark_functions.count(spark_functions.when(scaled_neighbour > 0, 1)).alias("wet_stations"))
    return statistics.groupBy("slot").agg(*aggregates)


def station_sum_columns() -> list[Column]:
    """Return the scaled sums and present shares of the station windows, with the fill for empty windows."""
    columns: list[Column] = []
    for window_name, _ in STATION_WINDOWS:
        inverse_distance_weight = spark_functions.col(f"inverse_distance_weight_{window_name}")
        stations = spark_functions.col(f"stations_{window_name}")
        filled = spark_functions.coalesce(
            spark_functions.col(f"scaled_{window_name}"),
            spark_functions.when(
                inverse_distance_weight > 0,
                spark_functions.col(f"inverse_distance_weighted_sum_{window_name}") / inverse_distance_weight,
            ),
            spark_functions.when(stations > 0, spark_functions.col(f"total_{window_name}") / stations),
        )
        columns.append(filled.alias(rain_sum_column(window_name)))
    for window_name, window_slots in STATION_WINDOWS:
        present = spark_functions.coalesce(spark_functions.col(f"present_{window_name}"), spark_functions.lit(0))
        columns.append((present / window_slots).alias(present_share_column(window_name)))
    return columns


def neighbour_columns() -> list[Column]:
    """Return the radius means and the wet share of the other stations' scaled 30-minute sums."""
    own_scaled = spark_functions.col(f"scaled_{NEIGHBOUR_WINDOW}")
    own_counted = spark_functions.when(own_scaled.isNotNull(), 1).otherwise(0)
    own_wet = spark_functions.when(own_scaled > 0, 1).otherwise(0)
    other_stations = (
        spark_functions.coalesce(spark_functions.col(f"stations_{NEIGHBOUR_WINDOW}"), spark_functions.lit(0))
        - own_counted
    )
    # The slot total holds the station's own sum once, and a rounded sum of values at least 0 is at least each value,
    # so the difference is at least 0.
    other_total = spark_functions.col(f"total_{NEIGHBOUR_WINDOW}") - spark_functions.coalesce(
        own_scaled, spark_functions.lit(0.0)
    )
    next_larger_value = spark_functions.when(other_stations > 0, other_total / other_stations)
    means: dict[int, Column] = {}
    for radius_km in reversed(NEIGHBOUR_RADII_KM):
        stations = spark_functions.col(f"within_{radius_km}_stations")
        radius_mean = spark_functions.when(stations > 0, spark_functions.col(f"within_{radius_km}_total") / stations)
        means[radius_km] = spark_functions.coalesce(radius_mean, next_larger_value)
        next_larger_value = means[radius_km]
    wet_share = spark_functions.when(
        other_stations > 0, (spark_functions.col("wet_stations") - own_wet) / other_stations
    )
    return [
        *(means[radius_km].alias(neighbour_mean_column(radius_km)) for radius_km in NEIGHBOUR_RADII_KM),
        wet_share.alias("island_wet_share_30min"),
    ]


def calendar_columns() -> list[Column]:
    """Return the key columns from prediction_time to season and the 4 calendar features."""
    prediction_time = spark_functions.col("prediction_time")
    month = spark_functions.month(prediction_time)
    hour = spark_functions.hour(prediction_time)
    day_fraction = (hour + spark_functions.minute(prediction_time) / 60.0) / 24.0
    year_fraction = (month - 1) / 12.0
    season_by_month = spark_functions.create_map(
        *(spark_functions.lit(value) for pair in MONSOON_SEASON_BY_MONTH.items() for value in pair)
    )
    return [
        spark_functions.year(prediction_time).cast("int").alias("year"),
        month.cast("int").alias("month"),
        hour.cast("int").alias("hour"),
        spark_functions.element_at(season_by_month, month).alias("season"),
        spark_functions.sin(2 * math.pi * day_fraction).alias("hour_sin"),
        spark_functions.cos(2 * math.pi * day_fraction).alias("hour_cos"),
        spark_functions.sin(2 * math.pi * year_fraction).alias("month_sin"),
        spark_functions.cos(2 * math.pi * year_fraction).alias("month_cos"),
    ]


def amount_column() -> Column:
    """Return amount_next_30min_mm: null unless the 6 following slots are present and s + 6 lies in the year of s."""
    slot = spark_functions.col("slot")
    end_year = spark_functions.year(spark_functions.timestamp_seconds((slot + AMOUNT_SLOTS) * SLOT_SECONDS))
    complete = (spark_functions.col("amount_present") == AMOUNT_SLOTS) & (end_year == spark_functions.col("year"))
    return spark_functions.when(complete, spark_functions.col("amount_mm")).alias(AMOUNT_COLUMN)


def build_station_features(
    readings: DataFrame, stations: pandas.DataFrame, prediction_rows: DataFrame, fill_radius_km: float
) -> DataFrame:
    """Return one row per prediction row with the keys, the next-30-minute amount and the 23 features.

    Args:
        readings: The silver grid with station_id, slot and rain_mm.
        stations: The station table with station_id, latitude_deg, longitude_deg, first_slot and last_slot.
        prediction_rows: One row per prediction with station_id and slot. Each station_id must be in the station table.
        fill_radius_km: The radius of the inverse-distance fill, in km.

    Returns:
        The columns of FEATURE_TABLE_COLUMNS, in that order.

    Raises:
        ValueError: When the fill radius is not positive or the station table holds a station ID twice.
    """
    session = readings.sparkSession
    station_columns = ["station_id", "latitude_deg", "longitude_deg", "first_slot", "last_slot"]
    station_table = session.createDataFrame(stations[station_columns])
    pairs = neighbour_pairs_table(session, stations, max(fill_radius_km, *NEIGHBOUR_RADII_KM))
    prediction_slots = prediction_rows.select("slot").distinct()
    statistics = window_statistics(add_probe_rows(readings, station_table, prediction_rows)).join(
        prediction_slots, on="slot", how="left_semi"
    )
    joined = (
        prediction_rows.select("station_id", "slot")
        .join(statistics, on=["station_id", "slot"], how="left")
        .join(neighbour_aggregates(statistics, pairs, fill_radius_km), on=["station_id", "slot"], how="left")
        .join(slot_aggregates(statistics), on="slot", how="left")
        .join(
            spark_functions.broadcast(station_table.select("station_id", "latitude_deg", "longitude_deg")),
            on="station_id",
        )
        .withColumn("prediction_time", spark_functions.timestamp_seconds(spark_functions.col("slot") * SLOT_SECONDS))
    )
    last_wet_slot = spark_functions.col("last_wet_slot")
    minutes_since_rain = spark_functions.coalesce(
        ((spark_functions.col("slot") - last_wet_slot) * MINUTES_PER_SLOT).cast("double"),
        spark_functions.lit(float(NO_RECENT_RAIN_MINUTES)),
    )
    features = joined.select(
        "*",
        *calendar_columns(),
        *station_sum_columns(),
        minutes_since_rain.alias("minutes_since_rain_station"),
        *neighbour_columns(),
    ).withColumn(AMOUNT_COLUMN, amount_column())
    return features.select(*FEATURE_TABLE_COLUMNS)
