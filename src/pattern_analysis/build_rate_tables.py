"""Task 1 rate tables: wet-slot frequency, rain per wet slot, rain per day and station anomalies.

Input: the silver grid (station_id, slot_time, year, rain_mm null when missing), the station list, the years of the
grid and the days of month that the input run covers (None for every day). A present slot has a rain_mm value, and a
wet slot is a present slot with rain_mm > 0. Rates use present slots only, so a missing slot changes no denominator.

Measures of a cell (one table row): present_slots, wet_slots, wet_slot_share (wet / present), rain_per_wet_slot_mm
(rain / wet, null with 0 wet slots), mean_rain_mm_per_day (rain / present x 288) and stations (stations with a
present slot in the cell). A cell with 0 present slots is not written.

Station anomalies: a station's long-run wet-slot share and rain per wet slot come from all its present slots in the
grid. Its frequency ratio in a cell is its wet-slot share in the cell / its long-run share. Its intensity ratio is
the same ratio for rain per wet slot. The cell's slots for one station are the covered days of the grid years in the
cell, at 288 slots a day or 12 for a cell of one hour. A station enters the frequency mean when both hold:
    - its present slots in the cell are at least the minimum present share of the cell's slots
    - its long-run wet-slot share is above 0.
A station of the frequency mean also enters the intensity mean when it has a wet slot in the cell.
The columns frequency_anomaly and intensity_anomaly are the unweighted means of the ratios. The columns
anomaly_stations and intensity_anomaly_stations count the stations in each mean.

Tables (columns in the order of the schemas in data_schemas, rows sorted by their key columns):
    years: one row per panel and year. Panel all holds every station. Panel complete_75 holds the stations with
        present slots in at least 75% of the covered slots of each year from 2017 to 2024. Adds
        equivalent_annual_total_mm (rain / present x the slots of the calendar year).
    month_by_year: one row per year and month.
    daily_cycle_by_season: one row per monsoon season and hour of day (Singapore time).
    station_maps_by_season: one row per season (the 4 monsoon seasons and all) and station, with the station's
        latitude and longitude. Adds equivalent_annual_total_mm (mean_rain_mm_per_day x 365.25).
"""

from __future__ import annotations

import dataclasses
import datetime

import pandas
from pyspark.sql import DataFrame
from pyspark.sql import functions as spark_functions

from src.rainfall_records.data_schemas import ALL_SEASONS, FIRST_YEAR, LAST_YEAR, MEASURE_COLUMNS
from src.rainfall_records.slot_arithmetic import MONSOON_SEASON_BY_MONTH, SLOTS_PER_DAY, SLOTS_PER_HOUR, slots_in_year

COMPLETE_PANEL = "complete_75"
COMPLETE_PANEL_MINIMUM_SHARE = 0.75
DAYS_PER_YEAR = 365.25
SUM_COLUMNS = ["present_slots", "wet_slots", "total_mm"]


@dataclasses.dataclass(frozen=True)
class RateTables:
    """The 4 Task 1 rate tables and the stations of the complete_75 panel."""

    years: pandas.DataFrame
    month_by_year: pandas.DataFrame
    daily_cycle_by_season: pandas.DataFrame
    station_maps_by_season: pandas.DataFrame
    complete_panel_stations: tuple[str, ...]


def aggregate_station_cells(readings: DataFrame) -> pandas.DataFrame:
    """Return present slots, wet slots and rain by station, year, month and hour, with the monsoon season.

    Args:
        readings: The silver grid. Month and hour come from slot_time in the Spark session time zone.

    Returns:
        One row per station, year, month and hour with at least 1 present slot: station_id, year, month, hour,
        season, present_slots, wet_slots and total_mm.
    """
    present = readings.filter(spark_functions.col("rain_mm").isNotNull())
    station_cells: pandas.DataFrame = (
        present.groupBy(
            "station_id",
            "year",
            spark_functions.month("slot_time").alias("month"),
            spark_functions.hour("slot_time").alias("hour"),
        )
        .agg(
            spark_functions.count(spark_functions.lit(1)).alias("present_slots"),
            spark_functions.sum((spark_functions.col("rain_mm") > 0).cast("long")).alias("wet_slots"),
            spark_functions.sum("rain_mm").alias("total_mm"),
        )
        .toPandas()
    )
    for column in ("year", "month", "hour", "present_slots", "wet_slots"):
        station_cells[column] = station_cells[column].astype("int64")
    station_cells["season"] = station_cells["month"].map(MONSOON_SEASON_BY_MONTH)
    return station_cells


def build_covered_calendar(years: list[int], covered_days_of_month: list[int] | None) -> pandas.DataFrame:
    """Return one row per covered date of the years: year, month and season.

    Args:
        years: The calendar years.
        covered_days_of_month: The days of month that the input covers, or None for every day.
    """
    rows = []
    for year in years:
        date = datetime.date(year, 1, 1)
        while date.year == year:
            if covered_days_of_month is None or date.day in covered_days_of_month:
                rows.append((year, date.month, MONSOON_SEASON_BY_MONTH[date.month]))
            date += datetime.timedelta(days=1)
    return pandas.DataFrame(rows, columns=["year", "month", "season"])


def with_all_seasons(frame: pandas.DataFrame) -> pandas.DataFrame:
    """Return the rows of a frame with a season column, followed by a copy of every row with season all."""
    return pandas.concat([frame, frame.assign(season=ALL_SEASONS)], ignore_index=True)


def summarise_cells(
    station_cells: pandas.DataFrame,
    calendar: pandas.DataFrame,
    cell_keys: list[str],
    minimum_present_share: float,
) -> pandas.DataFrame:
    """Return the measures and station anomalies of each cell, one row per cell with a present slot.

    Args:
        station_cells: The output of aggregate_station_cells, for the stations of one panel.
        calendar: The covered dates with every calendar key of cell_keys (year, month or season).
        cell_keys: The columns that define a cell, from station_id, year, month, season and hour.
        minimum_present_share: The smallest share of the cell's slots that a station of the anomaly means has present.

    Returns:
        The cell keys, MEASURE_COLUMNS and total_mm.

    Raises:
        ValueError: When a present slot lies on a date outside the covered calendar.
    """
    long_run = station_cells.groupby("station_id")[SUM_COLUMNS].sum()
    long_run_share = long_run["wet_slots"] / long_run["present_slots"]
    long_run_rain_per_wet_slot = (long_run["total_mm"] / long_run["wet_slots"]).where(long_run["wet_slots"] > 0)

    station_keys = cell_keys if "station_id" in cell_keys else ["station_id", *cell_keys]
    per_station = station_cells.groupby(station_keys, as_index=False)[SUM_COLUMNS].sum()
    calendar_keys = [key for key in cell_keys if key not in ("station_id", "hour")]
    slots_per_covered_day = SLOTS_PER_HOUR if "hour" in cell_keys else SLOTS_PER_DAY
    if calendar_keys:
        covered_days = calendar.groupby(calendar_keys).size().rename("covered_days").reset_index()
        per_station = per_station.merge(covered_days, on=calendar_keys, how="left", validate="many_to_one")
    else:
        per_station["covered_days"] = len(calendar)
    if per_station["covered_days"].isna().any():
        raise ValueError(f"present slots lie outside the covered days of the input run, in cells by {cell_keys}")
    cell_slots = per_station["covered_days"] * slots_per_covered_day

    station_long_run_share = per_station["station_id"].map(long_run_share)
    station_long_run_rain_per_wet_slot = per_station["station_id"].map(long_run_rain_per_wet_slot)
    frequency_eligible = (per_station["present_slots"] >= minimum_present_share * cell_slots) & (
        station_long_run_share > 0
    )
    intensity_eligible = frequency_eligible & (per_station["wet_slots"] > 0)
    share = per_station["wet_slots"] / per_station["present_slots"]
    rain_per_wet_slot = per_station["total_mm"] / per_station["wet_slots"].where(per_station["wet_slots"] > 0)
    per_station["frequency_ratio"] = (share / station_long_run_share).where(frequency_eligible)
    per_station["intensity_ratio"] = (rain_per_wet_slot / station_long_run_rain_per_wet_slot).where(intensity_eligible)

    cells = per_station.groupby(cell_keys, as_index=False).agg(
        present_slots=("present_slots", "sum"),
        wet_slots=("wet_slots", "sum"),
        total_mm=("total_mm", "sum"),
        stations=("station_id", "nunique"),
        frequency_anomaly=("frequency_ratio", "mean"),
        anomaly_stations=("frequency_ratio", "count"),
        intensity_anomaly=("intensity_ratio", "mean"),
        intensity_anomaly_stations=("intensity_ratio", "count"),
    )
    cells["wet_slot_share"] = cells["wet_slots"] / cells["present_slots"]
    cells["rain_per_wet_slot_mm"] = cells["total_mm"] / cells["wet_slots"].where(cells["wet_slots"] > 0)
    cells["mean_rain_mm_per_day"] = cells["total_mm"] / cells["present_slots"] * SLOTS_PER_DAY
    for column in ("present_slots", "wet_slots"):
        cells[column] = cells[column].astype("int64")
    for column in ("stations", "anomaly_stations", "intensity_anomaly_stations"):
        cells[column] = cells[column].astype("int32")
    return cells[[*cell_keys, *MEASURE_COLUMNS, "total_mm"]]


def find_complete_panel_stations(
    station_cells: pandas.DataFrame, covered_days_of_month: list[int] | None
) -> tuple[str, ...]:
    """Return the stations with present slots in at least 75% of the covered slots of each year, 2017 to 2024."""
    study_years = list(range(FIRST_YEAR, LAST_YEAR + 1))
    covered_slots = (
        build_covered_calendar(study_years, covered_days_of_month).groupby("year").size().reindex(study_years)
        * SLOTS_PER_DAY
    )
    present_by_year = station_cells.pivot_table(
        index="station_id", columns="year", values="present_slots", aggfunc="sum", fill_value=0
    ).reindex(columns=study_years, fill_value=0)
    complete = (present_by_year >= COMPLETE_PANEL_MINIMUM_SHARE * covered_slots).all(axis=1)
    return tuple(sorted(present_by_year.index[complete]))


def build_years_table(
    station_cells: pandas.DataFrame,
    calendar: pandas.DataFrame,
    complete_panel_stations: tuple[str, ...],
    minimum_present_share: float,
) -> pandas.DataFrame:
    """Return the years table of panel all and, when it has stations, panel complete_75."""
    panels = [summarise_cells(station_cells, calendar, ["year"], minimum_present_share).assign(panel="all")]
    if complete_panel_stations:
        complete_cells = station_cells[station_cells["station_id"].isin(complete_panel_stations)]
        panels.append(
            summarise_cells(complete_cells, calendar, ["year"], minimum_present_share).assign(panel=COMPLETE_PANEL)
        )
    table = pandas.concat(panels, ignore_index=True)
    table["equivalent_annual_total_mm"] = (
        table["total_mm"] / table["present_slots"] * table["year"].map(slots_in_year)
    ).astype("float64")
    table = table.sort_values(["panel", "year"]).reset_index(drop=True)
    return table[["panel", "year", *MEASURE_COLUMNS, "equivalent_annual_total_mm"]]


def build_station_maps_table(
    station_cells: pandas.DataFrame,
    calendar: pandas.DataFrame,
    stations: pandas.DataFrame,
    minimum_present_share: float,
) -> pandas.DataFrame:
    """Return the station maps table: one row per station and season, the 4 monsoon seasons and all.

    Raises:
        ValueError: When a station of the grid is not in the station list.
    """
    cells = summarise_cells(
        with_all_seasons(station_cells), with_all_seasons(calendar), ["station_id", "season"], minimum_present_share
    )
    locations = stations[["station_id", "latitude_deg", "longitude_deg"]]
    table = cells.merge(locations, on="station_id", how="left", validate="many_to_one")
    if table["latitude_deg"].isna().any():
        unknown = sorted(table.loc[table["latitude_deg"].isna(), "station_id"].unique())
        raise ValueError(f"stations {unknown} of the grid are missing from stations.parquet; rerun readings-cleaning")
    table["equivalent_annual_total_mm"] = table["mean_rain_mm_per_day"] * DAYS_PER_YEAR
    table = table.sort_values(["season", "station_id"]).reset_index(drop=True)
    return table[
        ["station_id", "latitude_deg", "longitude_deg", "season", *MEASURE_COLUMNS, "equivalent_annual_total_mm"]
    ]


def build_rate_tables(
    readings: DataFrame,
    stations: pandas.DataFrame,
    years: list[int],
    covered_days_of_month: list[int] | None,
    minimum_present_share: float,
) -> RateTables:
    """Return the 4 Task 1 rate tables of a silver grid.

    Args:
        readings: The silver grid.
        stations: The validated station list, for the latitude and longitude of each station.
        years: The years of the grid.
        covered_days_of_month: The days of month that the grid covers, or None for every day.
        minimum_present_share: The smallest share of a cell's slots, 0 to 1, that a station of the anomaly means has
            present.

    Returns:
        The tables, without the helper column total_mm.

    Raises:
        ValueError: When a present slot lies outside the covered days, or a grid station has no location.
    """
    station_cells = aggregate_station_cells(readings)
    calendar = build_covered_calendar(years, covered_days_of_month)
    complete_panel_stations = find_complete_panel_stations(station_cells, covered_days_of_month)
    month_by_year = summarise_cells(station_cells, calendar, ["year", "month"], minimum_present_share)
    daily_cycle = summarise_cells(station_cells, calendar, ["season", "hour"], minimum_present_share)
    return RateTables(
        years=build_years_table(station_cells, calendar, complete_panel_stations, minimum_present_share),
        month_by_year=month_by_year.sort_values(["year", "month"]).reset_index(drop=True).drop(columns="total_mm"),
        daily_cycle_by_season=daily_cycle.sort_values(["season", "hour"])
        .reset_index(drop=True)
        .drop(columns="total_mm"),
        station_maps_by_season=build_station_maps_table(station_cells, calendar, stations, minimum_present_share),
        complete_panel_stations=complete_panel_stations,
    )
