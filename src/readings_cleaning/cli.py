"""Command line of readings-cleaning: bronze CSV files to the 5-minute grid in silver.

Reads every bronze file of `<data root>/bronze/` (or `--bronze-directory`) and writes `silver/<run name>/` with
readings.parquet (partitioned by year), stations.parquet, flagged_station_days.csv, blocked_station_weeks.csv and
summary.json. The bronze files are only read. The faulty-day rule applies at the 100 mm cut-off. The blocked-week
list applies only to the station-weeks of the `--apply-blocked-weeks` CSV, each a row of the list.

The counts of summary.json are rows_read, rows_read_by_file_year, rows_outside_sample (0 without a sample),
duplicate_slot, stations, flagged_days_100mm, flagged_days_50mm, blocked_weeks, faulty_day_readings,
blocked_week_readings (with `--apply-blocked-weeks` only), present_slots, grid_slots, absent_slots,
faulty_day_slots and blocked_week_slots. They satisfy rows_read = present_slots + duplicate_slot +
rows_outside_sample + faulty_day_readings + blocked_week_readings, and grid_slots = present_slots + absent_slots +
faulty_day_slots + blocked_week_slots.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import logging
from pathlib import Path

import pandas
import pyarrow
import pyarrow.parquet
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as spark_functions

from src.config import (
    BLOCKED_STATION_WEEKS_FILE,
    BRONZE_DIRECTORY_NAME,
    FLAGGED_STATION_DAYS_FILE,
    READINGS_FILE,
    SILVER_LAYER,
    STATIONS_FILE,
    CleaningSettings,
    load_configuration,
    resolve_data_root,
)
from src.rainfall_records.data_schemas import STATIONS_SCHEMA, validate_readings_parquet
from src.rainfall_records.run_records import (
    RunRecord,
    add_common_arguments,
    bronze_data_version,
    check_run_name,
    configure_logging,
    default_run_name,
    describe_device,
    prepare_run_directory,
    run_step_command,
)
from src.rainfall_records.spark_session import start_spark_session
from src.rainfall_records.station_distances import neighbour_pairs_table
from src.readings_cleaning.build_slot_grid import (
    build_station_grid,
    build_station_table,
    keep_latest_reading_per_slot,
    restrict_to_sample,
)
from src.readings_cleaning.flag_faulty_gauges import (
    add_calendar_columns,
    blocked_weeks_table,
    flag_station_days,
    flagged_days_table,
    list_blocked_weeks,
    read_approved_blocked_weeks,
    write_flag_table,
)
from src.readings_cleaning.read_bronze_readings import (
    count_rows_by_file_year,
    find_bronze_files,
    read_parsed_readings,
)

STEP = "readings-cleaning"
STATIONS_ARROW_SCHEMA = pyarrow.schema(
    [
        ("station_id", pyarrow.string()),
        ("station_name", pyarrow.string()),
        ("latitude_deg", pyarrow.float64()),
        ("longitude_deg", pyarrow.float64()),
        ("first_slot", pyarrow.int64()),
        ("last_slot", pyarrow.int64()),
        ("years", pyarrow.list_(pyarrow.int32())),
    ]
)

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the step."""
    parser = argparse.ArgumentParser(prog=f"run_rainfall.py {STEP}", description=__doc__.splitlines()[0])
    parser.add_argument("--bronze-directory", type=Path, default=None, help="folder of the bronze CSV files")
    parser.add_argument(
        "--sample",
        choices=("full", "smoke"),
        default="full",
        help="smoke keeps the stations and days of month of the [smoke] section of config.toml",
    )
    parser.add_argument(
        "--apply-blocked-weeks",
        type=Path,
        default=None,
        help="CSV of approved station-weeks (station_id, week_start), each a row of blocked_station_weeks.csv",
    )
    parser.add_argument("--run-name", default=None, help="run folder name under silver/ (default: step and time)")
    add_common_arguments(parser)
    return parser


def write_station_table(stations: pandas.DataFrame, path: Path) -> None:
    """Validate the station table and write it as one Parquet file through a temporary sibling."""
    STATIONS_SCHEMA.validate(stations, lazy=True)
    table = pyarrow.Table.from_pandas(stations, schema=STATIONS_ARROW_SCHEMA, preserve_index=False)
    temporary_path = path.with_name(f".{path.name}.partial")
    pyarrow.parquet.write_table(table, temporary_path)
    temporary_path.replace(path)


def read_checked_readings(session: SparkSession, bronze_files: list[Path]) -> tuple[DataFrame, dict[str, int]]:
    """Read and parse the bronze files, and return the parsed readings and the rows read per file year.

    Raises:
        ValueError: When a row does not parse or rounds to a slot outside the year of its file.
    """
    parsed = read_parsed_readings(session, bronze_files)
    by_file_year = count_rows_by_file_year(parsed)
    rows_unparsed = sum(counts["rows_unparsed"] for counts in by_file_year.values())
    rows_outside_file_year = sum(counts["rows_outside_file_year"] for counts in by_file_year.values())
    if rows_unparsed:
        raise ValueError(f"{rows_unparsed} bronze rows have a station, time, value or location that does not parse")
    if rows_outside_file_year:
        raise ValueError(f"{rows_outside_file_year} bronze rows round to a slot outside the year of their file")
    rows_read_by_file_year = {str(year): by_file_year[year]["rows_read"] for year in sorted(by_file_year)}
    return parsed.drop("parse_failed", "file_year"), rows_read_by_file_year


@dataclasses.dataclass(frozen=True)
class GaugeRuleResult:
    """The flagged lists, the Spark tables of applied station-days and station-weeks, and their counts."""

    flagged_days: pandas.DataFrame
    blocked_weeks: pandas.DataFrame
    applied_faulty_days: DataFrame
    applied_blocked_weeks: DataFrame | None
    counts: dict[str, int]


def apply_gauge_rules(
    session: SparkSession,
    readings: DataFrame,
    pairs: DataFrame,
    settings: CleaningSettings,
    approved: pandas.DataFrame | None,
) -> GaugeRuleResult:
    """Flag faulty station-days, list blocked station-weeks after the faulty-day rule, and mark the approved weeks.

    Args:
        session: The Spark session.
        readings: One reading per station and slot, with day and week_start.
        pairs: Neighbour pairs with station_id and neighbour_id.
        settings: The cleaning parameters.
        approved: The approved station-weeks, or None.

    Returns:
        The lists, the applied station-days and station-weeks, and the counts flagged_days_100mm,
        flagged_days_50mm, blocked_weeks, faulty_day_readings and blocked_week_readings.

    Raises:
        ValueError: When an approved station-week is not a row of the blocked list.
    """
    flagged_rows: pandas.DataFrame = (
        flag_station_days(readings, pairs, settings).orderBy("station_id", "day").toPandas()
    )
    applied_days = flagged_rows[flagged_rows["applied"].astype(bool)]
    applied_faulty_days = session.createDataFrame(
        list(zip(applied_days["station_id"], applied_days["day"], strict=True)), schema="station_id string, day date"
    )
    after_faulty_days = readings.join(
        spark_functions.broadcast(applied_faulty_days), on=["station_id", "day"], how="left_anti"
    )
    blocked_rows = list_blocked_weeks(after_faulty_days, pairs, settings).orderBy("station_id", "week_start").toPandas()
    blocked_weeks = blocked_weeks_table(blocked_rows, approved)
    applied_weeks = blocked_weeks[blocked_weeks["applied"]]
    applied_blocked_weeks = None
    if approved is not None:
        week_rows = [
            (station_id, datetime.date.fromisoformat(week_start))
            for station_id, week_start in zip(applied_weeks["station_id"], applied_weeks["week_start"], strict=True)
        ]
        applied_blocked_weeks = session.createDataFrame(week_rows, schema="station_id string, week_start date")
    flagged_days = flagged_days_table(flagged_rows)
    counts = {
        "flagged_days_100mm": int(flagged_days["flagged_at_100mm"].sum()),
        "flagged_days_50mm": int(flagged_days["flagged_at_50mm"].sum()),
        "blocked_weeks": len(blocked_weeks),
        "faulty_day_readings": int(applied_days["readings"].sum()),
        "blocked_week_readings": int(applied_weeks["present_slots"].sum()),
    }
    return GaugeRuleResult(flagged_days, blocked_weeks, applied_faulty_days, applied_blocked_weeks, counts)


def count_written_grid(session: SparkSession, readings_path: Path, present_slots: int) -> dict[str, int]:
    """Count the grid rows of the written readings.parquet per missing reason, check them, and validate the file.

    Raises:
        ValueError: When one of these pairs of counts differs:
            - the present slots of the grid and the readings kept
            - the grid slots and the present slots plus the slots of each missing reason
            - the rows that the schema check reads and the grid slots.
    """
    reason = spark_functions.col("missing_reason")
    # An aggregate without grouping columns returns exactly 1 row.
    grid_counts = (
        session.read.parquet(str(readings_path))
        .agg(
            spark_functions.count(spark_functions.lit(1)).alias("grid_slots"),
            spark_functions.count("rain_mm").alias("present_slots"),
            spark_functions.sum((reason == "absent").cast("long")).alias("absent_slots"),
            spark_functions.sum((reason == "faulty_day").cast("long")).alias("faulty_day_slots"),
            spark_functions.sum((reason == "blocked_week").cast("long")).alias("blocked_week_slots"),
        )
        .collect()[0]
    )
    counts = {
        name: int(grid_counts[name] or 0)
        for name in ("grid_slots", "absent_slots", "faulty_day_slots", "blocked_week_slots")
    }
    if int(grid_counts["present_slots"]) != present_slots:
        raise ValueError(f"grid holds {grid_counts['present_slots']} present slots, readings hold {present_slots}")
    missing_slots = counts["absent_slots"] + counts["faulty_day_slots"] + counts["blocked_week_slots"]
    if counts["grid_slots"] != present_slots + missing_slots:
        raise ValueError(f"grid slots {counts['grid_slots']} differ from {present_slots} present plus {missing_slots}")
    rows_checked = validate_readings_parquet(readings_path)
    if rows_checked != counts["grid_slots"]:
        raise ValueError(f"schema check read {rows_checked} rows, the grid holds {counts['grid_slots']}")
    return counts


def clean_readings(args: argparse.Namespace, records: list[RunRecord]) -> None:
    """Run the cleaning: read bronze, keep one reading per slot, apply the gauge rules, build the grid, write silver.

    Raises:
        FileNotFoundError: When the bronze folder holds no bronze file, or the approved weeks file does not exist.
        ValueError: When a row does not parse, a slot year differs from its file year, the run folder exists, an
            approved station-week is not in the blocked list, or a count does not add up.
    """
    configuration = load_configuration()
    data_root = resolve_data_root(args.data_root)
    bronze_directory = (args.bronze_directory or data_root / BRONZE_DIRECTORY_NAME).resolve()
    bronze_files = find_bronze_files(bronze_directory)
    run_name = args.run_name or default_run_name(STEP)
    check_run_name(run_name)
    approved = read_approved_blocked_weeks(args.apply_blocked_weeks) if args.apply_blocked_weeks else None
    smoke = args.sample == "smoke"
    days_of_month = configuration.smoke.days_of_month if smoke else None

    run_directory = prepare_run_directory(data_root, SILVER_LAYER, run_name)
    record = RunRecord(
        step=STEP,
        layer=SILVER_LAYER,
        run_name=run_name,
        run_directory=run_directory,
        arguments={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        configuration=configuration.as_dictionary(),
        device=describe_device(configuration.spark.master),
        data_version=bronze_data_version(bronze_files),
        sample=args.sample,
        covered_days_of_month=list(days_of_month) if days_of_month else None,
    )
    records.append(record)
    logger.info("reading %d bronze files from %s", len(bronze_files), bronze_directory)

    session = start_spark_session(configuration.spark, STEP)
    readings, rows_read_by_file_year = read_checked_readings(session, bronze_files)
    rows_read = sum(rows_read_by_file_year.values())
    if smoke:
        readings = restrict_to_sample(readings, configuration.smoke.stations, configuration.smoke.days_of_month)
    readings = readings.cache()
    rows_in_sample = readings.count()
    deduplicated = add_calendar_columns(keep_latest_reading_per_slot(readings)).cache()
    deduplicated_slots = deduplicated.count()
    stations = build_station_table(deduplicated).toPandas()
    write_station_table(stations, run_directory / STATIONS_FILE)

    pairs = (
        neighbour_pairs_table(session, stations, configuration.cleaning.neighbour_radius_km).drop("distance_km").cache()
    )
    gauge_rules = apply_gauge_rules(session, deduplicated, pairs, configuration.cleaning, approved)
    write_flag_table(gauge_rules.flagged_days, run_directory / FLAGGED_STATION_DAYS_FILE)
    write_flag_table(gauge_rules.blocked_weeks, run_directory / BLOCKED_STATION_WEEKS_FILE)

    readings_path = run_directory / READINGS_FILE
    grid = build_station_grid(
        deduplicated, days_of_month, gauge_rules.applied_faulty_days, gauge_rules.applied_blocked_weeks
    )
    grid.repartition("year").sortWithinPartitions("year", "station_id", "slot").write.partitionBy("year").parquet(
        str(readings_path)
    )

    rule_counts = dict(gauge_rules.counts)
    blocked_week_readings = rule_counts.pop("blocked_week_readings")
    present_slots = deduplicated_slots - rule_counts["faulty_day_readings"] - blocked_week_readings
    record.counts = {
        "rows_read": rows_read,
        "rows_read_by_file_year": rows_read_by_file_year,
        "rows_outside_sample": rows_read - rows_in_sample,
        "duplicate_slot": rows_in_sample - deduplicated_slots,
        "stations": len(stations),
        **rule_counts,
    }
    if approved is not None:
        record.counts["blocked_week_readings"] = blocked_week_readings
    record.counts["present_slots"] = present_slots
    record.counts.update(count_written_grid(session, readings_path, present_slots))
    logger.info("counts %s", record.counts)
    record.write_summary("success")
    logger.info("wrote %s", run_directory)


def main(argv: list[str] | None = None) -> int:
    """Run readings-cleaning with command-line arguments and return the exit code."""
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose)
    return run_step_command(STEP, args.verbose, lambda records: clean_readings(args, records))
