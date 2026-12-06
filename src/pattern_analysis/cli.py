"""Command line of pattern-analysis: Task 1 tables in gold from a silver cleaning run.

Reads `<data root>/<input run>/readings.parquet` and `stations.parquet`, checks both against their schemas, and
writes `gold/<run name>/task1/` with years.csv, month_by_year.csv, daily_cycle_by_season.csv,
station_maps_by_season.csv, windows_over_20mm.csv, rain_events.csv and exceedance_by_season.csv, then summary.json.
The summary copies data_version, sample and covered_days_of_month from the input run. Counts: rows_in (grid rows
read), present_slots, complete_75_stations, wet_slots, event_wet_slots, events, excluded_events, complete_windows,
heavy_windows and the rows of each table.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas

from src.config import (
    DAILY_CYCLE_BY_SEASON_TABLE_FILE,
    EXCEEDANCE_BY_SEASON_TABLE_FILE,
    GOLD_LAYER,
    MONTH_BY_YEAR_TABLE_FILE,
    RAIN_EVENTS_TABLE_FILE,
    READINGS_FILE,
    SILVER_LAYER,
    STATION_MAPS_BY_SEASON_TABLE_FILE,
    STATIONS_FILE,
    TASK1_DIRECTORY,
    WINDOWS_OVER_20MM_TABLE_FILE,
    YEARS_TABLE_FILE,
    load_configuration,
    resolve_data_root,
)
from src.pattern_analysis.build_event_tables import build_event_tables
from src.pattern_analysis.build_rate_tables import build_rate_tables
from src.rainfall_records.data_schemas import (
    DAILY_CYCLE_BY_SEASON_TABLE_SCHEMA,
    EXCEEDANCE_BY_SEASON_TABLE_SCHEMA,
    MONTH_BY_YEAR_TABLE_SCHEMA,
    RAIN_EVENTS_TABLE_SCHEMA,
    STATION_MAPS_BY_SEASON_TABLE_SCHEMA,
    WINDOWS_OVER_20MM_TABLE_SCHEMA,
    YEARS_TABLE_SCHEMA,
    partition_years,
    read_stations_parquet,
    validate_readings_parquet,
)
from src.rainfall_records.run_records import (
    RunRecord,
    add_common_arguments,
    check_run_name,
    configure_logging,
    default_run_name,
    describe_device,
    input_covered_days_of_month,
    input_data_version,
    prepare_run_directory,
    read_input_run,
    run_step_command,
    write_text_atomically,
)
from src.rainfall_records.spark_session import start_spark_session

STEP = "pattern-analysis"

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the step."""
    parser = argparse.ArgumentParser(prog=f"run_rainfall.py {STEP}", description=__doc__.splitlines()[0])
    parser.add_argument("--input-run", required=True, help="silver cleaning run, for example silver/smoke/cleaning")
    parser.add_argument("--run-name", default=None, help="run folder name under gold/ (default: step and time)")
    parser.add_argument(
        "--minimum-present-share",
        type=float,
        default=0.5,
        help="share of a cell's slots, 0 to 1, that a station must have present to enter the anomaly means",
    )
    add_common_arguments(parser)
    return parser


def write_table(table: pandas.DataFrame, path: Path) -> None:
    """Write a CSV table through a temporary sibling file."""
    write_text_atomically(path, table.to_csv(index=False))


def analyse_patterns(args: argparse.Namespace, records: list[RunRecord]) -> None:
    """Run the pattern analysis: read the silver grid and write the Task 1 tables.

    Raises:
        FileNotFoundError: When the input run or its readings do not exist.
        ValueError: When the minimum present share is outside 0 to 1, the input run is not a successful silver run,
            the run folder exists, or a table breaks its schema.
    """
    if not 0.0 <= args.minimum_present_share <= 1.0:
        raise ValueError(f"--minimum-present-share {args.minimum_present_share} must be from 0 to 1")
    configuration = load_configuration()
    data_root = resolve_data_root(args.data_root)
    input_directory, input_summary, input_summary_sha256 = read_input_run(data_root, args.input_run, SILVER_LAYER)
    covered_days_of_month = input_covered_days_of_month(input_summary)
    readings_path = input_directory / READINGS_FILE
    rows_in = validate_readings_parquet(readings_path)
    years = partition_years(readings_path, "readings-cleaning")
    stations = read_stations_parquet(input_directory / STATIONS_FILE)
    run_name = args.run_name or default_run_name(STEP)
    check_run_name(run_name)

    run_directory = prepare_run_directory(data_root, GOLD_LAYER, run_name)
    record = RunRecord(
        step=STEP,
        layer=GOLD_LAYER,
        run_name=run_name,
        run_directory=run_directory,
        arguments=vars(args),
        configuration=configuration.as_dictionary(),
        device=describe_device(configuration.spark.master),
        input_runs=[{"name": args.input_run, "summary_sha256": input_summary_sha256}],
        data_version=input_data_version(input_summary),
        sample=str(input_summary.get("sample", "full")),
        covered_days_of_month=covered_days_of_month,
    )
    records.append(record)

    session = start_spark_session(configuration.spark, STEP)
    readings = session.read.parquet(str(readings_path))
    rate_tables = build_rate_tables(readings, stations, years, covered_days_of_month, args.minimum_present_share)
    event_tables = build_event_tables(readings)
    tables = {
        YEARS_TABLE_FILE: YEARS_TABLE_SCHEMA.validate(rate_tables.years, lazy=True),
        MONTH_BY_YEAR_TABLE_FILE: MONTH_BY_YEAR_TABLE_SCHEMA.validate(rate_tables.month_by_year, lazy=True),
        DAILY_CYCLE_BY_SEASON_TABLE_FILE: DAILY_CYCLE_BY_SEASON_TABLE_SCHEMA.validate(
            rate_tables.daily_cycle_by_season, lazy=True
        ),
        STATION_MAPS_BY_SEASON_TABLE_FILE: STATION_MAPS_BY_SEASON_TABLE_SCHEMA.validate(
            rate_tables.station_maps_by_season, lazy=True
        ),
        WINDOWS_OVER_20MM_TABLE_FILE: WINDOWS_OVER_20MM_TABLE_SCHEMA.validate(
            event_tables.windows_over_20mm, lazy=True
        ),
        RAIN_EVENTS_TABLE_FILE: RAIN_EVENTS_TABLE_SCHEMA.validate(event_tables.rain_events, lazy=True),
        EXCEEDANCE_BY_SEASON_TABLE_FILE: EXCEEDANCE_BY_SEASON_TABLE_SCHEMA.validate(
            event_tables.exceedance_by_season, lazy=True
        ),
    }
    task1_directory = run_directory / TASK1_DIRECTORY
    task1_directory.mkdir()
    for file_name, table in tables.items():
        write_table(table, task1_directory / file_name)
    years_table = tables[YEARS_TABLE_FILE]
    record.counts = {
        "rows_in": rows_in,
        "present_slots": int(years_table.loc[years_table["panel"] == "all", "present_slots"].sum()),
        "complete_75_stations": len(rate_tables.complete_panel_stations),
        **event_tables.counts,
        **{f"{file_name.removesuffix('.csv')}_table_rows": len(table) for file_name, table in tables.items()},
    }
    logger.info("counts %s", record.counts)
    record.write_summary("success")
    logger.info("wrote %s", run_directory)


def main(argv: list[str] | None = None) -> int:
    """Run pattern-analysis with command-line arguments and return the exit code."""
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose)
    return run_step_command(STEP, args.verbose, lambda records: analyse_patterns(args, records))
