"""Command line of feature-building: the Task 2 feature table in gold from a silver cleaning run.

Reads `<data root>/<input run>/readings.parquet` and `stations.parquet`, checks both against their schemas, and
writes `gold/<run name>/` with feature_table.parquet (partitioned by year, one row per grid row of the input run,
columns of FEATURE_TABLE_SCHEMA), a copy of stations.parquet, then summary.json. The summary copies data_version,
sample and covered_days_of_month from the input run. Counts: rows_in (grid rows read), station_slots (feature rows
written), label_complete_rows (rows with an amount_next_30min_mm), null_feature_rows (rows with at least 1 null
feature), filled_window_values (per station window, the rows with present share 0 and a filled sum) and
rows_checked (rows that the schema check read).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from pyspark.sql import DataFrame
from pyspark.sql import functions as spark_functions

from src.config import (
    FEATURE_TABLE_FILE,
    GOLD_LAYER,
    READINGS_FILE,
    SILVER_LAYER,
    STATIONS_FILE,
    load_configuration,
    resolve_data_root,
)
from src.rainfall_records.data_schemas import (
    read_stations_parquet,
    validate_feature_table_parquet,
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
)
from src.rainfall_records.spark_session import start_spark_session
from src.rainfall_records.station_features import (
    AMOUNT_COLUMN,
    FEATURE_COLUMNS,
    STATION_WINDOWS,
    build_station_features,
    present_share_column,
    rain_sum_column,
)

STEP = "feature-building"

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the step."""
    parser = argparse.ArgumentParser(prog=f"run_rainfall.py {STEP}", description=__doc__.splitlines()[0])
    parser.add_argument("--input-run", required=True, help="silver cleaning run, for example silver/smoke/cleaning")
    parser.add_argument("--run-name", default=None, help="run folder name under gold/ (default: step and time)")
    add_common_arguments(parser)
    return parser


def copy_file_atomically(source: Path, destination: Path) -> None:
    """Copy a file to a temporary sibling of the destination, then move it onto the destination."""
    temporary_path = destination.with_name(f".{destination.name}.partial")
    temporary_path.write_bytes(source.read_bytes())
    temporary_path.replace(destination)


def count_feature_rows(features: DataFrame) -> dict[str, object]:
    """Return the row counts of a written feature table.

    Returns:
        station_slots, label_complete_rows, null_feature_rows, and filled_window_values with one count per station
        window (rows whose present share is 0 and whose scaled sum is not null).

    Raises:
        ValueError: When the count query returns no row.
    """
    any_null = spark_functions.lit(False)
    for name in FEATURE_COLUMNS:
        any_null = any_null | spark_functions.col(name).isNull()
    aggregates = [
        spark_functions.count(spark_functions.lit(1)).alias("station_slots"),
        spark_functions.count(AMOUNT_COLUMN).alias("label_complete_rows"),
        spark_functions.count(spark_functions.when(any_null, 1)).alias("null_feature_rows"),
    ]
    for window_name, _ in STATION_WINDOWS:
        empty_window = spark_functions.col(present_share_column(window_name)) == 0
        filled = empty_window & spark_functions.col(rain_sum_column(window_name)).isNotNull()
        aggregates.append(spark_functions.count(spark_functions.when(filled, 1)).alias(f"filled_{window_name}"))
    row = features.agg(*aggregates).first()
    if row is None:
        raise ValueError("the feature table count returned no row")
    return {
        "station_slots": int(row["station_slots"]),
        "label_complete_rows": int(row["label_complete_rows"]),
        "null_feature_rows": int(row["null_feature_rows"]),
        "filled_window_values": {window_name: int(row[f"filled_{window_name}"]) for window_name, _ in STATION_WINDOWS},
    }


def build_features(args: argparse.Namespace, records: list[RunRecord]) -> None:
    """Run the feature building: read the silver grid and write the feature table and the station table.

    Raises:
        FileNotFoundError: When the input run or its readings do not exist.
        ValueError: When the input run is not a successful silver run, the run folder exists, the feature table holds
            another number of rows than the grid, or the table breaks its schema.
    """
    configuration = load_configuration()
    data_root = resolve_data_root(args.data_root)
    input_directory, input_summary, input_summary_sha256 = read_input_run(data_root, args.input_run, SILVER_LAYER)
    covered_days_of_month = input_covered_days_of_month(input_summary)
    readings_path = input_directory / READINGS_FILE
    rows_in = validate_readings_parquet(readings_path)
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
    features = build_station_features(
        readings, stations, readings.select("station_id", "slot"), configuration.features.fill_radius_km
    )
    feature_table_path = run_directory / FEATURE_TABLE_FILE
    features.repartition("year").sortWithinPartitions("year", "station_id", "slot").write.partitionBy("year").parquet(
        str(feature_table_path)
    )
    copy_file_atomically(input_directory / STATIONS_FILE, run_directory / STATIONS_FILE)
    counts = count_feature_rows(session.read.parquet(str(feature_table_path)))
    if counts["station_slots"] != rows_in:
        raise ValueError(
            f"{feature_table_path} holds {counts['station_slots']} rows and the grid {rows_in}; every grid row must "
            "get one feature row"
        )
    rows_checked = validate_feature_table_parquet(feature_table_path)
    record.counts = {"rows_in": rows_in, **counts, "rows_checked": rows_checked}
    logger.info("counts %s", record.counts)
    record.write_summary("success")
    logger.info("wrote %s", run_directory)


def main(argv: list[str] | None = None) -> int:
    """Run feature-building with command-line arguments and return the exit code."""
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose)
    return run_step_command(STEP, args.verbose, lambda records: build_features(args, records))
