"""Command line of rain-prediction: P(rain in the next 30 minutes > T mm) for request rows, from a model bundle.

Inputs:
    --model-run: a model bundle of model-training --fold final. It is `models/<run name>` under the data root or the
        path of a bundle folder, for example model/ of the code archive. Every file of the bundle must match its
        SHA-256 in bundle.json.
    --readings-run: a silver cleaning run, for example silver/cleaning-full-blocked, with readings.parquet.
    --requests: a CSV file with a header and the columns station_id (a station of the bundle's stations.parquet),
        prediction_time (ISO 8601 with a UTC offset, for example 2024-03-03T15:00:00+08:00) and threshold_mm (0.2 to
        20 mm). Other columns are not read.

The prediction slot of a request is round(epoch seconds / 300) with halves rounded up, the slot rule of cleaning. A
time 150 s after a slot start gets the next slot, for example 12:02:30 gets the 12:05 slot. The step builds the 23
features of each request slot with station_features.build_station_features, the code of feature-building. It reads
the silver readings of slots s - 288 to s and the bundle's station table and fill radius. No feature reads slot s or a
later slot.

    A row with every feature present gets source `model`. The PipelineModel scores it at the 7 training thresholds.
        The bundle's isotonic maps, when it has them, map each score. The log-T blend and the running minimum then
        give P at the request threshold.
    A row with a null feature gets source `climatology`. A feature is null when no station has a present slot in its
        window. The bundle's climatology table for the station, month and hour gives P at the 7 training thresholds,
        and a cell without rows gives the training rate. The same blend gives P at the request threshold.

Outputs in `runs/<run name>/`:
    response.csv: the request columns station_id, prediction_time (as written in the request) and threshold_mm, then
        probability (0 to 1), source and model_name (feature_settings.json of the bundle), in request order. It is
        checked against prediction_response.PREDICTION_RESPONSE_SCHEMA.
    request_features.parquet: row_index (0 for the first request row), then the key columns and the 23 features of
        each request row.
    summary.json: input_runs names the readings run (with the SHA-256 of its summary.json) and the bundle (with the
        SHA-256 of its bundle.json). Step fields: model_run, model_name, requests, requests_sha256. Counts: requests,
        model_rows, climatology_rows, readings_rows_checked (rows of the validated readings years) and rows_checked.
A request row stops the step before it makes a run folder when the row has one of these faults:
    - an unknown station
    - a threshold outside 0.2 to 20 mm
    - a time without a UTC offset.
The message names the row: row 1 is the first row after the header.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import logging
import math
import zoneinfo
from pathlib import Path

import pandas
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as spark_functions

from src.config import (
    BUNDLE_MANIFEST_FILE,
    BUNDLE_MODEL_DIRECTORY,
    CLIMATOLOGY_FILE,
    FEATURE_SETTINGS_FILE,
    ISOTONIC_MAPS_DIRECTORY,
    READINGS_FILE,
    REQUEST_FEATURES_FILE,
    RESPONSE_FILE,
    RUNS_LAYER,
    SILVER_LAYER,
    STATIONS_FILE,
    load_configuration,
    resolve_data_root,
)
from src.rainfall_records.baseline_tables import (
    apply_climatology_table,
    read_climatology_file,
    with_threshold_index,
)
from src.rainfall_records.data_schemas import (
    PREDICTION_MODEL_NAMES,
    READINGS_SCHEMA,
    SESSION_TIME_ZONE,
    partition_years,
    read_readings_year,
    read_stations_parquet,
)
from src.rainfall_records.prediction_response import (
    CLIMATOLOGY_SOURCE,
    MODEL_SOURCE,
    PREDICTION_RESPONSE_SCHEMA,
)
from src.rainfall_records.run_records import (
    RunRecord,
    add_common_arguments,
    check_bundle_manifest,
    check_new_run_directory,
    check_run_name,
    configure_logging,
    default_run_name,
    describe_device,
    file_sha256,
    input_covered_days_of_month,
    input_data_version,
    prepare_run_directory,
    read_input_run,
    resolve_bundle_directory,
    run_step_command,
)
from src.rainfall_records.slot_arithmetic import SLOT_SECONDS, slot_from_epoch_seconds
from src.rainfall_records.spark_session import start_spark_session
from src.rainfall_records.station_features import (
    FEATURE_COLUMNS,
    KEY_COLUMNS,
    LONGEST_WINDOW_SLOTS,
    build_station_features,
)
from src.rainfall_records.threshold_blend import (
    MAXIMUM_THRESHOLD_MM,
    MINIMUM_THRESHOLD_MM,
    TRAINING_THRESHOLDS_MM,
    apply_isotonic_maps,
    blended_at_row_threshold,
    load_isotonic_maps,
    score_at_training_thresholds,
)

STEP = "rain-prediction"
INPUT_STEP = "readings-cleaning"
REQUEST_COLUMNS = ("station_id", "prediction_time", "threshold_mm")
ROW_INDEX_COLUMN = "row_index"

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the step."""
    parser = argparse.ArgumentParser(prog=f"run_rainfall.py {STEP}", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model-run", required=True, help="model bundle: models/<run name> under the data root, or a folder path"
    )
    parser.add_argument(
        "--readings-run", required=True, help="silver cleaning run, for example silver/cleaning-full-blocked"
    )
    parser.add_argument("--requests", required=True, help="request CSV: station_id, prediction_time, threshold_mm")
    parser.add_argument("--run-name", default=None, help="run folder name under runs/ (default: step and time)")
    add_common_arguments(parser)
    return parser


@dataclasses.dataclass(frozen=True)
class ModelBundle:
    """A checked model bundle.

    Attributes:
        directory: The bundle folder.
        model_name: The model name of feature_settings.json.
        fill_radius_km: The radius of the feature fill, in km.
        training_rates: The training rate at each training threshold, for a climatology cell without rows.
        has_isotonic_maps: True when the bundle holds isotonic_maps/.
        manifest_sha256: The SHA-256 of bundle.json.
    """

    directory: Path
    model_name: str
    fill_radius_km: float
    training_rates: tuple[float, ...]
    has_isotonic_maps: bool
    manifest_sha256: str


def check_bundle_settings(directory: Path, settings: dict[str, object], has_isotonic_maps: bool) -> None:
    """Refuse feature settings that another feature set, threshold list or model name made.

    Raises:
        ValueError: When a setting differs from this code, or the model name does not match the isotonic maps.
    """
    settings_path = directory / FEATURE_SETTINGS_FILE
    if settings.get("feature_columns") != list(FEATURE_COLUMNS):
        raise ValueError(f"{settings_path} lists other feature columns than this code builds; refit the bundle")
    if settings.get("training_thresholds_mm") != list(TRAINING_THRESHOLDS_MM):
        raise ValueError(f"{settings_path} lists other training thresholds than {TRAINING_THRESHOLDS_MM}")
    model_name = settings.get("model_name")
    if model_name not in PREDICTION_MODEL_NAMES:
        raise ValueError(f"{settings_path} names the model {model_name!r}, not one of {PREDICTION_MODEL_NAMES}")
    if str(model_name).endswith("_calibrated") != has_isotonic_maps:
        raise ValueError(
            f"{settings_path} names {model_name!r} and the bundle {'holds' if has_isotonic_maps else 'lacks'} "
            f"{ISOTONIC_MAPS_DIRECTORY}/; a calibrated model name must come with the maps"
        )
    rates = settings.get("training_rates")
    if not isinstance(rates, list) or len(rates) != len(TRAINING_THRESHOLDS_MM):
        raise ValueError(f"{settings_path} must list one training rate per training threshold")


def read_model_bundle(directory: Path) -> ModelBundle:
    """Check every bundle file against bundle.json and return the bundle's settings.

    Raises:
        FileNotFoundError: When bundle.json or feature_settings.json does not exist.
        ValueError: When a file differs from its SHA-256, a file is missing or unlisted, or a setting is wrong.
    """
    check_bundle_manifest(directory)
    settings = json.loads((directory / FEATURE_SETTINGS_FILE).read_text(encoding="utf-8"))
    has_isotonic_maps = (directory / ISOTONIC_MAPS_DIRECTORY).is_dir()
    check_bundle_settings(directory, settings, has_isotonic_maps)
    return ModelBundle(
        directory=directory,
        model_name=str(settings["model_name"]),
        fill_radius_km=float(settings["fill_radius_km"]),
        training_rates=tuple(float(rate) for rate in settings["training_rates"]),
        has_isotonic_maps=has_isotonic_maps,
        manifest_sha256=file_sha256(directory / BUNDLE_MANIFEST_FILE),
    )


def parse_request_row(position: int, values: dict[str, str], station_ids: set[str], path: Path) -> dict[str, object]:
    """Return one checked request row with its slot.

    Args:
        position: The row number, 1 for the first row after the header.
        values: The text of station_id, prediction_time and threshold_mm.
        station_ids: The stations of the bundle.
        path: The request file, for messages.

    Raises:
        ValueError: When the row has one of these faults:
            - the station is unknown
            - the time is not ISO 8601 with a UTC offset
            - the threshold is not a number from 0.2 to 20 mm.
    """
    where = f"request row {position} of {path}"
    station_id = values["station_id"].strip()
    if station_id not in station_ids:
        raise ValueError(
            f"{where}: station_id {station_id!r} is not in the bundle's station table; use a known station"
        )
    time_text = values["prediction_time"].strip()
    try:
        prediction_time = datetime.datetime.fromisoformat(time_text)
    except ValueError as error:
        raise ValueError(
            f"{where}: prediction_time {time_text!r} is not ISO 8601, for example 2024-03-03T15:00:00+08:00"
        ) from error
    if prediction_time.tzinfo is None:
        raise ValueError(f"{where}: prediction_time {time_text!r} has no UTC offset; add one, for example +08:00")
    try:
        threshold_mm = float(values["threshold_mm"])
    except ValueError as error:
        raise ValueError(f"{where}: threshold_mm {values['threshold_mm']!r} is not a number") from error
    if not (math.isfinite(threshold_mm) and MINIMUM_THRESHOLD_MM <= threshold_mm <= MAXIMUM_THRESHOLD_MM):
        raise ValueError(
            f"{where}: threshold_mm {values['threshold_mm'].strip()} lies outside {MINIMUM_THRESHOLD_MM:g} to "
            f"{MAXIMUM_THRESHOLD_MM:g} mm; choose a threshold in that range"
        )
    return {
        ROW_INDEX_COLUMN: position - 1,
        "station_id": station_id,
        "prediction_time": time_text,
        "threshold_mm": threshold_mm,
        "slot": slot_from_epoch_seconds(prediction_time.timestamp()),
    }


def read_requests(path: Path, station_ids: set[str]) -> pandas.DataFrame:
    """Read and check the request CSV.

    Returns:
        row_index, station_id, prediction_time (text), threshold_mm and slot, one row per request row in file order.

    Raises:
        FileNotFoundError: When the file does not exist.
        ValueError: When a column is missing, the file has no row, or a row breaks a rule of parse_request_row.
    """
    if not path.is_file():
        raise FileNotFoundError(f"request file {path} does not exist")
    table = pandas.read_csv(path, dtype=str, keep_default_na=False)
    missing = [name for name in REQUEST_COLUMNS if name not in table.columns]
    if missing:
        raise ValueError(f"request file {path} lacks the columns {missing}; write a header {','.join(REQUEST_COLUMNS)}")
    if table.empty:
        raise ValueError(f"request file {path} holds no request row")
    records = table[list(REQUEST_COLUMNS)].to_dict("records")
    rows = [parse_request_row(position, values, station_ids, path) for position, values in enumerate(records, start=1)]
    return pandas.DataFrame(rows)


def slot_year(slot: int) -> int:
    """Return the year of a slot in Singapore time."""
    return datetime.datetime.fromtimestamp(slot * SLOT_SECONDS, tz=zoneinfo.ZoneInfo(SESSION_TIME_ZONE)).year


def validate_window_years(readings_path: Path, first_slot: int, last_slot: int) -> int:
    """Validate the readings years that the request windows touch against READINGS_SCHEMA, one year at a time.

    Returns:
        The rows that the schema check read.

    Raises:
        FileNotFoundError: When readings.parquet holds no year partition.
        pandera.errors.SchemaErrors: When a year breaks the schema.
    """
    years = set(range(slot_year(first_slot), slot_year(last_slot) + 1)) & set(
        partition_years(readings_path, INPUT_STEP)
    )
    rows_checked = 0
    for year in sorted(years):
        readings = read_readings_year(readings_path, year)
        READINGS_SCHEMA.validate(readings, lazy=True)
        rows_checked += len(readings)
    return rows_checked


def build_request_features(
    session: SparkSession,
    readings_path: Path,
    stations: pandas.DataFrame,
    requests: pandas.DataFrame,
    fill_radius_km: float,
) -> DataFrame:
    """Return the request rows (row_index, threshold_mm) with the key columns and the 23 features of their slot.

    The readings of slots first request slot - 288 to last request slot, of the bundle's stations, enter the
    features. Windows end at slot s - 1, so these slots give the same features as the full grid.
    """
    first_slot = int(requests["slot"].min()) - LONGEST_WINDOW_SLOTS
    last_slot = int(requests["slot"].max())
    slot = spark_functions.col("slot")
    readings = (
        session.read.parquet(str(readings_path))
        .filter((slot >= first_slot) & (slot <= last_slot))
        .filter(spark_functions.col("station_id").isin(*stations["station_id"].tolist()))
    )
    request_rows = session.createDataFrame(requests[[ROW_INDEX_COLUMN, "station_id", "slot", "threshold_mm"]])
    features = build_station_features(
        readings, stations, request_rows.select("station_id", "slot").distinct(), fill_radius_km
    )
    joined = request_rows.join(features, on=["station_id", "slot"], how="left")
    return joined.select(ROW_INDEX_COLUMN, "threshold_mm", *KEY_COLUMNS, *FEATURE_COLUMNS)


def complete_features() -> spark_functions.Column:
    """Return a condition that holds when no feature of a row is null."""
    condition = spark_functions.lit(True)
    for name in FEATURE_COLUMNS:
        condition = condition & spark_functions.col(name).isNotNull()
    return condition


def predict_probabilities(
    session: SparkSession, bundle: ModelBundle, features: DataFrame, thresholds_mm: list[float]
) -> pandas.DataFrame:
    """Return row_index, probability and source of each request row.

    Raises:
        ValueError: When the isotonic maps of the bundle are not the 7 folders 0 to 6.
        pandera.errors.SchemaErrors: When the bundle's climatology table breaks its schema.
    """
    complete = complete_features()
    probability = blended_at_row_threshold(spark_functions.col("threshold_mm"), thresholds_mm)
    model_scores = score_at_training_thresholds(
        PipelineModel.load(str(bundle.directory / BUNDLE_MODEL_DIRECTORY)), features.filter(complete)
    )
    if bundle.has_isotonic_maps:
        model_scores = apply_isotonic_maps(model_scores, load_isotonic_maps(bundle.directory / ISOTONIC_MAPS_DIRECTORY))
    climatology = with_threshold_index(
        session.createDataFrame(read_climatology_file(bundle.directory / CLIMATOLOGY_FILE))
    )
    climatology_scores = apply_climatology_table(features.filter(~complete), climatology, bundle.training_rates)
    model_rows = model_scores.select(
        ROW_INDEX_COLUMN, probability.alias("probability"), spark_functions.lit(MODEL_SOURCE).alias("source")
    )
    climatology_rows = climatology_scores.select(
        ROW_INDEX_COLUMN, probability.alias("probability"), spark_functions.lit(CLIMATOLOGY_SOURCE).alias("source")
    )
    return model_rows.unionByName(climatology_rows).toPandas()


def write_response(
    run_directory: Path, requests: pandas.DataFrame, predictions: pandas.DataFrame, model_name: str
) -> pandas.DataFrame:
    """Write response.csv in request order after the check against PREDICTION_RESPONSE_SCHEMA and return it.

    Raises:
        ValueError: When a request row has no prediction or more than one.
        pandera.errors.SchemaErrors: When the response breaks the schema.
    """
    if sorted(predictions[ROW_INDEX_COLUMN]) != sorted(requests[ROW_INDEX_COLUMN]):
        raise ValueError(f"{len(predictions)} predictions for {len(requests)} request rows; each row needs one")
    merged = requests.merge(predictions, on=ROW_INDEX_COLUMN, how="left").sort_values(ROW_INDEX_COLUMN)
    response = merged[[*REQUEST_COLUMNS, "probability", "source"]].assign(model_name=model_name)
    response = PREDICTION_RESPONSE_SCHEMA.validate(response.reset_index(drop=True), lazy=True)
    response_path = run_directory / RESPONSE_FILE
    temporary_path = response_path.with_name(f".{RESPONSE_FILE}.partial")
    response.to_csv(temporary_path, index=False)
    temporary_path.replace(response_path)
    return response


def predict_requests(args: argparse.Namespace, records: list[RunRecord]) -> None:
    """Check the bundle and the requests, build the request features, predict and write the response.

    Raises:
        FileNotFoundError: When the bundle, the readings run, its readings or the request file does not exist.
        ValueError: When one of these holds:
            - the bundle differs from bundle.json
            - the readings run is not a successful silver run
            - a request row breaks a rule
            - the run folder exists.
    """
    configuration = load_configuration()
    data_root = resolve_data_root(args.data_root)
    bundle = read_model_bundle(resolve_bundle_directory(data_root, args.model_run))
    stations = read_stations_parquet(bundle.directory / STATIONS_FILE)
    readings_directory, readings_summary, readings_summary_sha256 = read_input_run(
        data_root, args.readings_run, SILVER_LAYER
    )
    if readings_summary.get("step") != INPUT_STEP:
        raise ValueError(f"readings run {args.readings_run} is a {readings_summary.get('step')!r} run")
    readings_path = readings_directory / READINGS_FILE
    requests_path = Path(args.requests)
    requests = read_requests(requests_path, set(stations["station_id"]))
    run_name = args.run_name or default_run_name(STEP)
    check_run_name(run_name)
    check_new_run_directory(data_root, RUNS_LAYER, run_name)

    run_directory = prepare_run_directory(data_root, RUNS_LAYER, run_name)
    record = RunRecord(
        step=STEP,
        layer=RUNS_LAYER,
        run_name=run_name,
        run_directory=run_directory,
        arguments=vars(args),
        configuration=configuration.as_dictionary(),
        device=describe_device(configuration.spark.master),
        input_runs=[
            {"name": args.readings_run, "summary_sha256": readings_summary_sha256},
            {"name": str(bundle.directory), "bundle_sha256": bundle.manifest_sha256},
        ],
        data_version=input_data_version(readings_summary),
        sample=str(readings_summary.get("sample", "full")),
        covered_days_of_month=input_covered_days_of_month(readings_summary),
        step_fields={
            "model_run": args.model_run,
            "model_name": bundle.model_name,
            "requests": str(requests_path),
            "requests_sha256": file_sha256(requests_path),
        },
    )
    records.append(record)

    readings_rows_checked = validate_window_years(
        readings_path, int(requests["slot"].min()) - LONGEST_WINDOW_SLOTS, int(requests["slot"].max())
    )
    session = start_spark_session(configuration.spark, STEP)
    features = build_request_features(session, readings_path, stations, requests, bundle.fill_radius_km).cache()
    features.orderBy(ROW_INDEX_COLUMN).coalesce(1).write.parquet(str(run_directory / REQUEST_FEATURES_FILE))
    predictions = predict_probabilities(session, bundle, features, sorted(set(requests["threshold_mm"])))
    response = write_response(run_directory, requests, predictions, bundle.model_name)
    sources = response["source"].value_counts()
    record.counts = {
        "requests": len(requests),
        "model_rows": int(sources.get(MODEL_SOURCE, 0)),
        "climatology_rows": int(sources.get(CLIMATOLOGY_SOURCE, 0)),
        "readings_rows_checked": readings_rows_checked,
        "rows_checked": len(response),
    }
    logger.info("counts %s", record.counts)
    record.write_summary("success")
    logger.info("wrote %s", run_directory)


def main(argv: list[str] | None = None) -> int:
    """Run rain-prediction with command-line arguments and return the exit code."""
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose)
    return run_step_command(STEP, args.verbose, lambda records: predict_requests(args, records))
