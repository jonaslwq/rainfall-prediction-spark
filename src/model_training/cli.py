"""Command line of model-training: fit one model per walk-forward fold and score the fold year.

Reads `<data root>/<input run>/feature_table.parquet` and `stations.parquet` of a gold feature-building run. Each fold
in `--folds` gets these 3 actions:
    1. Fit the `--model` on the label rows of the years before the fold year.
    2. Score the label rows of the fold year at the 7 training thresholds.
    3. Blend the scores to the 29 evaluation thresholds with the log-T blend and the running minimum.
The step writes `runs/<run name>/predictions.parquet` (columns of PREDICTIONS_SCHEMA, split
validation) and summary.json. For logistic_regression and gbt it also saves the PipelineModel of each fold in
`runs/<run name>/fold_models/<fold year>/`, and writes the scores at the 7 training thresholds of every fold into
`training_threshold_predictions.parquet` (columns of TRAINING_THRESHOLD_PREDICTION_COLUMNS). The blend reads that
file back, so each fold model scores the fold year once.

`--calibration-run runs/<fold run>` names an earlier logistic_regression or gbt run of the same `--model`, made from
the same `--input-run` with the same `--negative-fraction`. The step then fits no model and reads no feature row. For
each fold year Y in `--folds` it fits 7 isotonic maps (threshold_blend.fit_isotonic_maps) on the rows of
`training_threshold_predictions.parquet` of that run with a fold before Y. It applies them to the rows of fold Y of
that run, then blends to the 29 evaluation thresholds with the running minimum. A fold year without an earlier fold in
the calibration run is skipped and listed in skipped_folds. model_name is `<model>_calibrated`. For example, with
folds 2021, 2022 and 2023 in the calibration run, 2021 is skipped, 2022 uses maps fitted on 2021, and 2023 uses maps
fitted on 2021 and 2022.

`--negative-fraction` f (default 1.0) keeps a seeded share f of the training rows with amount at most 0.21 mm, before
the expansion to the training thresholds, with the weight 1 / f (split_fold_rows). Only logistic_regression and gbt
read the weights, so the baselines refuse a fraction below 1.

summary.json is written first with exit_status `running` and holds the step fields change, prediction (from
`--change` and `--prediction`), model_name, negative_fraction and seed from the start. When the run ends it adds
fit_seconds per fold, training_rows and training_positives per fold and training threshold (of the rows that the fit
reads, after the sampling), training_weights per fold, and fold_models (fold year to folder, for LR and GBT). It also
holds calibration_run (null without `--calibration-run`) and skipped_folds (fold years as text, empty without
calibration). Counts: rows_in (feature rows read), null_feature_rows (rows with at least 1 null feature), per fold the
counts of split_fold_rows plus prediction_rows, training_threshold_rows_checked (LR and GBT), and rows_checked
(prediction rows that the schema check read).
A calibration run holds these fields per fold:
    training_rows and training_positives: the rows and positives that fit the maps.
    fit_seconds: the seconds of the 7 map fits.
    calibration_map_folds: the earlier folds of the maps.
    counts: validation_label_rows (rows of fold Y in the calibration run) and prediction_rows.

`--fold final` fits the `--model` once on the label rows of 2017 to 2023, the fold `final`. It reads no 2024 row
unless `--score-test` is given. For logistic_regression and gbt it writes the model bundle `models/<run name>/`
(write_model_bundle), with the 7 isotonic maps when `--calibration-run` names a fold run. The maps are then fitted on
the rows of every fold of that run, and model_name is `<model>_calibrated`. summary.json holds model_run
(`models/<run name>`) and model_sha256 (the content of bundle.json). With `--calibration-run` it also holds
calibration_map_folds ({"final": the folds of the maps}), calibration_fit_seconds and calibration_rows (the rows and
positives per training threshold that fit the maps).

A baseline writes no bundle, so a final baseline run must have `--score-test`. `--score-test` scores the label rows
of 2024 with the final model and the maps, if any. It writes predictions.parquet with fold `final` and split `test`.
The counts of the final fold name the 2024 rows test_slots, test_label_rows and test_null_feature_rows.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import time
from functools import reduce
from pathlib import Path

import pandas
from pyspark import StorageLevel
from pyspark.ml.regression import IsotonicRegressionModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as spark_functions

from src.config import (
    FEATURE_TABLE_FILE,
    FOLD_MODELS_DIRECTORY,
    GOLD_LAYER,
    PREDICTIONS_FILE,
    RUNS_LAYER,
    STATIONS_FILE,
    TRAINING_THRESHOLD_PREDICTIONS_FILE,
    Configuration,
    load_configuration,
    resolve_data_root,
)
from src.model_training.fit_fold_models import (
    MODEL_FITTERS,
    WEIGHTED_MODELS,
    FittedFoldModel,
    FittedPipelineModel,
    FoldTrainingData,
    fit_climatology,
)
from src.model_training.split_fold_rows import (
    FINAL_FOLD,
    FOLD_YEARS,
    TEST_YEAR,
    FoldCounts,
    FoldRows,
    check_feature_table_columns,
    check_negative_fraction,
    complete_features,
    count_fold_rows,
    scored_rows_prefix,
    split_fold_rows,
)
from src.model_training.write_model_bundle import FinalModelBundle, prepare_final_directories, write_model_bundle
from src.rainfall_records.data_schemas import (
    CALIBRATED_MODEL_SOURCES,
    CALIBRATED_MODEL_SUFFIX,
    PREDICTION_COLUMNS,
    TRAINING_THRESHOLD_PREDICTION_COLUMNS,
    read_stations_parquet,
    validate_predictions_parquet,
    validate_training_threshold_predictions_parquet,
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
    STATION_WINDOWS,
    present_share_column,
)
from src.rainfall_records.threshold_blend import (
    EVALUATION_THRESHOLDS_MM,
    TRAINING_THRESHOLDS_MM,
    apply_isotonic_maps,
    expand_to_evaluation_grid,
    fit_isotonic_maps,
    format_threshold,
    label_column,
)

STEP = "model-training"
INPUT_STEP = "feature-building"
VALIDATION_SPLIT = "validation"
TEST_SPLIT = "test"
PREDICTION_KEY_COLUMNS = PREDICTION_COLUMNS[: PREDICTION_COLUMNS.index("threshold_mm")]

logger = logging.getLogger(__name__)


def parse_folds(text: str) -> list[int]:
    """Return the fold years of a comma-separated list, for example 2021,2022,2023.

    Raises:
        argparse.ArgumentTypeError: When an item is not one of FOLD_YEARS or is in the list twice.
    """
    items = [item.strip() for item in text.split(",") if item.strip()]
    folds = []
    for item in items:
        if not item.isdigit() or int(item) not in FOLD_YEARS:
            raise argparse.ArgumentTypeError(f"fold {item!r} is not one of {FOLD_YEARS}")
        folds.append(int(item))
    if not folds or len(set(folds)) != len(folds):
        raise argparse.ArgumentTypeError(f"--folds {text!r} must name each fold once, for example 2021,2022,2023")
    return sorted(folds)


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the step."""
    parser = argparse.ArgumentParser(prog=f"run_rainfall.py {STEP}", description=__doc__.splitlines()[0])
    parser.add_argument("--input-run", required=True, help="gold feature run, for example gold/smoke/features")
    parser.add_argument("--model", required=True, choices=list(MODEL_FITTERS), help="model to fit per fold")
    fold_choice = parser.add_mutually_exclusive_group()
    fold_choice.add_argument(
        "--folds",
        type=parse_folds,
        default=list(FOLD_YEARS),
        help="comma-separated fold years to validate (default: 2021,2022,2023)",
    )
    fold_choice.add_argument(
        "--fold",
        choices=[FINAL_FOLD],
        default=None,
        help="final: fit once on 2017 to 2023 and, for logistic_regression and gbt, write the bundle under models/",
    )
    parser.add_argument(
        "--score-test",
        action="store_true",
        help="with --fold final, score the 2024 label rows into predictions.parquet (split test)",
    )
    parser.add_argument("--change", required=True, help="what this run changes, written into summary.json")
    parser.add_argument("--prediction", required=True, help="the expected result, written into summary.json")
    parser.add_argument(
        "--negative-fraction",
        type=float,
        default=1.0,
        help="share of the training rows with amount at most 0.21 mm to keep, weighted 1 / share (default: 1.0)",
    )
    parser.add_argument(
        "--seed", type=int, default=1, help="seed of the negative sample and of the GBT subsample (default: 1)"
    )
    parser.add_argument(
        "--calibration-run",
        default=None,
        help="earlier fold run of the same --model, for example runs/smoke/training-gbt; fits isotonic maps per fold",
    )
    parser.add_argument("--run-name", default=None, help="run folder name under runs/ (default: step and time)")
    add_common_arguments(parser)
    return parser


def check_model_arguments(model_name: str, negative_fraction: float) -> None:
    """Refuse a negative fraction outside (0, 1], or below 1 for a model that does not read row weights.

    Raises:
        ValueError: When the fraction lies outside (0, 1], or lies below 1 for a baseline.
    """
    check_negative_fraction(negative_fraction)
    if negative_fraction < 1.0 and model_name not in WEIGHTED_MODELS:
        raise ValueError(
            f"--negative-fraction {negative_fraction} needs a model that reads row weights {WEIGHTED_MODELS}; "
            f"fit {model_name} with --negative-fraction 1.0"
        )


def check_final_arguments(args: argparse.Namespace) -> None:
    """Refuse `--score-test` without `--fold final`, and a final baseline run without `--score-test`.

    Raises:
        ValueError: When `--score-test` comes without `--fold final`, or a baseline final run, which writes no
            bundle, comes without `--score-test`.
    """
    if args.score_test and args.fold != FINAL_FOLD:
        raise ValueError("--score-test scores the test year with the final model; add --fold final")
    if args.fold == FINAL_FOLD and args.model not in WEIGHTED_MODELS and not args.score_test:
        raise ValueError(
            f"a final {args.model} run writes no model bundle, so it writes nothing without --score-test; "
            "add --score-test"
        )


def score_fold(
    fold_rows: FoldRows,
    fold_counts: FoldCounts,
    stations: pandas.DataFrame,
    configuration: Configuration,
    args: argparse.Namespace,
    run_directory: Path,
) -> tuple[DataFrame, float, str | None]:
    """Fit the model on the training rows of one fold and return its scores at the training thresholds.

    Returns:
        The validation label rows with the columns of TRAINING_THRESHOLD_PREDICTION_COLUMNS, the fit seconds, and
        the folder of the saved Spark model relative to the run folder (fold_models/<fold year>/), None for a
        baseline.
    """
    data = FoldTrainingData(
        training_label_rows=fold_rows.training_label_rows,
        training_slots=fold_rows.training_slots,
        stations=stations,
        training_rates=fold_counts.training_rates(),
        settings=configuration.training,
        seed=args.seed,
    )
    started = time.monotonic()
    model = MODEL_FITTERS[args.model](data)
    fit_seconds = round(time.monotonic() - started, 3)
    model_folder = None
    if isinstance(model, FittedPipelineModel):
        model_folder = f"{FOLD_MODELS_DIRECTORY}/{fold_rows.fold}"
        model.save(run_directory / model_folder)
    scored = score_label_rows(model, fold_rows, args.model, configuration.spark.shuffle_partitions)
    return scored, fit_seconds, model_folder


def score_label_rows(model: FittedFoldModel, fold_rows: FoldRows, model_name: str, partitions: int) -> DataFrame:
    """Return the scores of a fitted model on the label rows of the fold year at the training thresholds.

    Returns:
        The rows in the columns of TRAINING_THRESHOLD_PREDICTION_COLUMNS, with model_name and the fold of fold_rows.
    """
    full_inputs = reduce(
        lambda left, right: left & right,
        (spark_functions.col(present_share_column(window_name)) == 1.0 for window_name, _ in STATION_WINDOWS),
    )
    # feature-building writes one file per year, so the fold year arrives in 1 or 2 partitions. Spread over the
    # shuffle partitions, the 29-fold expansion runs on every core.
    label_rows = fold_rows.validation_label_rows.repartition(partitions)
    scored = (
        model.score(label_rows)
        .withColumn("model_name", spark_functions.lit(model_name))
        .withColumn("fold", spark_functions.lit(fold_rows.fold))
        .withColumn("dry_now", spark_functions.col("rain_sum_30min_station_mm") == 0.0)
        .withColumn("full_inputs", full_inputs)
    )
    return scored.select(*TRAINING_THRESHOLD_PREDICTION_COLUMNS)


def blend_scores(scores: DataFrame, split: str = VALIDATION_SPLIT) -> DataFrame:
    """Return the evaluation-grid rows (PREDICTION_COLUMNS, with the split) of the training-threshold scores."""
    with_split = scores.withColumn("split", spark_functions.lit(split))
    return expand_to_evaluation_grid(with_split, PREDICTION_KEY_COLUMNS, AMOUNT_COLUMN).select(*PREDICTION_COLUMNS)


def count_input_rows(features: DataFrame, path: str) -> dict[str, object]:
    """Return rows_in and null_feature_rows of the feature table.

    Raises:
        ValueError: When the count query returns no row.
    """
    totals = features.agg(
        spark_functions.count(spark_functions.lit(1)).alias("rows_in"),
        spark_functions.count(spark_functions.when(~complete_features(), 1)).alias("null_feature_rows"),
    ).first()
    if totals is None:
        raise ValueError(f"the row count of {path} returned no row")
    return {"rows_in": int(totals["rows_in"]), "null_feature_rows": int(totals["null_feature_rows"])}


def check_written_predictions(
    session: SparkSession, predictions_path: Path, fold_counts: dict[str, dict[str, int]]
) -> int:
    """Check the rows per fold and the schema of the written predictions, add prediction_rows to each fold's counts.

    Each fold must hold its scored label rows x 29 rows: validation_label_rows, or test_label_rows for the final fold.

    Returns:
        The rows that the schema check read.

    Raises:
        ValueError: When a fold holds other than its scored label rows x 29 rows.
        pandera.errors.SchemaErrors: When a row breaks the schema.
    """
    grouped = session.read.parquet(str(predictions_path)).groupBy("fold").count().collect()
    written = {str(row["fold"]): int(row["count"]) for row in grouped}
    for fold, fold_count in fold_counts.items():
        label_rows_key = f"{scored_rows_prefix(fold)}_label_rows"
        expected_rows = fold_count[label_rows_key] * len(EVALUATION_THRESHOLDS_MM)
        if written.get(fold, 0) != expected_rows:
            raise ValueError(
                f"{predictions_path} holds {written.get(fold, 0)} rows of fold {fold}, expected {expected_rows} "
                f"({label_rows_key} x evaluation thresholds)"
            )
        fold_count["prediction_rows"] = written[fold]
    return validate_predictions_parquet(predictions_path)


def train_folds(
    features: DataFrame,
    stations: pandas.DataFrame,
    configuration: Configuration,
    args: argparse.Namespace,
    run_directory: Path,
) -> tuple[list[DataFrame], dict[str, dict[str, int]], dict[str, object]]:
    """Fit and score each fold of `--folds`.

    Returns:
        The scores at the training thresholds of each fold (columns of TRAINING_THRESHOLD_PREDICTION_COLUMNS), the
        counts of each fold, and the summary fields fit_seconds, training_rows, training_positives,
        training_weights and fold_models, each keyed by fold.

    Raises:
        ValueError: When a fold has no training or validation label rows, or a training row leaks into the fold year.
    """
    fold_counts: dict[str, dict[str, int]] = {}
    fit_seconds: dict[str, float] = {}
    training_rows: dict[str, dict[str, int]] = {}
    training_positives: dict[str, dict[str, int]] = {}
    training_weights: dict[str, dict[str, dict[str, float | None]]] = {}
    fold_models: dict[str, str] = {}
    fold_scores = []
    for fold_year in args.folds:
        fold = str(fold_year)
        fold_rows = split_fold_rows(
            features,
            fold_year,
            negative_fraction=args.negative_fraction,
            seed=args.seed,
            partitions=configuration.spark.shuffle_partitions,
        )
        counted = count_fold_rows(fold_rows, configuration.spark.session_time_zone)
        scores, fit_seconds[fold], model_folder = score_fold(
            fold_rows, counted, stations, configuration, args, run_directory
        )
        # The scores read the fitted model and the validation rows only, so the cached training rows can go.
        fold_rows.release()
        fold_scores.append(scores)
        if model_folder is not None:
            fold_models[fold] = model_folder
        fold_counts[fold] = counted.counts
        training_rows[fold] = counted.training_rows
        training_positives[fold] = counted.training_positives
        training_weights[fold] = counted.training_weights
        logger.info("fold %d: %s, fit %.1f s", fold_year, counted.counts, fit_seconds[fold])
    step_fields: dict[str, object] = {
        "fit_seconds": fit_seconds,
        "training_rows": training_rows,
        "training_positives": training_positives,
        "training_weights": training_weights,
        "fold_models": fold_models,
    }
    return fold_scores, fold_counts, step_fields


def fit_fold_scores(
    session: SparkSession,
    feature_table_path: Path,
    stations: pandas.DataFrame,
    configuration: Configuration,
    args: argparse.Namespace,
    run_directory: Path,
) -> tuple[DataFrame, dict[str, object], dict[str, dict[str, int]], dict[str, object]]:
    """Fit and score each fold on the feature table and return the scores at the training thresholds of all folds.

    For logistic_regression and gbt the scores are written to training_threshold_predictions.parquet, checked against
    its schema and read back, so each fold model scores the fold year once.

    Returns:
        The scores (columns of TRAINING_THRESHOLD_PREDICTION_COLUMNS), the run counts, the counts of each fold and
        the summary fields of train_folds.

    Raises:
        ValueError: When the feature table lacks a column, a fold has no training or validation label rows, or a
            training row leaks into the fold year.
        pandera.errors.SchemaErrors: When a written score breaks its schema.
    """
    features = session.read.parquet(str(feature_table_path))
    check_feature_table_columns(features, str(feature_table_path))
    counts = count_input_rows(features, str(feature_table_path))
    fold_scores, fold_counts, fold_fields = train_folds(features, stations, configuration, args, run_directory)
    scores = reduce(DataFrame.unionByName, fold_scores)
    if args.model in WEIGHTED_MODELS:
        scores_path = run_directory / TRAINING_THRESHOLD_PREDICTIONS_FILE
        scores.write.parquet(str(scores_path))
        counts["training_threshold_rows_checked"] = validate_training_threshold_predictions_parquet(scores_path)
        # A small file arrives in few partitions. Spread over the shuffle partitions, the 29-fold expansion runs on
        # every core.
        scores = session.read.parquet(str(scores_path)).repartition(configuration.spark.shuffle_partitions)
    return scores, counts, fold_counts, fold_fields


@dataclasses.dataclass(frozen=True)
class CalibrationSource:
    """An earlier fold run whose scores at the training thresholds fit and receive the isotonic maps.

    Attributes:
        run: `runs/<run name>` of the fold run.
        scores_path: Its training_threshold_predictions.parquet.
        summary_sha256: The SHA-256 of its summary.json.
    """

    run: str
    scores_path: Path
    summary_sha256: str


def read_calibration_run(data_root: Path, args: argparse.Namespace, input_summary_sha256: str) -> CalibrationSource:
    """Return the run of `--calibration-run` after the checks that it matches this run.

    Raises:
        FileNotFoundError: When the run, its summary.json or its training_threshold_predictions.parquet does not
            exist.
        ValueError: When `--model` is a baseline, or the run is not a successful model-training run of `--model`
            made from `--input-run` with `--negative-fraction`.
    """
    if args.model not in CALIBRATED_MODEL_SOURCES:
        raise ValueError(f"--calibration-run needs --model in {CALIBRATED_MODEL_SOURCES}, not {args.model}")
    run = str(args.calibration_run).rstrip("/")
    directory, summary, summary_sha256 = read_input_run(data_root, run, RUNS_LAYER)
    if summary.get("step") != STEP:
        raise ValueError(f"calibration run {run} is a {summary.get('step')!r} run; name a {STEP} fold run")
    if summary.get("model_name") != args.model:
        raise ValueError(
            f"calibration run {run} holds model_name {summary.get('model_name')!r} and --model is {args.model!r}; "
            f"name a fold run of {args.model}"
        )
    input_runs = summary.get("input_runs")
    entries = input_runs if isinstance(input_runs, list) else []
    sources = [(entry.get("name"), entry.get("summary_sha256")) for entry in entries if isinstance(entry, dict)]
    if (args.input_run, input_summary_sha256) not in sources:
        raise ValueError(
            f"calibration run {run} was made from {[name for name, _ in sources]}, not from the summary of "
            f"--input-run {args.input_run}; name a fold run made from {args.input_run}"
        )
    if summary.get("negative_fraction") != args.negative_fraction:
        raise ValueError(
            f"calibration run {run} has negative_fraction {summary.get('negative_fraction')!r} and "
            f"--negative-fraction is {args.negative_fraction}; give the fraction of the calibration run"
        )
    scores_path = directory / TRAINING_THRESHOLD_PREDICTIONS_FILE
    if not scores_path.is_dir():
        raise FileNotFoundError(f"{scores_path} does not exist; name a {STEP} run of logistic_regression or gbt")
    return CalibrationSource(run=run, scores_path=scores_path, summary_sha256=summary_sha256)


def count_calibration_folds(scores: DataFrame, calibration: CalibrationSource, model_name: str) -> dict[str, int]:
    """Return the rows of each fold of the calibration scores.

    Raises:
        ValueError: When the scores hold another model than model_name.
    """
    grouped = scores.groupBy("fold", "model_name").count().collect()
    model_names = sorted({str(row["model_name"]) for row in grouped})
    if model_names != [model_name]:
        raise ValueError(f"{calibration.scores_path} holds the models {model_names}, expected only {model_name}")
    return {str(row["fold"]): int(row["count"]) for row in grouped}


def count_map_rows(map_rows: DataFrame, description: str) -> tuple[dict[str, int], dict[str, int]]:
    """Return the rows and the positives per training threshold of the rows that fit the isotonic maps.

    Raises:
        ValueError: When the count query returns no row.
    """
    amount = spark_functions.col(AMOUNT_COLUMN)
    totals = map_rows.agg(
        spark_functions.count(spark_functions.lit(1)).alias("rows"),
        *(
            spark_functions.count(spark_functions.when(label_column(amount, threshold_mm) == 1, 1)).alias(
                f"positives_{index}"
            )
            for index, threshold_mm in enumerate(TRAINING_THRESHOLDS_MM)
        ),
    ).first()
    if totals is None:
        raise ValueError(f"the row count of {description} returned no row")
    rows = {format_threshold(threshold_mm): int(totals["rows"]) for threshold_mm in TRAINING_THRESHOLDS_MM}
    positives = {
        format_threshold(threshold_mm): int(totals[f"positives_{index}"])
        for index, threshold_mm in enumerate(TRAINING_THRESHOLDS_MM)
    }
    return rows, positives


def calibrate_fold_scores(
    session: SparkSession, calibration: CalibrationSource, configuration: Configuration, args: argparse.Namespace
) -> tuple[DataFrame, dict[str, object], dict[str, dict[str, int]], dict[str, object]]:
    """Map the scores of each fold of `--folds` with isotonic maps fitted on the earlier folds of the calibration run.

    Returns:
        The mapped scores (columns of TRAINING_THRESHOLD_PREDICTION_COLUMNS, model_name `<model>_calibrated`), the
        run counts, the counts of each mapped fold, and the summary fields fit_seconds, training_rows,
        training_positives, calibration_map_folds and skipped_folds.

    Raises:
        ValueError: When the calibration run lacks a fold of `--folds`, holds another model, or no fold of
            `--folds` has an earlier fold in it.
        pandera.errors.SchemaErrors: When a row of the calibration scores breaks its schema.
    """
    rows_checked = validate_training_threshold_predictions_parquet(calibration.scores_path)
    scores = session.read.parquet(str(calibration.scores_path))
    rows_by_fold = count_calibration_folds(scores, calibration, args.model)
    missing = [str(fold_year) for fold_year in args.folds if str(fold_year) not in rows_by_fold]
    if missing:
        raise ValueError(
            f"calibration run {calibration.run} has no rows of the folds {missing} (it holds {sorted(rows_by_fold)}); "
            "choose --folds among them"
        )
    calibrated_name = f"{args.model}{CALIBRATED_MODEL_SUFFIX}"
    fold_column = spark_functions.col("fold")
    fold_scores: list[DataFrame] = []
    fold_counts: dict[str, dict[str, int]] = {}
    fit_seconds: dict[str, float] = {}
    training_rows: dict[str, dict[str, int]] = {}
    training_positives: dict[str, dict[str, int]] = {}
    map_folds: dict[str, list[str]] = {}
    skipped_folds: list[str] = []
    for fold_year in args.folds:
        fold = str(fold_year)
        earlier = sorted(other for other in rows_by_fold if int(other) < fold_year)
        if not earlier:
            skipped_folds.append(fold)
            logger.info("fold %s: no earlier fold in %s, skipped", fold, calibration.run)
            continue
        map_rows = scores.filter(fold_column.isin(*earlier))
        started = time.monotonic()
        maps = fit_isotonic_maps(map_rows, AMOUNT_COLUMN)
        fit_seconds[fold] = round(time.monotonic() - started, 3)
        training_rows[fold], training_positives[fold] = count_map_rows(map_rows, f"the folds {earlier}")
        mapped = apply_isotonic_maps(scores.filter(fold_column == fold), maps)
        fold_scores.append(mapped.withColumn("model_name", spark_functions.lit(calibrated_name)))
        fold_counts[fold] = {"validation_label_rows": rows_by_fold[fold]}
        map_folds[fold] = earlier
        logger.info("fold %s: maps from the folds %s, fit %.1f s", fold, earlier, fit_seconds[fold])
    if not fold_scores:
        raise ValueError(
            f"no fold of --folds {[str(fold_year) for fold_year in args.folds]} has an earlier fold in "
            f"{calibration.run} (it holds {sorted(rows_by_fold)}); add a later fold to --folds"
        )
    combined = reduce(DataFrame.unionByName, fold_scores).repartition(configuration.spark.shuffle_partitions)
    step_fields: dict[str, object] = {
        "fit_seconds": fit_seconds,
        "training_rows": training_rows,
        "training_positives": training_positives,
        "calibration_map_folds": map_folds,
        "skipped_folds": skipped_folds,
    }
    return combined, {"training_threshold_rows_checked": rows_checked}, fold_counts, step_fields


def fit_final_isotonic_maps(
    session: SparkSession, calibration: CalibrationSource, model_name: str
) -> tuple[tuple[IsotonicRegressionModel, ...], dict[str, object]]:
    """Fit the 7 isotonic maps of the final model on the rows of every fold of the calibration run.

    Returns:
        The maps in the order of the training thresholds, and the summary fields calibration_map_folds
        ({"final": the folds}), calibration_fit_seconds and calibration_rows (rows and positives per threshold).

    Raises:
        ValueError: When the calibration scores hold another model than model_name.
        pandera.errors.SchemaErrors: When a row of the calibration scores breaks its schema.
    """
    rows_checked = validate_training_threshold_predictions_parquet(calibration.scores_path)
    scores = session.read.parquet(str(calibration.scores_path))
    rows_by_fold = count_calibration_folds(scores, calibration, model_name)
    started = time.monotonic()
    maps = fit_isotonic_maps(scores, AMOUNT_COLUMN)
    fit_seconds = round(time.monotonic() - started, 3)
    rows, positives = count_map_rows(scores, f"the folds {sorted(rows_by_fold)} of {calibration.run}")
    logger.info("final maps from the folds %s of %s, fit %.1f s", sorted(rows_by_fold), calibration.run, fit_seconds)
    fields: dict[str, object] = {
        "calibration_map_folds": {FINAL_FOLD: sorted(rows_by_fold)},
        "calibration_fit_seconds": fit_seconds,
        "calibration_rows": {"rows": rows, "positives": positives, "rows_checked": rows_checked},
    }
    return maps, fields


def score_test_year(
    model: FittedFoldModel,
    fold_rows: FoldRows,
    maps: tuple[IsotonicRegressionModel, ...] | None,
    model_name: str,
    configuration: Configuration,
    predictions_path: Path,
) -> None:
    """Score the 2024 label rows with the final model and the maps, if any, and write the test predictions."""
    scores = score_label_rows(model, fold_rows, model_name, configuration.spark.shuffle_partitions)
    if maps is not None:
        scores = apply_isotonic_maps(scores, maps)
    # The 29 blended columns each read the 7 scores, so the scores are cached and the model scores each row once.
    cached = scores.persist(StorageLevel.MEMORY_AND_DISK)
    cached.count()
    blend_scores(cached, TEST_SPLIT).write.parquet(str(predictions_path))
    cached.unpersist()
    logger.info("wrote the test predictions %s", predictions_path)


@dataclasses.dataclass(frozen=True)
class FinalRunPaths:
    """The folders and inputs of a final run.

    Attributes:
        feature_table_path: feature_table.parquet of the input run.
        stations_path: stations.parquet of the input run.
        run_directory: runs/<run name>/.
        bundle_directory: models/<run name>/, or None for a baseline.
        model_run: `models/<run name>`, or None for a baseline.
    """

    feature_table_path: Path
    stations_path: Path
    run_directory: Path
    bundle_directory: Path | None
    model_run: str | None


def fit_final_model(
    session: SparkSession,
    paths: FinalRunPaths,
    stations: pandas.DataFrame,
    configuration: Configuration,
    args: argparse.Namespace,
    calibration: CalibrationSource | None,
) -> tuple[dict[str, object], dict[str, object]]:
    """Fit the model on 2017 to 2023, write the bundle and, with `--score-test`, the 2024 predictions.

    Returns:
        The run counts and the summary fields.

    Raises:
        ValueError: When the feature table lacks a column, the final fold has no training label row (or no 2024
            label row with `--score-test`), or a training row leaks into 2024.
        pandera.errors.SchemaErrors: When a written file breaks its schema.
    """
    features = session.read.parquet(str(paths.feature_table_path))
    check_feature_table_columns(features, str(paths.feature_table_path))
    counts = count_input_rows(features, str(paths.feature_table_path))
    fold_rows = split_fold_rows(
        features,
        TEST_YEAR,
        negative_fraction=args.negative_fraction,
        seed=args.seed,
        partitions=configuration.spark.shuffle_partitions,
    )
    counted = count_fold_rows(fold_rows, configuration.spark.session_time_zone, count_scored_rows=args.score_test)
    data = FoldTrainingData(
        training_label_rows=fold_rows.training_label_rows,
        training_slots=fold_rows.training_slots,
        stations=stations,
        training_rates=counted.training_rates(),
        settings=configuration.training,
        seed=args.seed,
    )
    started = time.monotonic()
    model = MODEL_FITTERS[args.model](data)
    fit_seconds = round(time.monotonic() - started, 3)
    logger.info("final fold: %s, fit %.1f s", counted.counts, fit_seconds)
    model_name = args.model
    step_fields: dict[str, object] = {
        "fit_seconds": {FINAL_FOLD: fit_seconds},
        "training_rows": {FINAL_FOLD: counted.training_rows},
        "training_positives": {FINAL_FOLD: counted.training_positives},
        "training_weights": {FINAL_FOLD: counted.training_weights},
    }
    maps = None
    if calibration is not None:
        maps, calibration_fields = fit_final_isotonic_maps(session, calibration, args.model)
        step_fields |= calibration_fields
        model_name = f"{args.model}{CALIBRATED_MODEL_SUFFIX}"
    if paths.bundle_directory is not None and isinstance(model, FittedPipelineModel):
        bundle = FinalModelBundle(
            model_name=model_name,
            maps=maps,
            calibration_run=calibration.run if calibration is not None else None,
            climatology=fit_climatology(data).table,
            training_rates=counted.training_rates(),
            stations_path=paths.stations_path,
        )
        step_fields["model_run"] = paths.model_run
        step_fields["model_sha256"] = write_model_bundle(paths.bundle_directory, model, bundle, configuration, args)
        logger.info("wrote the model bundle %s", paths.bundle_directory)
    fold_rows.release()
    if args.score_test:
        predictions_path = paths.run_directory / PREDICTIONS_FILE
        score_test_year(model, fold_rows, maps, model_name, configuration, predictions_path)
        fold_counts = {FINAL_FOLD: dict(counted.counts)}
        counts["rows_checked"] = check_written_predictions(session, predictions_path, fold_counts)
        counts["folds"] = fold_counts
    else:
        counts["folds"] = {FINAL_FOLD: counted.counts}
    return counts, step_fields


def write_fold_predictions(
    session: SparkSession,
    calibration: CalibrationSource | None,
    feature_table_path: Path,
    stations: pandas.DataFrame,
    configuration: Configuration,
    args: argparse.Namespace,
    run_directory: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    """Fit and score each fold, or map the scores of a calibration run, then blend, write and check the predictions.

    Returns:
        The run counts and the summary fields of the folds.

    Raises:
        ValueError: When a fold has no training or validation label rows, or the predictions break their row count.
        pandera.errors.SchemaErrors: When a written row breaks its schema.
    """
    if calibration is None:
        scores, counts, fold_counts, fold_fields = fit_fold_scores(
            session, feature_table_path, stations, configuration, args, run_directory
        )
    else:
        scores, counts, fold_counts, fold_fields = calibrate_fold_scores(session, calibration, configuration, args)
    predictions_path = run_directory / PREDICTIONS_FILE
    blend_scores(scores).write.parquet(str(predictions_path))
    rows_checked = check_written_predictions(session, predictions_path, fold_counts)
    return {**counts, "folds": fold_counts, "rows_checked": rows_checked}, fold_fields


def train_models(args: argparse.Namespace, records: list[RunRecord]) -> None:
    """Run the folds of `--folds`, or the final fit of `--fold final`, and write the summary.

    Raises:
        FileNotFoundError: When the input run, its feature table or its station table does not exist, or the
            calibration run or its scores do not exist.
        ValueError: When the input run is not a successful feature-building run or a run folder exists.
        ValueError: When the calibration run does not match `--model`, `--input-run` or `--negative-fraction`.
        ValueError: When `--score-test` comes without `--fold final`, or a final baseline run without it.
        ValueError: When a fold has no training or validation label rows.
        ValueError: When the predictions break their schema or their row count.
    """
    configuration: Configuration = load_configuration()
    check_model_arguments(args.model, args.negative_fraction)
    check_final_arguments(args)
    data_root = resolve_data_root(args.data_root)
    input_directory, input_summary, input_summary_sha256 = read_input_run(data_root, args.input_run, GOLD_LAYER)
    if input_summary.get("step") != INPUT_STEP:
        raise ValueError(f"input run {args.input_run} is a {input_summary.get('step')!r} run; name a {INPUT_STEP} run")
    feature_table_path = input_directory / FEATURE_TABLE_FILE
    if not feature_table_path.is_dir():
        raise FileNotFoundError(f"{feature_table_path} does not exist; run {INPUT_STEP} first")
    stations = read_stations_parquet(input_directory / STATIONS_FILE)
    input_runs = [{"name": args.input_run, "summary_sha256": input_summary_sha256}]
    model_name = args.model
    calibration = None
    if args.calibration_run is not None:
        calibration = read_calibration_run(data_root, args, input_summary_sha256)
        input_runs.append({"name": calibration.run, "summary_sha256": calibration.summary_sha256})
        model_name = f"{args.model}{CALIBRATED_MODEL_SUFFIX}"
    run_name = args.run_name or default_run_name(STEP)
    check_run_name(run_name)

    final_paths = None
    if args.fold == FINAL_FOLD:
        bundle_directory, model_run, run_directory = prepare_final_directories(data_root, run_name, args.model)
        final_paths = FinalRunPaths(
            feature_table_path, input_directory / STATIONS_FILE, run_directory, bundle_directory, model_run
        )
    else:
        run_directory = prepare_run_directory(data_root, RUNS_LAYER, run_name)
    record = RunRecord(
        step=STEP,
        layer=RUNS_LAYER,
        run_name=run_name,
        run_directory=run_directory,
        arguments=vars(args),
        configuration=configuration.as_dictionary(),
        device=describe_device(configuration.spark.master),
        input_runs=input_runs,
        data_version=input_data_version(input_summary),
        seeds={"seed": args.seed},
        sample=str(input_summary.get("sample", "full")),
        covered_days_of_month=input_covered_days_of_month(input_summary),
        step_fields={
            "change": args.change,
            "prediction": args.prediction,
            "model_name": model_name,
            "negative_fraction": args.negative_fraction,
            "seed": args.seed,
            "calibration_run": calibration.run if calibration is not None else None,
            "skipped_folds": [],
        },
    )
    records.append(record)
    record.write_summary("running")

    session = start_spark_session(configuration.spark, STEP)
    if final_paths is not None:
        record.counts, fields = fit_final_model(session, final_paths, stations, configuration, args, calibration)
    else:
        record.counts, fields = write_fold_predictions(
            session, calibration, feature_table_path, stations, configuration, args, run_directory
        )
    record.step_fields |= fields
    logger.info("counts %s", record.counts)
    record.write_summary("success")
    logger.info("wrote %s", run_directory)


def main(argv: list[str] | None = None) -> int:
    """Run model-training with command-line arguments and return the exit code."""
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose)
    return run_step_command(STEP, args.verbose, lambda records: train_models(args, records))
