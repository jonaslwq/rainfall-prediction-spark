"""Command line of model-evaluation: measure the prediction runs of model-training on one split.

Reads `<data root>/runs/<run name>/predictions.parquet` and `summary.json` of each run in `--prediction-runs` (one
model per run, lookup_table among them) and keeps the rows of `--split`. The step writes into `runs/<run name>/`:
    metrics.csv: brier (MLlib RegressionEvaluator, mse) and roc_auc (MLlib BinaryClassificationEvaluator) with rows and
        positives, per model, fold, slice value and threshold (measure_predictions).
    reliability.csv: the reliability bins at the 5 success thresholds (measure_predictions).
    skill_summary.csv: skill_vs_lookup per model and fold, and on the validation split the mean over the folds that
        every model outside climatology and lookup_table holds (summarise_skill).
    brier_difference_ranges.csv, test split only: the Brier difference with lookup_table and its range over 1,000 day
        resamples seeded with `--seed` (summarise_skill).
    summary.json: written first with exit_status `running` and the step fields change, prediction, seed and split. A
        validation run adds folds_in_mean (the folds of the mean rows, as text), model_metrics (skill_vs_lookup of
        fold mean per model) and primary_metric (the model with the highest value, among the models other than
        climatology and lookup_table when the run names one). Counts:
        prediction_rows per input run, and the rows of each written table.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas
import pandera.pandas as pandera

from src.config import (
    BRIER_DIFFERENCE_RANGES_FILE,
    EVALUATION_METRICS_FILE,
    PREDICTIONS_FILE,
    RELIABILITY_FILE,
    RUNS_LAYER,
    SKILL_SUMMARY_FILE,
    Configuration,
    load_configuration,
    resolve_data_root,
)
from src.model_evaluation.measure_predictions import RunMeasurements, measure_run
from src.model_evaluation.summarise_skill import (
    LOOKUP_MODEL,
    brier_difference_ranges,
    check_same_rows,
    model_metrics,
    skill_summary,
)
from src.rainfall_records.data_schemas import (
    BRIER_DIFFERENCE_RANGES_SCHEMA,
    EVALUATION_METRICS_SCHEMA,
    PREDICTION_SPLITS,
    RELIABILITY_SCHEMA,
    SKILL_SUMMARY_SCHEMA,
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

STEP = "model-evaluation"
INPUT_STEP = "model-training"
TEST_SPLIT = "test"
METRIC_KEY_COLUMNS = ["model_name", "fold", "split", "slice_name", "slice_value", "threshold_mm"]
METRIC_COLUMNS = [*METRIC_KEY_COLUMNS, "brier", "roc_auc", "rows", "positives"]
RELIABILITY_COLUMNS = ["model_name", "fold", "threshold_mm", "bin", "mean_probability", "observed_share", "rows"]

logger = logging.getLogger(__name__)


def parse_prediction_runs(text: str) -> list[str]:
    """Return the run names of a comma-separated list, each named once.

    Raises:
        argparse.ArgumentTypeError: When the list is empty or names a run twice.
    """
    runs = [item.strip().rstrip("/") for item in text.split(",") if item.strip()]
    if not runs or len(set(runs)) != len(runs):
        raise argparse.ArgumentTypeError(
            f"--prediction-runs {text!r} must name each run once, for example runs/smoke/training-gbt"
        )
    return runs


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the step."""
    parser = argparse.ArgumentParser(prog=f"run_rainfall.py {STEP}", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--prediction-runs",
        required=True,
        type=parse_prediction_runs,
        help="comma-separated model-training runs, one model each, lookup_table among them",
    )
    parser.add_argument("--split", required=True, choices=PREDICTION_SPLITS, help="split of the rows to measure")
    parser.add_argument("--seed", type=int, default=1, help="seed of the day resample of the test split (default: 1)")
    parser.add_argument("--change", required=True, help="what this run changes, written into summary.json")
    parser.add_argument("--prediction", required=True, help="the expected result, written into summary.json")
    parser.add_argument("--run-name", default=None, help="run folder name under runs/ (default: step and time)")
    add_common_arguments(parser)
    return parser


def single_value(summaries: dict[str, dict[str, object]], key: str) -> object:
    """Return the value of a summary key that every input run shares.

    Raises:
        ValueError: When the input runs hold different values.
    """
    values = {run: summary.get(key) for run, summary in summaries.items()}
    distinct = {repr(value) for value in values.values()}
    if len(distinct) != 1:
        raise ValueError(f"the prediction runs differ in {key}: {values}; name runs made from one feature run")
    return next(iter(values.values()))


def read_prediction_runs(
    data_root: Path, runs: list[str]
) -> tuple[dict[str, Path], dict[str, dict[str, object]], list[dict[str, str]]]:
    """Return the folder and summary of each prediction run, and the input_runs entries of the summary.

    Raises:
        FileNotFoundError: When a run folder or its summary.json does not exist.
        ValueError: When a run is not a successful model-training run, two runs hold one model, or no run holds
            lookup_table.
    """
    directories: dict[str, Path] = {}
    summaries: dict[str, dict[str, object]] = {}
    input_runs = []
    for run in runs:
        directory, summary, summary_sha256 = read_input_run(data_root, run, RUNS_LAYER)
        if summary.get("step") != INPUT_STEP:
            raise ValueError(f"input run {run} is a {summary.get('step')!r} run; name {INPUT_STEP} runs")
        directories[run] = directory
        summaries[run] = summary
        input_runs.append({"name": run, "summary_sha256": summary_sha256})
    model_names = [str(summary.get("model_name")) for summary in summaries.values()]
    if len(set(model_names)) != len(model_names):
        raise ValueError(f"the prediction runs hold the models {model_names}; name one run per model")
    if LOOKUP_MODEL not in model_names:
        raise ValueError(f"no {LOOKUP_MODEL} run among {runs}; skill_vs_lookup needs the {LOOKUP_MODEL} run")
    return directories, summaries, input_runs


def write_table(table: pandas.DataFrame, schema: pandera.DataFrameSchema, path: Path) -> int:
    """Validate a table against its schema, write it as CSV atomically, and return its rows.

    Raises:
        pandera.errors.SchemaErrors: When a row breaks the schema.
    """
    schema.validate(table, lazy=True)
    write_text_atomically(path, table.to_csv(index=False))
    return len(table)


def combine_measurements(measurements: list[RunMeasurements]) -> tuple[pandas.DataFrame, pandas.DataFrame]:
    """Return the metric and reliability rows of all runs in key order, with the contract column order."""
    metrics = pandas.concat([measured.metrics for measured in measurements], ignore_index=True)
    metrics = metrics[METRIC_COLUMNS].sort_values(METRIC_KEY_COLUMNS, kind="stable").reset_index(drop=True)
    metrics["roc_auc"] = metrics["roc_auc"].astype(float)
    reliability = pandas.concat([measured.reliability for measured in measurements], ignore_index=True)
    reliability = (
        reliability[RELIABILITY_COLUMNS]
        .sort_values(["model_name", "fold", "threshold_mm", "bin"], kind="stable")
        .reset_index(drop=True)
    )
    return metrics, reliability


def evaluate_predictions(args: argparse.Namespace, records: list[RunRecord]) -> None:
    """Measure each prediction run on the split, then write the 4 tables and the summary.

    Raises:
        FileNotFoundError: When an input run, its summary.json or its predictions.parquet does not exist.
        ValueError: When an input run is not a successful model-training run, the runs differ in their data or rows,
            a run holds no row of the split, or a table breaks its schema.
    """
    configuration: Configuration = load_configuration()
    data_root = resolve_data_root(args.data_root)
    directories, summaries, input_runs = read_prediction_runs(data_root, args.prediction_runs)
    data_version = input_data_version({"data_version": single_value(summaries, "data_version")})
    covered_days = input_covered_days_of_month(
        {"covered_days_of_month": single_value(summaries, "covered_days_of_month")}
    )
    sample = str(single_value(summaries, "sample") or "full")
    run_name = args.run_name or default_run_name(STEP)
    check_run_name(run_name)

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
        data_version=data_version,
        seeds={"seed": args.seed},
        sample=sample,
        covered_days_of_month=covered_days,
        step_fields={"change": args.change, "prediction": args.prediction, "seed": args.seed, "split": args.split},
    )
    records.append(record)
    record.write_summary("running")

    session = start_spark_session(configuration.spark, STEP)
    measurements = []
    for run, directory in directories.items():
        measured = measure_run(
            session, directory / PREDICTIONS_FILE, args.split, with_day_sums=args.split == TEST_SPLIT
        )
        if measured.model_name != summaries[run].get("model_name"):
            raise ValueError(
                f"{run} holds predictions of {measured.model_name} and a summary of {summaries[run].get('model_name')}"
            )
        measurements.append(measured)
    metrics, reliability = combine_measurements(measurements)
    check_same_rows(metrics)
    skill, folds_in_mean = skill_summary(metrics, args.split)

    counts: dict[str, object] = {
        "prediction_rows": {run: measured.rows for run, measured in zip(directories, measurements, strict=True)},
        "metric_rows": write_table(metrics, EVALUATION_METRICS_SCHEMA, run_directory / EVALUATION_METRICS_FILE),
        "reliability_rows": write_table(reliability, RELIABILITY_SCHEMA, run_directory / RELIABILITY_FILE),
        "skill_summary_rows": write_table(skill, SKILL_SUMMARY_SCHEMA, run_directory / SKILL_SUMMARY_FILE),
    }
    if args.split == TEST_SPLIT:
        day_sums = pandas.concat([measured.day_sums for measured in measurements], ignore_index=True)
        ranges = brier_difference_ranges(metrics, day_sums, args.seed)
        counts["resampled_days"] = int(day_sums["day"].nunique())
        counts["brier_difference_range_rows"] = write_table(
            ranges, BRIER_DIFFERENCE_RANGES_SCHEMA, run_directory / BRIER_DIFFERENCE_RANGES_FILE
        )
    else:
        entries, best = model_metrics(skill)
        record.step_fields |= {"folds_in_mean": folds_in_mean, "model_metrics": entries, "primary_metric": best}
        logger.info("skill_vs_lookup %s", {entry["model_name"]: entry["value"] for entry in entries})
    record.counts = counts
    logger.info("counts %s", counts)
    record.write_summary("success")
    logger.info("wrote %s", run_directory)


def main(argv: list[str] | None = None) -> int:
    """Run model-evaluation with command-line arguments and return the exit code."""
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose)
    return run_step_command(STEP, args.verbose, lambda records: evaluate_predictions(args, records))
