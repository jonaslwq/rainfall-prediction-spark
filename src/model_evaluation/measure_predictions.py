"""Brier score, ROC AUC, reliability bins and day sums of one prediction run, measured with Spark.

Reads `predictions.parquet` of a model-training run (columns of PREDICTION_COLUMNS) and keeps the rows of one split.
For each fold and evaluation threshold it measures these metrics on each slice of the rows:
    brier: the mean squared difference between the probability and the 0/1 label, from MLlib
        RegressionEvaluator(metricName="mse").
    roc_auc: the area under the ROC curve of the probability, from MLlib BinaryClassificationEvaluator
        (areaUnderROC, numBins=0, one curve point per distinct probability). It is None when the slice holds only
        label 0 or only label 1, because the evaluator then returns 0.0.
    rows, positives: the rows of the slice and the rows with label 1.
Slices: `all` at each of the 29 evaluation thresholds, and at the 5 success thresholds `dry_now` (true or false),
`season` (each monsoon season present) and `full_inputs` (true or false). A slice value with 0 rows gets no metric.

Reliability bins, at the 5 success thresholds: bin = floor(10 x probability), with probability 1.0 in bin 9. Each bin
gets the mean probability, the share of label 1 (observed_share) and its rows. A bin without rows is not written.

Day sums, for the day resample of the test split: the sum of squared errors and the rows per model, fold, threshold
and day (the Singapore-time date of the slot).
"""

from __future__ import annotations

import dataclasses
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas
from pyspark import StorageLevel
from pyspark.ml.evaluation import BinaryClassificationEvaluator, RegressionEvaluator
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as spark_functions
from pyspark.sql import types as spark_types

from src.rainfall_records.data_schemas import (
    PREDICTION_COLUMNS,
    PREDICTION_FOLDS,
    PREDICTION_MODEL_NAMES,
    RELIABILITY_BINS,
)
from src.rainfall_records.slot_arithmetic import SLOT_SECONDS
from src.rainfall_records.threshold_blend import EVALUATION_THRESHOLDS_MM, SUCCESS_THRESHOLDS_MM

logger = logging.getLogger(__name__)

# Each (fold, threshold) group of a run runs its evaluator jobs in its own thread. Spark runs the jobs of 8 groups at
# once, so the many small jobs of the slices keep the cores busy.
CONCURRENT_GROUPS = 8
COUNT_COLUMN = "rows"
POSITIVES_COLUMN = "positives"
DAY_COLUMN = "day"
SQUARED_ERROR_SUM_COLUMN = "squared_error_sum"
SLICE_COLUMNS = {"dry_now": "dry_now", "season": "season", "full_inputs": "full_inputs"}
ALL_SLICE = "all"
EXPECTED_COLUMN_TYPES = {
    "model_name": spark_types.StringType(),
    "fold": spark_types.StringType(),
    "split": spark_types.StringType(),
    "station_id": spark_types.StringType(),
    "slot": spark_types.LongType(),
    "season": spark_types.StringType(),
    "dry_now": spark_types.BooleanType(),
    "full_inputs": spark_types.BooleanType(),
    "threshold_mm": spark_types.DoubleType(),
    "probability": spark_types.DoubleType(),
    "label": spark_types.IntegerType(),
}
MEASURED_COLUMNS = (
    "model_name",
    "fold",
    "slot",
    "season",
    "dry_now",
    "full_inputs",
    "threshold_mm",
    "probability",
    "label",
)


@dataclasses.dataclass(frozen=True)
class RunMeasurements:
    """The measured tables of one prediction run on one split.

    metrics: brier, roc_auc, rows and positives per fold, slice value and threshold.
    reliability: one row per fold, success threshold and bin.
    day_sums: the sum of squared errors and the rows per fold, threshold and day.
    """

    model_name: str
    rows: int
    metrics: pandas.DataFrame
    reliability: pandas.DataFrame
    day_sums: pandas.DataFrame


def read_split_rows(session: SparkSession, predictions_path: Path, split: str) -> DataFrame:
    """Return the measured columns of the rows of one split of predictions.parquet.

    Raises:
        FileNotFoundError: When the file does not exist.
        ValueError: When a column of PREDICTION_COLUMNS is missing or has another type.
    """
    if not predictions_path.exists():
        raise FileNotFoundError(f"{predictions_path} does not exist; run model-training first")
    predictions = session.read.parquet(str(predictions_path))
    types = {field.name: field.dataType for field in predictions.schema.fields}
    wrong = {
        name: str(types.get(name)) for name in PREDICTION_COLUMNS if types.get(name) != EXPECTED_COLUMN_TYPES[name]
    }
    if wrong:
        raise ValueError(
            f"{predictions_path} has missing or mistyped columns {wrong}; rerun model-training to rewrite it"
        )
    return predictions.filter(spark_functions.col("split") == split).select(*MEASURED_COLUMNS)


def check_split_rows(rows: DataFrame, predictions_path: Path, split: str) -> tuple[str, int]:
    """Check the values of the split rows in one Spark job and return the model name and the row count.

    Raises:
        ValueError: When the split has no rows or more than one model name.
        ValueError: When a row has a null key, or a fold, threshold or model outside the contract.
        ValueError: When a probability lies outside 0 to 1 or a label is other than 0 or 1.
    """
    probability = spark_functions.col("probability")
    label = spark_functions.col("label")
    bad_conditions = {
        "null_keys": spark_functions.col("fold").isNull()
        | spark_functions.col("slot").isNull()
        | spark_functions.col("season").isNull()
        | spark_functions.col("dry_now").isNull()
        | spark_functions.col("full_inputs").isNull(),
        "bad_probability": probability.isNull()
        | spark_functions.isnan(probability)
        | (probability < 0.0)
        | (probability > 1.0),
        "bad_label": label.isNull() | ~label.isin(0, 1),
        "bad_threshold": ~spark_functions.col("threshold_mm").isin(*EVALUATION_THRESHOLDS_MM),
        "bad_fold": ~spark_functions.col("fold").isin(*PREDICTION_FOLDS),
        "bad_model": ~spark_functions.col("model_name").isin(*PREDICTION_MODEL_NAMES),
    }
    totals = rows.agg(
        spark_functions.count(spark_functions.lit(1)).alias("rows"),
        spark_functions.collect_set("model_name").alias("model_names"),
        *(
            spark_functions.count(spark_functions.when(condition, 1)).alias(name)
            for name, condition in bad_conditions.items()
        ),
    ).first()
    if totals is None or int(totals["rows"]) == 0:
        raise ValueError(f"{predictions_path} holds no rows of split {split}; name runs that scored the {split} split")
    bad_counts = {name: int(totals[name]) for name in bad_conditions if int(totals[name]) > 0}
    if bad_counts:
        raise ValueError(f"{predictions_path} has rows that break the predictions contract: {bad_counts}")
    model_names = sorted(totals["model_names"])
    if len(model_names) != 1:
        raise ValueError(f"{predictions_path} holds the models {model_names}; a prediction run holds one model")
    return model_names[0], int(totals["rows"])


def slice_names_at(threshold_mm: float) -> tuple[str, ...]:
    """Return the slice names measured at a threshold: all, and the 3 slices at a success threshold."""
    if threshold_mm in SUCCESS_THRESHOLDS_MM:
        return (ALL_SLICE, *SLICE_COLUMNS)
    return (ALL_SLICE,)


def count_slices(rows: DataFrame) -> pandas.DataFrame:
    """Return rows and positives per fold, threshold, slice name and slice value, from one Spark aggregate."""
    cells = pandas.DataFrame(
        rows.groupBy("fold", "threshold_mm", "dry_now", "full_inputs", "season")
        .agg(
            spark_functions.count(spark_functions.lit(1)).alias(COUNT_COLUMN),
            spark_functions.sum("label").cast("long").alias(POSITIVES_COLUMN),
        )
        .toPandas()
    )
    counted = []
    for (fold, threshold_mm), group in cells.groupby(["fold", "threshold_mm"]):
        for slice_name in slice_names_at(float(threshold_mm)):
            if slice_name == ALL_SLICE:
                values = pandas.Series(ALL_SLICE, index=group.index)
            elif slice_name == "season":
                values = group["season"].astype(str)
            else:
                values = group[SLICE_COLUMNS[slice_name]].map({True: "true", False: "false"})
            sums = group.groupby(values)[[COUNT_COLUMN, POSITIVES_COLUMN]].sum()
            counted += [
                {
                    "fold": str(fold),
                    "threshold_mm": float(threshold_mm),
                    "slice_name": slice_name,
                    "slice_value": str(slice_value),
                    COUNT_COLUMN: int(sums.loc[slice_value, COUNT_COLUMN]),
                    POSITIVES_COLUMN: int(sums.loc[slice_value, POSITIVES_COLUMN]),
                }
                for slice_value in sums.index
            ]
    return pandas.DataFrame(counted)


def slice_condition(slice_name: str, slice_value: str) -> Column:
    """Return the Spark condition that selects the rows of one slice value."""
    if slice_name == ALL_SLICE:
        return spark_functions.lit(True)
    column = spark_functions.col(SLICE_COLUMNS[slice_name])
    if slice_name == "season":
        return column == slice_value
    return column == (slice_value == "true")


def measure_group(rows: DataFrame, fold: str, threshold_mm: float, slice_counts: pandas.DataFrame) -> list[dict]:
    """Measure brier and roc_auc of each slice value of one fold and threshold with the MLlib evaluators.

    The group rows are cached for the evaluator jobs of its slices and released at the end.
    """
    group_rows = (
        rows.filter((spark_functions.col("fold") == fold) & (spark_functions.col("threshold_mm") == threshold_mm))
        .select("probability", "label", "dry_now", "full_inputs", "season")
        .persist(StorageLevel.MEMORY_AND_DISK)
    )
    # Evaluators are made per group, because the threads must not share the parameters of one evaluator.
    brier_evaluator = RegressionEvaluator(metricName="mse", labelCol="label", predictionCol="probability")
    # numBins=0 keeps every distinct probability as a curve point. The default of 1000 bins groups the sorted scores
    # within range partitions whose bounds come from a sample of shuffled rows, so the area changed by up to 0.0036
    # between two runs on the same rows. With numBins=0 only the order of the sum varies, by less than 1e-14.
    auc_evaluator = BinaryClassificationEvaluator(
        metricName="areaUnderROC", labelCol="label", rawPredictionCol="probability", numBins=0
    )
    measured = []
    try:
        for record in slice_counts.to_dict("records"):
            slice_rows = group_rows.filter(slice_condition(record["slice_name"], record["slice_value"]))
            one_class = record[POSITIVES_COLUMN] in (0, record[COUNT_COLUMN])
            measured.append(
                {
                    **record,
                    "brier": float(brier_evaluator.evaluate(slice_rows)),
                    "roc_auc": None if one_class else float(auc_evaluator.evaluate(slice_rows)),
                }
            )
    finally:
        group_rows.unpersist()
    return measured


def measure_metrics(rows: DataFrame, model_name: str, split: str) -> pandas.DataFrame:
    """Return the metric rows of one run: one per fold, slice value and threshold, in key order."""
    counts = count_slices(rows)
    groups = [
        (str(fold), float(threshold_mm), group.drop(columns=["fold", "threshold_mm"]))
        for (fold, threshold_mm), group in counts.groupby(["fold", "threshold_mm"])
    ]
    with ThreadPoolExecutor(max_workers=CONCURRENT_GROUPS) as executor:
        results = list(executor.map(lambda group: (group[0], group[1], measure_group(rows, *group)), groups))
    records = [
        {"model_name": model_name, "fold": fold, "split": split, "threshold_mm": threshold_mm, **record}
        for fold, threshold_mm, measured in results
        for record in measured
    ]
    return pandas.DataFrame(records)


def reliability_bin(probability: Column) -> Column:
    """Return the reliability bin of a probability: floor(10 x p), with p = 1.0 in the top bin 9."""
    return spark_functions.least(
        spark_functions.floor(probability * RELIABILITY_BINS), spark_functions.lit(RELIABILITY_BINS - 1)
    ).cast("long")


def measure_reliability(rows: DataFrame, model_name: str) -> pandas.DataFrame:
    """Return the reliability bins of one run at the 5 success thresholds."""
    reliability = pandas.DataFrame(
        rows.filter(spark_functions.col("threshold_mm").isin(*SUCCESS_THRESHOLDS_MM))
        .groupBy("fold", "threshold_mm", reliability_bin(spark_functions.col("probability")).alias("bin"))
        .agg(
            spark_functions.avg("probability").alias("mean_probability"),
            spark_functions.avg("label").alias("observed_share"),
            spark_functions.count(spark_functions.lit(1)).alias(COUNT_COLUMN),
        )
        .toPandas()
    )
    reliability.insert(0, "model_name", model_name)
    return reliability


def measure_day_sums(rows: DataFrame, model_name: str) -> pandas.DataFrame:
    """Return the sum of squared errors and the rows per fold, threshold and day of one run."""
    day = spark_functions.date_format(
        spark_functions.timestamp_seconds(spark_functions.col("slot") * SLOT_SECONDS), "yyyy-MM-dd"
    )
    squared_error = (spark_functions.col("probability") - spark_functions.col("label")) ** 2
    day_sums = pandas.DataFrame(
        rows.groupBy("fold", "threshold_mm", day.alias(DAY_COLUMN))
        .agg(
            spark_functions.sum(squared_error).alias(SQUARED_ERROR_SUM_COLUMN),
            spark_functions.count(spark_functions.lit(1)).alias(COUNT_COLUMN),
        )
        .toPandas()
    )
    day_sums.insert(0, "model_name", model_name)
    return day_sums


def measure_run(session: SparkSession, predictions_path: Path, split: str, *, with_day_sums: bool) -> RunMeasurements:
    """Read, check and measure the rows of one split of a prediction run.

    The split rows are cached while the step measures them and released at the end.

    Raises:
        FileNotFoundError: When predictions.parquet does not exist.
        ValueError: When the columns or values break the predictions contract, or the split has no rows.
    """
    rows = read_split_rows(session, predictions_path, split).persist(StorageLevel.MEMORY_AND_DISK)
    try:
        model_name, row_count = check_split_rows(rows, predictions_path, split)
        logger.info("%s: %d rows of split %s, model %s", predictions_path, row_count, split, model_name)
        metrics = measure_metrics(rows, model_name, split)
        reliability = measure_reliability(rows, model_name)
        day_sums = measure_day_sums(rows, model_name) if with_day_sums else pandas.DataFrame()
    finally:
        rows.unpersist()
    return RunMeasurements(model_name, row_count, metrics, reliability, day_sums)
