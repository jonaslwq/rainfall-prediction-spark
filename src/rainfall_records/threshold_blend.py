"""Thresholds of the rain model, the label, the threshold expansion, the log-T blend and the running minimum.

A model scores each prediction row at the 7 training thresholds 0.2, 0.5, 1, 2, 5, 10 and 20 mm. The label at a
threshold T is 1 when the next-30-minute amount is above T + 0.01 mm, else 0, so a sum of 5 slots of 0.2 mm (which can
add up to 1.0000000000000002 in floating point) gives 0 at T = 1 mm.

The evaluation grid holds 29 values: 0.2 x 100^(k / 24) for k = 0 to 24, rounded to 9 decimals, plus 0.5, 1, 5 and
10 mm. Rounding makes the values 0.2, 2 and 20 mm exact.

The log-T blend gives P at a T between training thresholds T1 < T < T2 as (1 - w) P(T1) + w P(T2), with
w = ln(T / T1) / ln(T2 / T1). For example, T = 0.3 mm lies between 0.2 and 0.5 mm with w = 0.44. The running minimum
then sets P(T) to the minimum of P at the training thresholds at or below T and the blend, so P never rises with T.
On the evaluation grid, P(T) is also the minimum over the grid values at or below T, which changes no value in exact
arithmetic.

Column formats: a scored table holds one probability column per training threshold, named by
training_probability_column, in the order of TRAINING_THRESHOLDS_MM. `expand_to_evaluation_grid` turns it into one
row per evaluation threshold with threshold_mm, probability and label (int32).

A fitted Spark model sees T as the input column log_threshold_mm = ln(T). `score_at_training_thresholds` applies it
once per training threshold and keeps P(label 1) of each, with the same ln(T) values as the threshold expansion of the
fit (LOG_TRAINING_THRESHOLDS_MM).

Isotonic maps: `fit_isotonic_maps` fits one increasing MLlib IsotonicRegression per training threshold T. Each map
reads the probability column of T and the label at T of the same rows. MLlib pools rows with equal probabilities by
their mean label, interpolates linearly between the pooled points and gives the end values outside them. For example,
4 rows at 0.1 with labels 0, 0, 0, 1 and 4 rows at 0.5 with labels 0, 1, 1, 1 give the points (0.1, 0.25) and
(0.5, 0.75). This map gives 0.5 at 0.3 and 0.25 at 0.05. `apply_isotonic_maps` replaces each probability column by its
mapped value, before the blend.

`save_isotonic_maps` writes the 7 maps as MLlib model folders `<index>/` (0 to 6 in the order of
TRAINING_THRESHOLDS_MM), and `load_isotonic_maps` reads them back.

`blended_at_row_threshold` gives the blend and the running minimum at the threshold of each row, for request rows
with their own threshold.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from pathlib import Path

from pyspark.ml import Transformer
from pyspark.ml.functions import vector_to_array
from pyspark.ml.regression import IsotonicRegression, IsotonicRegressionModel
from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as spark_functions

TRAINING_THRESHOLDS_MM = (0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
LOG_TRAINING_THRESHOLDS_MM = tuple(math.log(threshold_mm) for threshold_mm in TRAINING_THRESHOLDS_MM)
LOG_THRESHOLD_COLUMN = "log_threshold_mm"
# The output column of a Spark classifier: a vector of P(label 0) and P(label 1).
CLASSIFIER_PROBABILITY_COLUMN = "probability"
SUCCESS_THRESHOLDS_MM = (0.2, 1.0, 5.0, 10.0, 20.0)
LABEL_TOLERANCE_MM = 0.01
MINIMUM_THRESHOLD_MM = TRAINING_THRESHOLDS_MM[0]
MAXIMUM_THRESHOLD_MM = TRAINING_THRESHOLDS_MM[-1]
LOG_GRID_STEPS = 24
LOG_GRID_RATIO = 100.0
GRID_DECIMALS = 9
EXTRA_GRID_VALUES_MM = (0.5, 1.0, 5.0, 10.0)
EVALUATION_THRESHOLDS_MM = tuple(
    sorted(
        {
            round(MINIMUM_THRESHOLD_MM * LOG_GRID_RATIO ** (step / LOG_GRID_STEPS), GRID_DECIMALS)
            for step in range(LOG_GRID_STEPS + 1)
        }
        | set(EXTRA_GRID_VALUES_MM)
    )
)
if len(EVALUATION_THRESHOLDS_MM) != 29 or not set(SUCCESS_THRESHOLDS_MM) <= set(EVALUATION_THRESHOLDS_MM):
    raise ValueError("the evaluation grid must hold 29 values, among them the 5 success thresholds")


def format_threshold(threshold_mm: float) -> str:
    """Return the short text of a threshold for summary keys, for example 0.2 or 10."""
    return f"{threshold_mm:g}"


def training_probability_column(threshold_index: int) -> str:
    """Return the name of the probability column of a training threshold, by its index in TRAINING_THRESHOLDS_MM."""
    return f"probability_training_threshold_{threshold_index}"


def label_column(amount_mm: Column, threshold_mm: Column | float) -> Column:
    """Return the int32 label: 1 when the amount is above the threshold + 0.01 mm, else 0, null for a null amount."""
    threshold = threshold_mm if isinstance(threshold_mm, Column) else spark_functions.lit(threshold_mm)
    return (amount_mm > threshold + LABEL_TOLERANCE_MM).cast("int")


def expand_to_training_thresholds(rows: DataFrame, amount_column: str) -> DataFrame:
    """Return each row once per training threshold, with the threshold and its label.

    Args:
        rows: Rows with a non-null amount column.
        amount_column: The name of the next-30-minute amount column, in mm.

    Returns:
        The input columns plus threshold_index (int, the index in TRAINING_THRESHOLDS_MM), threshold_mm,
        log_threshold_mm (ln T, from LOG_TRAINING_THRESHOLDS_MM) and label (int32), 7 rows per input row.
    """
    entries = spark_functions.array(
        *(
            spark_functions.struct(
                spark_functions.lit(index).alias("threshold_index"),
                spark_functions.lit(threshold_mm).alias("threshold_mm"),
                spark_functions.lit(log_threshold_mm).alias(LOG_THRESHOLD_COLUMN),
            )
            for index, (threshold_mm, log_threshold_mm) in enumerate(
                zip(TRAINING_THRESHOLDS_MM, LOG_TRAINING_THRESHOLDS_MM, strict=True)
            )
        )
    )
    expanded = rows.withColumn("threshold_entry", spark_functions.explode(entries))
    threshold = spark_functions.col("threshold_entry.threshold_mm")
    return (
        expanded.withColumn("threshold_index", spark_functions.col("threshold_entry.threshold_index"))
        .withColumn("threshold_mm", threshold)
        .withColumn(LOG_THRESHOLD_COLUMN, spark_functions.col(f"threshold_entry.{LOG_THRESHOLD_COLUMN}"))
        .withColumn("label", label_column(spark_functions.col(amount_column), threshold))
        .drop("threshold_entry")
    )


def score_at_training_thresholds(model: Transformer, rows: DataFrame) -> DataFrame:
    """Return the rows with P(label 1) of a fitted Spark model at each training threshold.

    Args:
        model: A fitted model (for example a PipelineModel) that reads log_threshold_mm and the feature columns and
            writes the column `probability`.
        rows: Rows with the feature columns and without log_threshold_mm, one row per station-slot.

    Returns:
        The input columns plus one probability column per training threshold (training_probability_column), in the
        order of TRAINING_THRESHOLDS_MM. The model's own output columns are dropped.

    Raises:
        ValueError: When the rows already hold log_threshold_mm.
    """
    if LOG_THRESHOLD_COLUMN in rows.columns:
        raise ValueError(f"the rows to score already hold {LOG_THRESHOLD_COLUMN}; pass rows of one station-slot each")
    scored = rows
    for index, log_threshold_mm in enumerate(LOG_TRAINING_THRESHOLDS_MM):
        transformed = model.transform(scored.withColumn(LOG_THRESHOLD_COLUMN, spark_functions.lit(log_threshold_mm)))
        probability = vector_to_array(spark_functions.col(CLASSIFIER_PROBABILITY_COLUMN))[1]
        scored = transformed.select(*scored.columns, probability.alias(training_probability_column(index)))
    return scored


def blend_weight(threshold_mm: float) -> tuple[int, int, float]:
    """Return the indices of the training thresholds around a threshold and the weight w of the upper one.

    At a training threshold both indices are its index and w is 0.

    Raises:
        ValueError: When the threshold lies outside 0.2 to 20 mm.
    """
    if not MINIMUM_THRESHOLD_MM <= threshold_mm <= MAXIMUM_THRESHOLD_MM:
        raise ValueError(
            f"threshold {threshold_mm} mm lies outside {MINIMUM_THRESHOLD_MM} to {MAXIMUM_THRESHOLD_MM} mm; "
            "choose a threshold in that range"
        )
    upper_index = bisect.bisect_left(TRAINING_THRESHOLDS_MM, threshold_mm)
    if TRAINING_THRESHOLDS_MM[upper_index] == threshold_mm:
        return upper_index, upper_index, 0.0
    lower_index = upper_index - 1
    lower_mm, upper_mm = TRAINING_THRESHOLDS_MM[lower_index], TRAINING_THRESHOLDS_MM[upper_index]
    return lower_index, upper_index, math.log(threshold_mm / lower_mm) / math.log(upper_mm / lower_mm)


def blended_probability_column(probabilities: Sequence[Column], threshold_mm: float) -> Column:
    """Return P at a threshold from P at the training thresholds: the log-T blend, then the running minimum.

    Args:
        probabilities: One column per training threshold, in the order of TRAINING_THRESHOLDS_MM.
        threshold_mm: A threshold from 0.2 to 20 mm.

    Raises:
        ValueError: When the threshold lies outside 0.2 to 20 mm or the probabilities are not 7 columns.
    """
    if len(probabilities) != len(TRAINING_THRESHOLDS_MM):
        raise ValueError(f"{len(probabilities)} probability columns given, one per training threshold expected")
    lower_index, upper_index, weight = blend_weight(threshold_mm)
    blend = probabilities[lower_index]
    if upper_index != lower_index:
        # P(T1) + w (P(T2) - P(T1)) equals (1 - w) P(T1) + w P(T2). In this form, rounding gives exactly P(T1) when
        # P(T2) = P(T1), and the value never rises with w.
        blend = probabilities[lower_index] + weight * (probabilities[upper_index] - probabilities[lower_index])
    candidates = [*probabilities[: lower_index + 1], blend]
    return spark_functions.least(*candidates)


def expand_to_evaluation_grid(scored: DataFrame, key_columns: Sequence[str], amount_column: str) -> DataFrame:
    """Return one row per scored row and evaluation threshold, with the blended probability and the label.

    Args:
        scored: Rows with the key columns, the amount column and the 7 columns of training_probability_column.
        key_columns: The columns to keep, in order.
        amount_column: The name of the next-30-minute amount column, in mm.

    Returns:
        The key columns, then threshold_mm, probability and label (int32), 29 rows per scored row.
    """
    probabilities = [
        spark_functions.col(training_probability_column(index)) for index in range(len(TRAINING_THRESHOLDS_MM))
    ]
    grid_columns = [f"grid_probability_{index}" for index in range(len(EVALUATION_THRESHOLDS_MM))]
    blended = scored.select(
        *key_columns,
        amount_column,
        *(
            blended_probability_column(probabilities, threshold_mm).alias(name)
            for name, threshold_mm in zip(grid_columns, EVALUATION_THRESHOLDS_MM, strict=True)
        ),
    )
    # The minimum over the grid values at or below T equals the blend in exact arithmetic. It removes a rise of one
    # unit in the last place that rounding can leave just below a training threshold.
    entries = spark_functions.array(
        *(
            spark_functions.struct(
                spark_functions.lit(threshold_mm).alias("threshold_mm"),
                spark_functions.least(*(spark_functions.col(name) for name in grid_columns[: index + 1])).alias(
                    "probability"
                )
                if index > 0
                else spark_functions.col(grid_columns[0]).alias("probability"),
            )
            for index, threshold_mm in enumerate(EVALUATION_THRESHOLDS_MM)
        )
    )
    expanded = blended.select(*key_columns, amount_column, spark_functions.explode(entries).alias("grid_entry"))
    threshold = spark_functions.col("grid_entry.threshold_mm")
    return expanded.select(
        *key_columns,
        threshold.alias("threshold_mm"),
        spark_functions.col("grid_entry.probability").alias("probability"),
        label_column(spark_functions.col(amount_column), threshold).alias("label"),
    )


ISOTONIC_INPUT_COLUMN = "isotonic_input"
ISOTONIC_LABEL_COLUMN = "isotonic_label"
ISOTONIC_OUTPUT_COLUMN = "isotonic_output"


def fit_isotonic_maps(rows: DataFrame, amount_column: str) -> tuple[IsotonicRegressionModel, ...]:
    """Fit one increasing isotonic map per training threshold, from the probability at T to the label at T.

    Args:
        rows: Rows with the amount column and the 7 columns of training_probability_column, no value null.
        amount_column: The name of the next-30-minute amount column, in mm.

    Returns:
        7 fitted maps in the order of TRAINING_THRESHOLDS_MM.
    """
    maps = []
    for index, threshold_mm in enumerate(TRAINING_THRESHOLDS_MM):
        labelled = rows.select(
            spark_functions.col(training_probability_column(index)).alias(ISOTONIC_INPUT_COLUMN),
            label_column(spark_functions.col(amount_column), threshold_mm).cast("double").alias(ISOTONIC_LABEL_COLUMN),
        )
        isotonic_regression = IsotonicRegression(
            featuresCol=ISOTONIC_INPUT_COLUMN,
            labelCol=ISOTONIC_LABEL_COLUMN,
            predictionCol=ISOTONIC_OUTPUT_COLUMN,
            isotonic=True,
        )
        maps.append(isotonic_regression.fit(labelled))
    return tuple(maps)


def apply_isotonic_maps(scored: DataFrame, maps: Sequence[IsotonicRegressionModel]) -> DataFrame:
    """Return the scored rows with each training probability column replaced by its mapped value.

    Args:
        scored: Rows with the 7 columns of training_probability_column.
        maps: One fitted map per training threshold, in the order of TRAINING_THRESHOLDS_MM.

    Raises:
        ValueError: When the maps are not 7.
    """
    if len(maps) != len(TRAINING_THRESHOLDS_MM):
        raise ValueError(f"{len(maps)} isotonic maps given, one per training threshold expected")
    mapped = scored
    for index, isotonic_map in enumerate(maps):
        column = training_probability_column(index)
        transformed = (
            isotonic_map.copy().setFeaturesCol(column).setPredictionCol(ISOTONIC_OUTPUT_COLUMN).transform(mapped)
        )
        # The map interpolates between labels of 0 and 1, and the clamp removes a rounding step outside 0 to 1.
        clamped = spark_functions.least(
            spark_functions.lit(1.0),
            spark_functions.greatest(spark_functions.lit(0.0), transformed[ISOTONIC_OUTPUT_COLUMN]),
        )
        mapped = transformed.withColumn(column, clamped).drop(ISOTONIC_OUTPUT_COLUMN)
    return mapped


def save_isotonic_maps(maps: Sequence[IsotonicRegressionModel], directory: Path) -> None:
    """Save the isotonic maps into `<directory>/<index>/`, index 0 to 6 in the order of TRAINING_THRESHOLDS_MM.

    Raises:
        ValueError: When the maps are not 7.
    """
    if len(maps) != len(TRAINING_THRESHOLDS_MM):
        raise ValueError(f"{len(maps)} isotonic maps given, one per training threshold expected")
    for index, isotonic_map in enumerate(maps):
        isotonic_map.write().save(str(directory / str(index)))


def load_isotonic_maps(directory: Path) -> tuple[IsotonicRegressionModel, ...]:
    """Load the isotonic maps of `<directory>/<index>/`, index 0 to 6 in the order of TRAINING_THRESHOLDS_MM.

    Raises:
        ValueError: When the folder does not hold exactly the 7 map folders 0 to 6.
    """
    expected = [str(index) for index in range(len(TRAINING_THRESHOLDS_MM))]
    folders = sorted(
        (child.name for child in directory.iterdir() if child.is_dir()), key=lambda name: (len(name), name)
    )
    if folders != expected:
        raise ValueError(f"{directory} holds the map folders {folders}, expected {expected}; refit the model bundle")
    return tuple(IsotonicRegressionModel.load(str(directory / name)) for name in expected)


def blended_at_row_threshold(threshold_mm: Column, thresholds_mm: Sequence[float]) -> Column:
    """Return P at the threshold of each row: the log-T blend and the running minimum of blended_probability_column.

    Args:
        threshold_mm: The column of the threshold of each row, in mm.
        thresholds_mm: Every threshold that the column holds, each from 0.2 to 20 mm. A row with another value gets
            null.

    Raises:
        ValueError: When a threshold lies outside 0.2 to 20 mm or the list is empty.
    """
    if not thresholds_mm:
        raise ValueError("no threshold given; pass the thresholds of the rows")
    probabilities = [
        spark_functions.col(training_probability_column(index)) for index in range(len(TRAINING_THRESHOLDS_MM))
    ]
    return spark_functions.coalesce(
        *(
            spark_functions.when(threshold_mm == float(value), blended_probability_column(probabilities, float(value)))
            for value in sorted(set(thresholds_mm))
        )
    )
