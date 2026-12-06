"""The rows of one walk-forward fold from the gold feature table, and their counts.

A fold validates one year (2021, 2022 or 2023) and trains on every earlier year in the feature table. A label row has
a non-null amount_next_30min_mm and no null feature. Rows with a null feature are dropped and counted. The feature
table gives a null amount to a row whose label window reaches into the next year. The counts check that no training
label row has slot + 6 at or after the first slot of the fold year. The training counts, the positives and this check
run on the training label rows that a fit reads, so a wrong year filter shows in the counts or stops the run.

Negative sampling: a negative row has amount_next_30min_mm at most 0.21 mm, so its label is 0 at every training
threshold. With a negative fraction f below 1, the training label rows keep each negative row when a uniform number
in [0, 1) from the hash of (seed, "training", station_id, slot) is below f, and every positive row. A kept negative
row has the weight 1 / f in the column training_weight, and every other row the weight 1.0. The hash gives each row
the same choice in every fold, in every run with the same seed and on any number of Spark workers. The training
label rows are hash-partitioned by station_id and slot, sorted within each partition and cached, so a seeded fit
reads the same rows in the same order in every run.

Counts of a fold:
    training_slots: the feature rows in the training years, label null or not.
    training_label_rows: the rows that the fit reads, after the sampling.
    training_negative_rows: the negative rows of training_label_rows.
    training_negative_rows_before_sampling, training_null_feature_rows, validation_slots, validation_label_rows and
        validation_null_feature_rows.
    For each training threshold: the training rows and the positives (label 1 at amount > T + 0.01 mm).
    training_weights: the lowest and highest weight of the negative rows and of the other rows.

The final fold, named `final`, trains on 2017 to 2023 and scores the test year 2024. Its counts name the 2024 rows
test_slots, test_label_rows and test_null_feature_rows. Without count_scored_rows, count_fold_rows reads no 2024 row
and gives no count of them.
"""

from __future__ import annotations

import dataclasses
import datetime
import zoneinfo

from pyspark import StorageLevel
from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as spark_functions

from src.rainfall_records.slot_arithmetic import SLOT_SECONDS
from src.rainfall_records.station_features import AMOUNT_COLUMN, AMOUNT_SLOTS, FEATURE_COLUMNS, FEATURE_TABLE_COLUMNS
from src.rainfall_records.threshold_blend import (
    MINIMUM_THRESHOLD_MM,
    TRAINING_THRESHOLDS_MM,
    format_threshold,
    label_column,
)

FOLD_YEARS = (2021, 2022, 2023)
# The final fold trains on every year before the test year and scores the test year.
FINAL_FOLD = "final"
TEST_YEAR = 2024
DOUBLE_COLUMNS = (AMOUNT_COLUMN, *FEATURE_COLUMNS)
WEIGHT_COLUMN = "training_weight"
SAMPLING_SPLIT = "training"
# A uniform number in [0, 1) takes the low 53 bits of a 64-bit hash, the precision of a double.
UNIFORM_BITS = 53


@dataclasses.dataclass(frozen=True)
class FoldRows:
    """The rows of one fold.

    Attributes:
        fold: The fold year as text, or `final` for the test year.
        fold_year: The year that the fold scores.
        training_feature_rows: The feature rows of the years before the fold year, label null or not.
        training_label_rows: The label rows of the years before the fold year that the fit reads: after the negative
            sampling, with training_weight, hash-partitioned, sorted and cached. Call release() after the fit.
        training_slots: station_id and training_slots, the feature rows of a station in the training years.
        validation_feature_rows: The feature rows of the fold year, label null or not.
        validation_label_rows: The label rows of the fold year.
    """

    fold: str
    fold_year: int
    training_feature_rows: DataFrame
    training_label_rows: DataFrame
    training_slots: DataFrame
    validation_feature_rows: DataFrame
    validation_label_rows: DataFrame

    def release(self) -> None:
        """Remove the cached training label rows from memory and disk."""
        self.training_label_rows.unpersist()


@dataclasses.dataclass(frozen=True)
class FoldCounts:
    """The row counts of one fold, the training rows and positives per training threshold, and the weights."""

    counts: dict[str, int]
    training_rows: dict[str, int]
    training_positives: dict[str, int]
    training_weights: dict[str, dict[str, float | None]]

    def training_rates(self) -> tuple[float, ...]:
        """Return the share of label 1 among the training label rows at each training threshold."""
        return tuple(
            self.training_positives[format_threshold(threshold_mm)] / self.training_rows[format_threshold(threshold_mm)]
            for threshold_mm in TRAINING_THRESHOLDS_MM
        )


def check_feature_table_columns(features: DataFrame, path: str) -> None:
    """Refuse a feature table without the columns of FEATURE_TABLE_COLUMNS or with a non-double amount or feature.

    Raises:
        ValueError: When a column is missing or has another type.
    """
    types = dict(features.dtypes)
    missing = [name for name in FEATURE_TABLE_COLUMNS if name not in types]
    if missing:
        raise ValueError(f"feature table {path} lacks the columns {missing}; rerun feature-building")
    wrong = {name: types[name] for name in DOUBLE_COLUMNS if types[name] != "double"}
    if wrong:
        raise ValueError(f"feature table {path} has non-double columns {wrong}; rerun feature-building")


def complete_features() -> Column:
    """Return a condition that holds when no feature of a row is null."""
    condition = spark_functions.lit(True)
    for name in FEATURE_COLUMNS:
        condition = condition & spark_functions.col(name).isNotNull()
    return condition


def label_row() -> Column:
    """Return a condition that holds for a label row: a non-null amount and no null feature."""
    return spark_functions.col(AMOUNT_COLUMN).isNotNull() & complete_features()


def negative_row() -> Column:
    """Return a condition that holds when the amount is at most 0.21 mm, so the label is 0 at every threshold."""
    return label_column(spark_functions.col(AMOUNT_COLUMN), MINIMUM_THRESHOLD_MM) == 0


def uniform_from_hash(seed: int) -> Column:
    """Return a number in [0, 1) per row from the hash of (seed, "training", station_id, slot)."""
    row_hash = spark_functions.xxhash64(
        spark_functions.lit(seed),
        spark_functions.lit(SAMPLING_SPLIT),
        spark_functions.col("station_id"),
        spark_functions.col("slot"),
    )
    return row_hash.bitwiseAND((1 << UNIFORM_BITS) - 1).cast("double") / float(1 << UNIFORM_BITS)


def check_negative_fraction(negative_fraction: float) -> None:
    """Refuse a negative fraction outside (0, 1].

    Raises:
        ValueError: When the fraction is not above 0 and at most 1.
    """
    if not 0.0 < negative_fraction <= 1.0:
        raise ValueError(f"negative fraction {negative_fraction} lies outside (0, 1]; choose a value such as 0.5")


def sample_training_rows(label_rows: DataFrame, negative_fraction: float, seed: int, partitions: int) -> DataFrame:
    """Return the label rows that a fit reads: sampled, weighted, hash-partitioned, sorted and cached.

    Args:
        label_rows: The training label rows of a fold.
        negative_fraction: The share of negative rows to keep, above 0 and at most 1.
        seed: The seed of the row choice.
        partitions: The number of hash partitions by station_id and slot.

    Raises:
        ValueError: When the negative fraction lies outside (0, 1].
    """
    check_negative_fraction(negative_fraction)
    negative = negative_row()
    kept = label_rows
    if negative_fraction < 1.0:
        kept = label_rows.filter(~negative | (uniform_from_hash(seed) < negative_fraction))
    weighted = kept.withColumn(
        WEIGHT_COLUMN,
        spark_functions.when(negative, spark_functions.lit(1.0 / negative_fraction)).otherwise(
            spark_functions.lit(1.0)
        ),
    )
    ordered = weighted.repartition(partitions, "station_id", "slot").sortWithinPartitions("station_id", "slot")
    return ordered.persist(StorageLevel.MEMORY_AND_DISK)


def first_slot_of_year(year: int, time_zone: str) -> int:
    """Return the slot of 1 January 00:00 of a year in a time zone."""
    start = datetime.datetime(year, 1, 1, tzinfo=zoneinfo.ZoneInfo(time_zone))
    return int(start.timestamp()) // SLOT_SECONDS


def split_fold_rows(
    features: DataFrame, fold_year: int, *, negative_fraction: float, seed: int, partitions: int
) -> FoldRows:
    """Return the training and validation rows of the fold that validates fold_year.

    Args:
        features: The gold feature table.
        fold_year: The year to validate, or TEST_YEAR for the final fold.
        negative_fraction: The share of negative training rows to keep (see sample_training_rows).
        seed: The seed of the row choice.
        partitions: The number of partitions of the training label rows.

    Raises:
        ValueError: When the fold year is not one of FOLD_YEARS or TEST_YEAR, or the negative fraction lies outside
            (0, 1].
    """
    if fold_year not in (*FOLD_YEARS, TEST_YEAR):
        raise ValueError(f"fold {fold_year} is not one of {FOLD_YEARS} or {TEST_YEAR}; choose --folds from these years")
    year = spark_functions.col("year")
    training = features.filter(year < fold_year)
    validation = features.filter(year == fold_year)
    return FoldRows(
        fold=FINAL_FOLD if fold_year == TEST_YEAR else str(fold_year),
        fold_year=fold_year,
        training_feature_rows=training,
        training_label_rows=sample_training_rows(training.filter(label_row()), negative_fraction, seed, partitions),
        training_slots=training.groupBy("station_id").agg(
            spark_functions.count(spark_functions.lit(1)).alias("training_slots")
        ),
        validation_feature_rows=validation,
        validation_label_rows=validation.filter(label_row()),
    )


def count_where(condition: Column, name: str) -> Column:
    """Return an aggregate that counts the rows where a condition holds."""
    return spark_functions.count(spark_functions.when(condition, 1)).alias(name)


def first_aggregate_row(rows: DataFrame, aggregates: list[Column], description: str) -> dict[str, object]:
    """Return the values of aggregates over rows, by aggregate name.

    Raises:
        ValueError: When the aggregate query returns no row.
    """
    row = rows.agg(*aggregates).first()
    if row is None:
        raise ValueError(f"the row count of {description} returned no row")
    return row.asDict()


def integer_values(values: dict[str, object]) -> dict[str, int]:
    """Return the count values of an aggregate row as integers, without the weight values."""
    return {name: int(str(value)) for name, value in values.items() if not name.startswith("weight_")}


def weight_value(values: dict[str, object], name: str) -> float | None:
    """Return a weight value of an aggregate row as a float, or None when no row has that kind."""
    value = values[name]
    return None if value is None else float(str(value))


def weight_aggregates() -> list[Column]:
    """Return the lowest and highest training_weight of the negative rows and of the other rows."""
    negative = negative_row()
    weight = spark_functions.col(WEIGHT_COLUMN)
    return [
        spark_functions.min(spark_functions.when(negative, weight)).alias("weight_negative_minimum"),
        spark_functions.max(spark_functions.when(negative, weight)).alias("weight_negative_maximum"),
        spark_functions.min(spark_functions.when(~negative, weight)).alias("weight_other_minimum"),
        spark_functions.max(spark_functions.when(~negative, weight)).alias("weight_other_maximum"),
    ]


def training_label_aggregates(fold_start_slot: int) -> list[Column]:
    """Return the aggregates of the training label rows: rows, leaked rows, negative rows, weights and positives.

    Args:
        fold_start_slot: The first slot of the fold year. A row leaks when slot + 6 is at or after it.
    """
    amount = spark_functions.col(AMOUNT_COLUMN)
    leaked = spark_functions.col("slot") + AMOUNT_SLOTS >= fold_start_slot
    return [
        spark_functions.count(spark_functions.lit(1)).alias("training_label_rows"),
        count_where(leaked, "leaked_training_rows"),
        count_where(negative_row(), "training_negative_rows"),
        *weight_aggregates(),
        *(
            count_where(label_column(amount, threshold_mm) == 1, f"positives_{index}")
            for index, threshold_mm in enumerate(TRAINING_THRESHOLDS_MM)
        ),
    ]


def scored_rows_prefix(fold: str) -> str:
    """Return the prefix of the counts of the scored rows of a fold: `test` for the final fold, else `validation`."""
    return "test" if fold == FINAL_FOLD else "validation"


def feature_row_counts(fold_rows: FoldRows, count_scored_rows: bool) -> tuple[dict[str, int], dict[str, int]]:
    """Return the counts of the training and of the scored feature rows of a fold, one aggregate each.

    The scored counts are named `<prefix>_slots`, `<prefix>_null_feature_rows` and `<prefix>_label_rows`, with the
    prefix of scored_rows_prefix. Without count_scored_rows they are empty and no scored row is read.

    Raises:
        ValueError: When an aggregate query returns no row.
    """
    incomplete = ~complete_features()
    training = integer_values(
        first_aggregate_row(
            fold_rows.training_feature_rows,
            [
                spark_functions.count(spark_functions.lit(1)).alias("training_slots"),
                count_where(incomplete, "training_null_feature_rows"),
                count_where(label_row() & negative_row(), "training_negative_rows_before_sampling"),
            ],
            f"the training rows of fold {fold_rows.fold}",
        )
    )
    if not count_scored_rows:
        return training, {}
    prefix = scored_rows_prefix(fold_rows.fold)
    scored = integer_values(
        first_aggregate_row(
            fold_rows.validation_feature_rows,
            [
                spark_functions.count(spark_functions.lit(1)).alias(f"{prefix}_slots"),
                count_where(incomplete, f"{prefix}_null_feature_rows"),
                count_where(label_row(), f"{prefix}_label_rows"),
            ],
            f"the {prefix} rows of fold {fold_rows.fold}",
        )
    )
    return training, scored


def count_fold_rows(fold_rows: FoldRows, time_zone: str, *, count_scored_rows: bool = True) -> FoldCounts:
    """Count the rows of a fold on the row sets of fold_rows that the fit and the scoring read.

    The training label rows are cached, so their count also fills the cache that the fit reads. The feature rows of
    each split take one aggregate each, with the scored label rows counted by the condition of their filter.

    Args:
        fold_rows: The rows of the fold.
        time_zone: The session time zone, for the first slot of the fold year.
        count_scored_rows: Count the rows of the fold year. A final fit that scores no test row passes False, so
            no 2024 row is read.

    Raises:
        ValueError: When the fold has no training label row, or no scored label row when they are counted, or a
            training label row has its label window in or after the fold year.
    """
    fold_year = fold_rows.fold_year
    training_label_values = first_aggregate_row(
        fold_rows.training_label_rows,
        training_label_aggregates(first_slot_of_year(fold_year, time_zone)),
        f"the training label rows of fold {fold_rows.fold}",
    )
    training_labels = integer_values(training_label_values)
    training, scored = feature_row_counts(fold_rows, count_scored_rows)
    counts = {
        "training_slots": training["training_slots"],
        "training_label_rows": training_labels["training_label_rows"],
        "training_negative_rows": training_labels["training_negative_rows"],
        "training_negative_rows_before_sampling": training["training_negative_rows_before_sampling"],
        "training_null_feature_rows": training["training_null_feature_rows"],
        **scored,
    }
    if training_labels["leaked_training_rows"] != 0:
        raise ValueError(
            f"fold {fold_rows.fold} has {training_labels['leaked_training_rows']} training label rows whose label "
            f"window lies in or after {fold_year}"
        )
    scored_label_rows = f"{scored_rows_prefix(fold_rows.fold)}_label_rows"
    if counts["training_label_rows"] == 0 or (count_scored_rows and counts[scored_label_rows] == 0):
        raise ValueError(
            f"fold {fold_rows.fold} has {counts['training_label_rows']} training and "
            f"{counts.get(scored_label_rows)} {scored_label_rows}; choose --folds with label rows in the feature "
            "table and in earlier years"
        )
    training_rows = {
        format_threshold(threshold_mm): counts["training_label_rows"] for threshold_mm in TRAINING_THRESHOLDS_MM
    }
    training_positives = {
        format_threshold(threshold_mm): training_labels[f"positives_{index}"]
        for index, threshold_mm in enumerate(TRAINING_THRESHOLDS_MM)
    }
    training_weights = {
        kind: {
            "minimum": weight_value(training_label_values, f"weight_{prefix}_minimum"),
            "maximum": weight_value(training_label_values, f"weight_{prefix}_maximum"),
        }
        for kind, prefix in (("negative_rows", "negative"), ("other_rows", "other"))
    }
    return FoldCounts(
        counts=counts,
        training_rows=training_rows,
        training_positives=training_positives,
        training_weights=training_weights,
    )
