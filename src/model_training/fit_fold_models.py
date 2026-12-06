"""The fold models: one fit function per model name, each returning a model that scores feature rows.

A fit function takes the training data of one fold and returns an object whose `score(rows)` adds one probability
column per training threshold (threshold_blend.training_probability_column) to the rows. Fit functions read only the
training rows of the fold, so no row of the fold year enters a fit. MODEL_FITTERS maps each model name of
`--model` to its fit function. The baselines fit their tables with baseline_tables and hold them in memory.

logistic_regression and gbt fit one Spark Pipeline on the training rows expanded to the 7 training thresholds, with
label = amount > T + 0.01 mm and the row weight training_weight. Their PipelineModel has these stages:
    logistic_regression: VectorAssembler of the 23 features into feature_vector, Interaction of log_threshold_mm with
        feature_vector (23 products), VectorAssembler of feature_vector, the 23 products and log_threshold_mm (47
        inputs), StandardScaler (mean 0, standard deviation 1), LogisticRegression.
    gbt: VectorAssembler of the 23 features and log_threshold_mm (24 inputs), GBTClassifier with the depth, the
        iterations, the step size and the subsampling rate of config.toml, seeded with --seed.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import pandas
from pyspark import StorageLevel
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.feature import Interaction, StandardScaler, VectorAssembler
from pyspark.sql import DataFrame

from src.config import TrainingSettings
from src.model_training.split_fold_rows import WEIGHT_COLUMN
from src.rainfall_records.baseline_tables import (
    apply_climatology_table,
    apply_lookup_table,
    fit_climatology_table,
    fit_lookup_table,
)
from src.rainfall_records.station_features import AMOUNT_COLUMN, FEATURE_COLUMNS
from src.rainfall_records.threshold_blend import (
    LOG_THRESHOLD_COLUMN,
    expand_to_training_thresholds,
    score_at_training_thresholds,
)

LABEL_COLUMN = "label"
FEATURE_VECTOR_COLUMN = "feature_vector"
INTERACTION_COLUMN = "threshold_interactions"
MODEL_INPUT_COLUMN = "model_inputs"
SCALED_INPUT_COLUMN = "scaled_model_inputs"
LOGISTIC_REGRESSION_INPUTS = 2 * len(FEATURE_COLUMNS) + 1
GBT_INPUTS = len(FEATURE_COLUMNS) + 1


@dataclasses.dataclass(frozen=True)
class FoldTrainingData:
    """What a fit function may read: the training rows of one fold and the fold settings.

    Attributes:
        training_label_rows: The label rows of the training years.
        training_slots: station_id and training_slots, the feature rows of a station in the training years.
        stations: The station table with station_id, latitude_deg and longitude_deg.
        training_rates: The share of label 1 among the training label rows at each training threshold.
        settings: The training settings of config.toml.
        seed: The seed of the random choices of a fit.
    """

    training_label_rows: DataFrame
    training_slots: DataFrame
    stations: pandas.DataFrame
    training_rates: tuple[float, ...]
    settings: TrainingSettings
    seed: int


class FittedFoldModel(Protocol):
    """A fitted model of one fold."""

    def score(self, rows: DataFrame) -> DataFrame:
        """Return the rows with one probability column per training threshold."""
        ...


@dataclasses.dataclass(frozen=True)
class FittedBaselineTable:
    """A fitted baseline table and the function that applies it."""

    table: DataFrame
    apply_table: Callable[[DataFrame, DataFrame, Sequence[float]], DataFrame]
    training_rates: tuple[float, ...]

    def score(self, rows: DataFrame) -> DataFrame:
        """Return the rows with the table probability at each training threshold."""
        return self.apply_table(rows, self.table, self.training_rates)


def cache_table(table: DataFrame) -> DataFrame:
    """Cache a fitted table and count its rows, so that the fit time includes the work of the fit."""
    cached = table.persist(StorageLevel.MEMORY_AND_DISK)
    cached.count()
    return cached


def fit_climatology(data: FoldTrainingData) -> FittedBaselineTable:
    """Fit the climatology table on the training rows of a fold."""
    table = fit_climatology_table(
        expand_to_training_thresholds(data.training_label_rows, AMOUNT_COLUMN),
        data.training_slots,
        data.stations,
        data.settings.climatology_backoff_radius_km,
        data.settings.climatology_minimum_training_slots,
    )
    return FittedBaselineTable(cache_table(table), apply_climatology_table, data.training_rates)


def fit_lookup(data: FoldTrainingData) -> FittedBaselineTable:
    """Fit the lookup table on the training rows of a fold."""
    table = fit_lookup_table(expand_to_training_thresholds(data.training_label_rows, AMOUNT_COLUMN))
    return FittedBaselineTable(cache_table(table), apply_lookup_table, data.training_rates)


@dataclasses.dataclass(frozen=True)
class FittedPipelineModel:
    """A fitted Spark PipelineModel that reads log_threshold_mm and the 23 features."""

    pipeline_model: PipelineModel

    def score(self, rows: DataFrame) -> DataFrame:
        """Return the rows with P(label 1) at each training threshold."""
        return score_at_training_thresholds(self.pipeline_model, rows)

    def save(self, directory: Path) -> None:
        """Save the PipelineModel into a new folder."""
        self.pipeline_model.write().save(str(directory))


def expanded_training_rows(data: FoldTrainingData) -> DataFrame:
    """Return the training label rows expanded to the training thresholds, with label and training_weight."""
    return expand_to_training_thresholds(data.training_label_rows, AMOUNT_COLUMN)


def check_input_count(pipeline_model: PipelineModel, expected_inputs: int, model_name: str) -> None:
    """Refuse a fitted classifier whose input vector does not have the expected length.

    Raises:
        ValueError: When the classifier reads another number of inputs.
    """
    classifier = pipeline_model.stages[-1]
    inputs = int(classifier.numFeatures)  # type: ignore[attr-defined]
    if inputs != expected_inputs:
        raise ValueError(f"the {model_name} fit reads {inputs} inputs, expected {expected_inputs}")


def fit_logistic_regression(data: FoldTrainingData) -> FittedPipelineModel:
    """Fit logistic regression on the 23 features, their products with ln T, and ln T."""
    settings = data.settings
    pipeline = Pipeline(
        stages=[
            VectorAssembler(inputCols=list(FEATURE_COLUMNS), outputCol=FEATURE_VECTOR_COLUMN),
            Interaction(inputCols=[LOG_THRESHOLD_COLUMN, FEATURE_VECTOR_COLUMN], outputCol=INTERACTION_COLUMN),
            VectorAssembler(
                inputCols=[FEATURE_VECTOR_COLUMN, INTERACTION_COLUMN, LOG_THRESHOLD_COLUMN],
                outputCol=MODEL_INPUT_COLUMN,
            ),
            StandardScaler(inputCol=MODEL_INPUT_COLUMN, outputCol=SCALED_INPUT_COLUMN, withMean=True, withStd=True),
            LogisticRegression(
                featuresCol=SCALED_INPUT_COLUMN,
                labelCol=LABEL_COLUMN,
                weightCol=WEIGHT_COLUMN,
                maxIter=settings.logistic_regression_maximum_iterations,
                regParam=settings.logistic_regression_regularization,
            ),
        ]
    )
    pipeline_model = pipeline.fit(expanded_training_rows(data))
    check_input_count(pipeline_model, LOGISTIC_REGRESSION_INPUTS, "logistic_regression")
    return FittedPipelineModel(pipeline_model)


def fit_gbt(data: FoldTrainingData) -> FittedPipelineModel:
    """Fit gradient-boosted trees on the 23 features and ln T, with the fixed settings of config.toml."""
    settings = data.settings
    pipeline = Pipeline(
        stages=[
            VectorAssembler(inputCols=[*FEATURE_COLUMNS, LOG_THRESHOLD_COLUMN], outputCol=MODEL_INPUT_COLUMN),
            GBTClassifier(
                featuresCol=MODEL_INPUT_COLUMN,
                labelCol=LABEL_COLUMN,
                weightCol=WEIGHT_COLUMN,
                maxDepth=settings.gbt_maximum_depth,
                maxIter=settings.gbt_maximum_iterations,
                stepSize=settings.gbt_step_size,
                subsamplingRate=settings.gbt_subsampling_rate,
                seed=data.seed,
            ),
        ]
    )
    pipeline_model = pipeline.fit(expanded_training_rows(data))
    check_input_count(pipeline_model, GBT_INPUTS, "gbt")
    return FittedPipelineModel(pipeline_model)


MODEL_FITTERS: dict[str, Callable[[FoldTrainingData], FittedFoldModel]] = {
    "climatology": fit_climatology,
    "lookup_table": fit_lookup,
    "logistic_regression": fit_logistic_regression,
    "gbt": fit_gbt,
}
# Models whose fit reads the row weights, so they accept a negative fraction below 1.
WEIGHTED_MODELS = ("logistic_regression", "gbt")
