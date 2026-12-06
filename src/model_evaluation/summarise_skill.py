"""Skill against the lookup table, the primary metric and the day-resample ranges of the Brier difference.

Metrics:
    skill_vs_lookup of a model and fold: the mean over the 5 success thresholds of 1 - Brier / Brier of
        lookup_table, both on slice all of the same fold. For example, Brier 0.105 against 0.25 at each threshold
        gives 0.58. A model may lack a fold that lookup_table holds, and its rows cover its own folds. On the
        validation split the row with fold `mean` of every model averages the folds in mean: the folds that every
        model outside BASELINE_MODELS holds, or the folds of lookup_table when the run names only baselines. For
        example, gbt_calibrated with 2022 and 2023 and gbt with 2021 to 2023 give the folds in mean 2022 and 2023,
        and both mean rows average these two folds.
    primary_metric (validation split): skill_vs_lookup of fold `mean`, one entry per model in model_metrics. The
        primary_metric entry is the model with the highest value among the models outside BASELINE_MODELS, or among
        all models when the run names only baselines. lookup_table scores 0.0 against itself, so with the
        baselines in the choice a candidate model below 0 loses to lookup_table.
    brier_difference (test split): Brier of the model - Brier of lookup_table on slice all, per threshold. low_2_5
        and high_97_5 are the 2.5% and 97.5% quantiles (numpy linear interpolation) of the same difference over
        RESAMPLES resamples of the days present, drawn with replacement. Each resample draws one day list with the
        generator numpy.random.default_rng(seed), the same list for every model and threshold, and pools the
        squared errors and rows of the drawn days.
"""

from __future__ import annotations

import numpy
import pandas

from src.model_evaluation.measure_predictions import (
    ALL_SLICE,
    COUNT_COLUMN,
    DAY_COLUMN,
    POSITIVES_COLUMN,
    SQUARED_ERROR_SUM_COLUMN,
)
from src.rainfall_records.data_schemas import MEAN_FOLD
from src.rainfall_records.threshold_blend import SUCCESS_THRESHOLDS_MM

LOOKUP_MODEL = "lookup_table"
BASELINE_MODELS = ("climatology", LOOKUP_MODEL)
PRIMARY_METRIC_NAME = "skill_vs_lookup"
VALIDATION_SPLIT = "validation"
RESAMPLES = 1000
RANGE_QUANTILES = (0.025, 0.975)


def all_slice(metrics: pandas.DataFrame) -> pandas.DataFrame:
    """Return the slice-all rows of the metrics."""
    return metrics[metrics["slice_name"] == ALL_SLICE]


def check_same_rows(metrics: pandas.DataFrame) -> None:
    """Refuse models whose slice-all rows and positives differ for one fold and threshold.

    Each model is compared in the folds it holds, so a model without a fold of lookup_table still matches it in the
    others.

    Raises:
        ValueError: When two models of one fold and threshold have other rows or positives.
    """
    counts = all_slice(metrics).groupby(["fold", "threshold_mm"])[[COUNT_COLUMN, POSITIVES_COLUMN]].nunique()
    differing = counts[(counts > 1).any(axis=1)]
    if not differing.empty:
        cells = [f"fold {fold} at {threshold_mm} mm" for fold, threshold_mm in differing.index[:5]]
        raise ValueError(
            f"the prediction runs score other rows for {cells}; name runs made from one feature run and one split"
        )


def fold_set(brier: pandas.Series) -> list[str]:
    """Return the sorted folds of a Brier series indexed by fold and threshold."""
    return sorted(brier.index.get_level_values("fold").unique())


def check_model_folds(model_name: str, brier: pandas.Series, lookup_folds: list[str]) -> list[str]:
    """Return the folds of a model after the check that each lies in lookup_table with every success threshold.

    Raises:
        ValueError: When the model holds a fold that lookup_table lacks, or misses a success threshold in a fold.
    """
    folds = fold_set(brier)
    expected_cells = {(fold, threshold_mm) for fold in folds for threshold_mm in SUCCESS_THRESHOLDS_MM}
    if not set(folds) <= set(lookup_folds) or set(brier.index) != expected_cells:
        raise ValueError(
            f"{model_name} holds the folds {folds}; each must be a fold of lookup_table {lookup_folds} with each of "
            f"{SUCCESS_THRESHOLDS_MM} mm"
        )
    return folds


def shared_folds(folds_by_model: dict[str, list[str]], lookup_folds: list[str]) -> list[str]:
    """Return the folds that every model outside BASELINE_MODELS holds, or the lookup_table folds without such a model.

    Raises:
        ValueError: When these folds are none, or a model lacks one of them.
    """
    candidates = [folds for model_name, folds in folds_by_model.items() if model_name not in BASELINE_MODELS]
    folds_in_mean = sorted(set.intersection(*(set(folds) for folds in candidates))) if candidates else lookup_folds
    if not folds_in_mean:
        raise ValueError(f"the models share no validation fold: {folds_by_model}; name runs with a common fold")
    lacking = {
        model_name: folds for model_name, folds in folds_by_model.items() if not set(folds_in_mean) <= set(folds)
    }
    if lacking:
        raise ValueError(f"the models {lacking} lack a fold of the mean {folds_in_mean}; name runs that hold them")
    return folds_in_mean


def skill_summary(metrics: pandas.DataFrame, split: str) -> tuple[pandas.DataFrame, list[str]]:
    """Return skill_vs_lookup per model and fold, with the `mean` row per model on the validation split.

    Returns:
        The skill table and the folds in mean (see the module docstring).

    Raises:
        ValueError: When no lookup_table rows exist, a fold or success threshold has no lookup_table Brier, the
            lookup_table Brier is 0, a model holds a fold that lookup_table lacks or misses a success threshold in a
            fold, or the models share no fold.
    """
    success = all_slice(metrics)[all_slice(metrics)["threshold_mm"].isin(SUCCESS_THRESHOLDS_MM)]
    lookup = success[success["model_name"] == LOOKUP_MODEL].set_index(["fold", "threshold_mm"])["brier"]
    if lookup.empty:
        raise ValueError("no lookup_table run is named; add the lookup_table prediction run to --prediction-runs")
    if (lookup <= 0.0).any():
        raise ValueError(f"the lookup_table Brier is 0 at {list(lookup[lookup <= 0.0].index)}; skill is undefined")
    lookup_folds = check_model_folds(LOOKUP_MODEL, lookup, fold_set(lookup))
    fold_skills: dict[str, pandas.Series] = {}
    for model_name, model_rows in success.groupby("model_name", sort=True):
        brier = model_rows.set_index(["fold", "threshold_mm"])["brier"]
        check_model_folds(str(model_name), brier, lookup_folds)
        skill = 1.0 - brier / lookup.loc[brier.index]
        fold_skills[str(model_name)] = skill.groupby(level="fold").mean()
    folds_in_mean = shared_folds(
        {model_name: sorted(fold_skill.index) for model_name, fold_skill in fold_skills.items()}, lookup_folds
    )
    records = []
    for model_name, fold_skill in fold_skills.items():
        records += [
            {"model_name": model_name, "fold": fold, PRIMARY_METRIC_NAME: float(fold_skill[fold])}
            for fold in sorted(fold_skill.index)
        ]
        if split == VALIDATION_SPLIT:
            mean_skill = float(fold_skill.loc[folds_in_mean].mean())
            records.append({"model_name": model_name, "fold": MEAN_FOLD, PRIMARY_METRIC_NAME: mean_skill})
    return pandas.DataFrame(records), folds_in_mean


def model_metrics(skill: pandas.DataFrame) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Return the primary-metric entry of each model and the primary_metric entry.

    Each value is the `mean` row of the skill table, over the folds in mean. The primary_metric entry has the highest
    value among the models outside BASELINE_MODELS, or among all models when every model is a baseline. Ties go to
    the first model in name order.
    """
    mean_rows = skill[skill["fold"] == MEAN_FOLD].sort_values("model_name")
    entries: list[dict[str, object]] = [
        {
            "name": PRIMARY_METRIC_NAME,
            "value": float(row[PRIMARY_METRIC_NAME]),
            "split": VALIDATION_SPLIT,
            "direction": "higher",
            "model_name": str(row["model_name"]),
        }
        for row in mean_rows.to_dict("records")
    ]
    values = [float(value) for value in mean_rows[PRIMARY_METRIC_NAME]]
    candidates = [index for index, entry in enumerate(entries) if entry["model_name"] not in BASELINE_MODELS]
    if not candidates:
        candidates = list(range(len(entries)))
    best_index = max(candidates, key=lambda index: values[index])
    return entries, entries[best_index]


def day_resample_weights(days: int, seed: int) -> numpy.ndarray:
    """Return a RESAMPLES x days matrix: how often each resample draws each day, with replacement."""
    random_generator = numpy.random.default_rng(seed)
    draws = random_generator.integers(0, days, size=(RESAMPLES, days))
    weights = numpy.zeros((RESAMPLES, days))
    numpy.add.at(weights, (numpy.arange(RESAMPLES)[:, None], draws), 1.0)
    return weights


def day_table(day_sums: pandas.DataFrame, model_name: str, threshold_mm: float, days: list[str]) -> pandas.DataFrame:
    """Return the squared-error sums and rows of one model and threshold, one row per day in the given order.

    Raises:
        ValueError: When the model has no rows on a day of the list.
    """
    selected = day_sums[(day_sums["model_name"] == model_name) & (day_sums["threshold_mm"] == threshold_mm)]
    table = selected.set_index(DAY_COLUMN)[[SQUARED_ERROR_SUM_COLUMN, COUNT_COLUMN]]
    missing = [day for day in days if day not in table.index]
    if missing:
        raise ValueError(f"{model_name} has no rows at {threshold_mm} mm on the days {missing[:5]}")
    return table.loc[days]


def brier_difference_ranges(metrics: pandas.DataFrame, day_sums: pandas.DataFrame, seed: int) -> pandas.DataFrame:
    """Return the Brier difference with lookup_table and its day-resample range per model and threshold.

    Raises:
        ValueError: When the split holds more than one fold, or a model and lookup_table differ in their days or
            their rows per day.
    """
    folds = sorted(day_sums["fold"].unique())
    if len(folds) != 1:
        raise ValueError(f"the day resample needs one fold, the prediction runs hold {folds}")
    days = sorted(day_sums[DAY_COLUMN].unique())
    weights = day_resample_weights(len(days), seed)
    brier = all_slice(metrics).set_index(["model_name", "threshold_mm"])["brier"]
    records = []
    for model_name in sorted(set(day_sums["model_name"]) - {LOOKUP_MODEL}):
        for threshold_mm in sorted(day_sums["threshold_mm"].unique()):
            model_days = day_table(day_sums, model_name, threshold_mm, days)
            lookup_days = day_table(day_sums, LOOKUP_MODEL, threshold_mm, days)
            if not numpy.array_equal(model_days[COUNT_COLUMN].to_numpy(), lookup_days[COUNT_COLUMN].to_numpy()):
                raise ValueError(f"{model_name} and lookup_table differ in their rows per day at {threshold_mm} mm")
            resampled_rows = weights @ model_days[COUNT_COLUMN].to_numpy(dtype=float)
            difference = (
                weights @ model_days[SQUARED_ERROR_SUM_COLUMN].to_numpy()
                - weights @ lookup_days[SQUARED_ERROR_SUM_COLUMN].to_numpy()
            ) / resampled_rows
            low, high = numpy.quantile(difference, RANGE_QUANTILES)
            records.append(
                {
                    "model_name": model_name,
                    "threshold_mm": float(threshold_mm),
                    "brier_difference": float(brier[(model_name, threshold_mm)] - brier[(LOOKUP_MODEL, threshold_mm)]),
                    "low_2_5": float(low),
                    "high_97_5": float(high),
                }
            )
    return pandas.DataFrame(records)
