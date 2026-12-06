r"""Task 2 report assets: the derived tables, the metric table and the 4 figures, from evaluation runs and a bundle.

Reads, from a model-evaluation run folder, metrics.csv, reliability.csv, skill_summary.csv and, on the test split,
brier_difference_ranges.csv, each checked against its schema in data_schemas. Reads the fitted PipelineModel of a model
bundle for its feature importances. Reads, from the shipped model's training run, the probability and label of the
predictions.parquet rows of the shipped model at 20 mm that have a label.

Writes the text or content of these files of the report-assets run folder:
    tables/task2_test_skill.csv: one row per model, slice and threshold of the test metrics.csv with model_name,
        slice_name, slice_value, threshold_mm, brier, lookup_brier (the lookup_table Brier of the same slice and
        threshold) and skill_vs_lookup = 1 - brier / lookup_brier (empty when lookup_brier is 0).
    tables/task2_feature_importance.csv: feature_group, features (the feature names joined by spaces) and
        importance, the sum of the featureImportances of the model's features in the group. The 6 groups are station
        rain (the 6 scaled sums and minutes since rain), station present shares, nearby rain (the 3 radius means and
        the island wet share), calendar (hour and month sine and cosine), place (latitude and longitude) and
        threshold (log T).
    tables/task2_derived_values.csv: quantity, threshold_mm (empty for a quantity without a threshold), value (empty
        when a source cell is absent or a denominator is 0) and formula (the expression in words). One row per
        number that combines 2 or more source cells, in this order:
        wet_now_row_share at each success threshold: rows on dry_now=false / rows on all rows, of the shipped model
            in the test metrics.csv.
        wet_now_reduction_share at each success threshold: (lookup_table Brier - shipped Brier) x rows on
            dry_now=false / the same on all rows, from the test metrics.csv.
        calibration_skill_increase: the validation mean skill_vs_lookup of gbt_calibrated - that of gbt.
        positive_brier_share at 20 mm: the sum of (probability - label)^2 over the rows with label 1 / that sum over
            all labelled rows, of the shipped model in predictions.parquet of its training run.
        gbt_floor_trees_<n>_step_<s>: the GBT floor (see gbt_floor) for the trees and step size of the shipped run's
            configuration.training, then for each setting of CHANGED_GBT_SETTINGS.
        dry_now_label_share_2023 at 20 mm: positives / rows of the lookup_table row of fold 2023, slice dry_now=true,
            in the validation metrics.csv. rows and positives are the same for every model.
        floor_to_dry_now_share_ratio: the lower floor of CHANGED_GBT_SETTINGS / dry_now_label_share_2023.
    tables/task2_metrics.tex: a LaTeX tabular of the Brier score (x 10^-3) and the ROC AUC on the test split. Its rows
        are the shipped model, the lookup table and climatology, its columns the 5 success thresholds, and its cells
        the Task 2 macros, for example \BrierShippedOneMm, so a document must input task2_numbers.tex before the table.
    figures/task2_reliability, task2_skill_by_threshold, task2_skill_by_slice, task2_feature_importance: PDF and PNG.

Figures, drawn at the report width in the house style of figure_style:
    task2_reliability: observed share against mean predicted probability per reliability bin, one panel per success
        threshold, for the shipped model and both baselines on the test split.
    task2_skill_by_threshold: skill_vs_lookup at the 29 evaluation thresholds for every model of the test run.
    task2_skill_by_slice: the shipped model's skill_vs_lookup at the 5 success thresholds on dry-now and wet-now rows,
        and per monsoon season.
    task2_feature_importance: the feature group importances of the shipped model.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot
import pandas
import pandera.pandas as pandera
import pyarrow.compute
import pyarrow.dataset
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pyspark.ml import PipelineModel
from pyspark.ml.feature import VectorAssembler

from src.config import (
    BRIER_DIFFERENCE_RANGES_FILE,
    EVALUATION_METRICS_FILE,
    RELIABILITY_FILE,
    SKILL_SUMMARY_FILE,
    TASK2_FEATURE_IMPORTANCE_FIGURE_FILE,
    TASK2_NUMBERS_TEX_FILE,
    TASK2_RELIABILITY_FIGURE_FILE,
    TASK2_SKILL_BY_SLICE_FIGURE_FILE,
    TASK2_SKILL_BY_THRESHOLD_FIGURE_FILE,
    SparkSettings,
)
from src.rainfall_records.data_schemas import (
    BRIER_DIFFERENCE_RANGES_SCHEMA,
    EVALUATION_METRICS_SCHEMA,
    MEAN_FOLD,
    NOT_AVAILABLE_TEXT,
    PREDICTION_MODEL_NAMES,
    RELIABILITY_SCHEMA,
    SKILL_SUMMARY_SCHEMA,
)
from src.rainfall_records.figure_style import (
    COLORS,
    LINE_IDENTITY,
    LINE_ZERO,
    PALETTE,
    add_panel_labels,
    figure_size,
    figure_style,
    save_figure,
)
from src.rainfall_records.slot_arithmetic import MONSOON_SEASONS
from src.rainfall_records.spark_session import start_spark_session
from src.rainfall_records.station_features import (
    NEIGHBOUR_RADII_KM,
    STATION_WINDOWS,
    neighbour_mean_column,
    present_share_column,
    rain_sum_column,
)
from src.rainfall_records.threshold_blend import LOG_THRESHOLD_COLUMN, SUCCESS_THRESHOLDS_MM
from src.report_assets.build_number_macros import (
    CLIMATOLOGY_MODEL,
    DERIVED_VALUES_SOURCE,
    FINAL_FOLD,
    LOOKUP_MODEL,
    SHIPPED_MACRO_NAME,
    SKILL_COLUMN,
    MacroSpecification,
    identifier_in_words,
    threshold_in_words,
    threshold_text,
)
from src.report_assets.draw_task1_figures import SEASON_LABELS, SEASON_STYLES

logger = logging.getLogger(__name__)

EVALUATION_TABLE_SCHEMAS = {
    EVALUATION_METRICS_FILE: EVALUATION_METRICS_SCHEMA,
    RELIABILITY_FILE: RELIABILITY_SCHEMA,
    SKILL_SUMMARY_FILE: SKILL_SUMMARY_SCHEMA,
    BRIER_DIFFERENCE_RANGES_FILE: BRIER_DIFFERENCE_RANGES_SCHEMA,
}
# Text columns of the evaluation tables. A fold such as 2023 and a slice value such as true stay text.
EVALUATION_TEXT_COLUMNS = {"model_name": str, "fold": str, "split": str, "slice_name": str, "slice_value": str}
ALL_SLICE = "all"
TEST_SKILL_SCHEMA = pandera.DataFrameSchema(
    {
        "model_name": pandera.Column(str, pandera.Check.isin(PREDICTION_MODEL_NAMES)),
        "slice_name": pandera.Column(str),
        "slice_value": pandera.Column(str),
        "threshold_mm": pandera.Column(float, pandera.Check.gt(0.0)),
        "brier": pandera.Column(float, pandera.Check.in_range(0.0, 1.0)),
        "lookup_brier": pandera.Column(float, pandera.Check.in_range(0.0, 1.0)),
        SKILL_COLUMN: pandera.Column(float, pandera.Check.le(1.0), nullable=True),
    },
    unique=["model_name", "slice_name", "slice_value", "threshold_mm"],
    strict=True,
    ordered=True,
    name="task2_test_skill",
)
FEATURE_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "station rain",
        (*(rain_sum_column(window_name) for window_name, _ in STATION_WINDOWS), "minutes_since_rain_station"),
    ),
    ("station present shares", tuple(present_share_column(window_name) for window_name, _ in STATION_WINDOWS)),
    (
        "nearby rain",
        (*(neighbour_mean_column(radius_km) for radius_km in NEIGHBOUR_RADII_KM), "island_wet_share_30min"),
    ),
    ("calendar", ("hour_sin", "hour_cos", "month_sin", "month_cos")),
    ("place", ("latitude_deg", "longitude_deg")),
    ("threshold", (LOG_THRESHOLD_COLUMN,)),
)
FEATURE_IMPORTANCE_SCHEMA = pandera.DataFrameSchema(
    {
        "feature_group": pandera.Column(str, pandera.Check.isin([group for group, _ in FEATURE_GROUPS]), unique=True),
        "features": pandera.Column(str),
        "importance": pandera.Column(float, pandera.Check.in_range(0.0, 1.0)),
    },
    checks=[pandera.Check(lambda table: math.isclose(table["importance"].sum(), 1.0, abs_tol=1e-9))],
    strict=True,
    ordered=True,
    name="task2_feature_importance",
)
MODEL_LABELS = {
    "gbt_calibrated": "Calibrated GBT",
    "gbt": "GBT",
    "logistic_regression_calibrated": "Calibrated logistic regression",
    "logistic_regression": "Logistic regression",
    CLIMATOLOGY_MODEL: "Climatology",
    LOOKUP_MODEL: "Lookup table",
}
# Line styles of the models that are neither shipped nor a baseline, in model-name order.
OTHER_MODEL_STYLES: tuple[dict[str, Any], ...] = (
    {"color": PALETTE[2], "marker": "^", "linestyle": "-."},
    {"color": PALETTE[3], "marker": "D", "linestyle": ":"},
    {"color": PALETTE[4], "marker": "v", "linestyle": "-."},
)
LINE_MARKER_SIZE = 3.5
THRESHOLD_TICKS_MM = (0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
DRY_NOW_LABELS = {"true": "Dry now (no rain in the last 30 min)", "false": "Wet now (rain in the last 30 min)"}
DERIVED_VALUES_SCHEMA = pandera.DataFrameSchema(
    {
        "quantity": pandera.Column(str, pandera.Check.str_matches(r"^[a-z0-9_.]+$")),
        "threshold_mm": pandera.Column(float, pandera.Check.isin(SUCCESS_THRESHOLDS_MM), nullable=True),
        "value": pandera.Column(float, pandera.Check(lambda values: values.apply(math.isfinite)), nullable=True),
        "formula": pandera.Column(str, pandera.Check.str_length(min_value=1)),
    },
    unique=["quantity", "threshold_mm"],
    strict=True,
    ordered=True,
    name="task2_derived_values",
)
# Macro name to (trees, step size) of the 2 GBT settings whose floor the report compares with the shipped setting.
CHANGED_GBT_SETTINGS = {"GbtFloorThreeHundredTrees": (300, 0.1), "GbtFloorStepPointThree": (100, 0.3)}
# The margin of the first GBT tree at a leaf of rows with label 0, which Spark fits to the labels -1 and +1.
GBT_FIRST_TREE_MARGIN = -1.0
# The positive-row Brier share and the dry-now label share read the largest success threshold.
SHARE_THRESHOLD_MM = 20.0
# The validation fold whose dry-now label share the report compares with the GBT floor.
LABEL_SHARE_FOLD = "2023"
CALIBRATED_GBT_MODEL = "gbt_calibrated"
UNCALIBRATED_GBT_MODEL = "gbt"


def read_evaluation_tables(run_directory: Path, file_names: tuple[str, ...]) -> dict[str, pandas.DataFrame]:
    """Read and check the named evaluation tables of a model-evaluation run folder.

    Raises:
        FileNotFoundError: When a table does not exist.
        pandera.errors.SchemaErrors: When a table breaks its schema.
    """
    tables = {}
    for file_name in file_names:
        path = run_directory / file_name
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist; rerun model-evaluation into a new run folder")
        table = pandas.read_csv(path, dtype=EVALUATION_TEXT_COLUMNS, float_precision="round_trip")
        tables[file_name] = EVALUATION_TABLE_SCHEMAS[file_name].validate(table, lazy=True)
    return tables


def test_skill_table(metrics: pandas.DataFrame) -> pandas.DataFrame:
    """Return task2_test_skill.csv: each model's Brier against the lookup_table Brier of the same slice and threshold.

    Raises:
        ValueError: When the metrics hold no lookup_table row.
    """
    keys = ["slice_name", "slice_value", "threshold_mm"]
    lookup = metrics.loc[metrics["model_name"] == LOOKUP_MODEL, [*keys, "brier"]]
    if lookup.empty:
        raise ValueError("the test metrics hold no lookup_table row; evaluate the lookup_table run with the others")
    joined = metrics[["model_name", *keys, "brier"]].merge(
        lookup.rename(columns={"brier": "lookup_brier"}), on=keys, how="inner", validate="many_to_one"
    )
    skill = 1.0 - joined["brier"] / joined["lookup_brier"].where(joined["lookup_brier"] > 0.0)
    joined[SKILL_COLUMN] = skill.astype(float)
    ordered = joined.sort_values(["model_name", *keys], kind="stable").reset_index(drop=True)
    return TEST_SKILL_SCHEMA.validate(ordered, lazy=True)


def feature_group_importances(feature_names: list[str], importances: list[float]) -> pandas.DataFrame:
    """Return task2_feature_importance.csv: the importances of the model inputs summed per feature group.

    Args:
        feature_names: The input columns of the model's assembler, in vector order.
        importances: The model's featureImportances, one per input.

    Raises:
        ValueError: When the counts differ, an input has no group, or the importances do not sum to 1.
    """
    if len(feature_names) != len(importances):
        raise ValueError(f"the model has {len(importances)} importances for {len(feature_names)} inputs")
    group_of = {name: group for group, names in FEATURE_GROUPS for name in names}
    unknown = sorted(set(feature_names) - set(group_of))
    if unknown:
        raise ValueError(f"the model inputs {unknown} have no feature group; add them to FEATURE_GROUPS")
    by_feature = dict(zip(feature_names, importances, strict=True))
    rows = [
        {
            "feature_group": group,
            "features": " ".join(name for name in names if name in by_feature),
            "importance": float(sum(by_feature.get(name, 0.0) for name in names)),
        }
        for group, names in FEATURE_GROUPS
    ]
    return FEATURE_IMPORTANCE_SCHEMA.validate(pandas.DataFrame(rows), lazy=True)


def read_model_feature_importances(model_directory: Path, spark_settings: SparkSettings) -> pandas.DataFrame:
    """Load a bundle's Spark PipelineModel and return its feature group importances.

    The first stage is the VectorAssembler of the model inputs, and the last stage is the classifier.

    Raises:
        ValueError: When the classifier has no featureImportances (logistic regression) or the importances do not
            fit the assembler's inputs.
    """
    session = start_spark_session(spark_settings, "report-assets")
    model = PipelineModel.load(str(model_directory))
    assembler, classifier = model.stages[0], model.stages[-1]
    if not hasattr(classifier, "featureImportances"):
        raise ValueError(
            f"the model in {model_directory} is a {type(classifier).__name__} without featureImportances; "
            "name a bundle of a GBT fit with --model-run"
        )
    if not isinstance(assembler, VectorAssembler):
        raise ValueError(f"the first stage of {model_directory} is a {type(assembler).__name__}, not a VectorAssembler")
    feature_names = list(assembler.getInputCols())
    importances = [float(value) for value in classifier.featureImportances.toArray()]
    logger.info("read %d feature importances with Spark %s", len(importances), session.version)
    return feature_group_importances(feature_names, importances)


def read_share_rows(predictions_path: Path, shipped_model: str) -> pandas.DataFrame:
    """Return probability and label of the shipped model's prediction rows at 20 mm that have a label.

    Raises:
        FileNotFoundError: When predictions.parquet does not exist.
        ValueError: When a probability lies outside 0 to 1 or a label is neither 0 nor 1.
    """
    if not predictions_path.exists():
        raise FileNotFoundError(f"{predictions_path} does not exist; name the training run that scored the test year")
    field = pyarrow.compute.field
    rows = (
        pyarrow.dataset.dataset(predictions_path, format="parquet")
        .to_table(
            columns=["probability", "label"],
            filter=(field("model_name") == shipped_model)
            & (field("threshold_mm") == SHARE_THRESHOLD_MM)
            & field("label").is_valid(),
        )
        .to_pandas()
    )
    if not (rows["probability"].between(0.0, 1.0).all() and rows["label"].isin([0, 1]).all()):
        raise ValueError(f"{predictions_path} holds a probability outside 0 to 1 or a label other than 0 and 1")
    logger.info("read %d labelled rows of %s at %g mm", len(rows), shipped_model, SHARE_THRESHOLD_MM)
    return rows


def logistic_probability(margin: float) -> float:
    """Return the GBT probability of a margin, 1 / (1 + exp(-2 margin)), the link of Spark's log loss."""
    return 1.0 / (1.0 + math.exp(-2.0 * margin))


def gbt_floor(trees: int, step_size: float) -> float:
    """Return the lowest probability that a GBT can give: its probability at a leaf of rows with label 0.

    The first tree fits the labels -1 and +1, so the margin is m(1) = -1. Each later tree fits the negative gradient
    of the log loss, which is -4 p(k) at such a leaf, with p(k) = logistic_probability(m(k)). The margin thus
    follows m(k+1) = m(k) - step_size x 4 p(k). The floor is the probability after trees - 1 updates, for example
    0.011616 for 100 trees and step size 0.1.
    """
    margin = GBT_FIRST_TREE_MARGIN
    for _ in range(trees - 1):
        margin -= step_size * 4.0 * logistic_probability(margin)
    return logistic_probability(margin)


def gbt_floor_quantity(trees: int, step_size: float) -> str:
    """Return the quantity name of a GBT floor, for example gbt_floor_trees_100_step_0.1."""
    return f"gbt_floor_trees_{trees}_step_{step_size:g}"


def shipped_gbt_settings(shipped_summary: dict[str, object]) -> tuple[int, float]:
    """Return gbt_maximum_iterations and gbt_step_size of configuration.training in the shipped run's summary.

    The summary holds the settings of the fit. config.toml holds the settings of the next fit, which can differ.

    Raises:
        ValueError: When the summary lacks either setting.
    """
    configuration = shipped_summary.get("configuration")
    training = configuration.get("training") if isinstance(configuration, dict) else None
    if not isinstance(training, dict) or not {"gbt_maximum_iterations", "gbt_step_size"} <= set(training):
        raise ValueError(
            "the shipped run's summary.json has no configuration.training.gbt_maximum_iterations and gbt_step_size; "
            "name a test evaluation of the model-training run that fitted the bundle"
        )
    return int(training["gbt_maximum_iterations"]), float(training["gbt_step_size"])


def metric_row(
    metrics: pandas.DataFrame, model_name: str, slice_filter: tuple[str, str], threshold_mm: float, fold: str
) -> pandas.Series | None:
    """Return the metrics.csv row of a model, fold, slice (name, value) and threshold, or None when it is absent."""
    slice_name, slice_value = slice_filter
    selected = metrics[
        (metrics["model_name"] == model_name)
        & (metrics["fold"] == fold)
        & (metrics["slice_name"] == slice_name)
        & (metrics["slice_value"] == slice_value)
        & (metrics["threshold_mm"] == threshold_mm)
    ]
    return None if selected.empty else selected.iloc[0]


def ratio(numerator: float | None, denominator: float | None) -> float | None:
    """Return numerator / denominator, or None when either is absent or the denominator is 0."""
    if numerator is None or denominator is None or denominator == 0:
        return None
    return float(numerator) / float(denominator)


def derived_row(quantity: str, threshold_mm: float | None, value: float | None, formula: str) -> dict[str, object]:
    """Return one row of task2_derived_values.csv, with NaN for an absent threshold or value."""
    return {
        "quantity": quantity,
        "threshold_mm": math.nan if threshold_mm is None else threshold_mm,
        "value": math.nan if value is None else value,
        "formula": formula,
    }


def wet_now_values(
    test_metrics: pandas.DataFrame, shipped_model: str, threshold_mm: float
) -> tuple[float | None, float | None]:
    """Return the wet-now row share and the wet-now share of the Brier reduction at a threshold, None when absent."""
    shipped_all = metric_row(test_metrics, shipped_model, (ALL_SLICE, ALL_SLICE), threshold_mm, FINAL_FOLD)
    shipped_wet = metric_row(test_metrics, shipped_model, ("dry_now", "false"), threshold_mm, FINAL_FOLD)
    lookup_all = metric_row(test_metrics, LOOKUP_MODEL, (ALL_SLICE, ALL_SLICE), threshold_mm, FINAL_FOLD)
    lookup_wet = metric_row(test_metrics, LOOKUP_MODEL, ("dry_now", "false"), threshold_mm, FINAL_FOLD)
    if shipped_all is None or shipped_wet is None or lookup_all is None or lookup_wet is None:
        return None, None
    share = ratio(shipped_wet["rows"], shipped_all["rows"])
    reduction = ratio(
        (lookup_wet["brier"] - shipped_wet["brier"]) * shipped_wet["rows"],
        (lookup_all["brier"] - shipped_all["brier"]) * shipped_all["rows"],
    )
    return share, reduction


def wet_now_rows(test_metrics: pandas.DataFrame, shipped_model: str) -> list[dict[str, object]]:
    """Return the wet-now row share and the wet-now share of the Brier reduction at each success threshold."""
    shares, reductions = [], []
    for threshold_mm in SUCCESS_THRESHOLDS_MM:
        share, reduction = wet_now_values(test_metrics, shipped_model, threshold_mm)
        shares.append(derived_row("wet_now_row_share", threshold_mm, share, "rows on dry_now=false / rows on all rows"))
        reductions.append(
            derived_row(
                "wet_now_reduction_share",
                threshold_mm,
                reduction,
                "(lookup Brier - shipped Brier) x rows on dry_now=false / the same on all rows",
            )
        )
    return [*shares, *reductions]


def derived_values_table(
    test_metrics: pandas.DataFrame,
    validation_tables: dict[str, pandas.DataFrame],
    share_rows: pandas.DataFrame,
    shipped_model: str,
    default_gbt_settings: tuple[int, float],
) -> pandas.DataFrame:
    """Return task2_derived_values.csv: each number of the report that combines 2 or more source cells.

    Args:
        test_metrics: metrics.csv of the test evaluation run.
        validation_tables: metrics.csv and skill_summary.csv of the validation evaluation run by file name.
        share_rows: The rows of read_share_rows.
        shipped_model: The model name of the bundle.
        default_gbt_settings: The trees and step size of the shipped run, from shipped_gbt_settings.

    Raises:
        pandera.errors.SchemaErrors: When the rows break DERIVED_VALUES_SCHEMA.
    """
    skill = validation_tables[SKILL_SUMMARY_FILE]
    means = skill[skill["fold"] == MEAN_FOLD].set_index("model_name")[SKILL_COLUMN]
    calibration_increase = None
    if {CALIBRATED_GBT_MODEL, UNCALIBRATED_GBT_MODEL} <= set(means.index):
        calibration_increase = float(means[CALIBRATED_GBT_MODEL] - means[UNCALIBRATED_GBT_MODEL])
    squared_errors = (share_rows["probability"] - share_rows["label"]) ** 2
    positive_share = ratio(squared_errors[share_rows["label"] == 1].sum(), squared_errors.sum())
    dry_now = metric_row(
        validation_tables[EVALUATION_METRICS_FILE],
        LOOKUP_MODEL,
        ("dry_now", "true"),
        SHARE_THRESHOLD_MM,
        LABEL_SHARE_FOLD,
    )
    label_share = None if dry_now is None else ratio(dry_now["positives"], dry_now["rows"])
    floor_settings = dict.fromkeys([default_gbt_settings, *CHANGED_GBT_SETTINGS.values()])
    lower_changed_floor = min(gbt_floor(*settings) for settings in CHANGED_GBT_SETTINGS.values())
    rows = [
        *wet_now_rows(test_metrics, shipped_model),
        derived_row(
            "calibration_skill_increase", None, calibration_increase, "validation mean skill: gbt_calibrated - gbt"
        ),
        derived_row(
            "positive_brier_share",
            SHARE_THRESHOLD_MM,
            positive_share,
            "sum of (probability - label)^2 on label 1 rows / the same on all labelled rows",
        ),
        *(
            derived_row(
                gbt_floor_quantity(*settings),
                None,
                gbt_floor(*settings),
                "m(1) = -1, m(k+1) = m(k) - step x 4 p(k), p = 1 / (1 + exp(-2 m)), after trees - 1 updates",
            )
            for settings in floor_settings
        ),
        derived_row(
            f"dry_now_label_share_{LABEL_SHARE_FOLD}",
            SHARE_THRESHOLD_MM,
            label_share,
            f"lookup_table positives / rows, fold {LABEL_SHARE_FOLD}, dry_now=true",
        ),
        derived_row(
            "floor_to_dry_now_share_ratio",
            None,
            ratio(lower_changed_floor, label_share),
            f"lower floor of the 2 changed settings / dry_now_label_share_{LABEL_SHARE_FOLD}",
        ),
    ]
    table = pandas.DataFrame(rows).astype({"threshold_mm": float, "value": float})
    return DERIVED_VALUES_SCHEMA.validate(table, lazy=True)


def derived_value_macros(default_gbt_settings: tuple[int, float]) -> list[MacroSpecification]:
    """Return the 10 macros of task2_derived_values.csv in the order of task2_numbers.tex.

    Args:
        default_gbt_settings: The trees and step size of the shipped run, whose floor GbtFloorDefault reads.
    """
    share_threshold = (("threshold_mm", threshold_text(SHARE_THRESHOLD_MM)),)
    share_words = threshold_in_words(SHARE_THRESHOLD_MM)
    reduction = (("quantity", "wet_now_reduction_share"),)
    floor_quantities = {"GbtFloorDefault": default_gbt_settings, **CHANGED_GBT_SETTINGS}
    entries: list[tuple[str, tuple[tuple[str, str], ...], str, str]] = [
        ("WetNowRowShare", (("quantity", "wet_now_row_share"), *share_threshold), "cell", "percent_1dp"),
        ("WetNowReductionShareLow", reduction, "argmin:value", "percent_1dp"),
        ("WetNowReductionShareHigh", reduction, "argmax:value", "percent_1dp"),
        (
            f"PositiveBrierShare{share_words}",
            (("quantity", "positive_brier_share"), *share_threshold),
            "cell",
            "percent_1dp",
        ),
        ("CalibrationSkillIncrease", (("quantity", "calibration_skill_increase"),), "cell", "decimal_4dp"),
        *(
            (macro, (("quantity", gbt_floor_quantity(*settings)),), "cell", "decimal_4dp")
            for macro, settings in floor_quantities.items()
        ),
        (
            f"DryNowLabelShare{share_words}",
            (("quantity", f"dry_now_label_share_{LABEL_SHARE_FOLD}"), *share_threshold),
            "cell",
            "times_1000_3dp",
        ),
        ("FloorToDryNowShareRatio", (("quantity", "floor_to_dry_now_share_ratio"),), "cell", "decimal_1dp"),
    ]
    return [
        MacroSpecification(macro, DERIVED_VALUES_SOURCE, filters, "value", aggregation, number_format)
        for macro, filters, aggregation, number_format in entries
    ]


def model_label(model_name: str) -> str:
    """Return the label of a model in figures and tables."""
    return MODEL_LABELS.get(model_name, model_name)


def render_metric_table(numbers: pandas.DataFrame, shipped_model: str, header_lines: list[str]) -> str:
    """Return task2_metrics.tex: Brier and ROC AUC of the shipped model and both baselines at the success thresholds.

    Each cell holds the Task 2 macro of that model, metric and threshold, so the table holds no number of its own
    and its sources are the rows of task2_numbers.csv. A cell without a macro shows n/a.
    """
    macro_names = set(numbers["macro"])
    models = (
        (SHIPPED_MACRO_NAME, f"{model_label(shipped_model)} (shipped)"),
        (identifier_in_words(LOOKUP_MODEL), model_label(LOOKUP_MODEL)),
        (identifier_in_words(CLIMATOLOGY_MODEL), model_label(CLIMATOLOGY_MODEL)),
    )
    threshold_header = " & ".join(f"{threshold_mm:g} mm" for threshold_mm in SUCCESS_THRESHOLDS_MM)
    lines = [f"% {line}" for line in header_lines]
    lines += [
        f"% Each cell is a macro of {TASK2_NUMBERS_TEX_FILE}, so input that file before this table.",
        "\\begin{tabular}{l" + "r" * len(SUCCESS_THRESHOLDS_MM) + "}",
        "\\hline",
        f"Model & {threshold_header} \\\\",
        "\\hline",
    ]
    titles = (("Brier", "Brier score ($\\times 10^{-3}$, lower is better)"), ("RocAuc", "ROC AUC (higher is better)"))
    for prefix, title in titles:
        lines.append(f"\\multicolumn{{{len(SUCCESS_THRESHOLDS_MM) + 1}}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for macro_name, label in models:
            names = [
                f"{prefix}{macro_name}{threshold_in_words(threshold_mm)}" for threshold_mm in SUCCESS_THRESHOLDS_MM
            ]
            cells = [f"\\{name}" if name in macro_names else NOT_AVAILABLE_TEXT for name in names]
            lines.append(f"{label} & {' & '.join(cells)} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def model_styles(model_names: list[str], shipped_model: str) -> dict[str, dict[str, Any]]:
    """Return the line style of each model: primary for the shipped model, comparison and reference for baselines."""
    styles: dict[str, dict[str, Any]] = {
        shipped_model: {"color": COLORS["primary"], "marker": "o", "linestyle": "-"},
        LOOKUP_MODEL: {"color": COLORS["comparison"], "marker": "s", "linestyle": "--"},
        CLIMATOLOGY_MODEL: {"color": COLORS["reference"], "marker": "x", "linestyle": ":"},
    }
    others = sorted(name for name in model_names if name not in styles)
    for index, name in enumerate(others):
        styles[name] = OTHER_MODEL_STYLES[index % len(OTHER_MODEL_STYLES)]
    return styles


def finish_threshold_axis(axes: Axes) -> None:
    """Put the threshold on a log scale with ticks at the training thresholds, and draw the line of zero skill."""
    axes.set_xscale("log")
    axes.set_xticks(THRESHOLD_TICKS_MM, [f"{threshold_mm:g}" for threshold_mm in THRESHOLD_TICKS_MM])
    axes.minorticks_off()
    axes.axhline(0.0, **LINE_ZERO)
    axes.set_xlabel("Threshold T (mm in 30 min)")


def save(figure: Figure, output_directory: Path, pdf_file_name: str) -> list[Path]:
    """Save a figure as PNG and PDF under the PDF file name's stem and return both paths."""
    paths = save_figure(figure, output_directory / Path(pdf_file_name).stem)
    for path in paths:
        logger.info("wrote %s (%d bytes)", path, path.stat().st_size)
    return paths


def generate_reliability(reliability: pandas.DataFrame, shipped_model: str, output_directory: Path) -> list[Path]:
    """Draw the reliability diagrams of the shipped model and both baselines, one panel per success threshold."""
    figure, axes_row = matplotlib.pyplot.subplots(
        1, len(SUCCESS_THRESHOLDS_MM), figsize=figure_size("text_width", 0.27), sharex=True, sharey=True
    )
    models = [shipped_model, LOOKUP_MODEL, CLIMATOLOGY_MODEL]
    styles = model_styles(models, shipped_model)
    for axes, threshold_mm in zip(axes_row, SUCCESS_THRESHOLDS_MM, strict=True):
        axes.plot([0.0, 1.0], [0.0, 1.0], **{**LINE_IDENTITY, "linewidth": 0.8})
        for model_name in models:
            rows = reliability[
                (reliability["model_name"] == model_name) & (reliability["threshold_mm"] == threshold_mm)
            ].sort_values("bin")
            if rows.empty:
                continue
            axes.plot(
                rows["mean_probability"],
                rows["observed_share"],
                label=model_label(model_name),
                markersize=LINE_MARKER_SIZE,
                **styles[model_name],
            )
        axes.set_title(f"T = {threshold_mm:g} mm")
        axes.set_xlim(0.0, 1.0)
        axes.set_ylim(0.0, 1.0)
    # One x label under the middle panel, because 5 labels do not fit the panel widths.
    axes_row[len(axes_row) // 2].set_xlabel("Predicted Probability")
    axes_row[0].set_ylabel("Observed Share")
    # The upper-left triangle above the diagonal holds the fewest points at the highest threshold.
    axes_row[-1].legend(loc="upper left")
    add_panel_labels(axes_row)
    return save(figure, output_directory, TASK2_RELIABILITY_FIGURE_FILE)


def generate_skill_by_threshold(skill: pandas.DataFrame, shipped_model: str, output_directory: Path) -> list[Path]:
    """Draw skill_vs_lookup at the evaluation thresholds on the test split for every model of the test run."""
    rows = skill[(skill["slice_name"] == ALL_SLICE) & (skill["model_name"] != LOOKUP_MODEL)]
    model_names = sorted(rows["model_name"].unique(), key=lambda name: (name != shipped_model, name))
    styles = model_styles(model_names, shipped_model)
    figure, axes = matplotlib.pyplot.subplots(figsize=figure_size("one_and_half", 0.55))
    for model_name in model_names:
        model_rows = rows[rows["model_name"] == model_name].sort_values("threshold_mm")
        axes.plot(
            model_rows["threshold_mm"],
            model_rows[SKILL_COLUMN],
            label=model_label(model_name),
            markersize=LINE_MARKER_SIZE,
            **styles[model_name],
        )
    finish_threshold_axis(axes)
    axes.set_ylabel("Skill Against Lookup Table")
    axes.legend(loc="upper right")
    return save(figure, output_directory, TASK2_SKILL_BY_THRESHOLD_FIGURE_FILE)


def generate_skill_by_slice(skill: pandas.DataFrame, shipped_model: str, output_directory: Path) -> list[Path]:
    """Draw the shipped model's skill on dry-now and wet-now rows and per monsoon season at the success thresholds."""
    rows = skill[(skill["model_name"] == shipped_model) & skill["threshold_mm"].isin(SUCCESS_THRESHOLDS_MM)]
    figure, axes_row = matplotlib.pyplot.subplots(1, 2, figsize=figure_size("text_width", 0.34), sharey=True)
    dry_styles = {
        "true": {"color": COLORS["primary"], "marker": "o", "linestyle": "-"},
        "false": {"color": COLORS["comparison"], "marker": "s", "linestyle": "--"},
    }
    panels: tuple[tuple[Axes, str, dict[str, str], dict[str, dict[str, Any]]], ...] = (
        (axes_row[0], "dry_now", DRY_NOW_LABELS, dry_styles),
        (axes_row[1], "season", {season: SEASON_LABELS[season] for season in MONSOON_SEASONS}, SEASON_STYLES),
    )
    for axes, slice_name, labels, styles in panels:
        for slice_value, label in labels.items():
            slice_rows = rows[(rows["slice_name"] == slice_name) & (rows["slice_value"] == slice_value)]
            if slice_rows.empty:
                continue
            slice_rows = slice_rows.sort_values("threshold_mm")
            axes.plot(
                slice_rows["threshold_mm"],
                slice_rows[SKILL_COLUMN],
                label=label,
                markersize=LINE_MARKER_SIZE,
                **styles[slice_value],
            )
        finish_threshold_axis(axes)
        axes.legend(loc="lower left")
    axes_row[0].set_ylabel(f"Skill of {model_label(shipped_model)}")
    add_panel_labels(axes_row)
    return save(figure, output_directory, TASK2_SKILL_BY_SLICE_FIGURE_FILE)


def generate_feature_importance(importances: pandas.DataFrame, output_directory: Path) -> list[Path]:
    """Draw the feature group importances as horizontal bars, the largest at the top."""
    ordered = importances.sort_values("importance", kind="stable")
    figure, axes = matplotlib.pyplot.subplots(figsize=figure_size("single", 0.7))
    axes.barh(ordered["feature_group"].str.capitalize(), ordered["importance"], color=COLORS["primary"])
    for position, value in enumerate(ordered["importance"]):
        axes.text(value, position, f" {value:.2f}", va="center", fontsize=7)
    axes.set_xlim(0.0, max(1.0, float(ordered["importance"].max()) * 1.15))
    axes.set_xlabel("Share of GBT Feature Importance")
    return save(figure, output_directory, TASK2_FEATURE_IMPORTANCE_FIGURE_FILE)


def draw_task2_figures(
    test_tables: dict[str, pandas.DataFrame],
    skill: pandas.DataFrame,
    importances: pandas.DataFrame,
    shipped_model: str,
    figure_directory: Path,
) -> list[Path]:
    """Draw the 4 Task 2 figures into a folder and return the paths of the PNG and PDF files in drawing order."""
    paths = []
    with figure_style():
        paths += generate_reliability(test_tables[RELIABILITY_FILE], shipped_model, figure_directory)
        paths += generate_skill_by_threshold(skill, shipped_model, figure_directory)
        paths += generate_skill_by_slice(skill, shipped_model, figure_directory)
    with figure_style("bar"):
        paths += generate_feature_importance(importances, figure_directory)
    return paths
