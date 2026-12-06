"""Command line of report-assets: report figures, tables and number macros from pattern and evaluation runs.

Reads the 7 Task 1 tables in `<data root>/<pattern run>/task1/`, checks each against its schema, and reads the
summary.json of the silver run that the pattern run names in its input_runs. That summary must still have the
SHA-256 that the pattern run recorded. Writes `runs/<run name>/` with:
    figures/: the 7 Task 1 figures as PDF and as PNG at 300 dpi.
    tables/task1_numbers.tex and tables/task1_numbers.csv: one macro per measured number and the source of each.
    summary.json, with data_version, sample and covered_days_of_month copied from the pattern run. Counts:
        figure_files, macros and macros_not_available.

The options `--evaluation-run` (a model-evaluation run on the validation split), `--test-evaluation-run` (a
model-evaluation run on the test split) and `--model-run` (a model bundle, as `models/<run name>` under the data root
or as a folder path) go together. They add the Task 2 assets of build_task2_assets and the Task 2 macros of
build_number_macros: 4 more figures, tables/task2_numbers.tex and .csv, tables/task2_metrics.tex,
tables/task2_test_skill.csv, tables/task2_feature_importance.csv and tables/task2_derived_values.csv. The summary adds
the counts task2_macros and task2_macros_not_available.

The shipped model is the model_name of the bundle's feature_settings.json, and the test run must hold it. Every
bundle file must match its SHA-256 in bundle.json. The value fit_seconds comes from the training runs that the
validation run names in input_runs. The shipped run is the one model-training run with the shipped model_name that
the test run names in input_runs. Its summary.json gives the test counts, the final fit seconds and the GBT settings
of the fit, and its predictions.parquet gives the positive-row Brier share. The summary of each of these runs must
still have the SHA-256 that the evaluation run recorded.

With `--output-directory <folder>`, the step then copies figures/ and tables/ into `<folder>/figures/` and
`<folder>/tables/`, and replaces files of the same name there.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import shutil
from pathlib import Path

import pandas

from src.config import (
    BRIER_DIFFERENCE_RANGES_FILE,
    BUNDLE_MANIFEST_FILE,
    BUNDLE_MODEL_DIRECTORY,
    DAILY_CYCLE_BY_SEASON_TABLE_FILE,
    EVALUATION_METRICS_FILE,
    EXCEEDANCE_BY_SEASON_TABLE_FILE,
    FEATURE_SETTINGS_FILE,
    FIGURES_DIRECTORY,
    GOLD_LAYER,
    MONTH_BY_YEAR_TABLE_FILE,
    PREDICTIONS_FILE,
    RAIN_EVENTS_TABLE_FILE,
    RELIABILITY_FILE,
    RUNS_LAYER,
    SILVER_LAYER,
    SKILL_SUMMARY_FILE,
    STATION_MAPS_BY_SEASON_TABLE_FILE,
    SUMMARY_FILE,
    TABLES_DIRECTORY,
    TASK1_DIRECTORY,
    TASK1_NUMBERS_CSV_FILE,
    TASK1_NUMBERS_TEX_FILE,
    TASK2_DERIVED_VALUES_FILE,
    TASK2_FEATURE_IMPORTANCE_FILE,
    TASK2_METRICS_TABLE_FILE,
    TASK2_NUMBERS_CSV_FILE,
    TASK2_NUMBERS_TEX_FILE,
    TASK2_TEST_SKILL_FILE,
    WINDOWS_OVER_20MM_TABLE_FILE,
    YEARS_TABLE_FILE,
    Configuration,
    load_configuration,
    resolve_data_root,
)
from src.rainfall_records.data_schemas import (
    DAILY_CYCLE_BY_SEASON_TABLE_SCHEMA,
    EXCEEDANCE_BY_SEASON_TABLE_SCHEMA,
    MONTH_BY_YEAR_TABLE_SCHEMA,
    NOT_AVAILABLE_TEXT,
    RAIN_EVENTS_TABLE_SCHEMA,
    STATION_MAPS_BY_SEASON_TABLE_SCHEMA,
    WINDOWS_OVER_20MM_TABLE_SCHEMA,
    YEARS_TABLE_SCHEMA,
    read_task1_table,
)
from src.rainfall_records.run_records import (
    RunRecord,
    add_common_arguments,
    check_bundle_manifest,
    check_new_run_directory,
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
    write_text_atomically,
)
from src.report_assets.build_number_macros import (
    DERIVED_VALUES_SOURCE,
    FEATURE_IMPORTANCE_SOURCE,
    FIT_SECONDS_MODELS,
    SHIPPED_SUMMARY_SOURCE,
    TEST_METRICS_SOURCE,
    TEST_RANGES_SOURCE,
    TEST_SKILL_SOURCE,
    TEST_SKILL_SUMMARY_SOURCE,
    VALIDATION_SKILL_SOURCE,
    MacroSource,
    build_number_rows,
    build_task2_number_rows,
    fit_seconds_source,
    render_macro_file,
)
from src.report_assets.build_task2_assets import (
    FEATURE_GROUPS,
    derived_value_macros,
    derived_values_table,
    draw_task2_figures,
    read_evaluation_tables,
    read_model_feature_importances,
    read_share_rows,
    render_metric_table,
    shipped_gbt_settings,
    test_skill_table,
)
from src.report_assets.draw_task1_figures import draw_task1_figures

STEP = "report-assets"
PATTERN_STEP = "pattern-analysis"
EVALUATION_STEP = "model-evaluation"
TRAINING_STEP = "model-training"
VALIDATION_SPLIT = "validation"
TEST_SPLIT = "test"
TASK1_TABLE_SCHEMAS = {
    YEARS_TABLE_FILE: YEARS_TABLE_SCHEMA,
    MONTH_BY_YEAR_TABLE_FILE: MONTH_BY_YEAR_TABLE_SCHEMA,
    DAILY_CYCLE_BY_SEASON_TABLE_FILE: DAILY_CYCLE_BY_SEASON_TABLE_SCHEMA,
    STATION_MAPS_BY_SEASON_TABLE_FILE: STATION_MAPS_BY_SEASON_TABLE_SCHEMA,
    WINDOWS_OVER_20MM_TABLE_FILE: WINDOWS_OVER_20MM_TABLE_SCHEMA,
    RAIN_EVENTS_TABLE_FILE: RAIN_EVENTS_TABLE_SCHEMA,
    EXCEEDANCE_BY_SEASON_TABLE_FILE: EXCEEDANCE_BY_SEASON_TABLE_SCHEMA,
}

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the step."""
    parser = argparse.ArgumentParser(prog=f"run_rainfall.py {STEP}", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--pattern-run", required=True, help="gold pattern-analysis run, for example gold/smoke/patterns"
    )
    parser.add_argument(
        "--evaluation-run", default=None, help="model-evaluation run on the validation split, for example runs/x"
    )
    parser.add_argument(
        "--test-evaluation-run", default=None, help="model-evaluation run on the test split, for example runs/y"
    )
    parser.add_argument(
        "--model-run", default=None, help="model bundle: models/<run name> under the data root, or a folder path"
    )
    parser.add_argument("--run-name", default=None, help="run folder name under runs/ (default: step and time)")
    parser.add_argument(
        "--output-directory",
        default=None,
        help="folder that receives copies of figures/ and tables/, for example report",
    )
    add_common_arguments(parser)
    return parser


def read_silver_summary(data_root: Path, pattern_summary: dict[str, object]) -> tuple[str, dict[str, object], str]:
    """Return the name, the summary and the summary SHA-256 of the silver run that a pattern run read.

    Raises:
        ValueError: When the pattern run names no silver input run, or the silver summary.json changed after the
            pattern run read it.
    """
    input_runs = pattern_summary.get("input_runs")
    silver_runs = [
        entry
        for entry in (input_runs if isinstance(input_runs, list) else [])
        if isinstance(entry, dict) and str(entry.get("name", "")).startswith(f"{SILVER_LAYER}/")
    ]
    if not silver_runs:
        raise ValueError(f"the pattern run names no {SILVER_LAYER} input run in input_runs; rerun pattern-analysis")
    silver_name = str(silver_runs[0]["name"])
    _, silver_summary, silver_sha256 = read_input_run(data_root, silver_name, SILVER_LAYER)
    if silver_sha256 != silver_runs[0].get("summary_sha256"):
        raise ValueError(
            f"{silver_name}/{SUMMARY_FILE} changed after the pattern run read it; rerun pattern-analysis on it"
        )
    return silver_name, silver_summary, silver_sha256


def resolve_output_directory(value: str | None) -> Path | None:
    """Return the absolute output folder, or None when the option is absent.

    Raises:
        FileNotFoundError: When the parent folder of the output folder does not exist.
        ValueError: When the path, or its figures or tables entry, exists and is not a folder.
    """
    if value is None:
        return None
    directory = Path(value).resolve()
    if directory.exists() and not directory.is_dir():
        raise ValueError(f"--output-directory {directory} exists and is not a folder; name a folder")
    if not directory.parent.is_dir():
        raise FileNotFoundError(f"--output-directory {directory} has no parent folder; create {directory.parent}")
    for folder_name in (FIGURES_DIRECTORY, TABLES_DIRECTORY):
        target_folder = directory / folder_name
        if target_folder.exists() and not target_folder.is_dir():
            raise ValueError(f"{target_folder} exists and is not a folder; move it or name another --output-directory")
    return directory


def copy_assets(run_directory: Path, output_directory: Path) -> list[Path]:
    """Copy the files of figures/ and tables/ into the output folder through temporary sibling files."""
    copied = []
    for folder_name in (FIGURES_DIRECTORY, TABLES_DIRECTORY):
        target_folder = output_directory / folder_name
        target_folder.mkdir(parents=True, exist_ok=True)
        for source in sorted((run_directory / folder_name).iterdir()):
            target = target_folder / source.name
            temporary_target = target_folder / f".{source.name}.partial"
            shutil.copyfile(source, temporary_target)
            temporary_target.replace(target)
            copied.append(target)
    return copied


@dataclasses.dataclass(frozen=True)
class Task2Inputs:
    """The checked Task 2 inputs of a report-assets run.

    Attributes:
        shipped_model: The model_name of the bundle.
        bundle_directory: The bundle folder.
        test_tables: The tables of the test evaluation run by file name.
        validation_tables: metrics.csv and skill_summary.csv of the validation evaluation run by file name.
        shipped_directory: The folder of the shipped run.
        shipped_summary: The summary.json of the shipped run.
        macro_sources: The source of each Task 2 macro source key, without the tables that the run derives.
        input_runs: The input_runs entries of the evaluation runs, the bundle and the training runs.
        source_names: The names of the evaluation runs and the bundle, for the header of the generated files.
    """

    shipped_model: str
    bundle_directory: Path
    test_tables: dict[str, pandas.DataFrame]
    validation_tables: dict[str, pandas.DataFrame]
    shipped_directory: Path
    shipped_summary: dict[str, object]
    macro_sources: dict[str, MacroSource]
    input_runs: list[dict[str, str]]
    source_names: tuple[str, ...]


def task2_requested(args: argparse.Namespace) -> bool:
    """Return True when the Task 2 options are given.

    Raises:
        ValueError: When some, but not all, of the 3 Task 2 options are given.
    """
    given = [args.evaluation_run, args.test_evaluation_run, args.model_run]
    if any(value is not None for value in given) and not all(value is not None for value in given):
        raise ValueError("--evaluation-run, --test-evaluation-run and --model-run go together; give all 3 or none")
    return all(value is not None for value in given)


def read_evaluation_run(data_root: Path, evaluation_run: str, split: str) -> tuple[Path, dict[str, object], str]:
    """Return the folder, summary and summary SHA-256 of a successful model-evaluation run on a split.

    Raises:
        FileNotFoundError: When the run or its summary.json does not exist.
        ValueError: When the run is not a successful model-evaluation run on the split.
    """
    directory, summary, summary_sha256 = read_input_run(data_root, evaluation_run, RUNS_LAYER)
    if summary.get("step") != EVALUATION_STEP or summary.get("split") != split:
        raise ValueError(
            f"input run {evaluation_run} has step {summary.get('step')!r} and split {summary.get('split')!r}; "
            f"name a {EVALUATION_STEP} run on the {split} split"
        )
    return directory, summary, summary_sha256


def read_bundle_model_name(directory: Path) -> str:
    """Check every bundle file against bundle.json and return the model_name of feature_settings.json.

    Raises:
        FileNotFoundError: When bundle.json does not exist.
        ValueError: When a bundle file differs from its SHA-256, or a file is missing or unlisted.
    """
    check_bundle_manifest(directory)
    settings = json.loads((directory / FEATURE_SETTINGS_FILE).read_text(encoding="utf-8"))
    return str(settings["model_name"])


def training_sources(
    data_root: Path, evaluation_run: str, evaluation_summary: dict[str, object]
) -> tuple[dict[str, MacroSource], list[dict[str, str]]]:
    """Return the fit-seconds source of LR and GBT and the input_runs entries of their training runs.

    The training run of a model is the input run of the validation evaluation whose summary has that model_name. A
    model without such a run gets the evaluation run's summary.json as a source without content, so its macro is n/a.

    Raises:
        ValueError: When a training summary changed after the evaluation run read it.
    """
    sources = {
        fit_seconds_source(model_name): MacroSource(Path(evaluation_run) / SUMMARY_FILE)
        for model_name in FIT_SECONDS_MODELS
    }
    entries = []
    input_runs = evaluation_summary.get("input_runs")
    for entry in input_runs if isinstance(input_runs, list) else []:
        name = str(entry.get("name", ""))
        _, summary, summary_sha256 = read_input_run(data_root, name, RUNS_LAYER)
        model_name = summary.get("model_name")
        if summary.get("step") != TRAINING_STEP or model_name not in FIT_SECONDS_MODELS:
            continue
        if summary_sha256 != entry.get("summary_sha256"):
            raise ValueError(f"{name}/{SUMMARY_FILE} changed after {evaluation_run} read it; rerun model-evaluation")
        sources[fit_seconds_source(str(model_name))] = MacroSource(Path(name) / SUMMARY_FILE, summary=summary)
        entries.append({"name": name, "summary_sha256": summary_sha256})
    return sources, entries


def read_shipped_run(
    data_root: Path, test_evaluation_run: str, test_summary: dict[str, object], shipped_model: str
) -> tuple[Path, str, dict[str, object], str]:
    """Return the folder, name, summary and summary SHA-256 of the training run of the shipped model.

    The shipped run is the model-training run with the shipped model_name that the test evaluation run names in
    input_runs.

    Raises:
        ValueError: When the test run names no such run or 2 or more, or the summary changed after the test
            evaluation run read it.
    """
    matches = []
    input_runs = test_summary.get("input_runs")
    for entry in input_runs if isinstance(input_runs, list) else []:
        name = str(entry.get("name", ""))
        directory, summary, summary_sha256 = read_input_run(data_root, name, RUNS_LAYER)
        if summary.get("step") == TRAINING_STEP and summary.get("model_name") == shipped_model:
            matches.append((directory, name, summary, summary_sha256, entry.get("summary_sha256")))
    if len(matches) != 1:
        raise ValueError(
            f"test evaluation run {test_evaluation_run} names {len(matches)} {TRAINING_STEP} runs of {shipped_model} "
            "in input_runs, expected 1; evaluate the test predictions of the final run of the bundle"
        )
    directory, name, summary, summary_sha256, recorded_sha256 = matches[0]
    if summary_sha256 != recorded_sha256:
        raise ValueError(f"{name}/{SUMMARY_FILE} changed after {test_evaluation_run} read it; rerun model-evaluation")
    return directory, name, summary, summary_sha256


def read_task2_inputs(data_root: Path, args: argparse.Namespace) -> Task2Inputs:
    """Read and check the validation and test evaluation runs, the bundle and the training summaries.

    Raises:
        FileNotFoundError: When a run, a table or the bundle does not exist.
        ValueError: When a run is not a successful evaluation run on its split, a table breaks its schema, or the
            bundle differs from bundle.json. Also when the test run lacks the bundle's model or its training run, or a
            training summary changed.
    """
    validation_directory, validation_summary, validation_sha256 = read_evaluation_run(
        data_root, args.evaluation_run, VALIDATION_SPLIT
    )
    test_directory, test_summary, test_sha256 = read_evaluation_run(data_root, args.test_evaluation_run, TEST_SPLIT)
    bundle_directory = resolve_bundle_directory(data_root, args.model_run)
    shipped_model = read_bundle_model_name(bundle_directory)
    validation_tables = read_evaluation_tables(validation_directory, (EVALUATION_METRICS_FILE, SKILL_SUMMARY_FILE))
    test_tables = read_evaluation_tables(
        test_directory, (EVALUATION_METRICS_FILE, RELIABILITY_FILE, SKILL_SUMMARY_FILE, BRIER_DIFFERENCE_RANGES_FILE)
    )
    test_models = sorted(set(test_tables[EVALUATION_METRICS_FILE]["model_name"]))
    if shipped_model not in test_models:
        raise ValueError(
            f"test evaluation run {args.test_evaluation_run} holds {test_models} and not {shipped_model}, the model of "
            f"the bundle {args.model_run}; evaluate the test predictions of that final run"
        )
    sources, training_entries = training_sources(data_root, args.evaluation_run, validation_summary)
    shipped_directory, shipped_run, shipped_summary, shipped_sha256 = read_shipped_run(
        data_root, args.test_evaluation_run, test_summary, shipped_model
    )
    test_path = Path(args.test_evaluation_run)
    sources |= {
        VALIDATION_SKILL_SOURCE: MacroSource(
            Path(args.evaluation_run) / SKILL_SUMMARY_FILE, table=validation_tables[SKILL_SUMMARY_FILE]
        ),
        TEST_METRICS_SOURCE: MacroSource(
            test_path / EVALUATION_METRICS_FILE, table=test_tables[EVALUATION_METRICS_FILE]
        ),
        TEST_RANGES_SOURCE: MacroSource(
            test_path / BRIER_DIFFERENCE_RANGES_FILE, table=test_tables[BRIER_DIFFERENCE_RANGES_FILE]
        ),
        TEST_SKILL_SUMMARY_SOURCE: MacroSource(test_path / SKILL_SUMMARY_FILE, table=test_tables[SKILL_SUMMARY_FILE]),
        SHIPPED_SUMMARY_SOURCE: MacroSource(Path(shipped_run) / SUMMARY_FILE, summary=shipped_summary),
    }
    return Task2Inputs(
        shipped_model=shipped_model,
        bundle_directory=bundle_directory,
        test_tables=test_tables,
        validation_tables=validation_tables,
        shipped_directory=shipped_directory,
        shipped_summary=shipped_summary,
        macro_sources=sources,
        input_runs=[
            {"name": args.evaluation_run, "summary_sha256": validation_sha256},
            {"name": args.test_evaluation_run, "summary_sha256": test_sha256},
            {"name": args.model_run, "bundle_sha256": file_sha256(bundle_directory / BUNDLE_MANIFEST_FILE)},
            *training_entries,
            {"name": shipped_run, "summary_sha256": shipped_sha256},
        ],
        source_names=(args.evaluation_run, args.test_evaluation_run, args.model_run),
    )


@dataclasses.dataclass(frozen=True)
class Task2Assets:
    """The Task 2 tables of a report-assets run, made before its run folder exists."""

    inputs: Task2Inputs
    skill: pandas.DataFrame
    importances: pandas.DataFrame
    derived: pandas.DataFrame
    numbers: pandas.DataFrame


def build_task2_assets(inputs: Task2Inputs, configuration: Configuration, run_name: str) -> Task2Assets:
    """Derive the test skill and derived values tables, read the feature importances and resolve every Task 2 macro.

    Raises:
        FileNotFoundError: When the shipped run has no predictions.parquet.
        ValueError: When the test metrics hold no lookup_table row, the shipped run's summary lacks its GBT settings,
            the model has no feature importances, or a macro cannot take its value.
    """
    skill = test_skill_table(inputs.test_tables[EVALUATION_METRICS_FILE])
    gbt_settings = shipped_gbt_settings(inputs.shipped_summary)
    derived = derived_values_table(
        inputs.test_tables[EVALUATION_METRICS_FILE],
        inputs.validation_tables,
        read_share_rows(inputs.shipped_directory / PREDICTIONS_FILE, inputs.shipped_model),
        inputs.shipped_model,
        gbt_settings,
    )
    importances = read_model_feature_importances(inputs.bundle_directory / BUNDLE_MODEL_DIRECTORY, configuration.spark)
    tables_path = Path(RUNS_LAYER) / run_name / TABLES_DIRECTORY
    numbers = build_task2_number_rows(
        inputs.shipped_model,
        inputs.macro_sources
        | {
            TEST_SKILL_SOURCE: MacroSource(tables_path / TASK2_TEST_SKILL_FILE, table=skill),
            DERIVED_VALUES_SOURCE: MacroSource(tables_path / TASK2_DERIVED_VALUES_FILE, table=derived),
            FEATURE_IMPORTANCE_SOURCE: MacroSource(tables_path / TASK2_FEATURE_IMPORTANCE_FILE, table=importances),
        },
        tuple(group for group, _ in FEATURE_GROUPS),
        derived_value_macros(gbt_settings),
    )
    return Task2Assets(inputs, skill, importances, derived, numbers)


def write_task2_assets(assets: Task2Assets, run_directory: Path) -> int:
    """Write the Task 2 tables and figures into a run folder and return the number of figure files."""
    tables_directory = run_directory / TABLES_DIRECTORY
    sources = ", ".join(assets.inputs.source_names)
    header_lines = [
        f"Generated by run_rainfall.py {STEP} from {sources}. Do not edit.",
        f"The source of each macro is in {TASK2_NUMBERS_CSV_FILE}.",
    ]
    write_text_atomically(tables_directory / TASK2_NUMBERS_TEX_FILE, render_macro_file(assets.numbers, header_lines))
    write_text_atomically(tables_directory / TASK2_NUMBERS_CSV_FILE, assets.numbers.to_csv(index=False))
    write_text_atomically(
        tables_directory / TASK2_METRICS_TABLE_FILE,
        render_metric_table(assets.numbers, assets.inputs.shipped_model, header_lines),
    )
    write_text_atomically(tables_directory / TASK2_TEST_SKILL_FILE, assets.skill.to_csv(index=False))
    write_text_atomically(tables_directory / TASK2_FEATURE_IMPORTANCE_FILE, assets.importances.to_csv(index=False))
    write_text_atomically(tables_directory / TASK2_DERIVED_VALUES_FILE, assets.derived.to_csv(index=False))
    figure_paths = draw_task2_figures(
        assets.inputs.test_tables,
        assets.skill,
        assets.importances,
        assets.inputs.shipped_model,
        run_directory / FIGURES_DIRECTORY,
    )
    return len(figure_paths)


def macro_counts(prefix: str, numbers: pandas.DataFrame) -> dict[str, object]:
    """Return the summary counts of a macro file: macros and macros_not_available, with a name prefix."""
    return {
        f"{prefix}macros": len(numbers),
        f"{prefix}macros_not_available": int((numbers["formatted"] == NOT_AVAILABLE_TEXT).sum()),
    }


def write_assets(args: argparse.Namespace, records: list[RunRecord]) -> None:
    """Run report-assets: read the Task 1 tables and resolve every macro, then write the figures, macros and summary.

    The reads and checks run before the run folder exists, so a failed check writes no file.

    Raises:
        FileNotFoundError: When the pattern run, a table or the silver run does not exist.
        ValueError: When the pattern run is not a successful pattern-analysis run, a table breaks its schema, the
            silver summary changed, the run folder exists, or a macro cannot take its value.
    """
    configuration = load_configuration()
    data_root = resolve_data_root(args.data_root)
    pattern_directory, pattern_summary, pattern_sha256 = read_input_run(data_root, args.pattern_run, GOLD_LAYER)
    if pattern_summary.get("step") != PATTERN_STEP:
        raise ValueError(f"input run {args.pattern_run} has step {pattern_summary.get('step')!r}, not {PATTERN_STEP}")
    task1_directory = pattern_directory / TASK1_DIRECTORY
    tables: dict[str, pandas.DataFrame] = {
        file_name: read_task1_table(task1_directory / file_name, schema)
        for file_name, schema in TASK1_TABLE_SCHEMAS.items()
    }
    silver_name, silver_summary, silver_sha256 = read_silver_summary(data_root, pattern_summary)
    task2_inputs = read_task2_inputs(data_root, args) if task2_requested(args) else None
    output_directory = resolve_output_directory(args.output_directory)
    run_name = args.run_name or default_run_name(STEP)
    check_new_run_directory(data_root, RUNS_LAYER, run_name)
    task1_source = Path(args.pattern_run) / TASK1_DIRECTORY
    numbers = build_number_rows(
        tables,
        {file_name: task1_source / file_name for file_name in tables},
        silver_summary,
        Path(silver_name) / SUMMARY_FILE,
    )
    task2_assets = None if task2_inputs is None else build_task2_assets(task2_inputs, configuration, run_name)

    run_directory = prepare_run_directory(data_root, RUNS_LAYER, run_name)
    record = RunRecord(
        step=STEP,
        layer=RUNS_LAYER,
        run_name=run_name,
        run_directory=run_directory,
        arguments=vars(args),
        configuration=configuration.as_dictionary(),
        device=describe_device(configuration.spark.master if task2_assets is not None else "none"),
        input_runs=[
            {"name": args.pattern_run, "summary_sha256": pattern_sha256},
            {"name": silver_name, "summary_sha256": silver_sha256},
            *(task2_inputs.input_runs if task2_inputs is not None else []),
        ],
        data_version=input_data_version(pattern_summary),
        sample=str(pattern_summary.get("sample", "full")),
        covered_days_of_month=input_covered_days_of_month(pattern_summary),
    )
    records.append(record)

    figure_directory = run_directory / FIGURES_DIRECTORY
    figure_directory.mkdir()
    figure_paths = draw_task1_figures(tables, figure_directory)

    tables_directory = run_directory / TABLES_DIRECTORY
    tables_directory.mkdir()
    header_lines = [
        f"Generated by run_rainfall.py {STEP} from {args.pattern_run} and {silver_name}. Do not edit.",
        f"The source of each macro is in {TASK1_NUMBERS_CSV_FILE}.",
    ]
    write_text_atomically(tables_directory / TASK1_NUMBERS_TEX_FILE, render_macro_file(numbers, header_lines))
    write_text_atomically(tables_directory / TASK1_NUMBERS_CSV_FILE, numbers.to_csv(index=False))

    task2_figure_files = 0 if task2_assets is None else write_task2_assets(task2_assets, run_directory)
    record.counts = {"figure_files": len(figure_paths) + task2_figure_files, **macro_counts("", numbers)}
    if task2_assets is not None:
        record.counts |= macro_counts("task2_", task2_assets.numbers)
    if output_directory is not None:
        copied = copy_assets(run_directory, output_directory)
        record.counts["copied_files"] = len(copied)
        logger.info("copied %d files into %s", len(copied), output_directory)
    logger.info("counts %s", record.counts)
    record.write_summary("success")
    logger.info("wrote %s", run_directory)


def main(argv: list[str] | None = None) -> int:
    """Run report-assets with command-line arguments and return the exit code."""
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose)
    return run_step_command(STEP, args.verbose, lambda records: write_assets(args, records))
