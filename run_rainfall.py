"""Entry point of the rainfall pipeline: `uv run run_rainfall.py [--data-root FOLDER] <step> [options]`.

Steps in pipeline order:
    readings-download: the yearly CSV files from the data.gov.sg API into bronze, skipping files that exist.
    readings-cleaning: bronze CSV files to the 5-minute grid in silver.
    pattern-analysis: Task 1 tables in gold from a silver cleaning run.
    feature-building: the Task 2 feature table in gold from a silver cleaning run.
    model-training: one model per walk-forward fold from a gold feature run, with the fold-year predictions in runs.
    model-evaluation: Brier score, ROC AUC, slices, reliability and skill against the lookup table from prediction runs.
    rain-prediction: the probability of rain above a threshold in the next 30 minutes for request rows, from a bundle.
    report-assets: report figures, tables and number macros in runs from a gold pattern-analysis run and, with the
        Task 2 options, from the validation and test evaluation runs and the model bundle.

The global options `--data-root` and `--verbose` go before the step name and pass on to the step. Run
`uv run run_rainfall.py <step> --help` for the options of a step.
"""

from __future__ import annotations

import argparse
import importlib
import sys

STEP_MODULES = {
    "readings-download": "src.readings_download.cli",
    "readings-cleaning": "src.readings_cleaning.cli",
    "pattern-analysis": "src.pattern_analysis.cli",
    "feature-building": "src.feature_building.cli",
    "model-training": "src.model_training.cli",
    "model-evaluation": "src.model_evaluation.cli",
    "rain-prediction": "src.rain_prediction.cli",
    "report-assets": "src.report_assets.cli",
}


def main(argv: list[str] | None = None) -> int:
    """Parse the global options, import the step's command line and run it."""
    parser = argparse.ArgumentParser(prog="run_rainfall.py", description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", default=None, help="data root folder (default: RAINFALL_DATA_ROOT or config)")
    parser.add_argument("--verbose", action="store_true", help="log at debug level and show tracebacks")
    parser.add_argument("step", choices=list(STEP_MODULES), help="pipeline step to run")
    parser.add_argument("step_arguments", nargs=argparse.REMAINDER, help="options of the step")
    args = parser.parse_args(argv)
    step_arguments = list(args.step_arguments)
    if args.data_root is not None:
        step_arguments += ["--data-root", args.data_root]
    if args.verbose:
        step_arguments.append("--verbose")
    step_module = importlib.import_module(STEP_MODULES[args.step])
    return int(step_module.main(step_arguments))


if __name__ == "__main__":
    sys.exit(main())
