"""Run folders, input runs and the run summary.

Each step writes one run folder, `<data root>/<layer>/<run name>/`, and writes `summary.json` last. A step refuses a
run folder that exists, except under `<layer>/smoke/`, where a rerun replaces the folder. A step reads an input run
only when its `summary.json` has `exit_status` `success`.

`summary.json` keys: step, layer, run_name, command, arguments, configuration, git_commit, git_dirty, input_runs
(name and SHA-256 of each input run's summary.json), data_version, seeds, sample (`full` or `smoke`),
covered_days_of_month (null for every day, else the list of days), uv_lock_sha256, device, started_at, finished_at,
duration_seconds, counts, the step fields, exit_status (`running`, `success` or `failed`) and, for a failed run,
error. Step fields are keys that one step adds, for example change, prediction and model_name of a model run. When
the git tree is dirty, `git_diff.patch` beside it holds `git diff HEAD`. When git fails, git_commit and git_dirty are
null.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from src.config import (
    BUNDLE_MANIFEST_FILE,
    GIT_DIFF_FILE,
    LAYERS,
    MODELS_LAYER,
    REPOSITORY_ROOT,
    SMOKE_FOLDER_NAME,
    SUMMARY_FILE,
    UV_LOCK_FILE,
)

logger = logging.getLogger(__name__)
MAXIMUM_ERROR_CHARACTERS = 600


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options that every step accepts: --data-root and --verbose."""
    parser.add_argument("--data-root", default=None, help="data root folder (default: RAINFALL_DATA_ROOT or config)")
    parser.add_argument("--verbose", action="store_true", help="log at debug level and show tracebacks")


def configure_logging(verbose: bool) -> None:
    """Send log records to stderr, at debug level when verbose."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    # py4j logs every call to the Java gateway at debug level.
    logging.getLogger("py4j").setLevel(logging.WARNING)
    # fontTools logs each font subset of a PDF figure at info level.
    logging.getLogger("fontTools").setLevel(logging.WARNING)


def default_run_name(step: str) -> str:
    """Return `<step>-<YYYYmmdd-HHMMSS>` for the current local time."""
    return f"{step}-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in blocks of 1 MiB."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bronze_data_version(files: list[Path]) -> str:
    """Return the SHA-256 of the sorted list of bronze file names and sizes, one line of name, tab and bytes each."""
    lines = sorted(f"{path.name}\t{path.stat().st_size}" for path in files)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def write_text_atomically(path: Path, text: str) -> None:
    """Write text to a temporary sibling file, then move it onto the path."""
    temporary_path = path.with_name(f".{path.name}.partial")
    temporary_path.write_text(text, encoding="utf-8")
    temporary_path.replace(path)


def check_run_name(run_name: str) -> None:
    """Refuse a run name that is empty, absolute or leaves its layer folder.

    Raises:
        ValueError: When the name is empty, absolute, or holds `..` or `.` parts.
    """
    parts = Path(run_name).parts
    if not run_name or Path(run_name).is_absolute() or any(part in ("..", ".") for part in parts):
        raise ValueError(f"run name {run_name!r} must be a relative path inside its layer, for example smoke/cleaning")


def check_new_run_directory(data_root: Path, layer: str, run_name: str) -> Path:
    """Return the run folder `<data root>/<layer>/<run name>/` after the checks that a step may write it.

    Args:
        data_root: The data root.
        layer: `silver`, `gold`, `runs` or `models`.
        run_name: The run name, relative to the layer folder.

    Raises:
        ValueError: When the layer is unknown, the run name is invalid, or the run folder exists outside smoke/.
    """
    if layer not in LAYERS:
        raise ValueError(f"layer {layer!r} is not one of {LAYERS}")
    check_run_name(run_name)
    layer_directory = data_root / layer
    run_directory = layer_directory / run_name
    if run_directory.exists():
        smoke_directory = (layer_directory / SMOKE_FOLDER_NAME).resolve()
        if smoke_directory not in run_directory.resolve().parents:
            raise ValueError(f"run folder {run_directory} exists; choose another --run-name")
    return run_directory


def prepare_run_directory(data_root: Path, layer: str, run_name: str) -> Path:
    """Return a new, empty run folder `<data root>/<layer>/<run name>/`.

    A folder under `<layer>/smoke/` that exists is removed first. Any other folder that exists is refused.

    Args:
        data_root: The data root.
        layer: `silver`, `gold`, `runs` or `models`.
        run_name: The run name, relative to the layer folder.

    Returns:
        The created run folder.

    Raises:
        ValueError: When the layer is unknown, the run name is invalid, or the run folder exists outside smoke/.
    """
    run_directory = check_new_run_directory(data_root, layer, run_name)
    if run_directory.exists():
        logger.info("replacing smoke run folder %s", run_directory)
        shutil.rmtree(run_directory)
    run_directory.mkdir(parents=True)
    return run_directory


def folder_file_hashes(directory: Path, excluded_name: str) -> dict[str, str]:
    """Return the SHA-256 of every file under a folder, by path relative to it, in path order.

    Args:
        directory: The folder, for example a model bundle.
        excluded_name: A file at the top of the folder to skip, for example bundle.json, which holds these hashes.
    """
    return {
        path.relative_to(directory).as_posix(): file_sha256(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.relative_to(directory).as_posix() != excluded_name
    }


def resolve_bundle_directory(data_root: Path, model_run: str) -> Path:
    """Return the folder of a model bundle: `models/<run name>` under the data root, else a folder path.

    Raises:
        FileNotFoundError: When neither names a folder.
    """
    candidate = Path(model_run)
    if not candidate.is_absolute() and candidate.parts[:1] == (MODELS_LAYER,) and (data_root / candidate).is_dir():
        return data_root / candidate
    if candidate.is_dir():
        return candidate.resolve()
    raise FileNotFoundError(
        f"--model-run {model_run} names no folder, neither under {data_root} nor as a path; run model-training "
        "--fold final first or give the path of a bundle folder"
    )


def check_bundle_manifest(directory: Path) -> dict[str, str]:
    """Check every file of a model bundle against its bundle.json and return the manifest.

    Returns:
        The SHA-256 of every bundle file other than bundle.json, by path relative to the bundle.

    Raises:
        FileNotFoundError: When bundle.json does not exist.
        ValueError: When a file differs from its SHA-256, or a file is missing or unlisted.
    """
    manifest_path = directory / BUNDLE_MANIFEST_FILE
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} does not exist; name a bundle of model-training --fold final")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual = folder_file_hashes(directory, BUNDLE_MANIFEST_FILE)
    differing = sorted(name for name in set(manifest) | set(actual) if manifest.get(name) != actual.get(name))
    if differing:
        raise ValueError(
            f"model bundle {directory} differs from its {BUNDLE_MANIFEST_FILE} in {len(differing)} files, for example "
            f"{differing[:3]}; copy the bundle again"
        )
    return {str(name): str(value) for name, value in manifest.items()}


def read_input_run(data_root: Path, input_run: str, expected_layer: str) -> tuple[Path, dict[str, object], str]:
    """Return the folder, the summary and the summary SHA-256 of a finished input run.

    Args:
        data_root: The data root.
        input_run: `<layer>/<run name>`, for example `silver/smoke/cleaning`.
        expected_layer: The layer that the step reads.

    Returns:
        The run folder, its parsed summary.json and the SHA-256 of summary.json.

    Raises:
        ValueError: When the layer differs from the expected layer or the run did not succeed.
        FileNotFoundError: When the run folder or its summary.json does not exist.
    """
    check_run_name(input_run)
    layer = Path(input_run).parts[0]
    if layer != expected_layer:
        raise ValueError(f"input run {input_run!r} must start with the layer {expected_layer}/")
    run_directory = data_root / input_run
    summary_path = run_directory / SUMMARY_FILE
    if not summary_path.is_file():
        raise FileNotFoundError(f"input run {run_directory} has no {SUMMARY_FILE}; run its step first")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("exit_status") != "success":
        raise ValueError(f"input run {run_directory} has exit_status {summary.get('exit_status')!r}; rerun its step")
    return run_directory, summary, file_sha256(summary_path)


def input_data_version(input_summary: dict[str, object]) -> str | None:
    """Return the data_version of an input run's summary, which later runs copy.

    Raises:
        ValueError: When data_version is neither text nor null.
    """
    data_version = input_summary.get("data_version")
    if data_version is not None and not isinstance(data_version, str):
        raise ValueError(f"input run data_version {data_version!r} must be text or null; rerun the input step")
    return data_version


def input_covered_days_of_month(input_summary: dict[str, object]) -> list[int] | None:
    """Return the covered_days_of_month of an input run's summary: null for every day, else the days.

    Raises:
        ValueError: When the value is neither null nor a non-empty list of days from 1 to 31.
    """
    days = input_summary.get("covered_days_of_month")
    if days is None:
        return None
    if (
        not isinstance(days, list)
        or not days
        or not all(isinstance(day, int) and not isinstance(day, bool) and 1 <= day <= 31 for day in days)
    ):
        raise ValueError(
            f"input run covered_days_of_month {days!r} must be null or a list of days 1 to 31; rerun the input step"
        )
    return sorted(set(days))


def git_output(arguments: list[str]) -> str | None:
    """Return the stdout of a git command in the repository, or None with a warning when git fails.

    git fails, for example, when the code runs from a copy without a `.git` folder or without git installed.
    """
    try:
        finished = subprocess.run(["git", *arguments], cwd=REPOSITORY_ROOT, capture_output=True, text=True, check=False)
    except OSError as error:
        logger.warning("git %s did not run (%s), so the summary records null", " ".join(arguments), error)
        return None
    if finished.returncode != 0:
        logger.warning(
            "git %s exited with code %d, so the summary records null", " ".join(arguments), finished.returncode
        )
        return None
    return finished.stdout


@dataclasses.dataclass
class RunRecord:
    """The facts of one run that go into its summary.json."""

    step: str
    layer: str
    run_name: str
    run_directory: Path
    arguments: dict[str, object]
    configuration: dict[str, object]
    device: dict[str, object]
    started_at: str = dataclasses.field(default_factory=lambda: datetime.datetime.now().astimezone().isoformat())
    started_monotonic_seconds: float = dataclasses.field(default_factory=time.monotonic)
    input_runs: list[dict[str, str]] = dataclasses.field(default_factory=list)
    data_version: str | None = None
    seeds: dict[str, int] = dataclasses.field(default_factory=dict)
    sample: str = "full"
    covered_days_of_month: list[int] | None = None
    counts: dict[str, object] = dataclasses.field(default_factory=dict)
    step_fields: dict[str, object] = dataclasses.field(default_factory=dict)

    def write_summary(self, exit_status: str, error: str | None = None) -> Path:
        """Write summary.json, and git_diff.patch when the tree is dirty, and return the summary path."""
        git_status = git_output(["status", "--porcelain"])
        # None records that nobody checked the tree, because git failed.
        git_dirty = None if git_status is None else bool(git_status.strip())
        if git_dirty:
            write_text_atomically(self.run_directory / GIT_DIFF_FILE, git_output(["diff", "HEAD"]) or "")
        summary: dict[str, object] = {
            "step": self.step,
            "layer": self.layer,
            "run_name": self.run_name,
            "command": sys.argv,
            "arguments": self.arguments,
            "configuration": self.configuration,
            "git_commit": (git_output(["rev-parse", "HEAD"]) or "").strip() or None,
            "git_dirty": git_dirty,
            "input_runs": self.input_runs,
            "data_version": self.data_version,
            "seeds": self.seeds,
            "sample": self.sample,
            "covered_days_of_month": self.covered_days_of_month,
            "uv_lock_sha256": file_sha256(UV_LOCK_FILE) if UV_LOCK_FILE.is_file() else None,
            "device": self.device,
            "started_at": self.started_at,
            "finished_at": datetime.datetime.now().astimezone().isoformat(),
            "duration_seconds": round(time.monotonic() - self.started_monotonic_seconds, 3),
            "counts": self.counts,
            **self.step_fields,
            "exit_status": exit_status,
        }
        if error is not None:
            summary["error"] = error
        summary_path = self.run_directory / SUMMARY_FILE
        write_text_atomically(summary_path, json.dumps(summary, indent=2, default=str) + "\n")
        return summary_path


def describe_device(spark_master: str) -> dict[str, object]:
    """Return the host facts of a local Spark run."""
    return {"spark_master": spark_master, "cpu_count": os.cpu_count(), "host": platform.node()}


def run_step_command(step: str, verbose: bool, body: Callable[[list[RunRecord]], None]) -> int:
    """Run a step body, print one line on failure, and record a failed summary when a run folder exists.

    Args:
        step: The step name for messages.
        verbose: Show the traceback of a failure when true.
        body: The step body. It appends its RunRecord to the list once the run folder exists.

    Returns:
        The exit code: 0 on success, 1 on failure.
    """
    records: list[RunRecord] = []
    try:
        body(records)
    # A step stops on its first error of any kind, prints one line and records the failure.
    except Exception as error:
        if verbose:
            logger.exception("%s failed", step)
        # Whitespace is collapsed, so a multi-line message (for example a pandera report) stays on one line.
        message = f"{type(error).__name__}: {' '.join(str(error).split())[:MAXIMUM_ERROR_CHARACTERS]}"
        for record in records:
            record.write_summary("failed", error=message)
        print(f"{step}: {message}", file=sys.stderr)
        return 1
    return 0
