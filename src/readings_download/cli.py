"""Command line of readings-download: the yearly rainfall CSV files from the data.gov.sg API into bronze.

For each year of `--years`, the step writes `<data root>/bronze/HistoricalRainfallacrossSingapore<year>.csv` with the
calls of `fetch_dataset_file`, or skips the year when that file exists. A year that fails stops the step with exit
code 1 and a message that names the manual download page of config.toml. The years after it are not tried.

The step writes `<data root>/runs/<run name>/summary.json`. Its counts are years_requested, files_skipped,
files_downloaded, bytes_downloaded, requests_sent, retries, skipped_years, downloaded_years and downloaded_sha256
(year to the SHA-256 of the written file). data_version is the SHA-256 of the sorted names and sizes of the bronze
files after the run.
"""

from __future__ import annotations

import argparse
import logging
import platform
import re
from pathlib import Path

from src.config import (
    BRONZE_DIRECTORY_NAME,
    BRONZE_FILE_GLOB,
    BRONZE_FILE_NAME_FORMAT,
    BRONZE_FILE_YEAR_PATTERN,
    RUNS_LAYER,
    load_configuration,
    resolve_data_root,
)
from src.rainfall_records.run_records import (
    RunRecord,
    add_common_arguments,
    bronze_data_version,
    check_run_name,
    configure_logging,
    default_run_name,
    prepare_run_directory,
    run_step_command,
)
from src.readings_download.fetch_dataset_file import DownloadClient, DownloadError, fetch_dataset_file

STEP = "readings-download"
YEAR_RANGE_PATTERN = r"(\d{4})(?:-(\d{4}))?"

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the step."""
    parser = argparse.ArgumentParser(prog=f"run_rainfall.py {STEP}", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--years",
        default="2017-2024",
        help="years to fetch, as a range, a list or both, for example 2017-2024 or 2019,2021-2022",
    )
    parser.add_argument("--api-base-url", default=None, help="dataset API base URL (default: config.toml)")
    parser.add_argument(
        "--seconds-between-requests",
        type=float,
        default=None,
        help="wait between two requests in seconds (default: config.toml)",
    )
    parser.add_argument("--run-name", default=None, help="run folder name under runs/ (default: step and time)")
    add_common_arguments(parser)
    return parser


def parse_years(text: str, known_years: set[int]) -> list[int]:
    """Return the sorted years of a `--years` value such as `2017-2024` or `2019,2021-2022`.

    Raises:
        ValueError: When a part is not a year or a range of years, or a year has no dataset ID in config.toml.
    """
    years: set[int] = set()
    for part in text.split(","):
        match = re.fullmatch(YEAR_RANGE_PATTERN, part.strip())
        if match is None:
            raise ValueError(f"--years part {part!r} is not a year or a range such as 2017-2024")
        first_year = int(match.group(1))
        last_year = int(match.group(2) or first_year)
        if last_year < first_year:
            raise ValueError(f"--years range {part!r} ends before it starts")
        years.update(range(first_year, last_year + 1))
    unknown_years = sorted(years - known_years)
    if unknown_years:
        raise ValueError(f"years {unknown_years} have no dataset ID in the [download] section of config.toml")
    return sorted(years)


def bronze_files_present(bronze_directory: Path) -> list[Path]:
    """Return the bronze CSV files of a folder, sorted by name."""
    return sorted(
        path for path in bronze_directory.glob(BRONZE_FILE_GLOB) if re.search(BRONZE_FILE_YEAR_PATTERN, path.name)
    )


def download_readings(args: argparse.Namespace, records: list[RunRecord]) -> None:
    """Run the download: skip each year whose bronze file exists and fetch the others.

    Raises:
        ValueError: When `--years`, `--api-base-url`, `--seconds-between-requests` or the run name is invalid, or the
            run folder exists.
        DownloadError: When a year fails. The message names the manual download page.
    """
    configuration = load_configuration()
    settings = configuration.download
    known_years = {int(year) for year in settings.dataset_ids}
    years = parse_years(args.years, known_years)
    api_base_url = (args.api_base_url or settings.api_base_url).rstrip("/")
    if not api_base_url.startswith(("https://", "http://")):
        raise ValueError(f"--api-base-url {api_base_url!r} must start with https:// or http://")
    seconds_between_requests = (
        settings.seconds_between_requests if args.seconds_between_requests is None else args.seconds_between_requests
    )
    if seconds_between_requests < 0:
        raise ValueError(f"--seconds-between-requests {seconds_between_requests} must be 0 or more")
    data_root = resolve_data_root(args.data_root)
    bronze_directory = data_root / BRONZE_DIRECTORY_NAME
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
        device={"host": platform.node()},
    )
    records.append(record)
    bronze_directory.mkdir(parents=True, exist_ok=True)
    client = DownloadClient(settings, api_base_url, seconds_between_requests)
    skipped_years: list[int] = []
    downloaded_sha256: dict[str, str] = {}
    bytes_downloaded = 0
    for year in years:
        bronze_path = bronze_directory / BRONZE_FILE_NAME_FORMAT.format(year=year)
        if bronze_path.exists():
            logger.info("%d: %s exists, %d bytes, skipped", year, bronze_path.name, bronze_path.stat().st_size)
            skipped_years.append(year)
            continue
        logger.info("%d: fetching dataset %s", year, settings.dataset_ids[str(year)])
        try:
            size_bytes, sha256 = fetch_dataset_file(client, settings.dataset_ids[str(year)], year, bronze_path)
        except DownloadError as error:
            raise DownloadError(
                f"{error}. Download the {year} file by hand from {settings.manual_download_url} and save it as "
                f"{bronze_path}"
            ) from None
        logger.info("%d: wrote %s, %d bytes, sha256 %s", year, bronze_path.name, size_bytes, sha256)
        bytes_downloaded += size_bytes
        downloaded_sha256[str(year)] = sha256

    record.data_version = bronze_data_version(bronze_files_present(bronze_directory))
    record.counts = {
        "years_requested": len(years),
        "files_skipped": len(skipped_years),
        "files_downloaded": len(downloaded_sha256),
        "bytes_downloaded": bytes_downloaded,
        "requests_sent": client.requests_sent,
        "retries": client.retries,
        "skipped_years": skipped_years,
        "downloaded_years": [int(year) for year in downloaded_sha256],
        "downloaded_sha256": downloaded_sha256,
    }
    logger.info("counts %s", record.counts)
    record.write_summary("success")
    logger.info("wrote %s", run_directory)


def main(argv: list[str] | None = None) -> int:
    """Run readings-download with command-line arguments and return the exit code."""
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose)
    return run_step_command(STEP, args.verbose, lambda records: download_readings(args, records))
