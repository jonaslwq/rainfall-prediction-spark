"""Fetch one yearly rainfall CSV file from the data.gov.sg dataset API into the bronze folder.

One file takes three kinds of GET request:

1. `<api base>/<dataset id>/initiate-download` starts the export of the dataset.
2. `<api base>/<dataset id>/poll-download` answers JSON `{"code": 0, "data": {"status": ..., "url": ...}}`. The
   step polls until the status is `DOWNLOAD_SUCCESS`, at most `maximum_polls` times.
3. The `url` of that answer is a pre-signed link to the CSV file. It carries a temporary credential, so no function
   here puts it in a log record, a return value or an exception message.

Every request waits `seconds_between_requests` after the previous one, because the API allows 2 requests per
10 seconds without a key. HTTP 429 and 5xx answers are retried up to `maximum_retries` times. Any other failure
raises `DownloadError`, whose message names the request and the status only.

The file streams into `.<file name>.partial` beside its final name and is renamed when complete. The bytes received
must equal the `Content-Length` of the answer. An answer without `Content-Length` must end with a newline. The first
line must be the 12 bronze column names. A failed download removes the partial file.
"""

from __future__ import annotations

import dataclasses
import hashlib
import http.client
import json
import logging
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from src.config import PARTIAL_FILE_SUFFIX, DownloadSettings
from src.rainfall_records.data_schemas import BRONZE_COLUMNS

logger = logging.getLogger(__name__)

SUCCESS_STATUS = "DOWNLOAD_SUCCESS"
# A status that matches this pattern is safe to print. A message names any other value by its type only.
PRINTABLE_STATUS_PATTERN = r"[A-Z_]{1,40}"
RETRIED_STATUS_CODES = frozenset({429})
BLOCK_BYTES = 8 * 1024 * 1024
EXPECTED_HEADER = ",".join(BRONZE_COLUMNS).encode("utf-8")


class DownloadError(RuntimeError):
    """A request or a file of the download failed. The message never holds the pre-signed link."""


@dataclasses.dataclass
class DownloadClient:
    """Sends the GET requests of the download with the User-Agent, the request gap and the retries of the settings.

    Attributes:
        settings: The download settings of config.toml.
        api_base_url: The API base URL, without a trailing slash.
        seconds_between_requests: The wait between two requests, in seconds.
        requests_sent: The requests sent so far, retries included.
        retries: The retried requests so far.
    """

    settings: DownloadSettings
    api_base_url: str
    seconds_between_requests: float
    requests_sent: int = 0
    retries: int = 0
    last_request_monotonic_seconds: float | None = None

    def wait_for_request_gap(self, factor: float = 1.0) -> None:
        """Sleep until `factor` times the request gap passes after the previous request."""
        if self.last_request_monotonic_seconds is None:
            return
        due = self.last_request_monotonic_seconds + factor * self.seconds_between_requests
        remaining_seconds = due - time.monotonic()
        if remaining_seconds > 0:
            time.sleep(remaining_seconds)

    def open(self, url: str, description: str) -> http.client.HTTPResponse:
        """Send one GET request and return the open response, with retries on HTTP 429 and 5xx.

        Args:
            url: The URL to request. It may be the pre-signed link, so it never enters a message.
            description: The request in words for log and error messages, for example `poll-download of 2024`.

        Returns:
            The open response with status 200 to 299. The caller closes it.

        Raises:
            DownloadError: When the server answers another HTTP status, when it still answers 429 or 5xx after the
                retries, or when the request fails in any other way.
        """
        request = urllib.request.Request(url, headers={"User-Agent": self.settings.user_agent})
        for attempt in range(self.settings.maximum_retries + 1):
            # The first attempt waits one gap, and retry k waits 2 to the power k gaps.
            self.wait_for_request_gap(1.0 if attempt == 0 else 2.0**attempt)
            self.requests_sent += 1
            self.last_request_monotonic_seconds = time.monotonic()
            try:
                return urllib.request.urlopen(request, timeout=self.settings.request_timeout_seconds)
            except urllib.error.HTTPError as error:
                error.close()
                retried = error.code in RETRIED_STATUS_CODES or 500 <= error.code <= 599
                if not retried:
                    raise DownloadError(f"{description} answered HTTP {error.code}") from None
                if attempt == self.settings.maximum_retries:
                    raise DownloadError(
                        f"{description} answered HTTP {error.code} after {self.settings.maximum_retries} retries"
                    ) from None
                self.retries += 1
                logger.info("%s answered HTTP %d, retry %d", description, error.code, attempt + 1)
            # The message names any other error, for example `http.client.InvalidURL` (a ValueError), by its type
            # only, because its text can hold the URL.
            except Exception as error:  # noqa: BLE001
                raise DownloadError(f"{description} failed: {error_type_names(error)}") from None
        raise DownloadError(f"{description} did not run")

    def request_json(self, url: str, description: str) -> dict[str, object]:
        """Send one GET request to the API and return its JSON object.

        Raises:
            DownloadError: When the request fails or the body is not a JSON object.
        """
        with self.open(url, description) as response:
            body_bytes = response.read()
        try:
            body = json.loads(body_bytes)
        except ValueError:
            raise DownloadError(f"{description} answered a body that is not JSON") from None
        if not isinstance(body, dict):
            raise DownloadError(f"{description} answered JSON that is not an object")
        return body


def error_type_names(error: BaseException) -> str:
    """Return the type names of an error and of its exception reason, without their text.

    For example `URLError (ConnectionRefusedError)` for a refused connection, and `InvalidURL` for a link with a space.
    """
    reason = getattr(error, "reason", None)
    if isinstance(reason, BaseException):
        return f"{type(error).__name__} ({type(reason).__name__})"
    return type(error).__name__


def check_transfer_complete(declared_length: str | None, size_bytes: int, last_byte: bytes, description: str) -> None:
    """Check that a file transfer received all its bytes.

    Args:
        declared_length: The `Content-Length` header of the answer, or None when the answer has none.
        size_bytes: The bytes received.
        last_byte: The last byte received, or empty bytes when none.
        description: The request in words for the error message.

    Raises:
        DownloadError: When `Content-Length` is not a number of bytes or differs from the bytes received. Without
            `Content-Length`, when the file does not end with a newline.
    """
    if declared_length is None:
        if last_byte != b"\n":
            raise DownloadError(
                f"{description} returned {size_bytes} bytes without Content-Length that do not end with a newline"
            )
        return
    if not declared_length.strip().isdigit():
        raise DownloadError(f"{description} answered a Content-Length that is not a number of bytes")
    if int(declared_length) != size_bytes:
        raise DownloadError(f"{description} broke off after {size_bytes} of {int(declared_length)} bytes")


def printable_status(status: object) -> str:
    """Return the status for a message when it is a short upper-case word, else its type only."""
    if isinstance(status, str) and re.fullmatch(PRINTABLE_STATUS_PATTERN, status):
        return status
    return f"of type {type(status).__name__}"


def poll_for_link(client: DownloadClient, dataset_id: str, year: int) -> str:
    """Start the export of a dataset and poll until the API answers the pre-signed link.

    Returns:
        The pre-signed link. The caller passes it only to `DownloadClient.open`.

    Raises:
        DownloadError: When a request fails, a status names a failure, the success answer has no link, or the
            export is not ready after the maximum number of polls.
    """
    client.request_json(f"{client.api_base_url}/{dataset_id}/initiate-download", f"initiate-download of {year}")
    description = f"poll-download of {year}"
    for poll in range(1, client.settings.maximum_polls + 1):
        body = client.request_json(f"{client.api_base_url}/{dataset_id}/poll-download", description)
        data = body.get("data")
        status = data.get("status") if isinstance(data, dict) else None
        if status == SUCCESS_STATUS and isinstance(data, dict):
            link = data.get("url")
            if not isinstance(link, str) or not link.startswith(("https://", "http://")):
                raise DownloadError(f"{description} answered {SUCCESS_STATUS} without an HTTP link")
            return link
        if not isinstance(status, str) or "FAIL" in status.upper():
            raise DownloadError(f"{description} answered the status {printable_status(status)}")
        logger.info(
            "%s: status %s, poll %d of %d", description, printable_status(status), poll, client.settings.maximum_polls
        )
    raise DownloadError(f"{description} was not ready after {client.settings.maximum_polls} polls")


def stream_to_file(client: DownloadClient, link: str, bronze_path: Path, year: int) -> tuple[int, str]:
    """Stream the file of a pre-signed link into a partial file, check its header and rename it to the bronze path.

    Returns:
        The size in bytes and the SHA-256 of the file.

    Raises:
        DownloadError: When the request fails, the transfer breaks off or ends short of its Content-Length, or the
            first line of the file is not the bronze header.
    """
    partial = bronze_path.with_name(f".{bronze_path.name}{PARTIAL_FILE_SUFFIX}")
    description = f"the file request of {year}"
    digest = hashlib.sha256()
    size_bytes = 0
    last_byte = b""
    try:
        with client.open(link, description) as response, partial.open("wb") as handle:
            try:
                while block := response.read(BLOCK_BYTES):
                    handle.write(block)
                    digest.update(block)
                    size_bytes += len(block)
                    last_byte = block[-1:]
            except (OSError, http.client.HTTPException) as error:
                raise DownloadError(
                    f"{description} broke off after {size_bytes} bytes: {type(error).__name__}"
                ) from None
            check_transfer_complete(response.headers.get("Content-Length"), size_bytes, last_byte, description)
        with partial.open("rb") as handle:
            first_line = handle.readline().rstrip(b"\r\n")
        if first_line != EXPECTED_HEADER:
            raise DownloadError(
                f"{description} returned {size_bytes} bytes whose first line is not the {len(BRONZE_COLUMNS)} bronze "
                "column names"
            )
        partial.replace(bronze_path)
    finally:
        partial.unlink(missing_ok=True)
    return size_bytes, digest.hexdigest()


def fetch_dataset_file(client: DownloadClient, dataset_id: str, year: int, bronze_path: Path) -> tuple[int, str]:
    """Download the CSV file of one dataset into its bronze path through a partial file.

    Args:
        client: The client that sends the requests.
        dataset_id: The data.gov.sg dataset ID of the year.
        year: The year of the readings, for messages.
        bronze_path: The path of the bronze file to write. It must not exist.

    Returns:
        The size in bytes and the SHA-256 of the written file.

    Raises:
        DownloadError: When a request fails, the export does not finish, or the file is not a bronze CSV file.
    """
    link = poll_for_link(client, dataset_id, year)
    return stream_to_file(client, link, bronze_path, year)
