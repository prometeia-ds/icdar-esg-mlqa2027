"""Download the reports listed in reports.csv.

    python download_reports.py --reports reports.csv --out reports/

Each report is saved as <out>/<report_id>.pdf using curl when available on PATH
(falling back to Python's stdlib urllib otherwise). A report that is already there
as a valid PDF is not downloaded again, so you can stop and resume the script.
Rows whose status column starts with "missing" are skipped.
The outcome of every attempted report is written to <out>/download_log.csv.
Run verify_reports.py afterwards to compare the files with the SHA-256 hashes of reports.csv.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)
CONNECT_TIMEOUT_SECONDS = "15"
MAX_TIME_SECONDS = "180"
RETRIES = "2"


def is_pdf(path: Path) -> bool:
    """Return True when ``path`` is a file containing a PDF header in its first kilobyte."""
    if not path.is_file():
        return False
    with path.open("rb") as handle:
        return b"%PDF-" in handle.read(1024)


def _fetch_urllib(fetch_url: str, part: Path) -> None:
    if urllib.parse.urlsplit(fetch_url).scheme.lower() not in ("http", "https"):
        raise ValueError(f"unsupported protocol: {fetch_url}")
    request = Request(
        fetch_url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/pdf,*/*;q=0.8",
        },
    )
    last_error: Exception | None = None
    for _ in range(int(RETRIES) + 1):
        try:
            with urlopen(request, timeout=int(MAX_TIME_SECONDS)) as response:  # nosec B310
                final_url = response.geturl()
                if not final_url.lower().startswith(("http://", "https://")):
                    raise ValueError(f"unsupported redirect protocol: {final_url}")
                with part.open("wb") as out:
                    for chunk in iter(lambda: response.read(1 << 20), b""):
                        out.write(chunk)
            return
        except (HTTPError, URLError, OSError) as error:
            last_error = error
    raise ValueError(str(last_error))


def download_report(url: str, target: Path, curl: str | None = "curl") -> str:
    """Save the PDF at ``url`` as ``target`` and return 'ok', 'exists', or 'failed: <reason>'."""
    if is_pdf(target):
        return "exists"
    if not url.lower().startswith(("http://", "https://")):
        return "failed: not an http(s) address"
    target.parent.mkdir(parents=True, exist_ok=True)
    # Strip URL fragments and encode spaces and non-ASCII characters while keeping existing escapes.
    fetch_url = urllib.parse.quote(url.split("#", 1)[0], safe=":/?[]@!$&'()*+,;=%~")
    part: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=str(target.parent),
            prefix=f"{target.name}.",
            suffix=".part",
            delete=False,
        ) as temp:
            part = Path(temp.name)
        if curl:
            result = subprocess.run(
                [
                    curl,
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--globoff",
                    "--proto",
                    "=http,https",
                    "--proto-redir",
                    "=http,https",
                    "--user-agent",
                    USER_AGENT,
                    "--header",
                    "Accept: application/pdf,*/*;q=0.8",
                    "--connect-timeout",
                    CONNECT_TIMEOUT_SECONDS,
                    "--max-time",
                    MAX_TIME_SECONDS,
                    "--retry",
                    RETRIES,
                    "--output",
                    str(part),
                    "--",
                    fetch_url,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if result.returncode:
                part.unlink(missing_ok=True)
                reason = result.stderr.strip() or f"curl exited with {result.returncode}"
                return f"failed: {reason}"
        else:
            _fetch_urllib(fetch_url, part)
        if not is_pdf(part):  # a link that has moved often answers with a web page
            part.unlink(missing_ok=True)
            return "failed: the server did not send a PDF"
        os.replace(part, target)
        return "ok"
    except (OSError, ValueError) as error:
        if part is not None:
            part.unlink(missing_ok=True)
        return f"failed: {error}"


def main() -> int:
    """Download every non-missing report of reports.csv and write the log."""
    parser = argparse.ArgumentParser(
        description="Download the reports listed in reports.csv."
    )
    parser.add_argument(
        "--reports",
        type=Path,
        default=Path(__file__).resolve().parent / "reports.csv",
        help="Path to reports.csv (default: ./reports.csv).",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Directory where the PDFs (<report_id>.pdf) are saved.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Downloads that run at the same time (default: 8).",
    )
    args = parser.parse_args()
    curl = shutil.which("curl")

    with args.reports.open("r", encoding="utf-8-sig", newline="") as handle:
        all_rows = list(csv.DictReader(handle))
    rows = [
        row
        for row in all_rows
        if not (row.get("status") or "").strip().lower().startswith("missing")
        and (row.get("url") or "").strip()
    ]
    skipped_missing = len(all_rows) - len(rows)
    # Spread out requests across companies so one site is not hit with many downloads at once.
    random.Random(0).shuffle(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "download_log.csv"

    def fetch(row: dict[str, str]) -> str:
        return download_report(
            row["url"].strip(),
            args.out / f"{Path(row['report_id']).name}.pdf",
            curl=curl,
        )

    counts: Counter[str] = Counter()
    with (
        ThreadPoolExecutor(max_workers=args.workers) as pool,
        log_path.open("w", encoding="utf-8", newline="") as out,
    ):
        log = csv.writer(out, lineterminator="\n")
        log.writerow(("report_id", "status", "url"))
        for row, status in zip(rows, pool.map(fetch, rows)):
            log.writerow((row["report_id"], status, row["url"]))
            counts[status.split(":")[0]] += 1
            print(row["report_id"], status, flush=True)
    missing_note = f", {skipped_missing} missing skipped" if skipped_missing else ""
    print(
        f"{counts['ok']} ok, {counts['exists']} exists, {counts['failed']} failed"
        f"{missing_note}. Log: {log_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
