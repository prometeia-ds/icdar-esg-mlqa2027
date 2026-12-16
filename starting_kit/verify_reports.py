"""Compare the reports on your disk with the SHA-256 hashes of reports.csv.

    python verify_reports.py --reports reports.csv --dir reports/

A report is expected at <dir>/<report_id>.pdf, where download_reports.py saves it.
The script prints the reports that are missing or whose hash differs, then a summary.
A different hash means that your file is not the document the questions were written on:
the company may have replaced it.
The exit code is 1 when a report is missing or differs.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
import sys


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hash of a file, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_report(path: Path, expected: str) -> str:
    """Return 'ok', 'mismatch', 'missing', or 'no_hash'."""
    if not path.is_file():
        return "missing"
    if not expected.strip():
        return "no_hash"
    return "ok" if sha256_of(path) == expected.strip().lower() else "mismatch"


def main() -> int:
    """Check every report of reports.csv and print the ones that are missing or differ."""
    parser = argparse.ArgumentParser(
        description="Compare the reports on disk with the hashes of reports.csv."
    )
    parser.add_argument(
        "--reports",
        type=Path,
        default=Path(__file__).resolve().parent / "reports.csv",
        help="Path to reports.csv (default: ./reports.csv).",
    )
    parser.add_argument(
        "--dir",
        required=True,
        type=Path,
        help="Directory with the PDFs, named <report_id>.pdf.",
    )
    args = parser.parse_args()

    counts: Counter[str] = Counter()
    with args.reports.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            status = check_report(
                args.dir / f"{Path(row['report_id']).name}.pdf",
                row.get("sha256") or "",
            )
            counts[status] += 1
            if status in ("mismatch", "missing"):
                print(row["report_id"], status)
    print(
        f"{counts['ok']} ok, {counts['mismatch']} mismatch, {counts['missing']} missing, "
        f"{counts['no_hash']} without a hash in reports.csv"
    )
    return 1 if counts["mismatch"] or counts["missing"] else 0


if __name__ == "__main__":
    sys.exit(main())
