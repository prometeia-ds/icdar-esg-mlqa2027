"""Majority-class baseline for Track 1 (Yes/No Disclosure QA).

Every question receives the most frequent answer in the development set:

    python majority.py --labelled dev_track1.csv --questions test_track1.csv --out submission.csv --zip submission.zip

It reads no report: it is the floor that a system must beat.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import csv
import io
from pathlib import Path
import sys
import zipfile


def _column(path: Path, name: str) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [row[name].strip() for row in csv.DictReader(handle) if row.get(name, "").strip()]


def majority_answer(labelled_csv: Path) -> str:
    """Return the most frequent answer of a labelled Track 1 CSV."""
    return Counter(_column(labelled_csv, "answer")).most_common(1)[0][0]


def main(argv: Sequence[str] | None = None) -> int:
    """Write a Codabench submission CSV (and optional ZIP) with the majority class."""
    parser = argparse.ArgumentParser(description="Majority-class baseline for Track 1.")
    parser.add_argument(
        "--labelled",
        required=True,
        type=Path,
        help="Questions with answers (dev_track1.csv).",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        help="Questions to answer (default: the labelled file).",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Destination submission CSV (id,answer).",
    )
    parser.add_argument(
        "--zip",
        dest="zip_out",
        type=Path,
        help="Optional destination ZIP archive ready for Codabench upload.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    answer = majority_answer(args.labelled)
    target_csv = args.questions or args.labelled
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(("id", "answer"))
    writer.writerows((row_id, answer) for row_id in _column(target_csv, "id"))
    csv_bytes = buf.getvalue().encode("utf-8")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(csv_bytes)

    if args.zip_out is not None:
        args.zip_out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.zip_out, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(args.out.name, csv_bytes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
