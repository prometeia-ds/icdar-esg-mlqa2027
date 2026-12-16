# Starting Kit

Tools and manifest to download and verify the ESG sustainability reports (PDFs) referenced by the **ICDAR 2027 ESG-MLQA** competition datasets (`dev_track1.csv`, `dev_track2.csv`, `test_track1.csv`, `test_track2.csv`).

Both scripts require **Python 3.9+** and use only the Python standard library (no `pip install` needed).

## Files

| File | Description |
|---|---|
| `reports.csv` | Manifest of the 1,524 reports (`report_id,company,year,language,country,url,sha256`). |
| `download_reports.py` | Downloads every report in `reports.csv` as `<out>/<report_id>.pdf` (uses `curl` when available, with automatic `urllib` fallback). |
| `verify_reports.py` | Verifies downloaded PDFs against the SHA-256 hashes in `reports.csv`. |

## 1. Download the PDF reports

```bash
python download_reports.py --reports reports.csv --out ../reports/
```

- Already downloaded valid PDFs are skipped, so you can stop and resume safely at any time.
- Adjust concurrency with `--workers` (default: `8`).
- Download outcomes are saved to `<out>/download_log.csv`.

## 2. Verify SHA-256 hashes

```bash
python verify_reports.py --reports reports.csv --dir ../reports/
```

Reports with a mismatched hash indicate that the publisher replaced the file at the original URL.

## Codabench submission format

Upload a `.zip` archive containing a single UTF-8 CSV file with header `id,answer`:

- **Track 1 (Disclosure QA):** `Yes` or `No`.
- **Track 2 (KPI QA):** a plain number in the unit requested by the question (dot for decimals, no thousands separator, no unit, e.g. `11.5`, `33902000`, `-2`). Leave `answer` empty (`<id>,`) if abstaining.
