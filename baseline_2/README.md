# Track 2 Baseline — EmbeddingGemma 2 + Gemma 4 12B (Numeric KPI QA)

Multimodal RAG baseline for **Track 2 (Numeric KPI QA)**:
1. Renders each page of every ESG PDF report and embeds it with [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2).
2. Retrieves the top-5 pages per question by cosine similarity.
3. Passes the top-5 page images and the question to [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it) for numeric KPI extraction, exporting a Codabench-ready `submission.csv` (`id,answer`) and optional `.zip`.

## Requirements

- **Python 3.10+** (Linux, macOS, or Windows).
- **Hardware**: CUDA GPU with >= 32–48 GB VRAM recommended for Gemma 4 12B (`--device auto|cuda|mps|cpu` supported; EmbeddingGemma 2 also runs on Apple Silicon MPS or CPU).
- Install dependencies (using the PyTorch build matching your CUDA/MPS/CPU setup):

```bash
python -m pip install -r requirements.txt
```

Models load automatically from `./models/<name>` when pre-downloaded, or directly from Hugging Face Hub otherwise (pass `--model` to override):

```bash
hf download google/embeddinggemma-2 --local-dir models/embeddinggemma-2
hf download google/gemma-4-12B-it --local-dir models/gemma-4-12B-it
```

## Usage

First download the PDFs using [../starting_kit/download_reports.py](../starting_kit/download_reports.py):

```bash
python ../starting_kit/download_reports.py --reports ../starting_kit/reports.csv --out ../reports/
```

Then run the 3-stage Track 2 pipeline on `dev_track2.csv` (or `test_track2.csv` for the test phase):

```bash
# 1. Build the page embedding bank (pass --reports to deduplicate identical PDFs by sha256)
python build_track2_page_bank.py \
  --questions path/to/dev_track2.csv \
  --reports ../starting_kit/reports.csv \
  --pdf-dir ../reports/

# 2. Retrieve the top-5 pages per question
python retrieve_track2_top5.py \
  --questions path/to/dev_track2.csv \
  --pdf-dir ../reports/ \
  --output track2_top5.jsonl

# 3. Extract KPI values and export Codabench submission CSV + ZIP
python generate_track2_kpis.py \
  --retrieval track2_top5.jsonl \
  --questions path/to/dev_track2.csv \
  --pdf-dir ../reports/ \
  --submission-csv submission_track2_dev.csv \
  --submission-zip submission_track2_dev.zip
```

Upload the generated `.zip` archive to Codabench.

- **Sharded execution**: both `build_track2_page_bank.py` and `generate_track2_kpis.py` accept `--shard-index` / `--shard-count`; combine shards with `generate_track2_kpis.py --merge --shard-count N ...`.
- **Re-export from JSONL**: convert any `predictions.jsonl` to Codabench CSV/ZIP using only the standard library:

```bash
python track2_codabench.py \
  --predictions track2_kpi_predictions/predictions.jsonl \
  --questions path/to/dev_track2.csv \
  --out submission_track2_dev.csv \
  --zip submission_track2_dev.zip
```

## Reference scores (`dev_track2.csv`, 4,706 questions)

| Metric | Score |
|---|---:|
| **Relaxed accuracy** (primary, ±1% tolerance) | `0.6511` |
| Exact match | `0.6143` |
| Median relative error | `0.0000` |
