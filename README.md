# ICDAR 2027 Competition on Multilingual ESG Report QA (ESG-MLQA)

Starting kit and official baselines for the **ICDAR 2027 Competition on Multilingual ESG Report Question Answering**:
- **Track 1 (Disclosure QA):** Yes/No questions evaluated with macro-F1 (primary), accuracy, and per-class F1.
- **Track 2 (KPI QA):** Numeric KPI questions evaluated with relaxed accuracy (±1% relative tolerance, primary), exact match, and median relative error.

## Repository structure

```text
.
├── starting_kit/   # PDF report downloader, SHA-256 verifier, and reports.csv manifest (1,524 reports)
├── baseline_1/     # Track 1 majority-class baseline (standard library only)
└── baseline_2/     # Track 2 multimodal RAG baseline (EmbeddingGemma 2 + Gemma 4 12B)
```

## Quick start

1. **Download and verify the PDF reports** (see [starting_kit/README.md](starting_kit/README.md)):

```bash
python starting_kit/download_reports.py --reports starting_kit/reports.csv --out reports/
python starting_kit/verify_reports.py --reports starting_kit/reports.csv --dir reports/
```

2. **Run a baseline** to produce a Codabench-ready `submission.csv` and `.zip`:
   - **Track 1:** see [baseline_1/README.md](baseline_1/README.md)
   - **Track 2:** see [baseline_2/README.md](baseline_2/README.md)

## Baseline scores on the development sets

| Track | Baseline | Questions | Primary metric | Secondary metrics |
|---|---|---:|---|---|
| **Track 1** | Majority class (`Yes`) | 2,093 | Macro-F1: **0.4269** | Accuracy: `0.7449` |
| **Track 2** | EmbeddingGemma 2 + Gemma 4 12B | 4,706 | Relaxed accuracy: **0.6511** | Exact match: `0.6143`, Median rel. error: `0.0000` |

## License

Code is released under the [MIT License](LICENSE). Competition questions and annotations are released under CC BY 4.0; corporate sustainability reports remain the property of their respective publishers.
