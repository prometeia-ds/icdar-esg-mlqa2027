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

Code is released under the [MIT License](LICENSE). Competition questions and annotations are released under CC BY-NC 4.0; corporate sustainability reports remain the property of their respective publishers.

## Organisation and funding

This competition is organised within ELIAS, the European Lighthouse of AI for Sustainability, funded by the European Union's Horizon Europe programme under grant agreement No. 101120237.

<table>
  <tr>
    <th align="left">Organised by</th>
    <th align="left">Within the ELIAS Project</th>
    <th align="left">Funded by</th>
  </tr>
  <tr>
    <td>
      <a href="https://www.prometeia.com/"><img src="logos/prometeia_logo.png" alt="Prometeia" height="50"></a>
      &nbsp;&nbsp;
      <a href="https://aimagelab.ing.unimore.it/"><img src="logos/aimagelab_logo.png" alt="AImageLab" height="50"></a>
      &nbsp;&nbsp;
      <a href="https://www.unimore.it/"><img src="logos/unimore_logo.png" alt="UNIMORE" height="50"></a>
    </td>
    <td><a href="https://elias-ai.eu/"><img src="logos/elias_logo.png" alt="ELIAS" height="70"></a></td>
    <td><img src="logos/eu_funded_en.jpg" alt="Funded by the European Union" height="70"></td>
  </tr>
</table>
