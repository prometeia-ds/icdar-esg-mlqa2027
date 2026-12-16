# Track 1 Baseline — Majority Class (Disclosure QA)

Simple majority-class baseline for **Track 1 (Yes/No Disclosure QA)**: predicts the most frequent answer of `dev_track1.csv` (`Yes`) for every question, without reading any PDF report. It defines the lower bound a system must beat.

## Requirements

- **Python 3.10+** (standard library only — `requirements.txt` has no external dependencies).

## Usage

### Development phase (`dev_track1.csv`)

```bash
python majority.py \
  --labelled path/to/dev_track1.csv \
  --out submission_track1_dev.csv \
  --zip submission_track1_dev.zip
```

### Test phase (`test_track1.csv`)

```bash
python majority.py \
  --labelled path/to/dev_track1.csv \
  --questions path/to/test_track1.csv \
  --out submission_track1_test.csv \
  --zip submission_track1_test.zip
```

Upload the generated `.zip` file to Codabench.

## Reference scores (`dev_track1.csv`, 2,093 questions)

| Metric | Score |
|---|---:|
| **Macro-F1** (primary) | `0.4269` |
| Accuracy | `0.7449` |
| F1 (`Yes`) | `0.8538` |
| F1 (`No`) | `0.0000` |
