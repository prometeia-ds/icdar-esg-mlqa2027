import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

from build_track2_page_bank import (
    atomic_write,
    DIMENSIONS,
    load_model,
    MODEL,
    MODEL_DIR,
    ROOT,
)
from track2_codabench import checkpoint_fingerprint, DEVICES, pdf_fingerprint, read_questions_csv, resolve_model


def load_bank_index(bank_dir, model_ref, is_local_model):
    with (bank_dir / "index.json").open(encoding="utf-8") as stream:
        index = json.load(stream)
    if (
        index["model"] != MODEL or index["dimensions"] != DIMENSIONS
        or not index["normalized"] or index["first_pdf_page"] != 1
    ):
        raise ValueError(f"Bank incompatibile: {bank_dir}")
    expected_files = (index.get("checkpoint") or {}).get("files")
    current_files = checkpoint_fingerprint(model_ref, is_local_model).get("files")
    if expected_files is not None and current_files is not None and expected_files != current_files:
        raise ValueError(f"Il checkpoint è cambiato dopo la creazione del bank: {bank_dir}")
    return index


def read_questions(questions_csv, pdf_dir, index, limit):
    questions = {}
    grouped = defaultdict(list)
    for row in itertools.islice(read_questions_csv(questions_csv), limit):
        question_id = row["id"]
        doc_id = index["question_to_document"].get(question_id)
        if doc_id != row["report_id"] or index["documents"].get(doc_id) != f"{doc_id}.pdf":
            raise ValueError(f"Riga non valida o non coerente con il bank: {question_id!r}")
        bank_doc_id = index["document_to_bank"][doc_id]
        pdf_name = index["documents"][bank_doc_id]
        available = (pdf_dir / pdf_name).is_file()
        record = {
            "id": question_id, "question": row["question"], "doc_id": doc_id,
            "bank_doc_id": bank_doc_id, "pdf_name": pdf_name,
            "status": "ok" if available else "missing_pdf", "top_pages": [],
        }
        questions[question_id] = record
        if available:
            grouped[bank_doc_id].append(record)
    if limit is None and questions.keys() != index["question_to_document"].keys():
        raise ValueError("Gli ID delle domande nel CSV non corrispondono a quelli del bank.")
    return questions, grouped


def rank_documents(grouped, args):
    if not grouped:
        return
    import numpy as np

    # Identical question texts share an embedding, even across different PDFs.
    question_index = {}
    for records in grouped.values():
        for record in records:
            question_index.setdefault(record["question"], len(question_index))
    print(f"Codifica di {len(question_index)} testi distinti.", flush=True)
    model = load_model(args)
    vectors = model.encode(
        list(question_index), prompt_name="SearchQuery", normalize_embeddings=True,
        batch_size=args.batch_size, show_progress_bar=True,
    ).astype(np.float32, copy=False)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if vectors.shape != (len(question_index), DIMENSIONS) or not np.isfinite(vectors).all() or (norms == 0).any():
        raise ValueError("Embedding delle domande non validi.")
    vectors /= norms
    print(f"Ranking delle pagine su {len(grouped)} PDF.", flush=True)

    for doc_id, records in grouped.items():
        pdf_name = records[0]["pdf_name"]
        pdf_size, pdf_sha256 = pdf_fingerprint(args.pdf_dir / pdf_name)
        with np.load(args.bank_dir / f"{doc_id}.npz", allow_pickle=False) as page_bank:
            page_numbers = np.asarray(page_bank["page_numbers"])
            pages = np.asarray(page_bank["embeddings"])
            if (
                str(np.asarray(page_bank["document_id"]).item()) != doc_id
                or str(np.asarray(page_bank["doc_name"]).item()) != pdf_name
                or int(np.asarray(page_bank["pdf_size"]).item()) != pdf_size
                or str(np.asarray(page_bank["pdf_sha256"]).item()) != pdf_sha256
                or not len(page_numbers) or pages.shape != (len(page_numbers), DIMENSIONS)
                or not np.isfinite(pages).all()
            ):
                raise ValueError(f"Embedding delle pagine non coerenti con il PDF {pdf_name}.")
        query_rows = [question_index[record["question"]] for record in records]
        scores = vectors[query_rows] @ pages.T
        # Stable sorting preserves PDF order when two pages have the same cosine score.
        top = np.argsort(-scores, axis=1, kind="stable")[:, :5]
        for record, scores_row, rank in zip(records, scores, top):
            record["top_pages"] = [
                {"page_number": int(page_numbers[page]), "score": float(scores_row[page])}
                for page in rank
            ]


def main():
    parser = argparse.ArgumentParser(description="Estrae le top 5 pagine per domanda di Track 2.")
    parser.add_argument(
        "--questions", required=True, type=Path, help="CSV Codabench (dev_track2.csv o test_track2.csv).",
    )
    parser.add_argument("--bank-dir", type=Path, default=ROOT / "track2_page_bank")
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--output", type=Path, default=ROOT / "track2_top5.jsonl")
    parser.add_argument("--model", "--model-dir", dest="model", help="Cartella modello locale o repo ID Hugging Face.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--limit", type=int, help="Limita il numero di domande per una prova.")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size e --limit devono essere positivi.")
    if args.limit is not None and args.output.resolve() == (ROOT / "track2_top5.jsonl").resolve():
        parser.error("Con --limit specifica un file di output per la prova.")
    try:
        args.model_ref, args.is_local_model = resolve_model(args.model, MODEL_DIR, MODEL)
        index = load_bank_index(args.bank_dir, args.model_ref, args.is_local_model)
        questions, grouped = read_questions(args.questions, args.pdf_dir, index, args.limit)
        rank_documents(grouped, args)
        args.output.parent.mkdir(parents=True, exist_ok=True)

        def write_results(stream):
            for record in questions.values():
                line = json.dumps(record, ensure_ascii=False, allow_nan=False)
                stream.write((line + "\n").encode("utf-8"))

        atomic_write(args.output, write_results)
        ranked = sum(len(records) for records in grouped.values())
        print(f"{ranked} domande con ranking, {len(questions) - ranked} con PDF mancante. Output: {args.output}")
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())
