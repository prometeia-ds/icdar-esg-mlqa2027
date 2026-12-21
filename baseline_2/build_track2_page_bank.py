import argparse
import json
import os
import sys
import tempfile
from functools import partial
from pathlib import Path

from track2_codabench import (
    checkpoint_fingerprint,
    DEVICES,
    pdf_fingerprint,
    read_questions_csv,
    read_reports_csv,
    resolve_device_and_dtype,
    resolve_model,
    write_once_or_verify,
)


ROOT = Path(__file__).resolve().parent
MODEL = "google/embeddinggemma-2"
MODEL_DIR = ROOT / "models" / "embeddinggemma-2"
DIMENSIONS = 768


def index_dataset(questions_csv, reports_csv=None):
    reports = read_reports_csv(reports_csv) if reports_csv else {}
    documents, questions, document_to_bank, first_for_key = {}, {}, {}, {}
    for row in read_questions_csv(questions_csv):
        doc_id = row["report_id"]
        documents[doc_id] = f"{doc_id}.pdf"
        questions[row["id"]] = doc_id
        meta = reports.get(doc_id, {})
        dedup_key = meta.get("sha256", "").lower() or meta.get("url", "")
        bank_id = first_for_key.setdefault(dedup_key, doc_id) if dedup_key else doc_id
        document_to_bank[doc_id] = bank_id
    return documents, questions, document_to_bank


def atomic_write(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def render_page(page, long_edge):
    import pymupdf
    from PIL import Image

    scale = long_edge / max(page.rect.width, page.rect.height)
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def embed_pdf(pdf, model, args):
    import numpy as np
    import pymupdf

    with pymupdf.open(str(pdf)) as document:
        if document.needs_pass or not len(document):
            raise ValueError("PDF protetto o senza pagine")
        vectors = np.empty((len(document), DIMENSIONS), dtype=np.float32)
        for start in range(0, len(document), args.batch_size):
            end = min(start + args.batch_size, len(document))
            images = [{"image": render_page(document[n], args.image_side)} for n in range(start, end)]
            batch = model.encode(
                images,
                batch_size=args.batch_size,
                normalize_embeddings=True,
                processing_kwargs={"image": {"max_soft_tokens": args.vision_tokens}},
                show_progress_bar=False,
            ).astype(np.float32, copy=False)
            norms = np.linalg.norm(batch, axis=1, keepdims=True)
            if batch.shape != (end - start, DIMENSIONS) or not np.isfinite(batch).all() or (norms == 0).any():
                raise ValueError(f"Embedding non valido per le pagine {start + 1}–{end}")
            vectors[start:end] = batch / norms
    return vectors


def load_model(args):
    from importlib.metadata import version

    from packaging.version import Version
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    sentence_transformers_version = version("sentence-transformers")
    if Version(sentence_transformers_version) < Version("6.1.0"):
        raise RuntimeError(
            f"EmbeddingGemma 2 richiede sentence-transformers>=6.1.0, versione attuale {sentence_transformers_version}"
        )
    if "embedding_gemma2" not in CONFIG_MAPPING:
        raise RuntimeError(f"Transformers {version('transformers')} non include EmbeddingGemma 2")

    from sentence_transformers import SentenceTransformer

    device, dtype = resolve_device_and_dtype(args.device)
    return SentenceTransformer(
        args.model_ref,
        device=device,
        model_kwargs={"dtype": dtype},
        config_kwargs={"audio_config": None},
        local_files_only=args.is_local_model,
    )


def run(args, documents, questions, document_to_bank):
    import numpy as np

    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": MODEL, "checkpoint": checkpoint_fingerprint(args.model_ref, args.is_local_model),
        "dimensions": DIMENSIONS, "normalized": True,
        "image_side": args.image_side, "vision_tokens": args.vision_tokens, "first_pdf_page": 1,
        "documents": documents, "question_to_document": questions, "document_to_bank": document_to_bank,
    }
    index = args.output / "index.json"
    # All array tasks use the same index. Exclusive creation detects incompatible launches.
    serialized = json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    write_once_or_verify(index, serialized, f"Il bank esistente usa impostazioni o un dataset diversi: {index}")

    model = None
    errors = 0
    for doc_id in args.selected:
        filename = documents[doc_id]
        pdf = args.pdf_dir / filename
        if not pdf.is_file():
            print(f"PDF mancante {doc_id} {filename}", flush=True)
            continue
        target = args.output / f"{doc_id}.npz"
        pdf_size, pdf_sha256 = pdf_fingerprint(pdf)
        if target.is_file():
            with np.load(target, allow_pickle=False) as existing:
                if (
                    "pdf_sha256" in existing
                    and int(np.asarray(existing["pdf_size"]).item()) == pdf_size
                    and str(np.asarray(existing["pdf_sha256"]).item()) == pdf_sha256
                ):
                    print(f"Già indicizzato {doc_id} {filename}", flush=True)
                    continue
        if model is None:
            model = load_model(args)
        try:
            vectors = embed_pdf(pdf, model, args)
            if pdf_fingerprint(pdf) != (pdf_size, pdf_sha256):
                raise ValueError("Il PDF è cambiato durante l'elaborazione")
            atomic_write(
                target,
                partial(
                    np.savez,
                    document_id=doc_id,
                    doc_name=filename,
                    pdf_size=np.int64(pdf_size),
                    pdf_sha256=pdf_sha256,
                    page_numbers=np.arange(1, len(vectors) + 1, dtype=np.int32),
                    embeddings=vectors,
                ),
            )
            print(f"Indicizzato {doc_id} {filename} {len(vectors)} pagine", flush=True)
        except (OSError, RuntimeError, ValueError) as error:
            errors += 1
            print(f"Errore {doc_id} {filename}: {error}", file=sys.stderr, flush=True)
    return int(errors > 0)


def main():
    parser = argparse.ArgumentParser(description="Crea il bank delle immagini di pagina per Track 2.")
    parser.add_argument(
        "--questions", required=True, type=Path, help="CSV Codabench (dev_track2.csv o test_track2.csv).",
    )
    parser.add_argument("--reports", type=Path, help="reports.csv opzionale per deduplicare PDF identici.")
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--model", "--model-dir", dest="model", help="Cartella modello locale o repo ID Hugging Face.")
    parser.add_argument("--output", type=Path, default=ROOT / "track2_page_bank")
    parser.add_argument("--doc-id", help="Elabora soltanto il documento indicato.")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-side", type=int, default=1800)
    parser.add_argument("--vision-tokens", type=int, choices=(70, 140, 280, 560, 1120), default=1120)
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument(
        "--inventory", action="store_true", help="Controlla i PDF disponibili senza caricare il modello.",
    )
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count or min(args.batch_size, args.image_side) <= 0:
        parser.error("Parametri dello shard, del batch o delle immagini non validi.")
    documents, questions, document_to_bank = index_dataset(args.questions, args.reports)
    args.model_ref, args.is_local_model = resolve_model(args.model, MODEL_DIR, MODEL)
    if args.doc_id and args.doc_id not in documents:
        parser.error(f"ID documento sconosciuto: {args.doc_id}")
    bank_ids = sorted(set(document_to_bank.values()))
    args.selected = [document_to_bank[args.doc_id]] if args.doc_id else bank_ids[args.shard_index::args.shard_count]
    available = sum((args.pdf_dir / documents[doc_id]).is_file() for doc_id in args.selected)
    print(f"{available}/{len(args.selected)} PDF disponibili nel gruppo, {len(questions)} domande nel CSV.", flush=True)
    if args.inventory:
        return 0
    try:
        return run(args, documents, questions, document_to_bank)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())
