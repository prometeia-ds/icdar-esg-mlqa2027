import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

from build_track2_page_bank import atomic_write, MODEL_DIR as EMBEDDING_MODEL_DIR, render_page, ROOT
from track2_codabench import (
    checkpoint_fingerprint,
    DEVICES,
    lock_file,
    parse_response,
    read_questions_csv,
    resolve_device_and_dtype,
    resolve_model,
    write_once_or_verify,
    write_submission_csv,
)

MODEL = "google/gemma-4-12B-it"
MODEL_DIR = EMBEDDING_MODEL_DIR.parent / "gemma-4-12B-it"
PROMPT = (
    "Answer the question using the supplied report pages.\n\n"
    "Extract exactly the KPI for the reporting year, entity, and scope specified in the question. "
    "Check the table headers, captions, and footnotes when they define the unit, scale, or reporting scope.\n\n"
    "Return the value in the unit requested by the question. "
    "Convert from the report's unit or scale when necessary. "
    'Express percentages as percentage values: for example, report 42% as value 42 and unit "%".\n\n'
    'Return only a JSON object with two keys: "value" and "unit".\n'
    'Use a JSON number for "value", with a decimal point and no thousands separators. '
    'Use a string for "unit" (or "" for dimensionless counts).\n\n'
    'If the supplied pages do not support the requested value, return {"value": null, "unit": null}.\n\n'
    "Question:\n"
)


def read_retrieval(path):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    ids = {row["id"] for row in rows}
    if not rows or len(ids) != len(rows) or any(row["status"] not in ("ok", "missing_pdf") for row in rows):
        raise ValueError(f"File di retrieval non valido: {path}")
    return rows, hashlib.sha256(raw).hexdigest()


def verify_questions(rows, questions_csv):
    by_id = {row["id"]: row for row in rows}
    order, expected_units = [], {}
    for item in read_questions_csv(questions_csv):
        question_id = item["id"]
        row = by_id.get(question_id)
        if row is None or row["question"] != item["question"]:
            raise ValueError(f"Il retrieval non corrisponde al CSV per {question_id!r}")
        order.append(question_id)
        expected_units[question_id] = item.get("unit", "")
    if set(order) != by_id.keys():
        raise ValueError("Gli ID delle domande nel CSV non corrispondono al retrieval.")
    return order, expected_units


def ensure_config(args, retrieval_hash):
    config = {
        "retrieval_sha256": retrieval_hash, "shards": args.shard_count, "limit": args.limit,
        "checkpoint": checkpoint_fingerprint(args.model_ref, args.is_local_model),
        "prompt": PROMPT, "image_side": args.image_side,
        "vision_tokens": args.vision_tokens, "max_new_tokens": args.max_new_tokens,
    }
    data = json.dumps(config, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    path = args.output_dir / "run_config.json"
    write_once_or_verify(path, data, f"Configurazione diversa dal run esistente: {path}")


def encode_record(record):
    return (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def output_record(row, status, value=None, unit=None, raw=None):
    json_value = None if value is None else (int(value) if value == value.to_integral_value() else float(value))
    return {
        "id": row["id"], "doc_id": row["doc_id"], "pdf_name": row["pdf_name"],
        "question": row["question"],
        "pages": [entry["page_number"] for entry in row["top_pages"]],
        "status": status, "value": json_value, "unit": unit if status == "ok" else None, "raw_response": raw,
    }


def predictions_from(stream, repair_tail=False):
    seen = set()
    offset = 0
    for line in stream:
        if not line.endswith(b"\n"):
            if not repair_tail:
                raise ValueError(f"Ultima riga incompleta in {stream.name}")
            stream.truncate(offset)
            break
        row = json.loads(line)
        if row["id"] in seen:
            raise ValueError(f"ID duplicato {row['id']} in {stream.name}")
        seen.add(row["id"])
        offset += len(line)
        yield row


def load_gemma(args):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device, dtype = resolve_device_and_dtype(args.device)
    revision = getattr(args, "revision", "main")
    processor = AutoProcessor.from_pretrained(
        args.model_ref, revision=revision, local_files_only=args.is_local_model,
    )
    print(f"Caricamento dei pesi di {args.model_ref} su {device} ({dtype}).", flush=True)
    if device == "cuda":
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_ref,
            revision=revision,
            dtype=dtype,
            device_map={"": "cuda:0"},
            local_files_only=args.is_local_model,
        ).eval()
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_ref, revision=revision, dtype=dtype, local_files_only=args.is_local_model,
        ).to(device).eval()
    return model, processor, dtype


def predict(row, model, processor, dtype, args):
    import pymupdf
    import torch

    pages = [entry["page_number"] for entry in row["top_pages"]]
    with pymupdf.open(str(args.pdf_dir / row["pdf_name"])) as pdf:
        if not 1 <= len(pages) <= 5 or any(not 1 <= page <= len(pdf) for page in pages):
            raise ValueError(f"Pagine del retrieval non valide per {row['id']}")
        content = [
            {"type": "image", "image": render_page(pdf[page - 1], args.image_side)}
            for page in pages
        ]
    content.append({"type": "text", "text": PROMPT + row["question"]})
    raw_inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt", enable_thinking=False,
        processor_kwargs={"images_kwargs": {"max_soft_tokens": args.vision_tokens}},
    )
    inputs = {
        k: (v.to(device=model.device, dtype=dtype) if torch.is_floating_point(v) else v.to(device=model.device))
        for k, v in raw_inputs.items()
    }
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    new_tokens = generated[:, inputs["input_ids"].shape[1]:]
    raw = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
    status, value, unit = parse_response(raw)
    return output_record(row, status, value, unit, raw)


def generate(args, rows):
    selected = rows[args.shard_index::args.shard_count]
    shard = args.output_dir / f"shard-{args.shard_index:02d}.jsonl"
    with shard.open("a+b") as output, lock_file(output):
        output.seek(0)
        done = {row["id"] for row in predictions_from(output, repair_tail=True)}
        if not done <= {row["id"] for row in selected}:
            raise ValueError(f"Risposte di un altro gruppo in {shard}")
        pending = [row for row in selected if row["id"] not in done]
        print(f"Task {args.shard_index}: {len(pending)} da generare, {len(done)} già salvate.", flush=True)
        if not pending:
            return
        model, processor, dtype = load_gemma(args)
        started = time.monotonic()
        for number, row in enumerate(pending, 1):
            answer = predict(row, model, processor, dtype, args)
            output.write(encode_record(answer))
            output.flush()
            if number <= 3 or number % 20 == 0 or number == len(pending):
                elapsed = time.monotonic() - started
                print(f"{number}/{len(pending)} {row['id']} {answer['status']} {elapsed:.1f}s", flush=True)


def merge(args, retrieval_rows, ranked_rows, question_order, expected_units):
    predictions = {}
    for shard in range(args.shard_count):
        expected = {row["id"] for row in ranked_rows[shard::args.shard_count]}
        if not expected:
            continue
        path = args.output_dir / f"shard-{shard:02d}.jsonl"
        with path.open("rb") as stream:
            data = {row["id"]: row for row in predictions_from(stream)}
        if data.keys() != expected:
            raise ValueError(f"Risposte incomplete o assegnate al gruppo sbagliato in {path}")
        predictions.update(data)

    merged_records = []
    counts = Counter()
    for row in retrieval_rows:
        answer = predictions[row["id"]] if row["status"] == "ok" else output_record(row, "missing_pdf")
        counts[answer["status"]] += 1
        merged_records.append(answer)

    merged = args.output_dir / "predictions.jsonl"
    atomic_write(merged, lambda stream: [stream.write(encode_record(rec)) for rec in merged_records])
    print(f"{merged}: {dict(counts)}", flush=True)

    submission_csv = args.submission_csv or (args.output_dir / "submission.csv")
    stats = write_submission_csv(
        merged_records, submission_csv,
        expected_units=expected_units, question_order=question_order, zip_path=args.submission_zip,
    )
    print(f"{submission_csv}: {stats['answered']}/{stats['total']} answered, {stats['empty']} empty", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Genera value e unit per Track 2 con Gemma 4 12B.")
    parser.add_argument("--retrieval", type=Path, default=ROOT / "track2_top5.jsonl")
    parser.add_argument(
        "--questions", required=True, type=Path, help="CSV Codabench (dev_track2.csv o test_track2.csv).",
    )
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--model", "--model-dir", dest="model", help="Cartella modello locale o repo ID Hugging Face.")
    parser.add_argument(
        "--revision", default="main", help="Revisione o commit Hugging Face da usare per il modello.",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "track2_kpi_predictions")
    parser.add_argument("--submission-csv", "--out", dest="submission_csv", type=Path)
    parser.add_argument("--submission-zip", type=Path)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--image-side", type=int, default=1600)
    parser.add_argument("--vision-tokens", type=int, choices=(70, 140, 280, 560, 1120), default=560)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--limit", type=int, help="Numero di domande con PDF da usare per una prova.")
    parser.add_argument("--merge", action="store_true", help="Unisce le risposte degli shard.")
    args = parser.parse_args(argv)
    if (
        not 0 <= args.shard_index < args.shard_count or min(args.image_side, args.max_new_tokens) < 1
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error("Parametri della generazione non validi.")
    if args.limit is not None and (
        args.merge or args.output_dir.resolve() == (ROOT / "track2_kpi_predictions").resolve()
    ):
        parser.error("Usa --limit con una cartella di prova separata.")
    try:
        args.model_ref, args.is_local_model = resolve_model(args.model, MODEL_DIR, MODEL)
        retrieval_rows, digest = read_retrieval(args.retrieval)
        question_order, expected_units = verify_questions(retrieval_rows, args.questions)
        ranked_rows = [row for row in retrieval_rows if row["status"] == "ok"][:args.limit]
        args.output_dir.mkdir(parents=True, exist_ok=True)
        ensure_config(args, digest)
        if not args.merge:
            generate(args, ranked_rows)
        if args.merge or (args.shard_count == 1 and args.limit is None):
            merge(args, retrieval_rows, ranked_rows, question_order, expected_units)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
