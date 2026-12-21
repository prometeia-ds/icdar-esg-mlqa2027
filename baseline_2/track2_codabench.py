"""Self-contained Codabench CSV I/O, portable helpers, and submission CSV/ZIP export for Track 2."""

from __future__ import annotations

import argparse
import csv
import errno
import hashlib
import importlib
import io
import json
import os
import re
import sys
import tempfile
import unicodedata
import zipfile
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEVICES = ("auto", "cuda", "mps", "cpu")
ONE = Decimal(1)

UNIT_WORDS = {
    "%": ("percent", "percentage", "per cent", "per cento", "por ciento"),
    "t": (
        "t.", "tonne", "tonnes", "metric ton", "metric tons",
        "metrische ton", "tonnellate", "tonnellata", "toneladas",
    ),
    "tCO2e": ("tco2e", "tco2eq", "teqco2", "tonne of co2e", "tonnes of co2e", "tonnes co2e",
              "ton co2e", "tonnes co2eq", "tonnes co2 equivalent", "tonnes of co2 equivalent"),
    "ktCO2e": ("ktco2e", "ktco2eq", "kteqco2"),
    "tCO2": ("tco2", "tonnes of co2"),
    "m3": ("mc", "cubic meter", "cubic meters", "cubic metre", "cubic metres", "metri cubi"),
    "m2": ("square meters", "square metres", "metri quadrati"),
    "ML": ("megaliter", "megaliters", "megalitre", "megalitres"),
    "l": ("litre", "litres", "liter", "liters", "litri", "litro", "L"),
    "kg": ("kilogram", "kilograms", "chilogrammi"),
    "hours": ("h", "hour", "hrs", "ore", "heure", "heures", "horas", "stunden"),
    "year": ("years", "yr", "yrs", "anno", "anni", "año", "años", "ans", "jahr", "jahre"),
    "EUR": ("€", "euro", "euros", "eur"),
    "USD": ("usd", "us dollar", "us dollars"),
    "MEUR": ("m.eur", "€m", "eurm", "m eur", "million eur", "million euro", "million euros",
             "mln euro", "mio €", "mio. €"),
    "MDKK": ("dkkm", "million dkk"),
    "MSEK": ("sekm", "million sek"),
    "MPLN": ("plnm", "million pln"),
    "kEUR": ("keur", "€k", "thousand eur", "thousand euros"),
}
UNIT_ALIASES = {word.casefold(): unit for unit, words in UNIT_WORDS.items() for word in words}
NAMED_UNIT_SCALES = {
    "kt": ("t", Decimal(10**3)),
    "ktCO2e": ("tCO2e", Decimal(10**3)),
    "ML": ("l", Decimal(10**6)),
    "kEUR": ("EUR", Decimal(10**3)),
    "MEUR": ("EUR", Decimal(10**6)),
    "MDKK": ("DKK", Decimal(10**6)),
    "MSEK": ("SEK", Decimal(10**6)),
    "MPLN": ("PLN", Decimal(10**6)),
}
SCALE_WORDS = {
    "1000": 1000, "1,000": 1000, "1 000": 1000, "thousand": 1000, "thousands": 1000,
    "million": 10**6, "millions": 10**6, "mln": 10**6, "mio": 10**6, "m": 10**6,
    "billion": 10**9, "billions": 10**9, "bn": 10**9,
    "trillion": 10**12, "trillions": 10**12,
}
_SCALES_PAT = "|".join(re.escape(w) for w in sorted(SCALE_WORDS, key=len, reverse=True))
_SCALE_PREFIX_RE = re.compile(rf"^({_SCALES_PAT})\s+(?:of\s+)?(.+)$", re.IGNORECASE)
_SCALE_SUFFIX_RE = re.compile(rf"^(.+?)\s+({_SCALES_PAT})$", re.IGNORECASE)
_ANSWER_IN_RE = re.compile(r"Answer\s+in\s+(.+?)\.\s*$", re.IGNORECASE)
_LOCALIZED_JSON_RE = re.compile(
    r'\{\s*"value"\s*:\s*([+\-−\d.,\s]+),\s*"unit"\s*:\s*(null|"(?:[^"\\]|\\.)*")\s*\}'
)


def valid_report_id(report_id: str) -> str:
    rid = report_id.strip()
    if not rid or rid in (".", "..") or "/" in rid or "\\" in rid or not rid.isprintable() or Path(rid).name != rid:
        raise ValueError(f"Invalid report_id: {report_id!r}")
    return rid


def _read_csv(path: Path, required: set[str], id_field: str) -> list[dict[str, str]]:
    rows, seen = [], set()
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header row: {path}")
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise ValueError(f"Missing column(s) in {path}: {', '.join(missing)}")
        for raw in reader:
            row = {k: (v.strip() if isinstance(v, str) else "") for k, v in raw.items() if k is not None}
            if not row or not any(row.values()):
                continue
            key = row[id_field]
            if not key or key in seen:
                raise ValueError(f"Empty or duplicate {id_field} ({key!r}) in {path}")
            seen.add(key)
            rows.append(row)
    if not rows:
        raise ValueError(f"CSV contains no rows: {path}")
    return rows


def read_questions_csv(path: Path) -> list[dict[str, str]]:
    rows = _read_csv(path, {"id", "report_id", "question"}, "id")
    for row in rows:
        row["report_id"] = valid_report_id(row["report_id"])
        if not row["question"]:
            raise ValueError(f"Empty question for id {row['id']!r} in {path}")
    return rows


def read_reports_csv(path: Path) -> dict[str, dict[str, str]]:
    rows = _read_csv(path, {"report_id", "url"}, "report_id")
    return {valid_report_id(row["report_id"]): row for row in rows}


def pdf_fingerprint(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return path.stat().st_size, digest.hexdigest()


def atomic_write(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(path.parent), delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_once_or_verify(path: Path, data: bytes, error_message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=str(path.parent), delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(data)
                stream.flush()
                stream.close()
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    pass
                except OSError as error:
                    if error.errno not in (
                        errno.EPERM, errno.EACCES, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV, errno.EINVAL, None,
                    ):
                        raise
                    os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
    if path.read_bytes() != data:
        raise ValueError(error_message)


@contextmanager
def lock_file(stream):
    if os.name == "nt":
        msvcrt = importlib.import_module("msvcrt")
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def resolve_model(requested: str | None, default_dir: Path, hub_id: str) -> tuple[str, bool]:
    if requested:
        path = Path(requested)
        return (str(path), True) if path.is_dir() else (requested, False)
    return (str(default_dir), True) if default_dir.is_dir() else (hub_id, False)


def checkpoint_fingerprint(model_ref: str, is_local: bool) -> dict:
    if not is_local:
        return {"source": "hub", "model": model_ref, "files": None}
    model_dir = Path(model_ref)
    files = sorted(model_dir.glob("*.safetensors")) or sorted(model_dir.glob("*.bin"))
    if not files:
        raise FileNotFoundError(f"No .safetensors or .bin weights found in {model_dir}")
    return {"source": "local", "model": model_dir.name, "files": [[p.name, p.stat().st_size] for p in files]}


def resolve_device_and_dtype(device_arg: str = "auto"):
    import torch

    if device_arg == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = device_arg
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    return device, dtype


def _normalize_atom(unit: str) -> str:
    key = unit.casefold()
    compact = re.sub(r"[\s.\-]", "", key)
    if compact in ("tco2e", "tco2eq", "teqco2", "ktco2e", "ktco2eq", "kteqco2", "tco2"):
        return UNIT_ALIASES[compact]
    return UNIT_ALIASES.get(key, unit)


def normalize_unit(raw_unit: str) -> tuple[str, Decimal]:
    unit = " ".join(unicodedata.normalize("NFKC", raw_unit).split())
    if not unit:
        return "", ONE
    unit = re.sub(r"\s+per\s+", "/", unit, flags=re.IGNORECASE)
    if "/" in unit:
        return "/".join(_normalize_atom(p.strip()) for p in unit.split("/")), ONE
    scale = ONE
    prefix = _SCALE_PREFIX_RE.fullmatch(unit)
    suffix = _SCALE_SUFFIX_RE.fullmatch(unit) if not prefix else None
    if prefix:
        factor, base = prefix.groups()
        scale, atom = Decimal(SCALE_WORDS[factor.casefold()]), _normalize_atom(base)
    elif suffix:
        base, factor = suffix.groups()
        scale, atom = Decimal(SCALE_WORDS[factor.casefold()]), _normalize_atom(base)
    else:
        atom = _normalize_atom(unit)
    if atom in NAMED_UNIT_SCALES:
        base, named_scale = NAMED_UNIT_SCALES[atom]
        return base, scale * named_scale
    return atom, scale


def parse_decimal(value) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, Decimal):
        return value if value.is_finite() else None
    if isinstance(value, (int, float)):
        try:
            dec = Decimal(str(value))
            return dec if dec.is_finite() else None
        except InvalidOperation:
            return None
    if not isinstance(value, str):
        return None
    text = unicodedata.normalize("NFKC", value).strip().replace("−", "-")
    if not text:
        return None
    suffix = re.fullmatch(r"(.+?)\s+(thousand|million|billion|trillion)", text, re.IGNORECASE)
    scale = Decimal(SCALE_WORDS[suffix[2].casefold()]) if suffix else ONE
    text = suffix[1].strip() if suffix else text
    if text.endswith("%"):
        text = text[:-1].strip()
    normalized = None
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text):
        normalized = text
    elif re.fullmatch(r"[+-]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?", text):
        normalized = text.replace(",", "")
    elif re.fullmatch(r"[+-]?\d{1,3}(?:\.\d{3})+(?:,\d+)?", text):
        normalized = text.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"[+-]?\d+,\d+", text):
        normalized = text.replace(",", ".")
    elif re.fullmatch(r"[+-]?\d{1,3}(?: \d{3})+(?:[.,]\d+)?", text):
        normalized = text.replace(" ", "").replace(",", ".")
    if normalized is None:
        return None
    try:
        dec = Decimal(normalized) * scale
        return dec if dec.is_finite() else None
    except InvalidOperation:
        return None


def parse_response(raw: str | None) -> tuple[str, Decimal | None, str]:
    if not isinstance(raw, str) or not raw.strip():
        return "invalid_response", None, ""
    cleaned = re.sub(r"^-?thought[ \t]*\r?\n", "", raw.strip(), count=1, flags=re.IGNORECASE).strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = fence[1].strip() if fence else cleaned
    try:
        answer = json.loads(cleaned, parse_float=Decimal, parse_int=Decimal)
    except ValueError:
        localized = _LOCALIZED_JSON_RE.fullmatch(cleaned)
        if not localized:
            return "invalid_response", None, ""
        answer = {"value": localized[1], "unit": None if localized[2] == "null" else json.loads(localized[2])}
    if not isinstance(answer, dict) or set(answer) != {"value", "unit"}:
        return "invalid_response", None, ""
    if answer["value"] is None:
        return "not_found", None, ""
    if answer["unit"] is not None and not isinstance(answer["unit"], str):
        return "invalid_response", None, ""
    dec = parse_decimal(answer["value"])
    if dec is None:
        return "invalid_response", None, ""
    return "ok", dec, (answer["unit"] or "").strip()


def align_value_to_unit(value: Decimal, predicted_unit: str, expected_unit: str) -> Decimal:
    if not predicted_unit or not expected_unit:
        return value
    pred_base, pred_scale = normalize_unit(predicted_unit)
    exp_base, exp_scale = normalize_unit(expected_unit)
    if pred_base and pred_base == exp_base and pred_scale != exp_scale:
        return value * (pred_scale / exp_scale)
    return value


def format_decimal(value: Decimal) -> str:
    if value == 0:
        return "0"
    rendered = format(value.normalize(), "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return "0" if rendered in ("-0", "+0", "") else rendered


def expected_unit_for(question: str = "", explicit_unit: str = "") -> str:
    if explicit_unit.strip():
        return explicit_unit.strip()
    match = _ANSWER_IN_RE.search(question.strip())
    return match[1].strip() if match else ""


def prediction_to_answer(record: dict, expected_unit: str = "") -> str:
    status = record.get("status")
    if status in ("missing_pdf", "not_found"):
        return ""
    value = parse_decimal(record.get("value")) if status == "ok" else None
    unit = record.get("unit") if isinstance(record.get("unit"), str) else ""
    if value is None and isinstance(record.get("raw_response"), str):
        parsed_status, value, unit = parse_response(record["raw_response"])
        if parsed_status != "ok":
            return ""
    if value is None:
        return ""
    target = expected_unit_for(record.get("question", ""), expected_unit or record.get("expected_unit", ""))
    return format_decimal(align_value_to_unit(value, unit, target))


def write_submission_csv(
    records,
    csv_path: Path,
    *,
    expected_units: dict[str, str] | None = None,
    question_order: list[str] | None = None,
    zip_path: Path | None = None,
) -> dict[str, int]:
    by_id, order = {}, []
    for record in records:
        row_id = str(record["id"])
        if row_id in by_id:
            raise ValueError(f"Duplicate prediction id: {row_id!r}")
        by_id[row_id] = record
        order.append(row_id)

    ids = question_order if question_order is not None else order
    counts: Counter[str] = Counter()
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(("id", "answer"))
    for row_id in ids:
        record = by_id.get(row_id)
        answer = "" if record is None else prediction_to_answer(record, (expected_units or {}).get(row_id, ""))
        writer.writerow((row_id, answer))
        counts["answered" if answer != "" else "empty"] += 1

    csv_bytes = buf.getvalue().encode("utf-8")
    atomic_write(csv_path, lambda stream: stream.write(csv_bytes))
    if zip_path is not None:
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(csv_path.name, csv_bytes)
        atomic_write(zip_path, lambda stream: stream.write(zbuf.getvalue()))
    return {"total": len(ids), "answered": counts["answered"], "empty": counts["empty"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export Track 2 predictions.jsonl to Codabench CSV/ZIP (id,answer).")
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--questions", type=Path, help="Codabench questions CSV for ID ordering and target units.")
    parser.add_argument("--out", required=True, type=Path, help="Destination submission CSV (id,answer).")
    parser.add_argument("--zip", dest="zip_out", type=Path, help="Optional destination ZIP archive for Codabench.")
    args = parser.parse_args(argv)
    try:
        with args.predictions.open("r", encoding="utf-8") as handle:
            records = [json.loads(line, parse_float=Decimal, parse_int=Decimal) for line in handle if line.strip()]
        order = units = None
        if args.questions is not None:
            questions = read_questions_csv(args.questions)
            order = [row["id"] for row in questions]
            units = {row["id"]: row.get("unit", "") for row in questions}
        stats = write_submission_csv(
            records, args.out, expected_units=units, question_order=order, zip_path=args.zip_out,
        )
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {args.out} ({stats['answered']}/{stats['total']} answered, {stats['empty']} empty).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
