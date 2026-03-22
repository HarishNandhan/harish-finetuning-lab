from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Iterable

from app.config import UPLOADS_DIR
from app.schemas import DatasetProfileResponse, PipelineConfig, PipelineResult

CANDIDATE_INPUT_KEYS = ["prompt", "instruction", "input", "question", "query", "text"]
CANDIDATE_OUTPUT_KEYS = ["response", "output", "answer", "completion", "target", "label"]


def _load_records(path: Path) -> list[dict]:
    if path.suffix.lower() == ".jsonl":
        records = []
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
        return records
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict) and "data" in payload and isinstance(payload["data"], list):
            return payload["data"]
    raise ValueError(f"Unsupported dataset format: {path.suffix}")


def _detect_field(records: list[dict], candidates: list[str]) -> str:
    if not records:
        raise ValueError("Dataset has no records")

    counts = {key: 0 for key in candidates}
    for row in records[:1000]:
        for key in candidates:
            if key in row and row[key] is not None:
                counts[key] += 1

    best = max(counts, key=counts.get)
    if counts[best] == 0:
        available = ", ".join(records[0].keys())
        raise ValueError(f"Could not detect field. Available keys: {available}")
    return best


def profile_dataset(dataset_path: str, input_field: str | None = None, output_field: str | None = None) -> DatasetProfileResponse:
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(dataset_path)

    records = _load_records(path)
    in_key = input_field or _detect_field(records, CANDIDATE_INPUT_KEYS)
    out_key = output_field or _detect_field(records, CANDIDATE_OUTPUT_KEYS)

    def _get_text(row: dict, key: str) -> str:
        value = row.get(key, "")
        return value if isinstance(value, str) else str(value)

    inputs = [_get_text(r, in_key) for r in records]
    outputs = [_get_text(r, out_key) for r in records]

    preview = []
    for row in records[:3]:
        preview.append({"input": _get_text(row, in_key), "output": _get_text(row, out_key)})

    return DatasetProfileResponse(
        dataset_path=str(path),
        records=len(records),
        detected_input_field=in_key,
        detected_output_field=out_key,
        avg_chars_input=round(mean(len(x) for x in inputs), 2),
        avg_chars_output=round(mean(len(x) for x in outputs), 2),
        preview_examples=preview,
    )


def build_prepared_dataset(config: PipelineConfig) -> PipelineResult:
    source = Path(config.dataset_path)
    if not source.exists():
        raise FileNotFoundError(config.dataset_path)

    profile = profile_dataset(config.dataset_path, config.input_field, config.output_field)
    records = _load_records(source)

    destination = UPLOADS_DIR / f"{config.output_dataset_name}.jsonl"
    with destination.open("w", encoding="utf-8") as writer:
        for row in records:
            prompt = row.get(profile.detected_input_field, "")
            response = row.get(profile.detected_output_field, "")
            text = (
                f"{config.instruction_prefix}:\n{prompt}\n\n"
                f"{config.response_prefix}:\n{response}"
            )
            writer.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

    return PipelineResult(prepared_path=str(destination), records=profile.records)
