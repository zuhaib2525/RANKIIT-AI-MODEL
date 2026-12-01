from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = {
    "id", "question", "solution", "final_answer", "subject", "topic",
    "difficulty", "source", "rights_basis",
}


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def validate_rows(rows: list[dict[str, Any]], label: str) -> list[str]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()

    if not rows:
        errors.append(f"{label}: dataset is empty")

    for index, row in enumerate(rows, start=1):
        missing = REQUIRED_FIELDS - set(row)
        if missing:
            errors.append(f"{label} row {index}: missing fields {sorted(missing)}")
            continue

        for key in ("id", "question", "solution", "final_answer", "subject", "topic", "source", "rights_basis"):
            if not isinstance(row[key], str) or not row[key].strip():
                errors.append(f"{label} row {index}: {key} must be a non-empty string")

        difficulty = row["difficulty"]
        if not isinstance(difficulty, int) or isinstance(difficulty, bool) or not 1 <= difficulty <= 5:
            errors.append(f"{label} row {index}: difficulty must be an integer from 1 to 5")

        record_id = str(row.get("id", "")).strip()
        question = " ".join(str(row.get("question", "")).lower().split())
        if record_id and record_id in seen_ids:
            errors.append(f"{label} row {index}: duplicate id {record_id!r}")
        if question and question in seen_questions:
            errors.append(f"{label} row {index}: duplicate normalized question")
        seen_ids.add(record_id)
        seen_questions.add(question)

    return errors


def validate_train_valid(train: list[dict[str, Any]], valid: list[dict[str, Any]]) -> list[str]:
    errors = validate_rows(train, "train") + validate_rows(valid, "valid")
    train_questions = {" ".join(str(r.get("question", "")).lower().split()) for r in train}
    valid_questions = {" ".join(str(r.get("question", "")).lower().split()) for r in valid}
    overlap = train_questions & valid_questions
    overlap.discard("")
    if overlap:
        errors.append(f"train/valid leakage: {len(overlap)} normalized question(s) appear in both splits")
    return errors


def make_completion(row: dict[str, Any]) -> str:
    solution = row["solution"].strip()
    answer = row["final_answer"].strip()
    return f"<think>\n{solution}\n</think>\nFinal answer: {answer}"


def make_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    system = (
        "You are RankIIT MathReason, a careful JEE Mathematics tutor. "
        "Explain the key steps clearly, check algebra and units, and do not invent missing facts. "
        "End with a concise line beginning 'Final answer:'."
    )
    user = (
        f"Topic: {row['topic']}\n"
        f"Difficulty: {row['difficulty']}/5\n\n"
        f"Solve this problem:\n{row['question']}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": make_completion(row)},
    ]
