"""Shared question-bank input and JSONL output for preprocessing."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def exam_fields(record):
    question = record.get("question_en") or record.get("question")
    answer = record.get("answer")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Expected nonempty question_en or question.")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Expected answer to be diagnosis text or a labeled option.")

    answer = answer.strip()
    options = record.get("option_en") or record.get("options")
    if isinstance(options, dict):
        answer = options.get(answer, options.get(answer.upper(), options.get(answer.lower(), answer)))
    if not isinstance(answer, str) or not answer.strip() or (len(answer) == 1 and answer.isalpha()):
        raise ValueError("Could not resolve the answer label to diagnosis text.")
    return question.strip(), answer.strip()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    ) as output:
        temporary = Path(output.name)
        try:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
