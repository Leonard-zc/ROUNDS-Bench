"""Shared prompt and JSONL runner for full-context diagnosis."""

import json
from pathlib import Path

from tqdm import tqdm


SYSTEM_PROMPT = """You are an experienced senior clinician at a top-tier tertiary hospital. Your task is to carefully analyze structured patient records and provide the most accurate final diagnosis based on the clinical information.

You must follow strict clinical reasoning and adhere to the output format and diagnostic criteria described below.

## Output Format
- When reaching a final diagnosis, YOU MUST start the response with:
  [Final Diagnosis] [Diagnosis Name]. Confirmed by:
  1. ...
  2. ...
  3. ...
- You MUST include the exact tag [Final Diagnosis] with [] — do not rephrase, omit, or replace it.
"""


def read_indexed_records(text, path):
    records = {}
    for line_number, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSONL") from error
        patient_id = record.get("patient_id") if isinstance(record, dict) else None
        if type(patient_id) not in (str, int) or not str(patient_id).strip():
            raise ValueError(f"{path}:{line_number}: missing or invalid patient_id")
        key = str(patient_id)
        if key in records:
            raise ValueError(f"{path}:{line_number}: duplicate patient_id {key!r}")
        records[key] = record
    return records


def run_diagnoses(input_file, output_file, generate):
    """Append one result per case and skip completed cases on resume."""
    input_path, output_path = Path(input_file), Path(output_file)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Use a different path for the output JSONL file.")
    cases = read_indexed_records(input_path.read_text(encoding="utf-8"), input_path)
    previous = output_path.read_text(encoding="utf-8") if output_path.exists() else ""
    completed = read_indexed_records(previous, output_path)
    for key, result in completed.items():
        case = cases.get(key)
        if case is None or any(
            result.get(field, "") != case.get(field, "")
            for field in ("formatted_record", "primary_diagnosis")
        ):
            raise ValueError(f"Existing output differs from the input for patient_id {key!r}.")
        answer = result.get("model_output")
        if not isinstance(answer, str) or answer == "⚠️ Generation failed":
            raise ValueError(f"Existing output for patient_id {key!r} has a failed generation. Use a new output file.")

    pending = [case for key, case in cases.items() if key not in completed]
    for case in pending:
        record = case.get("formatted_record")
        if not isinstance(record, str) or not record.strip():
            raise ValueError(f"Missing formatted_record for patient_id {case['patient_id']!r}.")
    if not pending:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as output:
        if previous and not previous.endswith("\n"):
            output.write("\n")
        for case in tqdm(pending, desc="Generating Task 1 answers"):
            record = case["formatted_record"]
            answer = generate(record)
            result = {
                "patient_id": case["patient_id"],
                "formatted_record": record,
                "primary_diagnosis": case.get("primary_diagnosis", ""),
                "model_output": answer,
            }
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()


def decode_final_text(tokenizer, output_ids):
    end_token = tokenizer.get_vocab().get("</think>")
    if end_token is not None:
        try:
            answer_start = len(output_ids) - output_ids[::-1].index(end_token)
            output_ids = output_ids[answer_start:]
        except ValueError:
            pass
    text = tokenizer.decode(output_ids, skip_special_tokens=True)
    return text.rpartition("</think>")[2].strip()
