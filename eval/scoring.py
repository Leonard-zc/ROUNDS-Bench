"""Shared input handling and judge runner for both evaluation metrics."""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from tqdm import tqdm


PRIMARY_JUDGE = "deepseek-v3-250324"


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: expected JSONL. Use --case_file for raw Task 2 JSON.") from error


def index_rows(rows, path):
    indexed = {}
    for row in rows:
        patient_id = row.get("patient_id") if isinstance(row, dict) else None
        if type(patient_id) not in (str, int) or not str(patient_id).strip():
            raise ValueError(f"{path}: missing or invalid patient_id")
        key = str(patient_id)
        if key in indexed:
            raise ValueError(f"{path}: duplicate patient_id {key!r}")
        indexed[key] = row
    return indexed


def task2_rows(dialogue_path, case_path):
    cases = index_rows(read_jsonl(case_path), case_path)
    with Path(dialogue_path).open(encoding="utf-8") as file:
        raw_entries = json.load(file)
    if not isinstance(raw_entries, dict):
        raise ValueError(f"{dialogue_path}: expected a JSON object keyed by patient_id.")
    entries = index_rows(raw_entries.values(), dialogue_path)
    if any(key != str(entry["patient_id"]) for key, entry in raw_entries.items()):
        raise ValueError(f"{dialogue_path}: case keys must match the patient_id fields.")
    if entries.keys() != cases.keys():
        missing = len(cases.keys() - entries.keys())
        extra = len(entries.keys() - cases.keys())
        raise ValueError(f"Task 2 case IDs differ from --case_file ({missing} missing, {extra} extra).")

    for key, case in cases.items():
        entry = entries[key]
        if "termination_reason" in entry and entry["termination_reason"] is None:
            raise ValueError(f"Task 2 dialogue for patient_id {key!r} is unfinished.")
        last_physician = next(
            (turn["Physician"] for turn in reversed(entry["dialogue"]) if "Physician" in turn),
            None,
        )
        if last_physician is None:
            raise ValueError(f"Task 2 dialogue for patient_id {key!r} has no physician response.")
        row = {
            "patient_id": case["patient_id"],
            "formatted_record": case.get("formatted_record"),
            "primary_diagnosis": case.get("primary_diagnosis"),
            "model_output": last_physician,
        }
        if "termination_reason" in entry:
            row["termination_reason"] = entry["termination_reason"]
        yield row


def run_scoring(system_prompt, score_field, build_prompt, needs_record=False):
    parser = argparse.ArgumentParser(description=f"Compute {score_field} for Task 1 or Task 2.")
    parser.add_argument("--backend", choices=("local", "api"), default="local", help="Judge backend")
    parser.add_argument("--model", help="Local model path or API model name")
    parser.add_argument("--api_key", default=os.getenv("OPENAI_API_KEY"), help="API key for the API backend")
    parser.add_argument("--base_url", default=os.getenv("OPENAI_BASE_URL"), help="OpenAI-compatible API URL")
    parser.add_argument("--input_file", required=True, help="Answer JSONL or raw Task 2 dialogue JSON")
    parser.add_argument("--case_file", help="Original benchmark case JSONL for raw Task 2 input")
    parser.add_argument("--output_file", required=True, help="Output score JSONL")
    parser.add_argument("--max_retries", type=int, default=3, help="Maximum attempts per case")
    args = parser.parse_args()
    if args.max_retries < 1:
        parser.error("--max_retries must be at least 1.")
    if args.backend == "local" and not args.model:
        parser.error("--model is required for a local judge.")
    if args.case_file and Path(args.output_file).resolve() == Path(args.case_file).resolve():
        parser.error("Use a different path for the output and case files.")

    rows = (
        task2_rows(args.input_file, args.case_file)
        if args.case_file
        else read_jsonl(args.input_file)
    )
    records = index_rows(rows, args.input_file)
    if not records:
        parser.error("The input contains no cases.")
    for key, row in records.items():
        diagnosis = row.get("primary_diagnosis")
        answer = row.get("model_output")
        if not isinstance(diagnosis, str) or not diagnosis.strip():
            raise ValueError(f"Missing primary_diagnosis for patient_id {key!r}.")
        if not isinstance(answer, str) or answer == "⚠️ Generation failed":
            raise ValueError(f"Missing model output for patient_id {key!r}.")
        if needs_record:
            record = row.get("formatted_record")
            if not isinstance(record, str) or not record.strip():
                raise ValueError(f"Missing full formatted_record for patient_id {key!r}.")

    if args.backend == "api":
        from openai import OpenAI

        options = {"api_key": args.api_key, "max_retries": 0}
        if args.base_url:
            options["base_url"] = args.base_url
        client = OpenAI(**options)
        model_name = args.model or PRIMARY_JUDGE

        def generate(messages):
            response = client.chat.completions.create(
                model=model_name, messages=messages, temperature=0, max_tokens=10
            )
            return response.choices[0].message.content if response.choices else None
    else:
        import torch
        from modelscope import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float16, device_map="auto"
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model)

        def generate(messages):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer([text], return_tensors="pt").to(model.device)
            output = model.generate(**inputs, max_new_tokens=10, do_sample=False)
            reply_ids = output[0][len(inputs.input_ids[0]):]
            return tokenizer.decode(reply_ids, skip_special_tokens=True)

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output_path.parent, suffix=".tmp", delete=False
    ) as output:
        temporary = Path(output.name)
        try:
            for key, row in tqdm(records.items(), desc=f"Computing {score_field}"):
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": build_prompt(row)},
                ]
                score = get_grade(generate, messages, key, args.max_retries)
                output.write(json.dumps({**row, score_field: score}, ensure_ascii=False) + "\n")
                counts[score] += 1
            output.close()
            temporary.replace(output_path)
        finally:
            temporary.unlink(missing_ok=True)

    for score in (2, 1, 0):
        print(f"Score {score}: {counts[score]} / {len(records)} ({100 * counts[score] / len(records):.2f}%)")


def get_grade(generate, messages, patient_id, max_retries):
    for attempt in range(1, max_retries + 1):
        try:
            reply = generate(messages)
            if isinstance(reply, str) and reply.strip() in {"0", "1", "2"}:
                return int(reply.strip())
            raise ValueError("The judge must return one of 0, 1, or 2.")
        except Exception as error:
            if attempt == max_retries:
                raise RuntimeError(f"Scoring failed for patient_id {patient_id!r} after {attempt} attempts.") from error
            time.sleep(1)
