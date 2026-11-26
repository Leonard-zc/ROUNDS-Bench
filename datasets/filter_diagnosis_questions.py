import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from openai import OpenAI
from tqdm import tqdm

from exam_records import exam_fields, read_jsonl, write_jsonl


class DoctorAPIClient:
    def __init__(self, base_url, api_key, model):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def get_response(self, prompt):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150,
        )
        return response.choices[0].message.content if response.choices else None


def build_question_prompt(question_text):
    return f"""
You are a medical board exam assistant. Determine whether the following question is a *diagnosis-type* question.

A diagnosis-type question asks the test taker to identify the most likely diagnosis or disease based on clinical presentation. It does NOT ask about cause, treatment, mechanism, or next step.

Please answer with only one word: "Yes" or "No".

Question:
{question_text}

Answer:
""".strip()


def build_answer_prompt(answer_text):
    return f"""
You are a medical expert. Determine whether the following term is a medical **diagnosis** (a disease or condition name), not a symptom, test, mechanism, or treatment.

Answer with only one word: "Yes" or "No".

Term:
{answer_text}

Answer:
""".strip()

def extract_diagnosis_questions(
    input_path, output_path, doctor_api_client, use_multithread, use_cache, debug_mode, debug_limit
):
    records = read_jsonl(input_path)
    if debug_mode:
        records = records[:debug_limit]
    entries = [(record, *exam_fields(record)) for record in records]
    cache = {}
    lock = Lock()

    def classify(prompt):
        if use_cache:
            with lock:
                if prompt in cache:
                    return cache[prompt]
        answer = doctor_api_client.get_response(prompt)
        value = answer.strip().lower().rstrip(".") if isinstance(answer, str) else ""
        if value not in {"yes", "no"}:
            raise ValueError("The filter must return Yes or No.")
        result = value == "yes"
        if use_cache:
            with lock:
                return cache.setdefault(prompt, result)
        return result

    def filter_record(entry):
        record, question, diagnosis = entry
        if classify(build_question_prompt(question)) and classify(build_answer_prompt(diagnosis)):
            return record
        return None

    if use_multithread:
        with ThreadPoolExecutor() as executor:
            results = list(tqdm(executor.map(filter_record, entries), total=len(entries), desc="Filtering"))
    else:
        results = [filter_record(entry) for entry in tqdm(entries, desc="Filtering")]

    selected = [record for record in results if record is not None]
    write_jsonl(output_path, selected)
    print(f"Kept {len(selected)} of {len(records)} records. Output: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter diagnosis-type questions using an OpenAI-compatible model.")
    parser.add_argument("--input", required=True, help="Input JSONL file path")
    parser.add_argument("--output", required=True, help="Output JSONL file path")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "qwen2.5:32b-instruct"), help="Model name")
    parser.add_argument("--base_url", default=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"), help="OpenAI-compatible base URL")
    parser.add_argument("--api_key", default=os.getenv("OPENAI_API_KEY", ""), help="API key (if required by provider)")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    parser.add_argument("--debug_limit", type=int, default=20, help="Limit number of items in debug mode")
    parser.add_argument("--no_cache", action="store_true", help="Disable in-memory cache")
    parser.add_argument("--single_thread", action="store_true", help="Disable multithreading")
    args = parser.parse_args()

    if Path(args.input).resolve() == Path(args.output).resolve():
        parser.error("Use a different path for the output JSONL file.")

    client = DoctorAPIClient(base_url=args.base_url, api_key=args.api_key, model=args.model)
    extract_diagnosis_questions(
        args.input,
        args.output,
        client,
        use_multithread=not args.single_thread,
        use_cache=not args.no_cache,
        debug_mode=args.debug,
        debug_limit=args.debug_limit,
    )
