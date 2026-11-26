import argparse
import os
import time
from openai import OpenAI, OpenAIError

from full_context import SYSTEM_PROMPT, run_diagnoses


def generate_diagnosis(client, model_name, formatted_record, max_retries=3):
    user_prompt = f"""Please analyze the following structured patient record and provide your diagnostic output accordingly.

Patient Record:
{formatted_record}
"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                max_tokens=4096
            )
            content = response.choices[0].message.content if response.choices else None
            if not isinstance(content, str):
                raise ValueError("The doctor API returned no text.")
            return content.strip()
        except (OpenAIError, ValueError) as e:
            print(f"⚠️ API Retry {attempt + 1} failed: {e}")
            time.sleep(1)
    raise RuntimeError(f"Diagnosis generation failed after {max_retries} attempts.")


def main():
    parser = argparse.ArgumentParser(description="Task 1 full-context diagnosis")

    parser.add_argument("--api_key", type=str, default=os.getenv("OPENAI_API_KEY"), help="OpenAI-compatible API Key")
    parser.add_argument("--base_url", type=str, default=os.getenv("OPENAI_BASE_URL", ""), help="OpenAI-compatible base URL")
    parser.add_argument("--model", type=str, default=os.getenv("OPENAI_MODEL") or "[aistudio]gemini-2.5-pro", help="Model name")
    parser.add_argument("--input_file", type=str, required=True, help="Input JSONL file")
    parser.add_argument("--output_file", type=str, required=True, help="Output JSONL file")
    parser.add_argument("--max_retries", type=int, default=3, help="Max retry times if API fails")

    args = parser.parse_args()
    if args.max_retries < 1:
        parser.error("--max_retries must be at least 1.")

    print(f"🔌 Connecting to API at {args.base_url}")
    client_kwargs = {"api_key": args.api_key}
    if args.base_url:
        client_kwargs["base_url"] = args.base_url
    client = OpenAI(**client_kwargs)

    def generate(record):
        return generate_diagnosis(client, args.model, record, args.max_retries)

    run_diagnoses(args.input_file, args.output_file, generate)


if __name__ == "__main__":
    main()
