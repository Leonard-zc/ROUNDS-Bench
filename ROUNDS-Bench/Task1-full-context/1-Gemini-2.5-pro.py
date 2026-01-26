import argparse
import json
import os
import time
from tqdm import tqdm
from datetime import datetime
from openai import OpenAI, OpenAIError

# === Prompt Template ===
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

# === Generate Diagnosis using API ===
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
            return response.choices[0].message.content.strip()
        except OpenAIError as e:
            print(f"⚠️ API Retry {attempt + 1} failed: {e}")
            time.sleep(1)
    return "⚠️ Generation failed"

# === Load already processed patient_ids ===
def load_processed_patient_ids(output_file):
    processed_ids = set()
    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    entry = json.loads(line.strip())
                    if "patient_id" in entry:
                        processed_ids.add(entry["patient_id"])
                except Exception:
                    continue
    return processed_ids

# === Main Function ===
def main():
    parser = argparse.ArgumentParser(description="Clinical Diagnosis Generator (API version with resume support)")

    parser.add_argument("--api_key", type=str, default=os.getenv("OPENAI_API_KEY", ""), help="OpenAI-compatible API Key")
    parser.add_argument("--base_url", type=str, default=os.getenv("OPENAI_BASE_URL", ""), help="OpenAI-compatible base URL")
    parser.add_argument("--model", type=str, default="[aistudio]gemini-2.5-pro", help="Model name")
    parser.add_argument("--input_file", type=str, required=True, help="Input JSONL file")
    parser.add_argument("--output_file", type=str, required=True, help="Output JSONL file")
    parser.add_argument("--max_retries", type=int, default=3, help="Max retry times if API fails")

    args = parser.parse_args()

    # === Setup API Client ===
    print(f"🔌 Connecting to API at {args.base_url}")
    client_kwargs = {"api_key": args.api_key}
    if args.base_url:
        client_kwargs["base_url"] = args.base_url
    client = OpenAI(**client_kwargs)

    # === Load input ===
    print(f"📂 Reading input file: {args.input_file}")
    with open(args.input_file, "r", encoding="utf-8") as f:
        input_lines = f.readlines()

    # === Load already processed patients ===
    processed_ids = load_processed_patient_ids(args.output_file)
    print(f"🔄 Found {len(processed_ids)} already processed patient(s), will skip them.")

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)

    print(f"💾 Writing output to: {args.output_file}")
    with open(args.output_file, "a", encoding="utf-8") as out_f:
        for line in tqdm(input_lines, desc="🩺 Processing records"):
            try:
                data = json.loads(line.strip())
                patient_id = data.get("patient_id")
                formatted_record = data.get("formatted_record", "")
                primary_diagnosis = data.get("primary_diagnosis", "")

                if patient_id in processed_ids:
                    tqdm.write(f"⏩ 已跳过 patient_id={patient_id}")
                    continue

                diagnosis_result = generate_diagnosis(client, args.model, formatted_record, args.max_retries)

                result_entry = {
                    "patient_id": patient_id,
                    "formatted_record": formatted_record,
                    "primary_diagnosis": primary_diagnosis,
                    "model_output": diagnosis_result
                }
                out_f.write(json.dumps(result_entry, ensure_ascii=False) + "\n")
                out_f.flush()
                processed_ids.add(patient_id)

            except Exception as e:
                print(f"❌ Error processing record: {e}")

    print(f"\n✅ Completed. All results saved to {args.output_file}")

if __name__ == "__main__":
    main()
