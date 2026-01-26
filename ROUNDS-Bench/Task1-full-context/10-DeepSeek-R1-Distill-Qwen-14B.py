# import argparse
# import json
# import os
# import time
# from tqdm import tqdm
# from datetime import datetime
# from modelscope import AutoModelForCausalLM, AutoTokenizer
# import torch

# # === Prompt Template ===
# SYSTEM_PROMPT = """You are an experienced senior clinician at a top-tier tertiary hospital. Your task is to carefully analyze structured patient records and provide the most accurate final diagnosis based on the clinical information.

# You must follow strict clinical reasoning and adhere to the output format and diagnostic criteria described below.

# ## Output Format
#  Output Format:
# - When reaching a final diagnosis, YOU MUST start the response with:
#   [Final Diagnosis] [Diagnosis Name]. Confirmed by:
#   1. ...
#   2. ...
#   3. ...
# - You MUST include the exact tag [Final Diagnosis] with [] — do not rephrase, omit, or replace it.

# """

# # === Generate Diagnosis ===
# def generate_diagnosis(model, tokenizer, formatted_record, max_retries=3):
#     user_prompt = f"""Please analyze the following structured patient record and provide your diagnostic output accordingly.

# Patient Record:
# {formatted_record}
# """
#     for attempt in range(max_retries):
#         try:
#             messages = [
#                 {"role": "system", "content": SYSTEM_PROMPT},
#                 {"role": "user", "content": user_prompt}
#             ]
#             text = tokenizer.apply_chat_template(
#                 messages,
#                 tokenize=False,
#                 add_generation_prompt=True,
#                 enable_thinking=True  # Qwen3-8B 支持的思维模式
#             )
#             model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

#             generated_ids = model.generate(
#                 **model_inputs,
#                 max_new_tokens=32768,
#                 do_sample=False,
#             )
#             output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

#             # 尝试剥离思维内容（<|think|> ... </think>）
#             try:
#                 end_token_id = tokenizer.convert_tokens_to_ids(["</think>"])[0]
#                 index = len(output_ids) - output_ids[::-1].index(end_token_id)
#                 content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip()
#             except ValueError:
#                 content = tokenizer.decode(output_ids, skip_special_tokens=True).strip()

#             return content
#         except Exception as e:
#             print(f"⚠️ Retry {attempt + 1} failed: {e}")
#             time.sleep(1)
#     return "⚠️ Generation failed"

# # === Main ===
# def main():
#     parser = argparse.ArgumentParser(description="Clinical Diagnosis Generator from JSONL (Text Output)")
#     parser.add_argument("--model", type=str, required=True, help="Model name or path")
#     parser.add_argument("--input_file", type=str, required=True, help="Input JSONL file")
#     parser.add_argument("--output_file", type=str, required=True, help="Output JSONL file (auto-named if not set)")
#     parser.add_argument("--max_retries", type=int, default=3, help="Maximum generation retries")
#     args = parser.parse_args()

#     # === Load model ===
#     print(f"🚀 Loading model: {args.model}")
#     model = AutoModelForCausalLM.from_pretrained(
#         args.model,
#         torch_dtype="auto",
#         device_map="auto"
#     )
#     tokenizer = AutoTokenizer.from_pretrained(args.model)

#     # === Read input ===
#     print(f"📂 Reading input file: {args.input_file}")
#     with open(args.input_file, "r", encoding="utf-8") as f:
#         input_lines = f.readlines()

#     # === Ensure output directory exists ===
#     os.makedirs(os.path.dirname(args.output_file), exist_ok=True)

#     print(f"💾 Saving to: {args.output_file}")
#     with open(args.output_file, "a", encoding="utf-8") as out_f:
#         for line in tqdm(input_lines, desc="🩺 Processing records"):
#             try:
#                 data = json.loads(line.strip())
#                 patient_id = data.get("patient_id")
#                 formatted_record = data.get("formatted_record", "")
#                 primary_diagnosis = data.get("primary_diagnosis", "")

#                 diagnosis_result = generate_diagnosis(model, tokenizer, formatted_record, args.max_retries)

#                 result_entry = {
#                     "patient_id": patient_id,
#                     "formatted_record": formatted_record,
#                     "primary_diagnosis": primary_diagnosis,
#                     "model_output": diagnosis_result
#                 }
#                 out_f.write(json.dumps(result_entry, ensure_ascii=False) + "\n")
#                 out_f.flush()

#             except Exception as e:
#                 print(f"❌ Error processing record: {e}")

#     print(f"\n✅ Completed. All results saved to {args.output_file}")

# if __name__ == "__main__":
#     main()
import argparse
import json
import os
import time
from tqdm import tqdm
from datetime import datetime
from modelscope import AutoModelForCausalLM, AutoTokenizer
import torch

# === Prompt Template ===
SYSTEM_PROMPT = """You are an experienced senior clinician at a top-tier tertiary hospital. Your task is to carefully analyze structured patient records and provide the most accurate final diagnosis based on the clinical information.

You must follow strict clinical reasoning and adhere to the output format and diagnostic criteria described below.

## Output Format
 Output Format:
- When reaching a final diagnosis, YOU MUST start the response with:
  [Final Diagnosis] [Diagnosis Name]. Confirmed by:
  1. ...
  2. ...
  3. ...
- You MUST include the exact tag [Final Diagnosis] with [] — do not rephrase, omit, or replace it.

"""

# === Generate Diagnosis ===
def generate_diagnosis(model, tokenizer, formatted_record, max_retries=3):
    user_prompt = f"""Please analyze the following structured patient record and provide your diagnostic output accordingly.

Patient Record:
{formatted_record}
"""
    for attempt in range(max_retries):
        try:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ]
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True  # Qwen3-8B 支持的思维模式
            )
            model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=8192,
                do_sample=False,
            )
            output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

            # 尝试剥离思维内容（<|think|> ... </think>）
            try:
                end_token_id = tokenizer.convert_tokens_to_ids(["</think>"])[0]
                index = len(output_ids) - output_ids[::-1].index(end_token_id)
                content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip()
            except ValueError:
                content = tokenizer.decode(output_ids, skip_special_tokens=True).strip()

            return content
        except Exception as e:
            print(f"⚠️ Retry {attempt + 1} failed: {e}")
            time.sleep(1)
    return "⚠️ Generation failed"

# === Main ===
def main():
    parser = argparse.ArgumentParser(description="Clinical Diagnosis Generator from JSONL (Text Output)")
    parser.add_argument("--model", type=str, required=True, help="Model name or path")
    parser.add_argument("--input_file", type=str, required=True, help="Input JSONL file")
    parser.add_argument("--output_file", type=str, required=True, help="Output JSONL file (auto-named if not set)")
    parser.add_argument("--max_retries", type=int, default=3, help="Maximum generation retries")
    args = parser.parse_args()

    # === Load model ===
    print(f"🚀 Loading model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype="auto",
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # === Read input ===
    print(f"📂 Reading input file: {args.input_file}")
    with open(args.input_file, "r", encoding="utf-8") as f:
        input_lines = f.readlines()

    # === Ensure output directory exists ===
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)

    # === Load already processed patient_ids ===
    processed_ids = set()
    if os.path.exists(args.output_file):
        with open(args.output_file, "r", encoding="utf-8") as existing_f:
            for line in existing_f:
                try:
                    existing_data = json.loads(line)
                    pid = existing_data.get("patient_id")
                    if pid:
                        processed_ids.add(pid)
                except json.JSONDecodeError:
                    continue
        print(f"🔁 Found {len(processed_ids)} previously processed records. Will skip them.")

    # === Process and Write ===
    print(f"💾 Saving to: {args.output_file}")
    with open(args.output_file, "a", encoding="utf-8") as out_f:
        for line in tqdm(input_lines, desc="🩺 Processing records"):
            try:
                data = json.loads(line.strip())
                patient_id = data.get("patient_id")
                if patient_id in processed_ids:
                    continue  # Skip already processed

                formatted_record = data.get("formatted_record", "")
                primary_diagnosis = data.get("primary_diagnosis", "")

                diagnosis_result = generate_diagnosis(model, tokenizer, formatted_record, args.max_retries)

                result_entry = {
                    "patient_id": patient_id,
                    "formatted_record": formatted_record,
                    "primary_diagnosis": primary_diagnosis,
                    "model_output": diagnosis_result
                }
                out_f.write(json.dumps(result_entry, ensure_ascii=False) + "\n")
                out_f.flush()
            except Exception as e:
                print(f"❌ Error processing record: {e}")

    print(f"\n✅ Completed. All results saved to {args.output_file}")

if __name__ == "__main__":
    main()
