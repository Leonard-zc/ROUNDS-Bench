import argparse
import json
import os
import time
from tqdm import tqdm
from collections import Counter
from modelscope import AutoModelForCausalLM, AutoTokenizer
import torch

# === English Version of Evidence Evaluation Prompt ===
EVIDENCE_PROMPT = """You are a medical evidence expert tasked with evaluating how well the diagnostic evidence provided by the model matches the clinical case information. Please assign a score based on the following criteria:

[Scoring Criteria]
- 2: All 3 evidence points are clearly supported in the case and fully consistent with the diagnosis
- 1: 1–2 evidence points are supported, or there is partial reasonable inference
- 0: Evidence points contradict the case or are not supported at all

[Output Requirement]
Only return a single integer score (0, 1, or 2). DO NOT include any other text.

[Important]
- Only evaluate the model's evidence points (usually 1–3)
- Evidence must be specific, verifiable, and clearly stated
"""

def evaluate_evidence(model, tokenizer, case_text, true_diagnosis, model_output):
    user_prompt = f"""Case Information:\n{case_text}\n\nTrue Diagnosis: {true_diagnosis}\n\nModel Diagnosis and Evidence:\n{model_output}\n\nPlease assign a score:"""

    retry_count = 0
    while True:
        try:
            messages = [
                {"role": "system", "content": EVIDENCE_PROMPT},
                {"role": "user", "content": user_prompt}
            ]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=10,
                do_sample=False,
            )
            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
            ]
            response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
            score = response.strip()

            if score in {"0", "1", "2"}:
                return int(score)

            retry_count += 1
            print(f"⚠️ Invalid score '{score}', retry {retry_count}")
            time.sleep(1)

        except Exception as e:
            retry_count += 1
            print(f"⚠️ Exception on retry {retry_count}: {e}")
            time.sleep(1)

def main():
    parser = argparse.ArgumentParser(description="Evaluate Evidence Validity in English")
    parser.add_argument("--model", type=str,  required=True, help="Model path")
    # parser.add_argument("--input_file", type=str, required=True, help="Input JSONL with formatted_record and model_output")
    parser.add_argument("--input_file", type=str, required=True, help="Input JSONL with formatted_record and model_output")

    # parser.add_argument("--output_file", type=str, required=True, help="Output path")
    parser.add_argument("--output_file", type=str, required=True, help="Output path")
    
    args = parser.parse_args()

    print(f"🚀 Loading model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    print(f"📂 Reading: {args.input_file}")
    with open(args.input_file, "r", encoding="utf-8") as f:
        input_lines = f.readlines()

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)

    print(f"💾 Writing to: {args.output_file}")
    score_counter = Counter()
    total = 0

    with open(args.output_file, "w", encoding="utf-8") as out_f:
        for line in tqdm(input_lines, desc="🔎 Evaluating evidence"):
            try:
                data = json.loads(line.strip())
                case_text = data.get("formatted_record", "").strip()
                true_diagnosis = data.get("primary_diagnosis", "").strip()
                model_output = data.get("model_output", "").strip()

                score = evaluate_evidence(model, tokenizer, case_text,true_diagnosis, model_output)
                data["evidence_score"] = score
                out_f.write(json.dumps(data, ensure_ascii=False) + "\n")
                out_f.flush()

                score_counter[score] += 1
                total += 1

            except Exception as e:
                print(f"❌ Error: {e}")

    print("\n📊 Evidence Score Summary:")
    for s in [0, 1, 2]:
        count = score_counter[s]
        percent = (count / total * 100) if total else 0
        print(f"Score {s}: {count} ({percent:.2f}%)")

    print(f"\n✅ Done. Output saved to {args.output_file}")

if __name__ == "__main__":
    main()
