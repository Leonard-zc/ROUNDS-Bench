import argparse
import json
import os
import time
from tqdm import tqdm
from datetime import datetime
from collections import Counter
from modelscope import AutoModelForCausalLM, AutoTokenizer
import torch

# === Evaluation Prompt in English ===
SYSTEM_PROMPT = """You are a senior medical expert tasked with evaluating whether the AI model's diagnosis is accurate. Score according to the criteria below:

[Scoring Criteria]
- 0: Completely incorrect (a different disease category)
- 1: Partially correct (correct disease category, but wrong subtype)
- 2: Completely correct (including synonyms or correct subtype)

[Output Requirements]
Return only a single integer score (0, 1, or 2). Do NOT include any other text.
"""

# === Evaluation Logic ===
def evaluate_diagnosis(model, tokenizer, true_diagnosis, model_diagnosis):
    user_prompt = f"""True Diagnosis: {true_diagnosis}
Model Diagnosis: {model_diagnosis}
Please provide the score:"""

    retry_count = 0
    while True:
        try:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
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
            print(f"⚠️ Invalid score '{score}' for: True='{true_diagnosis}', Model='{model_diagnosis}', retry {retry_count}")
            time.sleep(1)

        except Exception as e:
            retry_count += 1
            print(f"⚠️ Exception on retry {retry_count}: {e}")
            time.sleep(1)

# === Main Script ===
def main():
    parser = argparse.ArgumentParser(description="Evaluate AI Diagnosis Accuracy")
    parser.add_argument("--model", type=str, required=True, help="Model path")


    parser.add_argument("--input_file", type=str, required=True, help="Input JSONL file with model_output and primary_diagnosis")
 
    parser.add_argument("--output_file", type=str, required=True, help="Custom output JSONL file path")
    args = parser.parse_args()

    print(f"🚀 Loading model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    print(f"📂 Reading input file: {args.input_file}")
    with open(args.input_file, "r", encoding="utf-8") as f:
        input_lines = f.readlines()

    # Ensure output directory exists
    output_dir = os.path.dirname(args.output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    print(f"💾 Saving to: {args.output_file}")
    score_counter = Counter()
    total = 0

    with open(args.output_file, "w", encoding="utf-8") as out_f:
        for line in tqdm(input_lines, desc="🔍 Evaluating diagnoses"):
            try:
                data = json.loads(line.strip())
                true_diag = data.get("primary_diagnosis", "").strip()
                model_diag = data.get("model_output", "").strip()

                score = evaluate_diagnosis(model, tokenizer, true_diag, model_diag)
                data["evaluation_score"] = score
                out_f.write(json.dumps(data, ensure_ascii=False) + "\n")
                out_f.flush()

                score_counter[score] += 1
                total += 1

            except Exception as e:
                print(f"❌ Error processing record: {e}")

    # === Summary Statistics ===
    print("\n📊 Evaluation Summary:")
    for s in [0, 1, 2]:
        count = score_counter[s]
        percent = (count / total * 100) if total > 0 else 0
        print(f"Score {s}: {count} ({percent:.2f}%)")

    print(f"\n✅ Evaluation completed. Results saved to {args.output_file}")

if __name__ == "__main__":
    main()
