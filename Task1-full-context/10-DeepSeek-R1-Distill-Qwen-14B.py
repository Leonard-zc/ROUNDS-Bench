import argparse
import time
from modelscope import AutoModelForCausalLM, AutoTokenizer

from full_context import SYSTEM_PROMPT, decode_final_text, run_diagnoses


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
                enable_thinking=True
            )
            model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=8192,
                do_sample=False,
            )
            output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

            content = decode_final_text(tokenizer, output_ids)
            return content
        except Exception as e:
            print(f"⚠️ Retry {attempt + 1} failed: {e}")
            time.sleep(1)
    raise RuntimeError(f"Diagnosis generation failed after {max_retries} attempts.")


def main():
    parser = argparse.ArgumentParser(description="Task 1 full-context diagnosis")
    parser.add_argument("--model", type=str, required=True, help="Model name or path")
    parser.add_argument("--input_file", type=str, required=True, help="Input JSONL file")
    parser.add_argument("--output_file", type=str, required=True, help="Output JSONL file")
    parser.add_argument("--max_retries", type=int, default=3, help="Maximum generation retries")
    args = parser.parse_args()
    if args.max_retries < 1:
        parser.error("--max_retries must be at least 1.")

    print(f"🚀 Loading model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype="auto",
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def generate(record):
        return generate_diagnosis(model, tokenizer, record, args.max_retries)

    run_diagnoses(args.input_file, args.output_file, generate)


if __name__ == "__main__":
    main()
