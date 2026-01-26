import argparse
import json
import hashlib
import os
from tqdm import tqdm
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed

# === API 客户端 ===
class DoctorAPIClient:
    def __init__(self, base_url, api_key, model):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def get_response(self, prompt):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150
        )
        return response.choices[0].message.content.strip()

def text_hash(text):
    return hashlib.md5(text.encode('utf-8')).hexdigest()

# === Prompt 构造 ===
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

# === 判断题干是否是诊断题 ===
def is_diagnosis_question(question_text, doctor_api_client, cache, use_cache):
    h = text_hash("Q:" + question_text)
    if use_cache and h in cache:
        return cache[h]
    try:
        prompt = build_question_prompt(question_text)
        answer = doctor_api_client.get_response(prompt).lower()
        result = answer.strip().startswith("yes")
        if use_cache:
            cache[h] = result
        return result
    except Exception as e:
        print(f"[题干判断出错] {e}")
        return False

# === 判断答案是否为诊断名称 ===
def is_disease_answer(answer_text, doctor_api_client, cache, use_cache):
    h = text_hash("A:" + answer_text)
    if use_cache and h in cache:
        return cache[h]
    try:
        prompt = build_answer_prompt(answer_text)
        answer = doctor_api_client.get_response(prompt).lower()
        result = answer.strip().startswith("yes")
        if use_cache:
            cache[h] = result
        return result
    except Exception as e:
        print(f"[答案判断出错] {e}")
        return False

# === 处理单项 ===
def process_item(item, doctor_api_client, cache, use_cache):
    question_text = item.get("question", "")
    answer_text = item.get("answer", "")
    if is_diagnosis_question(question_text, doctor_api_client, cache, use_cache) and is_disease_answer(answer_text, doctor_api_client, cache, use_cache):
        return item
    return None

# === 主函数 ===
def extract_diagnosis_questions(input_path, output_path, doctor_api_client, use_multithread, use_cache, debug_mode, debug_limit):
    results = []
    with open(input_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    if debug_mode:
        lines = lines[:debug_limit]

    print(f"开始处理 {len(lines)} 条数据，多线程：{use_multithread}，缓存：{use_cache}，调试模式：{debug_mode}")

    cache = {}
    if use_multithread:
        with ThreadPoolExecutor() as executor:
            futures = [executor.submit(process_item, json.loads(line), doctor_api_client, cache, use_cache) for line in lines if line.strip()]
            for future in tqdm(as_completed(futures), total=len(futures), desc="筛选中"):
                result = future.result()
                if result:
                    results.append(result)
    else:
        for line in tqdm(lines, desc="筛选中"):
            if not line.strip():
                continue
            item = json.loads(line)
            result = process_item(item, doctor_api_client, cache, use_cache)
            if result:
                results.append(result)

    # 保存结果
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f_out:
        for result in results:
            f_out.write(json.dumps(result, ensure_ascii=False) + '\n')

    print(f"\n共筛选出诊断类题目（题干 + 答案确认）：{len(results)} 条")
    print(f"已保存至：{output_path}")

# === 脚本入口 ===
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
