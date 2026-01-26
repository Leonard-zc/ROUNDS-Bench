import json
import re
import logging
import argparse
import os
from tqdm import tqdm
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from collections import defaultdict


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    return logging.getLogger(__name__)


def clean_think_tags(text):
    return re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()


def process_patient_record(patient_data, client, model, index):
    question_text = patient_data.get("question_en", "")  # Use English version
    if not question_text:
        return None

    answer_letter = patient_data.get("answer", "").strip().upper()
    diagnosis = patient_data.get("option_en", {}).get(answer_letter, "") if answer_letter else ""

    prompt = f"""Please convert the following clinical vignette or case into a structured medical record. 
Do NOT include any diagnosis results. Fill "None" for missing fields. The text may be a clinical note or exam question.

Case:
{question_text}

Please strictly follow this format, but leave out the final diagnosis:
## 1.Patient Information
## 2.Chief Complaint
## 3.History of Present Illness
## 4.Past Medical History
## 5.Physical Examination
## 6.Auxiliary Examination
"""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": """
You are a clinical documentation expert. Convert any form of clinical vignette or patient record into a standardized medical record format. Do NOT infer or include any diagnosis.

Use this exact structure:

## 1. Patient Information  
- [Sex, Age] (or "None")

## 2. Chief Complaint  
- [Primary symptom] + [Duration] (or "None")

## 3. History of Present Illness  
- Progression: [Chronological illness course]  
- Accompanying symptoms: [Comma-separated symptoms]  
(Use "None" if not available)

## 4. Past Medical History  
- [Relevant history] (or "None")

## 5. Physical Examination  
- Vital signs: [Temperature, HR, RR, BP...] (or "None")  
- [System-specific findings] (or "None")

## 6. Auxiliary Examination  
- (1) Imaging test: [Findings] (or "None")  
- (2) Laboratory tests: [Key abnormal results] (or "None")
- (3).....
Repeat back only the structured output.
""" },
                {"role": "user", "content": prompt}
            ],
            temperature=0.5,
            max_tokens=1024
        )
        if not response.choices:
            raise ValueError("Empty response from API")
        formatted_record = clean_think_tags(response.choices[0].message.content)
    except Exception as e:
        logger.error(f"Error processing patient record: {str(e)}")
        return None

    return {
        "patient_id": f"CMB_{index + 1}",
        "formatted_record": formatted_record,
        "original_text": question_text,
        "primary_diagnosis": diagnosis,
        "exam_meta": {
            "exam_type": patient_data.get("exam_type", ""),
            "exam_subject": patient_data.get("exam_subject", ""),
            "exam_class": patient_data.get("exam_class", "")
        }
    }


def validate_record(formatted_record, original_text, client, model, max_retries=5):
    validation_prompt_template = """You are a critical evaluator of medical documentation quality.

Your task is to determine whether the following structured medical record is a faithful and properly formatted transformation of the original clinical case description.

Evaluation Criteria:
1. The record must contain all 6 required sections with their respective content:
   - Patient Information
   - Chief Complaint
   - History of Present Illness
   - Past Medical History
   - Physical Examination
   - Auxiliary Examination

   *Note: Minor variations in section titles (e.g., spacing, punctuation, casing) are acceptable as long as the structure is clearly preserved.*

2. The structured record must **not fabricate any content**. All included details must be:
   - Explicitly stated in the original case, OR
   - Clearly implied with no assumptions beyond clinical description.

3. If any section lacks source information, using "None" is acceptable.

Original Case:
{original_text}

Structured Medical Record:
{formatted_record}

Please assess strictly but reasonably.  
Answer only with **yes** (fully valid) or **no** (any fabrication, omission, or structural failure).
"""

    for attempt in range(max_retries):
        try:
            prompt = validation_prompt_template.format(
                original_text=original_text,
                formatted_record=formatted_record
            )
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a meticulous and critical medical reviewer."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.5,
                max_tokens=10
            )
            result = response.choices[0].message.content.strip().lower() if response.choices else ""
            if result == "yes":
                return True
            else:
                logger.warning(f"Validation attempt {attempt + 1} failed.")
        except Exception as e:
            logger.error(f"Validation exception (attempt {attempt + 1}): {str(e)}")

    logger.error("Validation failed after max retries.")
    return False


def save_record(record, output_file, lock, validated=True):
    output = {
        "patient_id": record.get("patient_id", ""),
        "formatted_record": record.get("formatted_record", ""),
        "primary_diagnosis": record.get("primary_diagnosis", ""),
        "original_text": record.get("original_text", ""),
        "validated": validated,
        "exam_meta": record.get("exam_meta", {})
    }
    with lock:
        with open(output_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(output, ensure_ascii=False) + "\n")


def process_and_save(index, record, client, output_file, lock, model, stats, stats_lock):
    retries = 0
    max_retries = 5
    while retries < max_retries:
        processed_record = process_patient_record(record, client, model, index)
        if not processed_record:
            retries += 1
            continue

        if validate_record(processed_record["formatted_record"], processed_record["original_text"], client, model):
            save_record(processed_record, output_file, lock, validated=True)
            with stats_lock:
                stats["validated"] += 1
            return
        else:
            retries += 1

    logger.warning(f"Record {index + 1} failed validation. Saving with warning flag.")
    processed_record["formatted_record"] += "\n\n[⚠️ WARNING: Failed validation after multiple attempts]"
    save_record(processed_record, output_file, lock, validated=False)
    with stats_lock:
        stats["failed"] += 1

# Example:
# python format.py -i datasets/single_choice_questions_en.jsonl -s datasets/CMB_records_en.jsonl --model_name qwen2.5:32b-instruct
def main():
    parser = argparse.ArgumentParser(description="Process question-answer based medical records from JSONL.")
    parser.add_argument('--input', '-i', required=True, help="输入 JSONL 文件路径")
    parser.add_argument('--save', '-s', required=True, help="输出 JSONL 文件路径")
    parser.add_argument('--total', type=int, default=10, help="线程数，默认值为 10")
    parser.add_argument('--port', '-p', default='11434', help="API 端口，默认值为 '11434' (仅当未提供 --base_url 时生效)")
    parser.add_argument('--base_url', default=os.getenv("OPENAI_BASE_URL", ""), help="OpenAI-compatible base URL (overrides --port)")
    parser.add_argument('--api_key', default=os.getenv("OPENAI_API_KEY", ""), help="API key (if required by provider)")
    parser.add_argument('--model_name', required=True, help="模型名称")
    args = parser.parse_args()

    try:
        base_url = args.base_url or f"http://localhost:{args.port}/v1"
        client = OpenAI(base_url=base_url, api_key=args.api_key)

        with open(args.input, "r", encoding="utf-8") as f:
            data = [json.loads(line) for line in f]

        output_dir = os.path.dirname(args.save)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        write_lock = Lock()
        stats_lock = Lock()
        stats = defaultdict(int)

        with ThreadPoolExecutor(max_workers=args.total) as executor:
            futures = [
                executor.submit(
                    process_and_save, idx, record, client, args.save, write_lock, args.model_name, stats, stats_lock
                )
                for idx, record in enumerate(data)
            ]
            for _ in tqdm(as_completed(futures), total=len(futures), desc="Processing records"):
                pass

        logger.info("Processing completed successfully.")
        logger.info(f"Validated records: {stats['validated']}")
        logger.info(f"Failed validations: {stats['failed']}")
        logger.info(f"Total records: {len(data)}")

    except Exception as e:
        logger.error(f"Error occurred during processing: {str(e)}")


if __name__ == "__main__":
    logger = setup_logging()
    main()
