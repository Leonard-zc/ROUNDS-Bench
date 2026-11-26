import argparse
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm

from exam_records import exam_fields, read_jsonl, write_jsonl


logger = logging.getLogger(__name__)


def clean_think_tags(text):
    return re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()


def process_patient_record(patient_data, client, model, index):
    question_text, diagnosis = exam_fields(patient_data)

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
        content = response.choices[0].message.content
        formatted_record = clean_think_tags(content) if isinstance(content, str) else ""
        if not formatted_record:
            raise ValueError("The formatter returned no text.")
    except Exception as e:
        logger.error(f"Error processing patient record: {str(e)}")
        return None

    record = {
        "patient_id": patient_data.get("patient_id", f"CMB_{index + 1}"),
        "formatted_record": formatted_record,
        "original_text": question_text,
        "primary_diagnosis": diagnosis,
        "exam_meta": {
            "exam_type": patient_data.get("exam_type", ""),
            "exam_subject": patient_data.get("exam_subject", ""),
            "exam_class": patient_data.get("exam_class", "")
        }
    }
    if "category" in patient_data:
        record["category"] = patient_data["category"]
    return record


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
            content = response.choices[0].message.content if response.choices else None
            result = content.strip().lower() if isinstance(content, str) else ""
            if result == "yes":
                return True
            else:
                logger.warning(f"Validation attempt {attempt + 1} failed.")
        except Exception as e:
            logger.error(f"Validation exception (attempt {attempt + 1}): {str(e)}")

    logger.error("Validation failed after max retries.")
    return False

def format_record(index, record, client, model):
    latest = None
    for _ in range(5):
        candidate = process_patient_record(record, client, model, index)
        if candidate is None:
            continue
        latest = candidate
        if validate_record(candidate["formatted_record"], candidate["original_text"], client, model):
            return {**candidate, "validated": True}
    if latest is None:
        raise RuntimeError(f"Could not format input record {index + 1}.")
    logger.warning("Record %s did not pass validation.", index + 1)
    return {**latest, "validated": False}


def main():
    parser = argparse.ArgumentParser(description="Format questions as case records.")
    parser.add_argument('--input', '-i', required=True, help="Input JSONL file")
    parser.add_argument('--save', '-s', required=True, help="Output JSONL file")
    parser.add_argument('--total', type=int, default=10, help="Worker threads (default: 10)")
    parser.add_argument('--port', '-p', default='11434', help="Local API port (default: 11434)")
    parser.add_argument('--base_url', default=os.getenv("OPENAI_BASE_URL", ""), help="OpenAI-compatible base URL (overrides --port)")
    parser.add_argument('--api_key', default=os.getenv("OPENAI_API_KEY", ""), help="API key (if required by provider)")
    parser.add_argument('--model_name', required=True, help="Model name")
    args = parser.parse_args()

    if Path(args.input).resolve() == Path(args.save).resolve():
        parser.error("Use a different path for the output JSONL file.")
    if args.total < 1:
        parser.error("--total must be at least 1.")

    records = read_jsonl(args.input)
    seen = set()
    for index, record in enumerate(records):
        exam_fields(record)
        patient_id = record.get("patient_id", f"CMB_{index + 1}")
        if type(patient_id) not in (int, str) or not str(patient_id).strip():
            raise ValueError(f"Invalid patient_id for input record {index + 1}.")
        key = str(patient_id)
        if key in seen:
            raise ValueError(f"Duplicate patient_id {key!r}.")
        seen.add(key)

    base_url = args.base_url or f"http://localhost:{args.port}/v1"
    client = OpenAI(base_url=base_url, api_key=args.api_key)

    def format_entry(entry):
        index, record = entry
        return format_record(index, record, client, args.model_name)

    with ThreadPoolExecutor(max_workers=args.total) as executor:
        formatted = list(tqdm(executor.map(format_entry, enumerate(records)), total=len(records), desc="Formatting"))

    write_jsonl(args.save, formatted)
    validated = sum(record["validated"] for record in formatted)
    logger.info("Saved %s records. %s passed validation.", len(formatted), validated)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()
