"""Shared prompts, patient simulator, and checkpointed Task 2 dialogue loop."""

import hashlib
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from tqdm import tqdm

from turn_budget import MAX_PHYSICIAN_TURNS


OPENING_PROMPTS = (
    'Hello, what brings you in today?',
    'Can you tell me the reason for your visit?',
    'Let’s begin — have you noticed anything unusual lately?',
    'What symptoms have you been experiencing?',
    'What seems to be the problem today?',
    'What kind of health concerns are you having recently?',
    "Please describe any discomfort or issues you've been having.",
    "Is there anything in particular that's been bothering you?",
    "Tell me what's going on — when did it start?",
    'Are you here because of any new or ongoing symptoms?',
    'What made you decide to come see a doctor today?',
    'We’ll start with your concerns — what would you like to discuss?',
    'Have you experienced any recent changes in your health?',
    'Can you walk me through your current symptoms?',
    'What’s the main reason for your appointment today?',
)

FINAL_DIAGNOSIS = re.compile(
    r"^[ \t#>*_`]*(?:\[\s*final\s+diagnosis\s*\]|final[ \t]+diagnosis[ \t]*[:：])",
    flags=re.IGNORECASE | re.MULTILINE,
)


class PatientLocalModel:
    def __init__(self, model_path):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto"
        )

    def get_response(self, formatted_record, historical_conversation):
        messages = build_message_list_for_patient(formatted_record, historical_conversation)
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(**inputs, max_new_tokens=4096)
        outputs = [o[len(i):] for i, o in zip(inputs.input_ids, outputs)]
        return self.tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]

def build_message_list_for_doctor(historical_conversation):
    messages = [{"role": "system", "content": f"""
You are an experienced senior clinician at a top-tier tertiary hospital. Your goal is to gather only the necessary clinical information to reach a diagnosis.

You may choose ONE action per turn from:
- [History of Present Illness]
- [Past Medical History]
- [Physical Examination]
- Request [Laboratory Tests: test_name]
- Request [Imaging Studies: test_name]
- Request [Functional Tests: test_name]
- Request [Specialized Panels: test_name]
- [Final Diagnosis]

Your output format should be:
(one of the actions): (your reasoning process for choosing the next action)

## Output Format for Final Diagnosis:
- When reaching a final diagnosis, YOU MUST start the response with:
  [Final Diagnosis] [Diagnosis Name]. Confirmed by:
  1. ...
  2. ...
  3. ...
- You MUST include the exact tag [Final Diagnosis] with [] — do not rephrase, omit, or replace it.

Note:
-To improve diagnostic efficiency,please perform Test only when necessary for diagnosis.
- You may only request one specific test per turn.
- Do NOT repeat tests or other modules.
- When you are confident in your diagnosis, issue a [Final Diagnosis].
- You must complete the diagnosis within a maximum of **{MAX_PHYSICIAN_TURNS} physician turns**, including the final answer.
- Use your last available turn for the final diagnosis and its three supporting evidence items.
- If a test or module returns “This test was not performed yet.”, you MUST NOT request it again.
- If your previous request failed (e.g.,This test was not performed yet.), consider alternative ways to gather evidence or proceed to [Final Diagnosis] if enough information is available.
- For each turn, before proposing the next action, check against your previous requests.
- Do not re-request the same test, even if it previously returned "This test was not performed yet.".
""".strip()}]

    for turn in historical_conversation:
        if 'Physician' in turn:
            messages.append({"role": "assistant", "content": turn["Physician"]})
        elif 'Patient' in turn:
            messages.append({"role": "user", "content": turn["Patient"]})
    return messages

def build_message_list_for_patient(formatted_record, historical_conversation):
    messages = [{"role": "system", "content": f"""
You are simulating a real patient during a clinical consultation. You will ONLY answer based on this record, and ONLY respond to the doctor’s most recent statement.

----- Case Record -----
{formatted_record}

## Opening Behavior:
When the consultation begins, the doctor will ask a general opening question (e.g., “What brings you in today?” or “Where do you feel unwell?”).
In your first response, you must present the following two sections **exactly as written in the case record**:
- ## 1.Patient Information  - ## 2.Chief Complaint

## After the opening, respond ONLY when the doctor requests a specific module or test.
### Allowed Module Responses:
- [History of Present Illness]
- [Past Medical History]
- [Physical Examination]
### Allowed Examination Requests (you will recognize them like this):
- [Laboratory Tests: ...]
- [Imaging Studies: ...]
- [Functional Tests: ...]
- [Specialized Panels: ...]

## How to respond:
- Only respond if the requested test **is present in the case record**.
- Return the exact predefined result from the record.
- If a test is **not included in the case**, reply with:
  "This test was not performed yet."
- Do NOT invent any additional information.
- Do NOT include or hint at the final diagnosis at any time.

## Response Format:
[Module Name]:Full original text from that section
[test_name]:  Full original test_result from that section
""".strip()}]

    for turn in historical_conversation:
        if 'Physician' in turn:
            messages.append({"role": "user", "content": turn["Physician"]})
        elif 'Patient' in turn:
            messages.append({"role": "assistant", "content": turn["Patient"]})
    return messages


def decode_final_text(tokenizer, output_ids):
    end_token = tokenizer.get_vocab().get("</think>")
    if end_token is not None:
        try:
            answer_start = len(output_ids) - output_ids[::-1].index(end_token)
            output_ids = output_ids[answer_start:]
        except ValueError:
            pass
    text = tokenizer.decode(output_ids, skip_special_tokens=True)
    return text.rpartition("</think>")[2].strip()


def load_case_data(file_path):
    with open(file_path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def termination_reason(history):
    physician_replies = [turn["Physician"] for turn in history if "Physician" in turn]
    if physician_replies:
        answer = physician_replies[-1]
        heading = FINAL_DIAGNOSIS.search(answer)
        if heading and answer[heading.end():].strip(" \t\r\n*_:-："):
            return "final_diagnosis"
    if len(physician_replies) >= MAX_PHYSICIAN_TURNS:
        return "turn_limit"
    return None


def save_checkpoint(path, entries):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            json.dump(entries, file, ensure_ascii=False, indent=2)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def run_dialogue(case_data, output_file_path, doctor_model, patient_model):
    output_path = Path(output_file_path)
    entries = json.loads(output_path.read_text(encoding="utf-8")) if output_path.exists() else {}
    if not isinstance(entries, dict):
        raise ValueError(f"Expected a JSON object in the Task 2 checkpoint: {output_path}")

    cases = {}
    for case in case_data:
        patient_id = case.get("patient_id")
        record = case.get("formatted_record")
        if type(patient_id) not in (int, str) or not str(patient_id).strip():
            raise ValueError("Every Task 2 case needs a valid patient_id.")
        key = str(patient_id)
        if key in cases:
            raise ValueError(f"Duplicate Task 2 patient_id: {key!r}")
        if not isinstance(record, str) or not record.strip():
            raise ValueError(f"Missing formatted_record for patient_id {key!r}.")
        cases[key] = case
    extra_keys = entries.keys() - cases.keys()
    if extra_keys:
        raise ValueError("The existing Task 2 checkpoint contains IDs absent from the case file.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    for key, case in tqdm(cases.items(), desc="Running Task 2 dialogues"):
        entry = entries.setdefault(
            key, {"patient_id": case["patient_id"], "dialogue": [], "termination_reason": None}
        )
        history = entry["dialogue"]
        reason = termination_reason(history)
        if reason is not None:
            if entry.get("termination_reason") != reason:
                entry["termination_reason"] = reason
                save_checkpoint(output_path, entries)
            continue

        while reason is None:
            if not history:
                opening_index = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest(), "big")
                opening = OPENING_PROMPTS[opening_index % len(OPENING_PROMPTS)]
                role = "Patient"
                reply = patient_model.get_response(case["formatted_record"], [{"Physician": opening}])
            elif "Physician" in history[-1]:
                role = "Patient"
                reply = patient_model.get_response(case["formatted_record"], history)
            else:
                role = "Physician"
                reply = doctor_model.get_response(history)
            if not isinstance(reply, str) or not reply.strip():
                raise ValueError(f"{role} returned no text for patient_id {key!r}.")

            history.append({role: reply})
            reason = termination_reason(history)
            entry["termination_reason"] = reason
            save_checkpoint(output_path, entries)
