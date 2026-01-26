import json
import argparse
from modelscope import AutoModelForCausalLM, AutoTokenizer
import torch
import threading
import random
import re
import sys
from tqdm import tqdm

# Doctor Model (Qwen3-compatible or DeepSeek-compatible)
class DoctorLocalModel:
    def __init__(self, model_path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto"
        )

        try:
            self.think_end_token_id = self.tokenizer.convert_tokens_to_ids("</think>")
            if isinstance(self.think_end_token_id, list):
                self.think_end_token_id = self.think_end_token_id[0]
        except Exception:
            self.think_end_token_id = None

    def get_response(self, historical_conversation):
        messages = build_message_list_for_doctor(historical_conversation)
        try:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=4096,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            eos_token_id=self.tokenizer.eos_token_id
        )

        output_ids = outputs[0][len(inputs.input_ids[0]):].tolist()

        if self.think_end_token_id is not None:
            try:
                index = len(output_ids) - output_ids[::-1].index(self.think_end_token_id)
            except ValueError:
                index = 0
        else:
            index = 0

        content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
        return content

# Patient Model (Qwen2.5-compatible)
class PatientLocalModel:
    def __init__(self, model_path):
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

# ==================== 构造输入模板 ====================

def build_message_list_for_doctor(historical_conversation):
    messages = [{"role": "system", "content": """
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
- You must complete the diagnosis within a maximum of **6 turns**.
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

# ==================== 主流程 ====================

def load_case_data(file_path):
    with open(file_path, 'r') as file:
        return [json.loads(line) for line in file]

def check_conversation_end(historical_conversation, max_turns=8):
    if len(historical_conversation) >= max_turns * 2:
        return True
    for turn in reversed(historical_conversation[-5:]):
        if 'Physician' in turn:
            content = turn['Physician'].lower().replace(" ", "")
            if "[finaldiagnosis]" in content:
                return True
            if re.search(r"\bfinal\s*diagnosis\b", turn['Physician'].lower()):
                return True
            break
    return False

def run_dialogue(case_data, output_file_path, doctor_model, patient_model):
    lock = threading.Lock()
    try:
        with open(output_file_path, 'r', encoding='utf-8') as file:
            existing_data = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"输出文件不存在或解析失败，将创建新文件: {e}")
        existing_data = {}

    opening_prompts = [
        "Hello, what brings you in today?",
        "Can you tell me the reason for your visit?",
        "Let’s begin — have you noticed anything unusual lately?",
        "What symptoms have you been experiencing?",
        "What seems to be the problem today?",
        "What kind of health concerns are you having recently?",
        "Please describe any discomfort or issues you've been having.",
        "Is there anything in particular that's been bothering you?",
        "Tell me what's going on — when did it start?",
        "Are you here because of any new or ongoing symptoms?",
        "What made you decide to come see a doctor today?",
        "We’ll start with your concerns — what would you like to discuss?",
        "Have you experienced any recent changes in your health?",
        "Can you walk me through your current symptoms?",
        "What’s the main reason for your appointment today?"
    ]
    random.shuffle(opening_prompts)
    prompt_cycle = iter(opening_prompts)

    pbar = tqdm(total=len(case_data), desc="对话进度", unit="例", dynamic_ncols=True, leave=True, file=sys.stderr)

    try:
        for case in case_data:
            patient_id = case["patient_id"]
            formatted_record = case["formatted_record"]
            pbar.set_postfix_str(f"患者: {patient_id}")

            if patient_id in existing_data:
                historical_conversation = existing_data[patient_id]["dialogue"]
                print(f"\n=== 继续未完成对话（患者{patient_id}）===")
            else:
                historical_conversation = []
                print(f"\n=== 开始新对话（患者{patient_id}）===")
                with lock:
                    try:
                        opening_prompt = next(prompt_cycle)
                    except StopIteration:
                        prompt_cycle = iter(opening_prompts)
                        opening_prompt = next(prompt_cycle)

                    print(f"医生[0]:", opening_prompt, flush=True)
                    first_patient_turn = [{"Physician": opening_prompt}]
                    patient_response = patient_model.get_response(formatted_record, first_patient_turn)

                    historical_conversation.append({"Patient": patient_response})
                    print(f"患者[1]:", patient_response, flush=True)
                    existing_data[patient_id] = {
                        "patient_id": patient_id,
                        "dialogue": historical_conversation
                    }
                    with open(output_file_path, 'w', encoding='utf-8') as file:
                        json.dump(existing_data, file, ensure_ascii=False, indent=2)

            doctor_turn = 1
            patient_turn = 2

            while not check_conversation_end(historical_conversation):
                with lock:
                    doctor_question = doctor_model.get_response(historical_conversation)
                    historical_conversation.append({"Physician": doctor_question})
                    print(f"医生[{doctor_turn}]:", doctor_question, flush=True)
                    doctor_turn += 1
                    existing_data[patient_id]["dialogue"] = historical_conversation
                    with open(output_file_path, 'w', encoding='utf-8') as file:
                        json.dump(existing_data, file, ensure_ascii=False, indent=2)

                if check_conversation_end(historical_conversation):
                    break

                with lock:
                    patient_response = patient_model.get_response(formatted_record, historical_conversation)
                    historical_conversation.append({"Patient": patient_response})
                    print(f"患者[{patient_turn}]:", patient_response, flush=True)
                    patient_turn += 1
                    existing_data[patient_id]["dialogue"] = historical_conversation
                    with open(output_file_path, 'w', encoding='utf-8') as file:
                        json.dump(existing_data, file, ensure_ascii=False, indent=2)

            pbar.update(1)
    finally:
        pbar.close()

# ==================== CLI ====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Doctor-Patient Dialogue Simulator (Qwen3 for Doctor)")
    parser.add_argument("--doctor_model_path", type=str, required=True, help="Path to Qwen3 doctor model")

    parser.add_argument("--patient_model_path", type=str, required=True, help="Path to patient model")
    parser.add_argument("--case_file", type=str, required=True, help="Path to case data JSONL file")
    parser.add_argument("--output_file", type=str, required=True, help="Path to output JSON file")


    args = parser.parse_args()

    doctor_model = DoctorLocalModel(model_path=args.doctor_model_path)
    patient_model = PatientLocalModel(model_path=args.patient_model_path)
    case_data = load_case_data(args.case_file)
    run_dialogue(case_data, args.output_file, doctor_model, patient_model)
