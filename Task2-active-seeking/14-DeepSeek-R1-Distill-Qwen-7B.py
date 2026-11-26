import argparse

from modelscope import AutoModelForCausalLM, AutoTokenizer

from dialogue import (
    PatientLocalModel,
    build_message_list_for_doctor,
    decode_final_text,
    load_case_data,
    run_dialogue,
)


class DoctorLocalModel:
    def __init__(self, model_path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto"
        )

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
        return decode_final_text(self.tokenizer, output_ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 2 active inquiry")
    parser.add_argument("--doctor_model_path", type=str, required=True, help="Path to local doctor model")

    parser.add_argument("--patient_model_path", type=str, required=True, help="Path to patient model")
    parser.add_argument("--case_file", type=str, required=True, help="Path to case data JSONL file")
    parser.add_argument("--output_file", type=str, required=True, help="Path to output JSON file")


    args = parser.parse_args()

    doctor_model = DoctorLocalModel(model_path=args.doctor_model_path)
    patient_model = PatientLocalModel(model_path=args.patient_model_path)
    case_data = load_case_data(args.case_file)
    run_dialogue(case_data, args.output_file, doctor_model, patient_model)
