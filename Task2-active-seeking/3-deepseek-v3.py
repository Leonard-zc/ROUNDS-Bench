import argparse
import os

from openai import OpenAI

from dialogue import (
    PatientLocalModel,
    build_message_list_for_doctor,
    load_case_data,
    run_dialogue,
)


class DoctorAPIModel:
    def __init__(self, api_key=None, base_url=None, model_name=None):
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        base_url = base_url or os.getenv("OPENAI_BASE_URL")
        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        self.client = OpenAI(**client_kwargs)
        self.model_name = model_name or os.getenv("OPENAI_MODEL") or "deepseek-v3-250324"

    def get_response(self, historical_conversation):
        messages = build_message_list_for_doctor(historical_conversation)

        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            extra_body={"enable_thinking": False},
            stream=True
        )

        content = ""
        for chunk in completion:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                content += chunk.choices[0].delta.content

        return content.strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 2 active inquiry")
    parser.add_argument("--doctor_base_url", default=os.getenv("OPENAI_BASE_URL"), help="OpenAI-compatible base URL")
    parser.add_argument("--doctor_api_key", default=os.getenv("OPENAI_API_KEY"), help="OpenAI-compatible API key")
    parser.add_argument("--doctor_model", help="API model name (overrides OPENAI_MODEL)")
    parser.add_argument("--patient_model_path", type=str, required=True, help="Path to patient model")
    parser.add_argument("--case_file", type=str, required=True, help="Path to case data JSONL file")
    parser.add_argument("--output_file", type=str, required=True, help="Path to output JSON file")

    args = parser.parse_args()

    doctor_model = DoctorAPIModel(
        api_key=args.doctor_api_key, base_url=args.doctor_base_url, model_name=args.doctor_model
    )
    patient_model = PatientLocalModel(model_path=args.patient_model_path)
    case_data = load_case_data(args.case_file)
    run_dialogue(case_data, args.output_file, doctor_model, patient_model)
