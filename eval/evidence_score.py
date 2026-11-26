from scoring import run_scoring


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


def build_prompt(row):
    return (
        f"Case Information:\n{row['formatted_record']}\n\n"
        f"True Diagnosis: {row['primary_diagnosis']}\n\n"
        f"Model Diagnosis and Evidence:\n{row['model_output']}\n\nPlease assign a score:"
    )


if __name__ == "__main__":
    run_scoring(EVIDENCE_PROMPT, "evidence_score", build_prompt, needs_record=True)
