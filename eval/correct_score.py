from scoring import run_scoring


SYSTEM_PROMPT = """You are a senior medical expert tasked with evaluating whether the AI model's diagnosis is accurate. Score according to the criteria below:

[Scoring Criteria]
- 0: Completely incorrect (a different disease category)
- 1: Partially correct (correct disease category, but wrong subtype)
- 2: Completely correct (including synonyms or correct subtype)

[Output Requirements]
Return only a single integer score (0, 1, or 2). Do NOT include any other text.
"""


def build_prompt(row):
    return (
        f"True Diagnosis: {row['primary_diagnosis']}\n"
        f"Model Diagnosis: {row['model_output']}\nPlease provide the score:"
    )


if __name__ == "__main__":
    run_scoring(SYSTEM_PROMPT, "evaluation_score", build_prompt)
