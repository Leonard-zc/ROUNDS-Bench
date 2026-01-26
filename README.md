# ROUNDS-Bench

ROUNDS-Bench is a benchmark for medical diagnosis reasoning with two tasks:
- **Task1 (full-context)**: the model receives a complete structured record and outputs the final diagnosis.
- **Task2 (active-seeking)**: a doctor model conducts multi-turn interaction with a patient model to request information and reach a diagnosis.

> WARNING: Research use only. Not for clinical decision making.

## Repository Layout
```
ROUNDS-Bench/
|-- Task1-full-context/          # single-turn diagnosis scripts
|-- Task2-active-seeking/        # multi-turn diagnosis scripts
|-- datasets/                    # data files and preprocessing scripts
|-- eval/                        # evaluation scripts
|-- README.md
|-- LICENSE
|-- CITATION.cff
|-- CONTRIBUTING.md
|-- requirements.txt
|-- .env.example
`-- .gitignore
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For OpenAI-compatible APIs, set environment variables:
```bash
cp .env.example .env
# edit .env and fill OPENAI_API_KEY / OPENAI_BASE_URL
```
Optional: set `OPENAI_MODEL` to override default model name in some scripts.

## Data
- `datasets/*.jsonl` are example data files.
- Add sources, licenses, and citations in `datasets/README.md` before open-sourcing.
- If redistribution is not allowed, remove the data files and keep only scripts/instructions.

## Preprocess
Format English question banks into structured records:
```bash
python datasets/format.py \
  --input /path/to/input.jsonl \
  --save /path/to/output.jsonl \
  --model_name qwen2.5:32b-instruct
```

Filter diagnosis-type questions (OpenAI-compatible API):
```bash
python datasets/filter_diagnosis_questions.py \
  --input /path/to/input.jsonl \
  --output /path/to/diagnosis_questions.jsonl \
  --model qwen2.5:32b-instruct \
  --base_url http://localhost:11434/v1
```

## Task1: Full-Context Diagnosis
```bash
python Task1-full-context/13-Qwen3-8B.py \
  --model /path/to/model \
  --input_file /path/to/records.jsonl \
  --output_file /path/to/results.jsonl
```

## Task2: Active-Seeking (Multi-turn)
```bash
python Task2-active-seeking/2-chatgpt-4o-mini.py \
  --patient_model_path /path/to/patient-model \
  --case_file /path/to/records.jsonl \
  --output_file /path/to/results.json
```

For API-based doctor models, set:
- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`

## Evaluation
```bash
python eval/correct_score.py \
  --model /path/to/judge-model \
  --input_file /path/to/results.jsonl \
  --output_file /path/to/scored.jsonl
```

```bash
python eval/evidence_score.py \
  --model /path/to/judge-model \
  --input_file /path/to/results.jsonl \
  --output_file /path/to/evidence.jsonl
```

## Citation
See `CITATION.cff`.

## Disclaimer
This project is for research and education only. It does not provide medical advice and must not be used for clinical diagnosis or treatment.
