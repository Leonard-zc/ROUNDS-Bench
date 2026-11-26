# ROUNDS-Bench

ROUNDS-Bench evaluates medical diagnostic reasoning in two tasks. Both require one diagnosis and three supporting evidence items.

- **Task 1 (full context)** gives the physician model the complete structured case.
- **Task 2 (active inquiry)** lets the physician model request information from a simulated patient.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For API runs, set the key and URL for your OpenAI-compatible provider.

```bash
export OPENAI_API_KEY="your_api_key"
export OPENAI_BASE_URL="https://your-provider.example/v1"
```

## Data

See [datasets/README.md](datasets/README.md) for data sources. The tasks use JSONL with a unique `patient_id` and a `formatted_record` for each case. Scoring requires `primary_diagnosis`, and summaries by clinical system require `category`.

### Preparing cases

Use `question_en` or `question` for the question text. Supply `answer` as text or as a key from `option_en` or `options`.

```bash
python datasets/filter_diagnosis_questions.py \
  --input questions.jsonl \
  --output diagnosis_questions.jsonl \
  --model qwen2.5:32b-instruct \
  --base_url http://localhost:11434/v1

python datasets/format.py \
  --input diagnosis_questions.jsonl \
  --save records.jsonl \
  --model_name qwen2.5:32b-instruct \
  --base_url http://localhost:11434/v1
```

Review records marked `"validated": false` before use.

## Running the tasks

Use a separate output file for each model and configuration. To resume a run, repeat the same command with the same output file.

### Task 1

```bash
python Task1-full-context/13-Qwen3-8B.py \
  --model /path/to/Qwen3-8B \
  --input_file records.jsonl \
  --output_file task1.jsonl
```

### Task 2

```bash
python Task2-active-seeking/2-chatgpt-4o-mini.py \
  --patient_model_path /path/to/Qwen2.5-32B-Instruct \
  --case_file records.jsonl \
  --output_file task2.json
```

Each encounter allows up to **10 physician replies, including the final diagnosis**. Counting starts after the patient's opening reply. An explicit final diagnosis ends the encounter early.

The 10-turn limit applies to new runs with these scripts. The results reported in the paper use archived outputs from earlier runs.

## Scoring

Both tasks use the same scoring criteria. Task 2 scores the last physician reply, including cases that reach the turn limit. Evidence scoring uses the complete case record in both tasks.

```bash
python eval/correct_score.py \
  --backend api \
  --input_file task2.json --case_file records.jsonl \
  --output_file task2-diagnosis.jsonl

python eval/evidence_score.py \
  --backend api \
  --input_file task2-diagnosis.jsonl \
  --output_file scored/task2.jsonl

python eval/count_results.py \
  --folder scored --category_file records.jsonl \
  --metric fsa --output_file fsa.txt
```

For Task 1, use `--input_file task1.jsonl` and omit `--case_file` in the first command. Select `exact-acc`, `strict-eq`, or `fsa` with `--metric`. FSA counts cases that receive grade 2 for both diagnostic accuracy and evidence support.

## Citation

See `CITATION.cff`.

## Disclaimer

This project is for research and education only. It does not provide medical advice and must not be used for clinical diagnosis or treatment.
