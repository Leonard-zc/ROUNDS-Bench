# Datasets

This directory contains ROUNDS-Bench data files and preprocessing scripts.

## Sources and Licenses
Before open-sourcing, add:
- Dataset names and original sources
- License terms (redistribution allowed or not)
- Required citations/acknowledgements

> WARNING: If redistribution is not permitted, remove the data files and keep only scripts/instructions.

## Files (examples)
- `MedQA.jsonl`
- `MedMCQA.jsonl`
- `MedFound.jsonl`
- `MedCase.jsonl`

## Preprocessing
- `format.py`: format English question banks into structured medical records
- `filter_diagnosis_questions.py`: filter diagnosis-type questions
