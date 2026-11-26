# Datasets

The benchmark draws from four case sources identified in the manuscript.

| File | Source |
| --- | --- |
| MedQA.jsonl | MedQA |
| MedMCQA.jsonl | MedMCQA |
| MedFound.jsonl | MedDX-Bench public test subset (MedFound) |
| MedCase.jsonl | MedCaseReasoning |

Refer to the original sources for their terms and citations.

The preprocessing commands in the [repository README](../README.md) filter diagnosis questions and format them as structured case records. The task and scoring commands use those records as JSONL, with one unique patient ID per row.
