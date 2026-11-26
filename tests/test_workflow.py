"""Run with python -m unittest discover -s tests. Uses no model weights or API calls."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
for directory in ("Task1-full-context", "Task2-active-seeking", "datasets", "eval"):
    sys.path.insert(0, str(ROOT / directory))

from count_results import process_scores
from dialogue import build_message_list_for_doctor, run_dialogue
from exam_records import exam_fields
from full_context import run_diagnoses
from scoring import get_grade, task2_rows
from turn_budget import MAX_PHYSICIAN_TURNS


class FakePhysician:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = 0

    def get_response(self, history):
        self.calls += 1
        if "Patient" not in history[-1]:
            raise AssertionError("The physician must follow a patient reply.")
        return next(self.replies)


class FakePatient:
    def __init__(self):
        self.calls = 0

    def get_response(self, record, history):
        self.calls += 1
        if "Physician" not in history[-1]:
            raise AssertionError("The patient must follow a physician reply.")
        return "I have a symptom."


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.case = {
            "patient_id": 42,
            "formatted_record": "Full case text",
            "primary_diagnosis": "Reference diagnosis",
            "category": "Metabolic, Renal & Genitourinary",
        }
        self.case_file = self.root / "cases.jsonl"
        self.case_file.write_text(json.dumps(self.case) + "\n", encoding="utf-8")

    def test_turn_cap_and_task2_scoring_input(self):
        physician = FakePhysician(["[History of Present Illness]: Needed before final diagnosis."] * 10)
        patient = FakePatient()
        dialogues = self.root / "runs" / "task2.json"
        run_dialogue([self.case], dialogues, physician, patient)
        entry = json.loads(dialogues.read_text())["42"]
        self.assertEqual(entry["termination_reason"], "turn_limit")
        self.assertEqual(physician.calls, MAX_PHYSICIAN_TURNS)
        self.assertEqual(patient.calls, MAX_PHYSICIAN_TURNS)
        self.assertIn("10 physician turns", build_message_list_for_doctor([])[0]["content"])
        [row] = task2_rows(dialogues, self.case_file)
        self.assertEqual(row["formatted_record"], self.case["formatted_record"])
        self.assertEqual(row["primary_diagnosis"], self.case["primary_diagnosis"])
        self.assertEqual(row["model_output"], entry["dialogue"][-1]["Physician"])

    def test_resume_between_a_question_and_its_answer(self):
        dialogues = self.root / "task2.json"
        dialogues.write_text(json.dumps({
            "42": {
                "patient_id": 42,
                "dialogue": [{"Patient": "Opening"}, {"Physician": "[Physical Examination]: Needed"}],
                "termination_reason": None,
            }
        }))
        with self.assertRaisesRegex(ValueError, "unfinished"):
            list(task2_rows(dialogues, self.case_file))
        physician = FakePhysician(["**[Final Diagnosis]** Test diagnosis"])
        patient = FakePatient()
        run_dialogue([self.case], dialogues, physician, patient)
        run_dialogue([self.case], dialogues, physician, patient)
        self.assertEqual(physician.calls, 1)
        self.assertEqual(patient.calls, 1)
        self.assertEqual(json.loads(dialogues.read_text())["42"]["termination_reason"], "final_diagnosis")

    def test_task1_resume_and_score_aggregation(self):
        output = self.root / "task1.jsonl"
        with patch("builtins.print"), contextlib.redirect_stderr(io.StringIO()):
            run_diagnoses(self.case_file, output, lambda record: "Final model answer")
            run_diagnoses(self.case_file, output, lambda record: self.fail("Case ran again"))
        [row] = map(json.loads, output.read_text().splitlines())
        scores = self.root / "scores.jsonl"
        scores.write_text(json.dumps({**row, "evaluation_score": 2, "evidence_score": 1}) + "\n")
        self.assertIn("ExactAcc 1/1", process_scores(scores, {"42": self.case}, "exact-acc"))
        self.assertIn("FSA 0/1", process_scores(scores, {"42": self.case}, "fsa"))

    def test_invalid_judge_output_is_bounded(self):
        with patch("scoring.time.sleep"):
            replies = iter(["Invalid", None, " 2 "])
            self.assertEqual(get_grade(lambda _: next(replies), [], 42, 3), 2)
            with self.assertRaisesRegex(RuntimeError, "after 2 attempts"):
                get_grade(lambda _: "invalid", [], 42, 2)

    def test_preprocessors_share_both_question_schemas(self):
        self.assertEqual(
            exam_fields({"question_en": "Case A", "answer": "B", "option_en": {"B": "Condition"}}),
            ("Case A", "Condition"),
        )
        self.assertEqual(
            exam_fields({"question": "Case B", "answer": "Condition"}),
            ("Case B", "Condition"),
        )


if __name__ == "__main__":
    unittest.main()
