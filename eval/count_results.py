import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from scoring import index_rows, read_jsonl


CATEGORIES = (
    "Gastro-Hepatobiliary System",
    "Neurological System",
    "Infectious Diseases",
    "Metabolic, Renal & Genitourinary",
    "Cardiovascular System",
    "Respiratory System",
)

METRICS = {
    "exact-acc": ("ExactAcc", ("evaluation_score",)),
    "strict-eq": ("StrictEQ", ("evidence_score",)),
    "fsa": ("FSA", ("evaluation_score", "evidence_score")),
}


def load_scores(path):
    path = Path(path)
    if path.suffix == ".json":
        with path.open(encoding="utf-8") as file:
            records = json.load(file)
        if isinstance(records, dict):
            records = records.values()
        return index_rows(records, path)
    return index_rows(read_jsonl(path), path)


def group_by_pid(pid):
    if pid.isdigit():
        return "Group_MedFound"
    if pid.startswith("PMC"):
        return "Group_MedCase"
    if pid.startswith("MedMCQA_"):
        return "Group_MedMCQA"
    if pid.startswith("MedQA_"):
        return "Group_MedQA"
    return "Unclassified"


def format_summary(label, grades, metric):
    name, fields = METRICS[metric]
    if not grades:
        return f"{label} (n=0): {name} n/a"
    count = Counter(grades)
    total = len(grades)

    def rate(grade):
        return 100 * count[grade] / total

    line = f"{label} (n={total}): {name} {count[2]}/{total} ({rate(2):.2f}%)"
    if len(fields) == 1:
        line += f"; grade 1: {count[1]} ({rate(1):.2f}%); grade 0: {count[0]} ({rate(0):.2f}%)"
    return line


def process_scores(score_file, cases, metric="strict-eq"):
    scores = load_scores(score_file)
    if scores.keys() - cases.keys():
        raise ValueError(f"{score_file}: some scored IDs are absent from --category_file.")
    _, fields = METRICS[metric]
    overall = []
    by_source = defaultdict(list)
    by_category = defaultdict(list)
    by_source_and_category = defaultdict(lambda: defaultdict(list))

    for pid, score in scores.items():
        grades = [score.get(field) for field in fields]
        if any(type(grade) is not int or grade not in (0, 1, 2) for grade in grades):
            raise ValueError(f"{score_file}: invalid or missing {', '.join(fields)} for patient_id {pid!r}.")
        grade = grades[0] if len(grades) == 1 else (2 if all(g == 2 for g in grades) else 0)
        category = cases[pid].get("category") or "Unknown"
        if category == "Metabolic, Renal & Genitourinary System":
            category = "Metabolic, Renal & Genitourinary"
        group = group_by_pid(pid)
        overall.append(grade)
        by_source[group].append(grade)
        by_category[category].append(grade)
        by_source_and_category[group][category].append(grade)

    lines = [f"Matched case IDs: {len(overall)}/{len(cases)}", format_summary("All sources", overall, metric)]
    for group in sorted(by_source):
        lines.extend(["", format_summary(group, by_source[group], metric)])
        for category, grades in sorted(by_source_and_category[group].items()):
            lines.append("  " + format_summary(category, grades, metric))
    lines.append("\nClinical systems across all sources:")
    for category in (*CATEGORIES, *sorted(by_category.keys() - set(CATEGORIES))):
        lines.append("  " + format_summary(category, by_category.get(category, []), metric))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Aggregate per-case scores by source and clinical system.")
    parser.add_argument("--folder", required=True, help="Folder containing scored JSON/JSONL files")
    parser.add_argument("--category_file", required=True, help="JSONL file with patient_id and category")
    parser.add_argument("--output_file", required=True, help="Output text path")
    parser.add_argument("--metric", choices=tuple(METRICS), default="strict-eq")
    args = parser.parse_args()

    cases = index_rows(read_jsonl(args.category_file), args.category_file)
    output_path = Path(args.output_file)
    paths = [
        path for path in sorted(Path(args.folder).iterdir())
        if path.is_file() and path.suffix in (".json", ".jsonl")
        and path.resolve() not in {output_path.resolve(), Path(args.category_file).resolve()}
    ]
    if not paths:
        parser.error("--folder contains no scored JSON or JSONL files.")
    summaries = [f"Model: {path.name}\n{process_scores(path, cases, args.metric)}" for path in paths]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n\n".join(summaries) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
