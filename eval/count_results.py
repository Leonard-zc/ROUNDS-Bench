import os
import json
import argparse
from collections import defaultdict, Counter
from tqdm import tqdm

def load_jsonl(file_path, key_field):
    data = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line.strip())
            if key_field in record:
                data[record[key_field]] = record
    return data

def group_by_pid(pid):
    if pid.isdigit():
        return "Group_MedFound"
    elif pid.startswith("PMC"):
        return "Group_MedCase"
    elif pid.startswith("MedMCQA_"):
        return "Group_MedMCQA"
    elif pid.startswith("MedQA_"):
        return "Group_MedQA"
    else:
        return None

def process_scores(score_file, category_data):
    output = []
    score_data = load_jsonl(score_file, "patient_id")
    results = defaultdict(lambda: defaultdict(list))
    global_cat_scores = defaultdict(list)

    for pid, cat_entry in category_data.items():
        group = group_by_pid(pid)
        if group is None:
            continue
        category = cat_entry.get("category", "Unknown")
        score_entry = score_data.get(pid)
        if score_entry and "evidence_score" in score_entry:
            score = score_entry["evidence_score"]
        # if score_entry and "evaluation_score" in score_entry:
        #     score = score_entry["evaluation_score"]
            results[group][category].append(score)
            global_cat_scores[category].append(score)

    # 全局统计
    all_scores = []
    for scores in global_cat_scores.values():
        all_scores.extend(scores)
    global_total = len(all_scores)
    global_counter = Counter(all_scores)
    output.append("📊 全局统计（所有分组 + 所有分类）:")
    header = "；".join([f"Score {s}" for s in [2, 1, 0]])
    values = "；".join([
        f"{global_counter.get(s, 0)} ({(global_counter.get(s, 0) / global_total * 100):.2f}%)"
        for s in [2, 1, 0]
    ])
    output.append(header)
    output.append(values)

    # 分组统计
    for group, categories in results.items():
        output.append(f"\n=== {group} ===")
        group_scores = []
        for scores in categories.values():
            group_scores.extend(scores)
        group_total = len(group_scores)
        group_counter = Counter(group_scores)
        output.append("📦 Group-level 统计:")
        header = "；".join([f"Score {s}" for s in [2, 1, 0]])
        values = "；".join([
            f"{group_counter.get(s, 0)} ({(group_counter.get(s, 0) / group_total * 100):.2f}%)"
            for s in [2, 1, 0]
        ])
        output.append(header)
        output.append(values)

    # 分类统计（按指定顺序）
    output.append("\n📊 全局分类统计（跨分组）:")
    category_order = [
        "Gastro-Hepatobiliary System",
        "Neurological System",
        "Infectious Diseases",
        "Metabolic, Renal & Genitourinary System",
        "Cardiovascular System",
        "Respiratory System"
    ]
    for cat in category_order:
        scores = global_cat_scores.get(cat, [])
        total = len(scores)
        count = Counter(scores)
        output.append(f"  {cat}:")
        header = "；".join([f"Score {s}" for s in [2, 1, 0]])
        values = "；".join([
            f"{count.get(s, 0)} ({(count.get(s, 0) / total * 100):.2f}%)" if total > 0 else "0 (0.00%)"
            for s in [2, 1, 0]
        ])
        output.append(header)
        output.append(values)

    return "\n".join(output)

def main():
    parser = argparse.ArgumentParser(description="Aggregate evidence/correctness scores by dataset category.")
    parser.add_argument("--folder", required=True, help="Folder containing model result JSON/JSONL files")
    parser.add_argument("--category_file", required=True, help="Category JSONL file (e.g., ROUNDS-bench.jsonl)")
    parser.add_argument("--output_file", required=True, help="Output text file path")
    args = parser.parse_args()

    category_data = load_jsonl(args.category_file, "patient_id")

    with open(args.output_file, "w", encoding="utf-8") as fout:
        for fname in sorted(os.listdir(args.folder)):
            if fname.endswith(".json") or fname.endswith(".jsonl"):
                model_path = os.path.join(args.folder, fname)
                fout.write(f"\n\n==========================\nModel: {fname}\n==========================\n")
                print(f"🔍 正在处理: {fname}")
                result = process_scores(model_path, category_data)
                fout.write(result)
                fout.write("\n")

if __name__ == "__main__":
    main()
