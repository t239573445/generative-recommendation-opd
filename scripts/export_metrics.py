"""Summarize the Product evaluations, using percentages for the CSV."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results/model_comparison.json"
LABELS = {"student": "蒸馏前 1.7B", "sft": "SFT 1.7B", "distilled": "蒸馏后 1.7B", "teacher": "教师 8B"}


def rows(comparison):
    data = json.loads(Path(comparison).read_text())
    protocol = data["protocol"]
    if (protocol["samples"], protocol["beam"], protocol["candidate_count"]) != (27910, 32, 27910 * 32):
        raise ValueError("Expected all 27,910 users and 32 candidates per user")
    for role, label in LABELS.items():
        if role == "sft" and role not in data["runs"]:
            continue
        metrics = data["runs"][role]["metrics"]
        yield {"users": str(protocol["samples"]), "model": label,
               "recall_at_32_pct": f'{metrics["iid_recall@32"] * 100:.12f}',
               "ndcg_at_32_pct": f'{metrics["iid_ndcg@32"] * 100:.12f}',
               "hit_at_32_pct": f'{metrics["iid_hit@32"] * 100:.12f}'}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = list(rows(args.comparison))
    with args.out.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(row["model"], f'Recall@32 {float(row["recall_at_32_pct"]):.4f}%',
              f'NDCG@32 {float(row["ndcg_at_32_pct"]):.4f}%',
              f'Hit@32 {float(row["hit_at_32_pct"]):.4f}%')
