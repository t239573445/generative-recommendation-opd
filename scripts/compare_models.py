"""Compare Product Rec predictions on the same users, including an optional supervised control."""
import argparse
import json
from pathlib import Path
from statistics import mean


def read_run(folder):
    metrics = json.loads((folder / "metrics.json").read_text())
    rows = {}
    with (folder / "predictions.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["sample_id"]
            if key in rows:
                raise ValueError(f"Duplicate evaluation sample in {folder}")
            rows[key] = row
    if not rows or len(rows) != metrics["samples"]:
        raise ValueError(f"Incomplete predictions in {folder}")
    return metrics, rows


def paired_change(before, after):
    if not before or before.keys() != after.keys():
        raise ValueError("Mismatched sample IDs")
    result = {}
    for metric in sorted(next(iter(before.values()))["metrics"]):
        deltas = [after[i]["metrics"][metric] - before[i]["metrics"][metric] for i in before]
        result[metric] = {"change": mean(deltas), "improved": sum(d > 0 for d in deltas),
                          "worsened": sum(d < 0 for d in deltas), "tied": sum(d == 0 for d in deltas)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ["student", "distilled", "teacher", "output"]:
        parser.add_argument("--" + role, required=True, type=Path)
    parser.add_argument("--sft", type=Path, help="Evaluation directory for the supervised adapter")
    args = parser.parse_args()
    runs = {name: read_run(getattr(args, name)) for name in ("student", "distilled", "teacher")}
    if args.sft is not None:
        runs["sft"] = read_run(args.sft)
    first, baseline = runs["student"]
    fields = ["engine", "eval_sha256", "samples", "precision", "beam", "seed", "decode", "iid_map",
              "iid_collision_rule", "candidate_count", "user_batch_size",
              "catalog_sha256", "iid_map_sha256", "chat_template_sha256"]
    for role, (summary, rows) in runs.items():
        if any(summary[k] != first[k] for k in fields) or rows.keys() != baseline.keys():
            raise ValueError(f"Evaluation protocol or sample mismatch for {role}")
        if any(rows[i]["target_sids"] != baseline[i]["target_sids"] for i in rows):
            raise ValueError(f"Ground truth mismatch for {role}")
        if summary["candidate_count"] != summary["samples"] * summary["beam"]:
            raise ValueError(f"Incomplete candidate lists for {role}")
    post_config, post = runs["distilled"]
    teacher = runs["teacher"][0]
    if (first["model"] != post_config["model"] or first["adapter"] or not post_config["adapter"]
            or teacher["adapter"] or teacher["model"] == first["model"]):
        raise ValueError("Expected the student base, its LoRA, and the frozen teacher")
    result = {"protocol": {k: first[k] for k in fields}, "runs": {},
              "paired_student_change": paired_change(baseline, post)}
    if "sft" in runs:
        sft_config, supervised = runs["sft"]
        if (sft_config["model"] != first["model"] or not sft_config["adapter"]
                or sft_config["adapter"] == post_config["adapter"]):
            raise ValueError("SFT must use the student base and a distinct adapter")
        result["paired_opd_minus_sft"] = paired_change(supervised, post)
    for role, (summary, _) in runs.items():
        result["runs"][role] = {k: summary[k] for k in
                                ["model", "adapter", "metrics", "invalid_sid_rate", "unmapped_iid_rate"]}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
