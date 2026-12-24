"""Re-rank saved student predictions and evaluate on the held-out RecIF users."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from .behavior_retrieval import neighbor_products, transition_products
from .candidate_fusion import WIDTH, RankingConfig, ambiguous_items, fuse_candidates, rerank_transitions
from .evaluate import inputs, metrics
from .run_state import stream_hash
from .sid_catalog import sid_key

# The original split uses this exact salt, including its trailing zero byte.
SPLIT_SALT = b"RecIF Product epoch2 periodic test subset v1\x00"
CALIBRATION_USERS = 4096
TEST_USERS = 27910


def calibration_users(uids):
    def key(uid):
        return sha256(SPLIT_SALT + str(uid).encode("utf-8")).digest()
    return set(sorted(uids, key=key)[:CALIBRATION_USERS])


def parquet_rows(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=1024):
        yield from batch.to_pylist()


def history(items):
    return [int(iid) for iid in (items or [])[-100:] if iid is not None]


def retrieve(data, window):
    """Join effective training labels to histories. Never use evaluation targets for retrieval."""
    labels = {}
    for row in inputs(data / "processed/train.jsonl"):
        uid = row["uid"]
        if uid in labels or not row["target_iids"]:
            raise ValueError("Duplicate training user or missing products")
        labels[uid] = sorted(set(row["target_iids"]))
    train_users = set(labels)
    goods, videos, targets = [], [], []
    columns = ["uid", "split", "hist_goods_pid", "hist_longview_video_list"]
    for row in parquet_rows(data / "onerec_bench_release.parquet", columns):
        uid = row["uid"]
        if uid in train_users:
            if row["split"] != 0 or uid not in labels:
                raise ValueError("Unexpected training split or duplicate raw user")
            goods.append(history(row["hist_goods_pid"]))
            videos.append(history(row["hist_longview_video_list"]))
            targets.append(labels.pop(uid))
    if labels or len(targets) != 115745:
        raise ValueError("Expected 115,745 training users with matching histories")

    seen, sample_ids, query_goods, query_videos = set(), set(), [], []
    raw_test = data / "benchmark_data/product/product_test.parquet"
    queries = parquet_rows(raw_test, ["hist_goods", "hist_longview", "metadata"])
    rows = inputs(data / "processed/eval.jsonl")
    for i, (query, row) in enumerate(zip(queries, rows, strict=True)):
        meta = json.loads(query["metadata"])
        uid, key = row["uid"], row["sample_id"]
        if uid in train_users or uid in seen or key in sample_ids:
            raise ValueError(f"Duplicate or overlapping evaluation user at {key}")
        if (row["source_row"], uid, key) != (i, meta["uid"], meta["uuid"]):
            raise ValueError(f"Evaluation history mismatch at {key}")
        seen.add(uid)
        sample_ids.add(key)
        query_goods.append(history(query["hist_goods"]))
        query_videos.append(history(query["hist_longview"]))
    if len(seen) != TEST_USERS:
        raise ValueError(f"Expected {TEST_USERS} test users")

    print("Retrieving products from similar click histories", flush=True)
    click_items = neighbor_products(goods, query_goods, targets, recent=True)
    print("Retrieving products from similar video histories", flush=True)
    video_items = neighbor_products(videos, query_videos, targets, recent=False)
    print("Computing history-to-click transitions", flush=True)
    transitions = transition_products(goods, query_goods, targets, window)
    return calibration_users(seen), targets, click_items, video_items, transitions


def prediction_sources(run, data):
    """Only read completed evaluations of the same examples, mapping and catalog."""
    expected = {
        "samples": TEST_USERS, "beam": WIDTH,
        "eval_sha256": stream_hash(data / "processed/eval.jsonl"),
        "iid_map_sha256": stream_hash(data / "benchmark_data/sid2iid.json"),
        "catalog_sha256": stream_hash(data / "product_pid2sid.parquet"),
    }
    roles = ["student", "distilled"]
    if (run / "teacher").exists():
        roles.append("teacher")
    for role in roles:
        folder = run / role
        summary = json.loads((folder / "metrics.json").read_text())
        if any(summary[k] != value for k, value in expected.items()):
            raise ValueError(f"Mismatched evaluation inputs for {role}")
        expected["seed"] = summary["seed"]
        if not (folder / "predictions.jsonl").is_file():
            raise FileNotFoundError(folder / "predictions.jsonl")
    return [inputs(run / role / "predictions.jsonl") for role in roles]


def read_beam(prediction, row):
    if (prediction["sample_id"] != row["sample_id"] or prediction["invalid_sids"]
            or prediction["target_sids"] != row["target_sids"]):
        raise ValueError(f"Invalid or misaligned prediction for {row['sample_id']}")
    keys = [sid_key(sid) for sid in prediction["pred_sids"]]
    if len(keys) != WIDTH or len(set(keys)) != WIDTH:
        raise ValueError(f"Expected {WIDTH} distinct codes for {row['sample_id']}")
    return list(zip(keys, prediction["pred_iids"], strict=True))


def evaluate_ranking(run, data, config):
    sources = prediction_sources(run, data)
    calibration, targets, clicks, videos, transitions = retrieve(data, config.transition_window)
    groups = ambiguous_items(data / "benchmark_data/sid2iid.json", targets)
    catalog = set(pq.read_table(data / "product_pid2sid.parquet", columns=["pid"])["pid"].to_pylist())
    stages = ["default", "personalized", "fusion", "transition"]
    if len(sources) == 3:
        stages.append("teacher")
    totals = {stage: [0., 0., 0.] for stage in stages}
    users = 0
    out = run / "reranked"
    out.mkdir(exist_ok=True)
    print("Mapping codes, merging beams and ranking products", flush=True)
    with TemporaryDirectory(dir=out) as tmp:
        predictions = Path(tmp) / "predictions.jsonl"
        table = Path(tmp) / "reranking.csv"
        rows = inputs(data / "processed/eval.jsonl")
        with predictions.open("w", encoding="utf-8") as stream:
            batches = zip(rows, clicks, videos, transitions, *sources, strict=True)
            for row, goods, video, related, base, distilled, *teacher in batches:
                student_beam = read_beam(distilled, row)
                base_beam = read_beam(base, row)
                personalized, fused = fuse_candidates(student_beam, base_beam, groups, goods, video, config)
                final = rerank_transitions(fused, related, config)
                if len(set(final)) != WIDTH or set(final) - catalog:
                    raise ValueError(f"Invalid final products for {row['sample_id']}")
                excluded = row["uid"] in calibration
                record = dict(sample_id=row["sample_id"], split="calibration" if excluded else "held_out",
                              personalized_iids=personalized, fusion_iids=fused, pred_iids=final)
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")
                if excluded:
                    continue
                users += 1
                rankings = [distilled["pred_iids"], personalized, fused, final]
                if teacher:
                    read_beam(teacher[0], row)
                    rankings.append(teacher[0]["pred_iids"])
                for stage, ranking in zip(stages, rankings, strict=True):
                    scores = metrics(ranking, row["target_iids"], WIDTH)
                    totals[stage][0] += scores["recall@32"]
                    totals[stage][1] += scores["ndcg@32"]
                    totals[stage][2] += scores["hit@32"]

        if users != TEST_USERS - CALIBRATION_USERS:
            raise ValueError("Unexpected number of held-out users")
        with table.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["users", "stage", "recall_at_32_pct", "ndcg_at_32_pct", "hit_at_32_pct"])
            for stage, sums in totals.items():
                recall, ndcg, hit = (100 * value / users for value in sums)
                writer.writerow([users, stage, f"{recall:.12f}", f"{ndcg:.12f}", f"{hit:.12f}"])
                print(f"{stage:>12}  Recall@32 {recall:.4f}%   NDCG@32 {ndcg:.4f}%   "
                      f"Hit@32 {hit:.4f}%  ({users:,} users)")
        predictions.replace(out / predictions.name)
        table.replace(run / table.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/local_product"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("configs/reranking.json"))
    args = parser.parse_args()
    config = RankingConfig(**json.loads(args.config.read_text()))
    evaluate_ranking(args.run, args.data, config)
