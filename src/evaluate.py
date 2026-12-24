"""Evaluate RecIF Product with catalog-constrained vLLM beam search."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import re
import time

from .run_state import model_fingerprint, stream_hash
from .prompt import TEMPLATE, prompt_ids
from .sid_catalog import load_catalog, sid_key

ROOT = Path(__file__).resolve().parents[1]
MAX_LEN = 1280


def metrics(predictions, targets, k):
    if not targets:
        raise ValueError("Empty ground truth")
    relevance = set(targets)
    seen = set()
    dcg = 0.0
    for rank, item in enumerate(predictions[:k], 1):
        if item in relevance and item not in seen:
            seen.add(item)
            dcg += 1.0 / math.log2(rank + 1)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(relevance)) + 1))
    return {f"recall@{k}": len(seen) / len(relevance), f"ndcg@{k}": dcg / idcg,
            f"hit@{k}": float(bool(seen))}


def load_iid_selector(path, seed):
    with path.open() as stream:
        mapping = json.load(stream)

    def lookup(sid):
        key = sid_key(sid)
        records = mapping.get(str(key), [])
        if not records:
            return None
        highest = max(v["count_after_downsample"] for v in records)
        winners = sorted(v.get("iid", v.get("pid")) for v in records if v["count_after_downsample"] == highest)
        return random.Random(seed + key).choice(winners)
    return lookup


def atomic_json(path, payload):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def inputs(path):
    with path.open("rb") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def inspect_input(args):
    ids = set()
    for row in inputs(args.eval):
        if row["sample_id"] in ids or not row["target_iids"] or not row["target_sids"]:
            raise ValueError(f"Duplicate sample or empty targets at {row['sample_id']}")
        ids.add(row["sample_id"])
    if len(ids) != args.expected_samples:
        raise ValueError(f"Expected {args.expected_samples} evaluation rows, found {len(ids)}")


def read_saved(stream, row, complete):
    start = stream.tell()
    line = stream.readline()
    if not line.endswith(b"\n"):
        if complete:
            raise ValueError("Incomplete published predictions")
        # A kill during a write can leave one unterminated row. Only this tail is discarded.
        if line:
            stream.seek(start)
            stream.truncate()
        return None
    result = json.loads(line)
    if result["sample_id"] != row["sample_id"] or result["target_sids"] != row["target_sids"]:
        raise ValueError(f"Prediction journal disagrees with input at {row['sample_id']}")
    return result


def recommend_batch(engine, prompts, catalog, width, adapter, params_type):
    """Batch forward passes across users while pruning each user's beams independently."""
    beams = [[((), 0.0)] for _ in prompts]
    for _ in range(3):
        requests = []
        params = []
        owners = []
        for user, (prompt, paths) in enumerate(zip(prompts, beams, strict=True)):
            for prefix, total in paths:
                children = catalog[prefix]
                requests.append({"prompt_token_ids": prompt + list(prefix)})
                params.append(params_type(
                    temperature=0, max_tokens=1, detokenize=False, ignore_eos=True,
                    logprobs=min(width, len(children)), extra_args={"beam_children": list(children)}))
                owners.append((user, prefix, total))
        outputs = engine.generate(requests, sampling_params=params, lora_request=adapter, use_tqdm=False)
        candidates = [[] for _ in prompts]
        for output, request, (user, prefix, total), spec in zip(outputs, requests, owners, params, strict=True):
            if output.prompt_token_ids != request["prompt_token_ids"]:
                raise RuntimeError("vLLM returned a score for the wrong input")
            if len(output.outputs) != 1 or len(output.outputs[0].logprobs or ()) != 1:
                raise RuntimeError("vLLM returned an incomplete next-token score")
            distribution = output.outputs[0].logprobs[0]
            if len(distribution) != spec.logprobs:
                raise ValueError("vLLM returned the wrong number of legal candidates")
            legal = set(catalog[prefix])
            for token, record in distribution.items():
                if token not in legal or not math.isfinite(record.logprob) or record.logprob > 0:
                    raise ValueError("Expected a finite full-vocabulary log probability for a catalog token")
                candidates[user].append((prefix + (token,), total + record.logprob))
        beams = [sorted(paths, key=lambda item: (-item[1], item[0]))[:width] for paths in candidates]
    if any(len(paths) != width for paths in beams):
        raise ValueError(f"Expected exactly {width} catalog candidates per user")
    return [[prefix for prefix, _ in paths] for paths in beams]


def make_predictor(args):
    # vLLM 0.30 supports request-level custom logits processors on model runner V1.
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    catalog = load_catalog(args.catalog, tokenizer)
    select_iid = lru_cache(maxsize=131072)(load_iid_selector(args.iid_map, args.seed))
    code_pattern = re.compile(r"<s_[abc]_(\d+)>")
    codes = {token_id: int(match.group(1)) for token, token_id in tokenizer.get_vocab().items()
             if (match := code_pattern.fullmatch(token))}
    rank = json.loads((args.adapter / "adapter_config.json").read_text())["r"] if args.adapter else 16
    adapter = LoRARequest("recif-product", 1, str(args.adapter.resolve())) if args.adapter else None
    # Make the processor importable when the engine starts a fresh worker interpreter.
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))
    engine = LLM(model=str(args.model.resolve()), skip_tokenizer_init=True, dtype="bfloat16",
                 enable_lora=bool(adapter), max_lora_rank=rank, seed=args.seed,
                 tensor_parallel_size=1, gpu_memory_utilization=args.gpu_memory_utilization,
                 max_model_len=MAX_LEN, max_num_seqs=64, max_num_batched_tokens=4096,
                 max_logprobs=args.beam, logprobs_mode="processed_logits",
                 logits_processors=["src.beam_search_scoring:CatalogBeamScores"],
                 enable_prefix_caching=True, enforce_eager=True, generation_config="vllm")

    def score(row, tokens):
        preds = [tuple(codes[t] for t in prefix) for prefix in tokens]
        iids = [select_iid(sid) for sid in preds]
        targets = [tuple(sid) for sid in row["target_sids"]]
        scores = {}
        for k in sorted({1, args.beam}):
            scores.update({"iid_" + m: v for m, v in metrics(iids, row["target_iids"], k).items()})
            scores.update({"sid_" + m: v for m, v in metrics(preds, targets, k).items()})
        return dict(sample_id=row["sample_id"], pred_sids=preds, target_sids=targets,
                    pred_iids=iids, metrics=scores, invalid_sids=0)

    def predict(rows):
        prompts = [prompt_ids(tokenizer, row["messages"]) for row in rows]
        if any(len(prompt) + 3 > MAX_LEN for prompt in prompts):
            raise ValueError("Product prompt exceeds the context length")
        ranked = recommend_batch(engine, prompts, catalog, args.beam, adapter, SamplingParams)
        return [score(row, tokens) for row, tokens in zip(rows, ranked, strict=True)]

    return predict


def eval_state(args):
    return {
        "max_model_len": MAX_LEN, "engine": "vllm",
        "model": str(args.model.resolve()), "model_id": model_fingerprint(args.model),
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "adapter_id": model_fingerprint(args.adapter) if args.adapter else None,
        "eval_sha256": stream_hash(args.eval), "expected_samples": args.expected_samples,
        "catalog_sha256": stream_hash(args.catalog), "iid_map": str(args.iid_map),
        "iid_map_sha256": stream_hash(args.iid_map), "chat_template_sha256": stream_hash(TEMPLATE),
        "gpu_memory_utilization": args.gpu_memory_utilization, "precision": "BF16",
        "beam": args.beam, "seed": args.seed, "user_batch_size": args.user_batch_size, "decode": "vLLM product-trie; full-vocab log-probabilities",
    }


def journal_rows(args, journal, complete):
    source = inputs(args.eval)
    predictor = None
    position = 0
    while rows := list(islice(source, args.user_batch_size)):
        saved = 0
        if predictor is None:
            for row in rows:
                existing = read_saved(journal, row, complete)
                if existing is None:
                    break
                yield row, existing
                saved += 1
            if saved < len(rows):
                print(f"Starting vLLM at {position+saved+1}/{args.expected_samples}", flush=True)
                predictor = make_predictor(args)
        if saved < len(rows):
            # Retain batch membership across a resume, even if a journal ended mid-batch.
            # Previously committed predictions are preserved; only the missing suffix is appended.
            start = time.monotonic()
            results = predictor(rows)
            per_user = (time.monotonic() - start) / len(rows)
            for offset, (row, result) in enumerate(zip(rows, results, strict=True)):
                if result["sample_id"] != row["sample_id"]:
                    raise ValueError("Prediction order differs from inputs")
                if offset < saved:
                    continue
                result["seconds"] = per_user
                journal.write(json.dumps(result, separators=(",", ":")).encode() + b"\n")
                journal.flush()
                index = position + offset + 1
                if index % 64 == 0 or index == args.expected_samples:
                    os.fsync(journal.fileno())
                    print(f"Evaluated {index}/{args.expected_samples}", flush=True)
                yield row, result
        position += len(rows)
    if journal.read(1):
        raise ValueError("Extra prediction journal rows")


def evaluate(args):
    inspect_input(args)
    state = eval_state(args)
    config = args.out / "eval_config.json"
    partial = args.out / "predictions.partial.jsonl"
    final = args.out / "predictions.jsonl"
    metrics_file = args.out / "metrics.json"
    if config.exists():
        if json.loads(config.read_text()) != state:
            raise ValueError("Run identity differs from existing vLLM evaluation")
    elif any(p.exists() for p in (partial, final, metrics_file)):
        raise ValueError("Found evaluation outputs without a matching configuration")
    else:
        atomic_json(config, state)
    complete = final.exists()
    if (complete and partial.exists()) or (metrics_file.exists() and not complete):
        raise ValueError("Inconsistent published evaluation files")

    totals = Counter()
    seconds = 0.0
    invalid = unmapped = candidates = 0
    if not complete:
        partial.touch(exist_ok=True)
    with (final if complete else partial).open("rb" if complete else "r+b") as journal:
        for row, result in journal_rows(args, journal, complete):
            if len(result["pred_sids"]) != args.beam or len(result["pred_iids"]) != args.beam:
                raise ValueError(f"Incomplete vLLM predictions at {row['sample_id']}")
            totals.update(result["metrics"])
            invalid += result["invalid_sids"]
            unmapped += result["pred_iids"].count(None)
            candidates += len(result["pred_iids"])
            seconds += result["seconds"]
    if not complete:
        os.replace(partial, final)
    summary = {k: state[k] for k in (
        "engine", "model", "adapter", "precision", "beam", "seed", "decode", "eval_sha256", "iid_map",
        "catalog_sha256", "iid_map_sha256", "chat_template_sha256")}
    summary.update(samples=args.expected_samples, user_batch_size=args.user_batch_size, seconds=round(seconds, 2), candidate_count=candidates,
                   invalid_sid_rate=invalid/candidates, unmapped_iid_rate=unmapped/candidates,
                   iid_collision_rule="highest downsampled count, seeded tie per SID",
                   metrics={k: v/args.expected_samples for k, v in sorted(totals.items())})
    atomic_json(metrics_file, summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval", type=Path, default=Path("data/processed/eval.jsonl"))
    parser.add_argument("--catalog", type=Path, default=Path("data/product_pid2sid.parquet"))
    parser.add_argument("--iid-map", type=Path, default=Path("data/benchmark_data/sid2iid.json"))
    parser.add_argument("--adapter", type=Path)
    parser.set_defaults(expected_samples=27910)
    parser.set_defaults(beam=32)
    parser.add_argument("--user-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = parser.parse_args()
    if min(args.beam, args.expected_samples, args.user_batch_size) < 1 or not 0 < args.gpu_memory_utilization <= 1:
        parser.error("Invalid beam width, sample count, or GPU memory fraction")
    args.out.mkdir(parents=True, exist_ok=True)
    fd = os.open(args.out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
