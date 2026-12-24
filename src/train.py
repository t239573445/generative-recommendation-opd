"""One pass of RecIF Product training with on-policy distillation or supervised clicks."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import tempfile
import time

TRAINING_CONFIG = Path(__file__).resolve().parents[1] / "configs/training.json"


def check_models(student_path, teacher_path):
    from transformers import AutoConfig, AutoTokenizer
    from .run_state import stream_hash

    def load_tokenizer(path):
        current = AutoTokenizer.from_pretrained(path, local_files_only=True)
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        if config.model_type != "qwen3" or max(current.get_vocab().values()) >= config.vocab_size:
            raise ValueError(f"Incompatible Qwen3 output vocabulary at {path}")
        return current

    tokenizer = load_tokenizer(student_path)
    if teacher_path is None:
        return tokenizer
    teacher_tokenizer = load_tokenizer(teacher_path)
    if tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
        raise ValueError("Teacher and student token IDs differ")
    if stream_hash(student_path / "tokenizer.json") != stream_hash(teacher_path / "tokenizer.json"):
        raise ValueError("Student and teacher tokenization differs")
    return tokenizer


def indexed_rows(path, seed):
    offsets = []
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if line.strip():
                offsets.append(stream.tell() - len(line))
    if not offsets:
        raise ValueError("Empty training split")
    random.Random(seed).shuffle(offsets)
    return offsets, digest.hexdigest()


def lr_at(step, total, warmup, peak):
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup - 1) / max(1, total - warmup)
    return peak * (1 + math.cos(math.pi * progress)) / 2


def read_args(argv=None):
    """Use the checked-in settings as defaults, with per-run CLI overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    options = {
        "student": Path, "teacher": Path, "train": Path, "catalog": Path,
        "batch_size": int, "micro_batch": int, "rank": int, "lr": float,
        "warmup_ratio": float, "seed": int, "checkpoint_every": int,
        "reserve_gib": float, "teacher_gpu_layers": str,
    }
    defaults = json.loads(TRAINING_CONFIG.read_text(encoding="utf-8"))
    if not isinstance(defaults, dict) or defaults.keys() != options.keys():
        parser.error(f"Expected these keys in {TRAINING_CONFIG}: {sorted(options)}")
    for name, dtype in options.items():
        # argparse applies the same type conversion to string defaults and CLI values.
        parser.add_argument("--" + name.replace("_", "-"), type=dtype, default=str(defaults[name]))
    parser.add_argument("--method", choices=("opd", "sft"), default="opd")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if not 0 <= args.warmup_ratio <= 1:
        parser.error("--warmup-ratio must be between 0 and 1.")
    if min(args.batch_size, args.micro_batch, args.rank, args.lr, args.checkpoint_every, args.reserve_gib) <= 0:
        parser.error("Training sizes, learning rate and GPU reserve must be positive.")
    if args.teacher_gpu_layers != "auto" and not args.teacher_gpu_layers.isdecimal():
        parser.error("--teacher-gpu-layers must be auto or a nonnegative integer.")
    return args


def run_config(args, count, digest):
    from .run_state import model_fingerprint, stream_hash
    from .prompt import TEMPLATE
    # The resolved step count identifies the schedule for checkpoint resume.
    values = {key: str(val.resolve()) if isinstance(val, Path) else val
              for key, val in vars(args).items() if key not in {"resume", "warmup_ratio"}}
    total = math.ceil(count / args.batch_size)
    if args.method == "sft":
        for field in ("teacher", "teacher_gpu_layers", "reserve_gib"):
            values.pop(field)
        values.update(backend="veRL FSDP", precision="BF16 base, FP32 LoRA, legal SID cross entropy",
                      target="one distinct clicked SID per user, sampled by seed and sample_id")
    else:
        # Preserve the existing OPD resume fingerprint.
        values.pop("method")
        values.update(backend="veRL FSDP + vLLM constrained on-policy rollout",
                      precision="BF16 bases, FP32 LoRA, exact conditional reverse KL over legal children",
                      teacher_id=model_fingerprint(args.teacher))
    return dict(values, schema=2, epoch=1, max_model_len=1280, examples=count, steps=total,
                warmup_steps=math.ceil(total * args.warmup_ratio),
                student_id=model_fingerprint(args.student),
                train_sha256=digest, catalog_sha256=stream_hash(args.catalog), template_sha256=stream_hash(TEMPLATE))


def indexed_examples(stream, offsets, tokenizer, method, seed):
    from .prompt import prompt_ids

    rows = []
    for offset in offsets:
        stream.seek(offset)
        row = json.loads(stream.readline())
        prompt = prompt_ids(tokenizer, row["messages"])
        if not prompt or len(prompt) + 3 > 1280:
            raise ValueError(f"Invalid prompt length for {row['sample_id']}")
        label = None
        if method == "sft":
            from .sft import target_tokens
            label = target_tokens(row, tokenizer, seed)
        rows.append((prompt, label))
    rows.sort(key=lambda pair: len(pair[0]))
    return [p for p, _ in rows], [label for _, label in rows]


def train(args, state, fingerprint, offsets, tokenizer, children, rollout, engine, adapter_tmp, stop):
    from .distillation_engine import export_adapter, restore_checkpoint, save_checkpoint, update

    folder = args.output
    total = state["steps"]
    start, log_size = restore_checkpoint(engine, folder, fingerprint) if args.resume else (0, 0)
    if not 0 <= start <= total:
        raise ValueError("Checkpoint step outside this run.")
    with (folder / "metrics.jsonl").open("a+b") as log, args.train.open("rb") as stream:
        if log_size > log.seek(0, os.SEEK_END):
            raise ValueError("Committed metrics are missing.")
        log.truncate(log_size)
        log.seek(log_size)
        final = folder / "adapter"
        if final.exists():
            if start != total or not (final / "adapter_model.safetensors").is_file():
                raise ValueError("Final adapter does not match the committed run.")
            print(f"Complete: {total} updates", flush=True)
            return
        if start < total and stop():
            return
        for step in range(start + 1, total + 1):
            began = time.monotonic()
            end = min(step * args.batch_size, len(offsets))
            prompts, actions = indexed_examples(stream, offsets[(step-1)*args.batch_size:end],
                                                tokenizer, args.method, args.seed)
            if args.method == "opd":
                export_adapter(engine, adapter_tmp)
                actions = rollout.sample(prompts, children, adapter_path=adapter_tmp, step=step)
            lr = lr_at(step, total, state["warmup_steps"], args.lr)
            loss, norm = update(engine, prompts, actions, lr, args.micro_batch)
            if not (math.isfinite(loss) and math.isfinite(norm)):
                raise FloatingPointError("Non-finite loss or gradient norm.")
            row = dict(step=step, total_steps=total, seen=end, examples=len(prompts), lr=lr,
                       grad_norm=norm, seconds=round(time.monotonic()-began, 3))
            row["reverse_kl" if args.method == "opd" else "cross_entropy"] = loss
            line = json.dumps(row)
            log.write((line+"\n").encode())
            log.flush()
            print(line, flush=True)
            pause = stop()
            if step % args.checkpoint_every == 0 or step == total or pause:
                os.fsync(log.fileno())
                save_checkpoint(engine, folder, fingerprint, step, log.tell())
            if pause and step != total:
                return
    # Publish only after the final optimizer step is durable.
    pending = folder / "adapter.partial"
    if pending.exists():
        shutil.rmtree(pending)
    pending.mkdir()
    export_adapter(engine, pending)
    pending.rename(final)


def main():
    args = read_args()
    if not args.train.is_file():
        raise FileNotFoundError(f"Missing {args.train}. Run scripts/prepare_data.py first.")
    # Set before importing torch, veRL or vLLM. The vLLM process must have its own CUDA context.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    import torch
    from .run_state import committed, locked_run, stream_hash
    from .sid_catalog import load_catalog
    from .distillation_engine import build_engine
    from .student_rollout import StudentRollout

    tok = check_models(args.student, args.teacher if args.method == "opd" else None)
    offsets, digest = indexed_rows(args.train, args.seed)
    state = run_config(args, len(offsets), digest)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    stop_requested = False

    def stopping(sig, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, stopping)
    signal.signal(signal.SIGINT, stopping)
    with locked_run(args.output, state, args.resume) as fingerprint:
        adapter = args.output / "adapter"
        receipt = args.output / "completed.json"
        if args.resume and receipt.is_file():
            saved = json.loads(receipt.read_text())
            checkpoints = committed(args.output)
            if (not checkpoints or checkpoints[-1].name != f"step-{state['steps']:08d}.pt"
                    or saved["run"] != fingerprint
                    or any(stream_hash(adapter / name) != saved[name] for name in
                           ("adapter_config.json", "adapter_model.safetensors"))):
                raise ValueError("Final adapter differs from the completed veRL run")
            print("Training complete. Reusing the verified adapter for evaluation.")
            return
        children = load_catalog(args.catalog, tok)
        # Two snapshots fit in shared memory on most hosts. Avoid writing one to disk per update.
        shm = Path("/dev/shm")
        parent = shm if (shm.is_dir() and os.access(shm, os.W_OK)
                         and shutil.disk_usage(shm).free >= 256 * 1024**2) else None
        with tempfile.TemporaryDirectory(prefix="recif-lora-", dir=parent) as scratch:
            rollout = None
            if args.method == "opd":
                rollout = StudentRollout(args.student, rank=args.rank, max_num_seqs=args.batch_size,
                                         max_model_len=state["max_model_len"], seed=args.seed)
            try:
                engine = build_engine(args, tok, children, state["steps"])
                train(args, state, fingerprint, offsets, tok, children, rollout, engine, Path(scratch),
                      lambda: stop_requested)
                if adapter.is_dir():
                    saved = {name: stream_hash(adapter / name) for name in
                             ("adapter_config.json", "adapter_model.safetensors")}
                    temporary = receipt.with_suffix(".tmp")
                    temporary.write_text(json.dumps({"run": fingerprint, **saved}) + "\n")
                    temporary.replace(receipt)
            finally:
                try:
                    if rollout is not None:
                        rollout.close()
                finally:
                    if torch.distributed.is_initialized():
                        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
