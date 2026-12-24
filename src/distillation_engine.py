"""Single-GPU veRL FSDP actor for catalog-constrained OPD and supervised fine-tuning."""
import atexit
import copy
import json
import math
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict
from safetensors.torch import save_file
from tensordict import TensorDict
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
from transformers import AutoModelForCausalLM
from verl.trainer.config.config import CheckpointConfig
from verl.utils import tensordict_utils as tu
from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

from .opd_loss import policy_logps, reverse_kl, supports_for_actions
from .sft import supervised_loss
from .prompt import left_pad, position_ids
from .run_state import committed
from .teacher_inference import streamed_teacher, teacher_logps

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def dense_lora_config(config):
    """Use PEFT's dense Linear implementation for the unquantized Qwen3 projections."""
    from peft.tuners.lora.layer import Linear
    from torch import nn
    config._register_custom_module({nn.Linear: Linear})
    return config


class CatalogTrainingEngine(FSDPEngine):
    def _build_module(self):
        model = AutoModelForCausalLM.from_pretrained(
            self.model_config.local_path, dtype=torch.bfloat16, local_files_only=True,
            attn_implementation="sdpa",
        )
        if model.config.model_type != "qwen3" or model.config.attention_dropout:
            raise ValueError("Expected the deterministic Qwen3 OneRec backbone")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return model

    def _build_lora_module(self, module):
        module.enable_input_require_grads()
        config = dense_lora_config(LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=self.model_config.lora_rank,
            lora_alpha=self.model_config.lora_alpha, lora_dropout=0.0, target_modules=TARGET_MODULES,
        ))
        self.peft_model = get_peft_model(module, config)
        return self.peft_model

    def _build_fsdp_module(self, module):
        # FSDP1 flat parameters must have one dtype. In world size one the FP32
        # LoRA parameters need no sharding or gradient all-reduce. Keep their named
        # references intact so hot-swapping a vLLM adapter never gathers the base.
        module = module.to("cuda")
        self.adapter_params = {name: param for name, param in module.named_parameters() if param.requires_grad}
        if not self.adapter_params or any(p.dtype != torch.float32 for p in self.adapter_params.values()):
            raise ValueError("Expected FP32 trainable LoRA weights")
        return FSDP(module, device_id=torch.cuda.current_device(),
                    sharding_strategy=ShardingStrategy.NO_SHARD, device_mesh=self.device_mesh,
                    use_orig_params=False, ignored_states=list(self.adapter_params.values()))

    def forward_step(self, micro_batch, loss_function, forward_only):
        actions = micro_batch["actions"].tolist()
        device = torch.device("cuda", torch.cuda.current_device())
        supports = supports_for_actions(actions, self.children, device)
        prompt_mask = micro_batch["prompt_mask"]
        width = int(prompt_mask.sum(1).max())
        inputs = torch.cat([micro_batch["prompt_ids"][:, -width:], micro_batch["actions"][:, :2]], dim=1).to(device)
        mask = torch.nn.functional.pad(prompt_mask[:, -width:], (0, 2), value=True).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            if self.method == "opd":
                targets = teacher_logps(self.teacher_body, self.teacher_heads, inputs, mask, supports)
            # The FSDP wrapper must see the forward. Ask HF for just the three logits
            # predicting the legal item tokens to avoid full prompt-by-vocabulary storage.
            logits = self.module(input_ids=inputs, attention_mask=mask, position_ids=position_ids(mask),
                                 use_cache=False, logits_to_keep=3).logits
            if self.method == "sft":
                local_loss = supervised_loss(logits, micro_batch["actions"].to(device), supports)
            else:
                local_loss = reverse_kl(policy_logps(logits, supports), targets, supports)
        global_rows = tu.get_non_tensor_data(micro_batch, "global_batch_size", default=None)
        if not isinstance(global_rows, int) or global_rows < len(actions):
            raise ValueError("Missing or invalid veRL global batch size")
        contribution = local_loss * (len(actions) / global_rows)
        return contribution, {"loss": contribution.detach().item(), "metrics": {}}


def build_engine(args, tokenizer, children, total_steps):
    if not torch.distributed.is_initialized():
        store_dir = TemporaryDirectory(prefix="recif-nccl-")
        atexit.register(store_dir.cleanup)
        rendezvous = (Path(store_dir.name) / "store").as_uri()
        torch.distributed.init_process_group("nccl", init_method=rendezvous, rank=0, world_size=1)
    if torch.distributed.get_world_size() != 1:
        raise ValueError("This experiment requires one process and one GPU")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = HFModelConfig(path=str(Path(args.student).resolve()), use_remove_padding=False,
                          use_fused_kernels=False, use_liger=False, override_config={"attn_implementation": "sdpa"},
                          lora_rank=args.rank, lora_alpha=2*args.rank, target_modules=TARGET_MODULES,
                          load_tokenizer=False)
    model.tokenizer = tokenizer
    cfg = FSDPEngineConfig(strategy="fsdp", fsdp_size=1, model_dtype="bf16", use_torch_compile=False,
                           use_no_sync_for_gradient_accumulation=False, seed=args.seed)
    optim = FSDPOptimizerConfig(lr=args.lr, weight_decay=0.0, clip_grad=1.0,
                                total_training_steps=total_steps, lr_warmup_steps=0,
                                override_optimizer_config={"foreach": False})
    engine = CatalogTrainingEngine(model, cfg, optim, CheckpointConfig())
    engine.initialize()
    optimized = {id(param) for group in engine.optimizer.param_groups for param in group["params"]
                 if param.requires_grad}
    if optimized != {id(param) for param in engine.adapter_params.values()}:
        raise RuntimeError("veRL optimizer and vLLM adapter export refer to different trainable parameters")
    engine.children = children
    engine.pad = tokenizer.pad_token_id
    engine.method = args.method
    if args.method == "sft":
        return engine
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa",
    ).requires_grad_(False).eval()
    layers = str(getattr(args, "teacher_gpu_layers", "auto"))
    if layers != "auto" and not (layers.isdecimal() and int(layers) <= len(teacher.model.layers)):
        raise ValueError("Invalid count of resident teacher layers")
    reserve = getattr(args, "reserve_gib", 8.5)
    engine.teacher_body, engine.teacher_heads, engine.placement = streamed_teacher(
        teacher, tokenizer, torch.device("cuda:0"), layers, reserve)
    print(json.dumps({"training_backend": "fsdp", "teacher_placement": engine.placement}), flush=True)
    return engine


def training_batch(prompts, sampled, micro_batch, pad):
    if len(prompts) != len(sampled) or not prompts or not all(prompts) or micro_batch <= 0:
        raise ValueError("Expected nonempty aligned prompts and one sampled SID per prompt")
    pairs = sorted(zip(prompts, sampled, strict=True), key=lambda pair: len(pair[0]))
    prompts, sampled = zip(*pairs)
    if any(len(row) != 3 for row in sampled):
        raise ValueError("Expected exactly three item tokens per rollout")
    ids, mask = left_pad(prompts, pad, torch.device("cpu"))
    actions = torch.tensor(sampled, dtype=torch.long)
    rows = len(prompts)
    data = TensorDict({"prompt_ids": ids, "prompt_mask": mask, "actions": actions,
                       "loss_mask": torch.ones_like(actions, dtype=torch.bool)}, batch_size=rows)
    # veRL static microbatching needs an exact divisor. The short last global batch
    # uses smaller equal-sized microbatches, preserving every example and its weight.
    size = math.gcd(rows, min(rows, micro_batch))
    tu.assign_non_tensor(data, use_dynamic_bsz=False, micro_batch_size_per_gpu=size,
                         global_batch_size=rows, pad_mode="no_padding", return_model_output=False)
    return data


def update(engine, prompts, sampled, lr, micro_batch):
    data = training_batch(prompts, sampled, micro_batch, engine.pad)
    for group in engine.optimizer.param_groups:
        group["lr"] = lr
    with engine.train_mode():
        output = engine.train_batch(data, loss_function=None)
    value, norm = sum(output["loss"]), float(output["metrics"]["grad_norm"])
    if not math.isfinite(norm) or not math.isfinite(value):
        raise FloatingPointError("Non-finite veRL loss or gradient norm")
    engine.optimizer_zero_grad()
    if engine.method == "opd":
        torch.cuda.empty_cache()
    return value, norm


def adapter_state(engine):
    return {k: p.detach().cpu().contiguous() for k, p in engine.adapter_params.items()}


def export_adapter(engine, directory):
    """Publish one complete PEFT snapshot, with weights atomically replaced for hot-reload."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    weights = get_peft_model_state_dict(engine.peft_model, state_dict=adapter_state(engine),
                                        save_embedding_layers=False)
    if len(weights) != len(engine.adapter_params):
        raise ValueError("Incomplete PEFT export")
    with TemporaryDirectory(dir=folder) as temporary:
        temp = Path(temporary)
        config = copy.copy(engine.peft_model.peft_config["default"])
        config.inference_mode = True
        config.save_pretrained(temp)
        save_file(weights, str(temp / "adapter_model.safetensors"), metadata={"format": "pt"})
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            (temp / name).replace(folder / name)
    return folder


def save_checkpoint(engine, folder, fingerprint, step, metrics_bytes):
    folder = Path(folder)
    state = dict(fingerprint=fingerprint, step=step, metrics_bytes=metrics_bytes,
                 adapter=adapter_state(engine), optimizer=engine.optimizer.state_dict(),
                 python_rng=random.getstate(), cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
    pending = folder / "step.partial"
    with pending.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(folder / f"step-{step:08d}.pt")
    for old in committed(folder)[:-2]:
        old.unlink()


def restore_checkpoint(engine, folder, fingerprint):
    paths = committed(Path(folder))
    if not paths:
        return 0, 0
    latest = paths[-1]
    state = torch.load(latest, weights_only=True, map_location="cpu")
    step = state["step"]
    if state["fingerprint"] != fingerprint or latest.name != f"step-{step:08d}.pt":
        raise ValueError(f"Incompatible checkpoint {latest}")
    if state["adapter"].keys() != engine.adapter_params.keys():
        raise ValueError("Mismatched LoRA parameters")
    with torch.no_grad():
        for key, param in engine.adapter_params.items():
            restored = state["adapter"][key]
            if param.shape != restored.shape or param.dtype != restored.dtype:
                raise ValueError(f"Mismatched LoRA parameter {key}")
            param.copy_(restored)
    engine.optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    return step, state["metrics_bytes"]
