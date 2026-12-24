"""On-policy sampling of three catalog tokens with vLLM."""

from hashlib import blake2b
import os
from pathlib import Path
from typing import Mapping, Sequence

Catalog = Mapping[tuple[int, ...], Sequence[int]]


def _request_seed(run_seed: int, step: int, row: int, depth: int) -> int:
    key = f"{run_seed}/{step}/{row}/{depth}".encode("ascii")
    return int.from_bytes(blake2b(key, digest_size=8).digest(), "big") & ((1 << 63) - 1)


def sample_tokens(llm, params_type, prompts: Sequence[Sequence[int]], children: Catalog,
                  adapter_request, seed: int, step: int) -> list[list[int]]:
    """Sample from the student's softmax renormalized over each legal prefix."""
    prompts = [list(p) for p in prompts]
    paths = [[] for _ in prompts]
    for depth in range(3):
        inputs = []
        params = []
        allowed = []
        for row, (prompt, path) in enumerate(zip(prompts, paths)):
            tokens = children.get(tuple(path))
            if not tokens:
                raise ValueError(f"No catalog children at SID token prefix {tuple(path)}")
            inputs.append({"prompt_token_ids": prompt + path})
            allowed.append(tokens)
            params.append(params_type(
                n=1, temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0,
                repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                max_tokens=1, ignore_eos=True, detokenize=False,
                allowed_token_ids=list(tokens), seed=_request_seed(seed, step, row, depth),
            ))
        results = llm.generate(inputs, sampling_params=params, lora_request=adapter_request,
                               use_tqdm=False)
        if len(results) != len(inputs):
            raise RuntimeError("vLLM returned an incomplete rollout batch")
        for req, result, tokens, path in zip(inputs, results, allowed, paths):
            if result.prompt_token_ids != req["prompt_token_ids"] or len(result.outputs) != 1:
                raise RuntimeError("vLLM changed prompt order or returned multiple samples")
            ids = result.outputs[0].token_ids
            if len(ids) != 1 or ids[0] not in tokens:
                raise RuntimeError(f"vLLM returned an invalid catalog continuation: {ids}")
            path.append(int(ids[0]))
    return paths


class StudentRollout:
    """Synchronous vLLM engine that sleeps between veRL policy updates."""

    def __init__(self, model, *, max_model_len=1280, max_num_seqs=32, rank=16, seed=42):
        # vLLM 0.30's V2 logit-bias kernel caps allowlists at 1,024. The V1
        # runner applies a full-vocabulary mask, which covers all 8,192 SID codes.
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        if max_model_len < 4 or max_num_seqs < 1 or seed < 0:
            raise ValueError("Invalid rollout context, batch size or seed")
        self.max_model_len = max_model_len
        self.seed = seed
        self.params_type = SamplingParams
        self.lora_request_type = LoRARequest
        self.llm = LLM(
            model=str(Path(model).resolve(strict=True)), dtype="bfloat16",
            tensor_parallel_size=1, distributed_executor_backend="uni",
            enforce_eager=True, enable_sleep_mode=True, enable_prefix_caching=False,
            max_model_len=max_model_len, max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_model_len, gpu_memory_utilization=0.32,
            kv_cache_memory_bytes=512 * 1024**2, enable_lora=True, max_lora_rank=rank,
            max_loras=1, max_cpu_loras=1, generation_config="vllm",
            seed=seed, disable_log_stats=True,
        )
        try:
            self.llm.sleep(level=1)
        except BaseException:
            self.close()
            raise

    def sample(self, prompts: Sequence[Sequence[int]], children: Catalog, *, adapter_path,
               step: int) -> list[list[int]]:
        """Use an up-to-date PEFT snapshot shared with the vLLM engine process."""
        if self.llm is None:
            raise RuntimeError("Student rollout engine is closed")
        if step < 0 or not prompts or any(not p or len(p) + 3 > self.max_model_len for p in prompts):
            raise ValueError("Empty batch, invalid step or prompt outside vLLM context")
        adapter = Path(adapter_path).resolve(strict=True)
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            if not (adapter / filename).is_file():
                raise ValueError(f"Incomplete student adapter: {adapter / filename}")
        request = self.lora_request_type(f"student-step-{step}", step + 1, str(adapter))

        self.llm.wake_up()
        try:
            return sample_tokens(self.llm, self.params_type, prompts, children,
                                 request, self.seed, step)
        finally:
            try:
                self.llm.llm_engine.remove_lora(request.lora_int_id)
            finally:
                self.llm.sleep(level=1)

    def close(self):
        if self.llm is not None:
            llm, self.llm = self.llm, None
            try:
                # Restore mapped allocations before vLLM's CUDA allocator frees them.
                if llm.llm_engine.is_sleeping():
                    llm.wake_up()
            finally:
                llm.llm_engine.engine_core.shutdown()
