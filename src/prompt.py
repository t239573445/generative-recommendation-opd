"""Render OneRec prompts and prepare padded inputs for distillation."""
from functools import lru_cache
import json
from pathlib import Path

TEMPLATE = (
    Path(__file__).resolve().parents[1] / "third_party/OpenOneRec/benchmarks"
    / "benchmark/tasks/v1_0/qwen3_soft_switch.jinja2"
)


@lru_cache(maxsize=1)
def chat_template():
    return TEMPLATE.read_text(encoding="utf-8")


def prompt_ids(tokenizer, messages):
    """Encode the upstream non-thinking prompt and forced SID opening marker."""
    if isinstance(messages, str):
        messages = json.loads(messages)
    if messages and messages[-1]["role"] == "assistant":
        messages = messages[:-1]
    if [msg["role"] for msg in messages] not in (["user"], ["system", "user"]):
        raise ValueError("Expected a Product Rec system/user or user prompt")
    normalized = []
    for msg in messages:
        content = msg["content"]
        if isinstance(content, list):
            content = "".join(block["text"] for block in content if block["type"] == "text")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty or unsupported Product Rec message")
        normalized.append({"role": msg["role"], "content": content})
    rendered = tokenizer.apply_chat_template(
        normalized, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        chat_template=chat_template(),
    )
    ids = tokenizer.encode(rendered + "<|sid_begin|>", add_special_tokens=False)
    if tokenizer.convert_ids_to_tokens(ids[-1]) != "<|sid_begin|>":
        raise ValueError("Tokenizer does not recognize the forced SID opening marker")
    return ids


def position_ids(mask):
    return (mask.long().cumsum(-1) - 1).clamp_min_(0)


def left_pad(rows, pad, device):
    import torch

    width = max(map(len, rows))
    padded = [([pad] * (width - len(row)) + row) for row in rows]
    lengths = torch.tensor([len(row) for row in rows], device=device)
    mask = torch.arange(width, device=device)[None, :] >= width - lengths[:, None]
    return torch.tensor(padded, device=device), mask
