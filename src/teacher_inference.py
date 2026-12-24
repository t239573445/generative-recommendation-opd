"""Frozen OneRec teacher with layer offload and SID-only output projections."""
import torch
from torch.nn import functional as F
from accelerate import cpu_offload

from .prompt import position_ids


class SidHeads:
    """Frozen rows of the LM head corresponding to each Itemic codebook."""
    def __init__(self, weights, tokenizer, device):
        self.ranges = []
        self.weights = []
        vocab = tokenizer.get_vocab()
        for letter in "abc":
            ids = [i for tok, i in vocab.items() if tok.startswith(f"<s_{letter}_")]
            lo, hi = min(ids), max(ids)
            self.ranges.append(lo)
            self.weights.append(weights.detach()[lo:hi + 1].to(device))

    def logits(self, hidden, support, depth):
        ids, valid = support
        logits = F.linear(hidden, self.weights[depth]).float()
        logits = logits.gather(1, ids - self.ranges[depth])
        return logits.masked_fill(~valid, -torch.inf)


def streamed_teacher(teacher, tokenizer, device, layer_count, reserve_gib):
    """Keep BF16 blocks resident while sampling embedding rows on the host."""
    body = teacher.model
    heads = SidHeads(teacher.get_output_embeddings().weight, tokenizer, device)
    body.norm.to(device)
    body.rotary_emb.to(device)
    free, total = torch.cuda.mem_get_info(device)
    available = free - reserve_gib * 2**30
    count = 0
    for block in body.layers:
        size = sum(p.numel() * p.element_size() for p in block.parameters())
        keep = (available >= size if layer_count == "auto" else count < int(layer_count))
        if keep:
            block.to(device)
            available -= size
            count += 1
        else:
            cpu_offload(block, execution_device=device)
    stats = dict(gpu_blocks=count, streamed_blocks=len(body.layers) - count,
                 gpu_total_gib=round(total/2**30, 2), gpu_free_before_blocks_gib=round(free/2**30, 2),
                 gpu_free_after_blocks_gib=round(torch.cuda.mem_get_info(device)[0]/2**30, 2))
    return body, heads, stats


@torch.no_grad()
def teacher_logps(body, heads, ids, mask, supports):
    embeddings = body.embed_tokens(ids.cpu()).to(ids.device)
    hidden = body(inputs_embeds=embeddings, attention_mask=mask, position_ids=position_ids(mask),
                  use_cache=False).last_hidden_state[:, -3:]
    return [heads.logits(hidden[:, depth], support, depth).log_softmax(-1)
            for depth, support in enumerate(supports)]
