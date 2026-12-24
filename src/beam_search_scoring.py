"""vLLM V1 logits processor for full-vocabulary-scored product beam search."""
import torch
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor


class CatalogBeamScores(AdapterLogitsProcessor):
    def is_argmax_invariant(self):
        return False

    def new_req_logits_processor(self, params):
        allowed = (params.extra_args or {}).get("beam_children")
        if allowed is None:
            return None
        count = params.logprobs
        if not allowed or count is None or not 1 <= count <= len(allowed):
            raise ValueError("Invalid legal children or requested beam width")

        def score(output_ids, logits):
            # vLLM calls this before greedy sampling, without a built-in allow-list.
            # Return full-vocabulary log probabilities through processed_logits.
            legal = torch.tensor(allowed, device=logits.device, dtype=torch.long)
            log_probs = logits.float().log_softmax(dim=-1)
            scores, positions = log_probs.index_select(0, legal).topk(count)
            logits.fill_(-torch.inf)
            logits.scatter_(0, legal.index_select(0, positions), scores)
            return logits

        return score
