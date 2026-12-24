"""One supervised product per user, with the same three SID positions as OPD."""
import random


def target_tokens(row, tokenizer, seed):
    # Choose independently of row order, microbatch size and checkpoint restarts.
    # Repeated clicks mapping to the same SID contribute just one choice.
    choices = sorted({tuple(codes) for codes in row["target_sids"]})
    if not choices or any(len(codes) != 3 for codes in choices):
        raise ValueError(f"Invalid training products for {row['sample_id']}")
    codes = random.Random(f"{seed}/{row['sample_id']}").choice(choices)
    terms = [f"<s_{letter}_{code}>" for letter, code in zip("abc", codes, strict=True)]
    ids = tokenizer.convert_tokens_to_ids(terms)
    if any(token is None for token in ids) or tokenizer.convert_ids_to_tokens(ids) != terms:
        raise ValueError(f"Unknown product tokens for {row['sample_id']}")
    return ids


def supervised_loss(logits, actions, supports):
    """Teacher-forced cross entropy conditional on the legal SID children."""
    import torch
    import torch.nn.functional as F

    losses = []
    for depth, (ids, valid) in enumerate(supports):
        # supports_for_actions already validated membership. Padding repeats a
        # real token, so only the first valid occurrence can be the target.
        target = (ids.eq(actions[:, depth, None]) & valid).long().argmax(dim=1)
        scores = logits[:, depth].gather(1, ids).float().masked_fill(~valid, -torch.inf)
        losses.append(F.cross_entropy(scores, target))
    return torch.stack(losses).mean()
