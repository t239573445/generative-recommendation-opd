"""Compute reverse KL over all legal next tokens at the three sampled SID prefixes."""
import torch


def support_for(children, prefixes, device):
    rows = [children[p] for p in prefixes]
    width = max(map(len, rows))
    ids = [[*r, *([r[0]] * (width - len(r)))] for r in rows]
    lens = torch.tensor([len(r) for r in rows], device=device)
    valid = torch.arange(width, device=device)[None, :] < lens[:, None]
    return torch.tensor(ids, device=device), valid


def supports_for_actions(actions, children, device):
    """Validate all three actions before looking up the exact sibling sets used in KL."""
    prefixes = [()] * len(actions)
    supports = []
    for depth in range(3):
        if any(len(row) != 3 or row[depth] not in children.get(prefix, ())
               for prefix, row in zip(prefixes, actions, strict=True)):
            raise ValueError(f"vLLM emitted an invalid catalog token at depth {depth}")
        supports.append(support_for(children, prefixes, device))
        prefixes = [prefix + (row[depth],) for prefix, row in zip(prefixes, actions, strict=True)]
    return supports


def policy_logps(logits, supports):
    return [logits[:, index].gather(1, ids).float().masked_fill(~valid, -torch.inf).log_softmax(-1)
            for index, (ids, valid) in enumerate(supports)]


def reverse_kl(student_logps, teacher_logps, supports):
    values = []
    for s, t, (_, valid) in zip(student_logps, teacher_logps, supports):
        # Mask before subtracting so zero-probability padding never computes -inf - -inf.
        delta = s.masked_fill(~valid, 0) - t.masked_fill(~valid, 0)
        values.append((s.exp() * delta).sum(-1))
    return torch.stack(values, dim=1).mean()
