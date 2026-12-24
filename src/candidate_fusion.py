"""Resolve ambiguous product codes, merge two student beams and rank distinct items."""
from collections import Counter
from dataclasses import dataclass
import json
import math

WIDTH = 32
RANK_WEIGHTS = tuple((1 + i / 10) ** -1.15 for i in range(WIDTH))


@dataclass(frozen=True)
class RankingConfig:
    video_weight: float
    neighbor_weight: float
    base_weight: float
    confidence_power: float
    min_probability_ratio: float
    alternative_weight: float
    direct_weight: float
    transition_window: int
    transition_weight: float


def ambiguous_items(path, targets):
    """Only SID collisions need rescoring. Each training user votes once per item."""
    counts = Counter(iid for row in targets for iid in row)
    groups = {}
    with path.open() as f:
        catalog = json.load(f)
    for key, records in catalog.items():
        if len(records) < 2:
            continue
        # Repeated catalog rows for one IID must not split its probability mass.
        priors = {}
        for record in records:
            iid = record.get("iid", record.get("pid"))
            prior = math.log1p(record["count_after_downsample"]) + math.log1p(counts[iid])
            priors[iid] = max(prior, priors.get(iid, -math.inf))
        if len(priors) > 1:
            groups[int(key)] = list(priors.items())
    return groups


def _resolve(group, default, evidence, config):
    """Return the top IID, its softmax probability and all qualifying alternatives."""
    if not group:
        return default, 1., []
    values = [(prior + config.neighbor_weight * evidence.get(iid, 0.), iid) for iid, prior in group]
    values.sort(key=lambda pair: (-pair[0], pair[1] != default, pair[1]))
    first, best = values[0]
    normalizer = 1.
    alternatives = []
    for score, iid in values[1:]:
        # p(iid) / p(best) cancels the common softmax denominator.
        ratio = math.exp(score - first)
        normalizer += ratio
        if ratio >= config.min_probability_ratio or math.isclose(
                ratio, config.min_probability_ratio, rel_tol=1e-14):
            alternatives.append((iid, ratio))
    return best, 1 / normalizer, alternatives


def _rank(scores):
    if len(scores) < WIDTH:
        raise ValueError(f"Only {len(scores)} distinct products for a top-{WIDTH} ranking")
    return sorted(scores, key=lambda iid: (-scores[iid], iid))[:WIDTH]


def fuse_candidates(distilled, base, groups, goods, videos, config):
    """Inputs are ordered (SID key, default IID) pairs and UserCF item lists."""
    evidence = {}
    for source, scale in ((goods, 1.), (videos, config.video_weight)):
        for i, iid in enumerate(source[:64]):
            evidence[iid] = evidence.get(iid, 0.) + scale / (1 + i / 14.)

    # Preserve the student order for the personalized mapping ablation.
    defaults = dict(base)
    defaults.update(distilled)
    resolved = {sid: _resolve(groups.get(sid), iid, evidence, config)
                for sid, iid in defaults.items()}
    personalized = [resolved[sid][0] for sid, _ in distilled]

    sid_scores = {sid: weight for (sid, _), weight in zip(distilled, RANK_WEIGHTS, strict=True)}
    for (sid, _), weight in zip(base, RANK_WEIGHTS, strict=True):
        sid_scores[sid] = sid_scores.get(sid, 0.) + config.base_weight * weight

    # Keep the strongest assignment per IID, then add direct neighbor votes.
    scores = {}
    for sid, score in sid_scores.items():
        best, confidence, alternatives = resolved[sid]
        value = score * confidence ** config.confidence_power
        if best is not None:
            scores[best] = max(scores.get(best, 0.), value)
        for iid, ratio in alternatives:
            scores[iid] = max(scores.get(iid, 0.), value * ratio * config.alternative_weight)
    for iid, weight in zip(goods, RANK_WEIGHTS):
        scores[iid] = scores.get(iid, 0.) + config.direct_weight * weight
    return personalized, _rank(scores)


def rerank_transitions(fused, transitions, config):
    """Start again from ranks. Transition-only items may enter the final top 32."""
    scores = dict(zip(fused, RANK_WEIGHTS, strict=True))
    for iid, weight in zip(transitions, RANK_WEIGHTS):
        scores[iid] = scores.get(iid, 0.) + config.transition_weight * weight
    return _rank(scores)
