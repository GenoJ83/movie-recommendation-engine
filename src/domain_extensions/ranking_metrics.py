import math
from typing import Sequence, Set


def ndcg_at_k(recommended: Sequence[str], relevant: Set[str], k: int) -> float:
    if k <= 0 or not relevant:
        return 0.0
    dcg = sum(
        1.0 / math.log2(idx + 2)
        for idx, item in enumerate(recommended[:k])
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
    return round(dcg / idcg, 6) if idcg > 0 else 0.0


def mrr_score(recommended: Sequence[str], relevant: Set[str]) -> float:
    for idx, item in enumerate(recommended, start=1):
        if item in relevant:
            return round(1.0 / idx, 6)
    return 0.0


def average_precision_at_k(recommended: Sequence[str], relevant: Set[str], k: int) -> float:
    if k <= 0 or not relevant:
        return 0.0
    hits = 0
    score = 0.0
    for idx, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            hits += 1
            score += hits / idx
    return round(score / min(len(relevant), k), 6)
