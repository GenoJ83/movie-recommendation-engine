from typing import Callable, Dict, List, Tuple


class MMRReranker:
    """Maximal Marginal Relevance (MMR) re-ranker balancing relevance and intra-list diversity."""

    def __init__(self, lambda_rel: float = 0.7) -> None:
        if not (0.0 <= lambda_rel <= 1.0):
            raise ValueError("lambda_rel must be in [0, 1]")
        self.lambda_rel = lambda_rel

    def rerank(
        self,
        candidates: List[Tuple[str, float]],
        sim_fn: Callable[[str, str], float],
        top_k: int,
    ) -> List[str]:
        remaining: Dict[str, float] = dict(candidates)
        selected: List[str] = []
        while remaining and len(selected) < top_k:
            if not selected:
                best = max(remaining.items(), key=lambda x: x[1])[0]
            else:
                best = max(
                    remaining.keys(),
                    key=lambda item: (
                        self.lambda_rel * remaining[item]
                        - (1.0 - self.lambda_rel) * max(sim_fn(item, s) for s in selected)
                    ),
                )
            selected.append(best)
            del remaining[best]
        return selected
