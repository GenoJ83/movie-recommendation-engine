from typing import Dict, List, Tuple


def blend_cold_start_scores(
    personal_scores: Dict[str, float],
    popularity_scores: Dict[str, float],
    interaction_count: int,
    warm_threshold: int = 20,
) -> List[Tuple[str, float]]:
    """Smoothly interpolates from global popularity to personalized scores as user history grows."""
    alpha = min(1.0, max(0.0, interaction_count / max(1, warm_threshold)))
    items = set(personal_scores.keys()) | set(popularity_scores.keys())
    blended = [
        (item, round(alpha * personal_scores.get(item, 0.0) + (1.0 - alpha) * popularity_scores.get(item, 0.0), 6))
        for item in items
    ]
    return sorted(blended, key=lambda x: x[1], reverse=True)
