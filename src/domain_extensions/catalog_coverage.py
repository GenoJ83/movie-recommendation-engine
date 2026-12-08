from typing import Sequence, Set


def catalog_coverage(recommendations: Sequence[Sequence[str]], catalog: Set[str]) -> float:
    if not catalog:
        return 0.0
    shown = {item for recs in recommendations for item in recs if item in catalog}
    return round(len(shown) / len(catalog), 6)
