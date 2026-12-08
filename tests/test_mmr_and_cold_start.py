from src.domain_extensions.cold_start import blend_cold_start_scores
from src.domain_extensions.mmr_reranker import MMRReranker


def test_mmr_promotes_diverse_genre():
    cands = [("action_1", 0.95), ("action_2", 0.92), ("comedy_1", 0.85)]
    sim = lambda a, b: 0.95 if a.split("_")[0] == b.split("_")[0] else 0.05
    ranked = MMRReranker(lambda_rel=0.5).rerank(cands, sim, top_k=2)
    assert ranked == ["action_1", "comedy_1"]


def test_cold_start_blending():
    pers = {"niche": 0.95, "popular": 0.20}
    pop = {"niche": 0.10, "popular": 0.90}
    cold = blend_cold_start_scores(pers, pop, interaction_count=0)
    warm = blend_cold_start_scores(pers, pop, interaction_count=25)
    assert cold[0][0] == "popular"
    assert warm[0][0] == "niche"
