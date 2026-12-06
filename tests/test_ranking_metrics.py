from src.domain_extensions.ranking_metrics import average_precision_at_k, mrr_score, ndcg_at_k


def test_ranking_metrics_perfect_and_partial():
    assert ndcg_at_k(["m1", "m2", "m3"], {"m1", "m2"}, k=2) == 1.0
    assert mrr_score(["m9", "m2", "m1"], {"m1", "m2"}) == 0.5
    assert average_precision_at_k(["m1", "m9", "m2"], {"m1", "m2"}, k=3) == round((1.0 + 2.0 / 3.0) / 2.0, 6)
