"""Truncated-SVD collaborative filtering with MMR diversity re-ranking and NDCG@K/Recall@K/MRR evaluation."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def generate_interaction_matrix(
    n_users: int = 160,
    n_items: int = 80,
    n_clusters: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Generates implicit user-item interaction matrix with latent genre clusters and item genre tags."""
    rng = np.random.default_rng(seed)
    genres = ["Sci-Fi", "Drama", "Thriller", "Comedy"]
    item_genres = [genres[i % n_clusters] for i in range(n_items)]
    user_cluster = np.arange(n_users) % n_clusters

    train = np.zeros((n_users, n_items), dtype=np.float64)
    test = np.zeros((n_users, n_items), dtype=np.float64)

    for u in range(n_users):
        c = user_cluster[u]
        prefs = np.where(np.arange(n_items) % n_clusters == c, 0.55, 0.04)
        # Mild popularity tilt so baseline isn't completely uniform
        pop_boost = np.linspace(0.08, 0.0, n_items)
        probs = np.clip(prefs + pop_boost, 0.01, 0.92)
        interacted = np.where(rng.random(n_items) < probs)[0]
        if len(interacted) < 5:
            interacted = rng.choice(n_items, size=5, replace=False)
        rng.shuffle(interacted)
        holdout = max(2, len(interacted) // 4)
        train[u, interacted[holdout:]] = 1.0
        test[u, interacted[:holdout]] = 1.0
    return train, test, item_genres


class TruncatedSvdRecommender:
    """Low-rank SVD collaborative filter with cosine item embeddings for MMR diversification."""

    def __init__(self, n_factors: int = 8) -> None:
        self.n_factors = n_factors
        self.scores_matrix: np.ndarray | None = None
        self.item_embeddings: np.ndarray | None = None
        self.train_mask: np.ndarray | None = None

    def fit(self, train_matrix: np.ndarray) -> TruncatedSvdRecommender:
        self.train_mask = train_matrix > 0
        user_means = train_matrix.mean(axis=1, keepdims=True)
        centered = train_matrix - user_means
        U, s, Vt = np.linalg.svd(centered, full_matrices=False)
        k = min(self.n_factors, len(s))
        Uk = U[:, :k]
        sk = s[:k]
        Vk = Vt[:k, :]
        self.scores_matrix = (Uk * sk) @ Vk + user_means
        emb = Vk.T * np.sqrt(np.maximum(sk, 1e-12))
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        self.item_embeddings = emb / np.where(norms > 1e-12, norms, 1.0)
        return self

    def recommend(self, user_id: int, top_k: int = 10, mmr_lambda: float = 1.0) -> list[int]:
        if self.scores_matrix is None or self.item_embeddings is None or self.train_mask is None:
            raise RuntimeError("Recommender not fitted")
        raw = self.scores_matrix[user_id].copy()
        raw[self.train_mask[user_id]] = -1e9
        if mmr_lambda >= 0.999:
            return [int(i) for i in np.argsort(-raw)[:top_k]]

        # Normalize candidate scores to [0, 1] and apply Maximal Marginal Relevance re-ranking
        pool = [int(i) for i in np.argsort(-raw)[: max(top_k * 3, 25)]]
        vals = np.array([raw[i] for i in pool], dtype=np.float64)
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        norm_scores = {i: (float(raw[i]) - vmin) / max(vmax - vmin, 1e-9) for i in pool}

        emb = self.item_embeddings
        selected: list[int] = []
        remaining = list(pool)
        while len(selected) < top_k and remaining:
            if not selected:
                best = remaining[0]
            else:
                sel_mat = emb[selected]
                best = max(
                    remaining,
                    key=lambda cand: mmr_lambda * norm_scores[cand]
                    - (1.0 - mmr_lambda) * float(np.max(sel_mat @ emb[cand])),
                )
            selected.append(best)
            remaining.remove(best)
        return selected


def evaluate_ranking(recs_by_user: list[list[int]], test_matrix: np.ndarray, k: int = 10) -> dict[str, float]:
    n_users, n_items = test_matrix.shape
    precs: list[float] = []
    recalls: list[float] = []
    ndcgs: list[float] = []
    mrrs: list[float] = []
    covered: set[int] = set()

    for u in range(n_users):
        truth = set(int(i) for i in np.where(test_matrix[u] > 0)[0])
        if not truth:
            continue
        recs = recs_by_user[u][:k]
        covered.update(recs)
        hits = [1 if i in truth else 0 for i in recs]
        precs.append(sum(hits) / k)
        recalls.append(sum(hits) / len(truth))
        dcg = sum(h / math.log2(rank + 2) for rank, h in enumerate(hits))
        idcg = sum(1.0 / math.log2(rank + 2) for rank in range(min(k, len(truth))))
        ndcgs.append(dcg / max(idcg, 1e-9))
        first_hit = next((rank + 1 for rank, h in enumerate(hits) if h == 1), 0)
        mrrs.append((1.0 / first_hit) if first_hit > 0 else 0.0)

    return {
        f"precision_at_{k}": round(float(np.mean(precs)), 4),
        f"recall_at_{k}": round(float(np.mean(recalls)), 4),
        f"ndcg_at_{k}": round(float(np.mean(ndcgs)), 4),
        "mrr": round(float(np.mean(mrrs)), 4),
        "catalog_coverage": round(len(covered) / max(1, n_items), 4),
    }


def run_recsys_benchmark(n_users: int = 160, n_items: int = 80, top_k: int = 10, seed: int = 42) -> dict[str, Any]:
    train, test, _ = generate_interaction_matrix(n_users=n_users, n_items=n_items, seed=seed)

    # Baseline: Global item popularity (excluding already-seen training items)
    pop_order = np.argsort(-train.sum(axis=0))
    pop_recs = []
    for u in range(n_users):
        seen = set(int(i) for i in np.where(train[u] > 0)[0])
        pop_recs.append([int(i) for i in pop_order if int(i) not in seen][:top_k])
    pop_metrics = evaluate_ranking(pop_recs, test, k=top_k)

    # Truncated SVD
    svd = TruncatedSvdRecommender(n_factors=6).fit(train)
    svd_recs = [svd.recommend(u, top_k=top_k, mmr_lambda=1.0) for u in range(n_users)]
    svd_metrics = evaluate_ranking(svd_recs, test, k=top_k)

    # SVD + MMR Diversity Re-Ranking
    mmr_recs = [svd.recommend(u, top_k=top_k, mmr_lambda=0.7) for u in range(n_users)]
    mmr_metrics = evaluate_ranking(mmr_recs, test, k=top_k)

    return {
        "users": n_users,
        "items": n_items,
        "top_k": top_k,
        "popularity_baseline": pop_metrics,
        "truncated_svd": svd_metrics,
        "svd_mmr_diversified": mmr_metrics,
    }
