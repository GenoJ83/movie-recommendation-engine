"""CLI entrypoint (`recsys-cli`) for ranking evaluation and top-K diversified recommendations."""
from __future__ import annotations

import argparse
import json
import sys

from src.pipeline.recsys_benchmark import (
    TruncatedSvdRecommender,
    generate_interaction_matrix,
    run_recsys_benchmark,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="recsys-cli", description="Movie Recommendation Engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Benchmark Popularity vs. Truncated-SVD vs. SVD+MMR")
    p_eval.add_argument("--users", type=int, default=160)
    p_eval.add_argument("--items", type=int, default=80)
    p_eval.add_argument("--k", type=int, default=10)
    p_eval.add_argument("--json", action="store_true")

    p_rec = sub.add_parser("recommend", help="Generate top-K recommendations for a user ID")
    p_rec.add_argument("--user-id", type=int, default=0)
    p_rec.add_argument("--k", type=int, default=5)
    p_rec.add_argument("--mmr-lambda", type=float, default=0.75)
    p_rec.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "evaluate":
        rep = run_recsys_benchmark(n_users=args.users, n_items=args.items, top_k=args.k)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            k = rep["top_k"]
            print(f"Recommender Ranking Benchmark (users={rep['users']}, items={rep['items']}, K={k})")
            for key, label in [("popularity_baseline", "Popularity Baseline "), ("truncated_svd", "Truncated-SVD       "), ("svd_mmr_diversified", "SVD + MMR (lam=0.7) ")]:
                m = rep[key]
                print(f"  {label}: NDCG@{k}={m[f'ndcg_at_{k}']:.4f}  Recall@{k}={m[f'recall_at_{k}']:.4f}  MRR={m['mrr']:.4f}  Coverage={m['catalog_coverage']:.1%}")
        return 0

    train, _, genres = generate_interaction_matrix(n_users=160, n_items=80, seed=42)
    svd = TruncatedSvdRecommender(n_factors=6).fit(train)
    recs = svd.recommend(args.user_id, top_k=args.k, mmr_lambda=args.mmr_lambda)
    payload = [{"rank": idx + 1, "movie_id": f"MOV-{mid:03d}", "genre": genres[mid]} for idx, mid in enumerate(recs)]
    if args.json:
        print(json.dumps({"user_id": args.user_id, "recommendations": payload}, indent=2))
    else:
        print(f"Top-{args.k} Recommendations for User #{args.user_id} (mmr_lambda={args.mmr_lambda})")
        for r in payload:
            print(f"  #{r['rank']} {r['movie_id']} ({r['genre']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
