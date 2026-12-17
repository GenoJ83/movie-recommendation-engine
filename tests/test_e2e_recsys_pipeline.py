"""End-to-end tests for Truncated-SVD collaborative filtering, MMR diversity, and CLI."""
from __future__ import annotations

import json
import subprocess
import sys

from src.pipeline.recsys_benchmark import run_recsys_benchmark


def test_svd_beats_popularity_on_ndcg_recall_and_coverage():
    rep = run_recsys_benchmark(n_users=120, n_items=60, top_k=10, seed=42)
    pop = rep["popularity_baseline"]
    svd = rep["truncated_svd"]
    mmr = rep["svd_mmr_diversified"]
    assert svd["ndcg_at_10"] > pop["ndcg_at_10"] + 0.15
    assert svd["recall_at_10"] > pop["recall_at_10"] + 0.15
    assert svd["catalog_coverage"] > pop["catalog_coverage"]
    assert mmr["catalog_coverage"] >= svd["catalog_coverage"]


def test_recsys_cli_evaluate_and_recommend_json():
    ev = subprocess.run(
        [sys.executable, "-m", "src.cli.recsys_cli", "evaluate", "--users", "80", "--items", "40", "--k", "5", "--json"],
        capture_output=True, text=True, check=True,
    )
    ev_data = json.loads(ev.stdout)
    assert ev_data["truncated_svd"]["ndcg_at_5"] > ev_data["popularity_baseline"]["ndcg_at_5"]
    assert ev_data["truncated_svd"]["ndcg_at_5"] > 0.30

    rc = subprocess.run(
        [sys.executable, "-m", "src.cli.recsys_cli", "recommend", "--user-id", "3", "--k", "5", "--json"],
        capture_output=True, text=True, check=True,
    )
    recs = json.loads(rc.stdout)["recommendations"]
    assert len(recs) == 5
    assert len({r["movie_id"] for r in recs}) == 5
