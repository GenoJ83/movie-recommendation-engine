# Movie Recommendation Engine (Truncated-SVD + MMR)

[![CI](https://github.com/GenoJ83/movie-recommendation-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/GenoJ83/movie-recommendation-engine/actions)
[![Release](https://img.shields.io/badge/release-v1.1.0-brightgreen)](https://github.com/GenoJ83/movie-recommendation-engine/releases/tag/v1.1.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A **collaborative filtering & diversified ranking** engine built with **Mean-Centered Truncated SVD** and **Maximal Marginal Relevance (MMR)** re-ranking, rigorously evaluated against a popularity baseline using **NDCG@K**, **Recall@K**, **Precision@K**, **MRR**, and **Catalog Coverage**.

---

## Table of Contents

- [Ranking & Diversification Architecture](#ranking--diversification-architecture)
- [Key Capabilities](#key-capabilities)
- [Installation](#installation)
- [CLI Usage & Reference](#cli-usage--reference)
- [Captured Ranking Benchmark](#captured-ranking-benchmark)
- [Project Structure](#project-structure)
- [Testing & CI Quality Gates](#testing--ci-quality-gates)
- [Contributing & Security](#contributing--security)

---

## Ranking & Diversification Architecture

```mermaid
flowchart LR
    Matrix["Implicit User-Item Interaction Matrix (Holdout Split per User)"] --> Pop["Baseline: Global Popularity Ranker"]
    Matrix --> SVD["Mean-Centered Truncated SVD (U_k * S_k * V_k^T)"]
    SVD --> Emb["L2-Normalized Latent Item Embeddings"]
    SVD & Emb --> MMR["Maximal Marginal Relevance Re-Ranker (lambda trade-off)"]
    Pop & SVD & MMR --> Eval["NDCG@K, Recall@K, MRR & Catalog Coverage"]
    MMR --> CLI["recsys-cli recommend"]
```

---

## Key Capabilities

- **Per-User Holdout Ranking Protocol**: Masks already-interacted training items at inference time so offline metrics measure true unseen-item discovery.
- **Truncated-SVD Collaborative Filtering**: Factorizes user-centered interaction matrices into low-rank latent embeddings (`n_factors=6`) to uncover user taste clusters.
- **MMR Diversity Re-Ranking**: Balances relevance against intra-list cosine similarity using configurable `mmr_lambda` (`1.0` = pure relevance, `< 1.0` = diversified slate).
- **Full Offline Ranking Metrics**: Computes **Precision@K**, **Recall@K**, **NDCG@K**, **Mean Reciprocal Rank (MRR)**, and **Catalog Coverage (%)**.

---

## Installation

```bash
git clone https://github.com/GenoJ83/movie-recommendation-engine.git
cd movie-recommendation-engine

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

---

## CLI Usage & Reference

```bash
# Run offline ranking benchmark (Popularity vs. Truncated-SVD vs. SVD+MMR)
python -m src.cli.recsys_cli evaluate --users 160 --items 80 --k 10

# Generate top-5 diversified recommendations for user #3
python -m src.cli.recsys_cli recommend --user-id 3 --k 5 --mmr-lambda 0.75

# Structured JSON recommendation response
python -m src.cli.recsys_cli recommend --user-id 3 --k 5 --json
```

| Subcommand | Flag | Default | Description |
|---|---|---|---|
| `evaluate` | `--users`, `--items`, `--k` | `160`, `80`, `10` | Matrix dimensions and top-K cutoff |
| `evaluate` | `--json` | `False` | Emit JSON ranking comparison |
| `recommend` | `--user-id` | `0` | Target user index |
| `recommend` | `--k` | `5` | Number of recommendations to return |
| `recommend` | `--mmr-lambda` | `0.75` | Relevance vs. diversity trade-off (`0.0–1.0`) |
| `recommend` | `--json` | `False` | Emit JSON recommendation slate |

---

## Captured Ranking Benchmark

### Captured Output (`users=160`, `items=80`, `K=10`, `v1.1.0`)

```text
Recommender Ranking Benchmark (users=160, items=80, K=10)
  Popularity Baseline : NDCG@10=0.1052  Recall@10=0.1400  MRR=0.1617  Coverage=22.5%
  Truncated-SVD       : NDCG@10=0.4390  Recall@10=0.6118  MRR=0.4984  Coverage=100.0%
  SVD + MMR (lam=0.7) : NDCG@10=0.3969  Recall@10=0.5472  MRR=0.4796  Coverage=100.0%
```

| Model | NDCG@10 | Recall@10 | MRR | Catalog Coverage |
|---|---:|---:|---:|---:|
| Popularity Baseline | 0.1052 | 0.1400 | 0.1617 | 22.5% |
| **Truncated-SVD** | **0.4390** | **0.6118** | **0.4984** | **100.0%** |
| SVD + MMR (`lambda=0.7`) | 0.3969 | 0.5472 | 0.4796 | 100.0% |

---

## Project Structure

```text
movie-recommendation-engine/
├── .github/workflows/ci.yml            # Python 3.10–3.12 matrix (Ruff, Mypy, Pytest + Coverage)
├── src/
│   ├── cli/recsys_cli.py               # `recsys-cli` (`evaluate`, `recommend`)
│   ├── pipeline/recsys_benchmark.py    # TruncatedSvdRecommender, MMR re-ranker & NDCG/MRR eval
│   └── domain_extensions/              # Ranking metrics, MMR re-ranker & cold-start blender
├── tests/test_e2e_recsys_pipeline.py   # Ranking lift, coverage & CLI tests
└── pyproject.toml
```

---

## Testing & CI Quality Gates

```bash
ruff check src/pipeline/recsys_benchmark.py src/cli/recsys_cli.py tests/test_e2e_recsys_pipeline.py
mypy src/pipeline/recsys_benchmark.py src/cli/recsys_cli.py
PYTHONPATH=. pytest --cov=src/pipeline --cov-report=term-missing tests/
```

---

## Contributing & Security

- Contribution guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- Security policy: [SECURITY.md](SECURITY.md)
- License: [MIT License](LICENSE)
