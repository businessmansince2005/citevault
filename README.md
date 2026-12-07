# citevault

## Problem Statement

Pure vector retrieval often misses exact enterprise identifiers such as `ERR_SETTLE_504` and can silently lose recall when embedding or corpus behavior changes. Citevault keeps lexical and dense retrieval over one PostgreSQL corpus, reranks candidates, verifies quoted spans against stored text, and measures retrieval behavior against a fixed labeled suite.

## Pipeline

```text
Markdown / text
      |
      v
Structure-aware chunker -> PostgreSQL document_chunks
                              | HNSW vector(384) + GIN tsvector
                              v
                   Dense top 30 + lexical top 30
                              |
                    Reciprocal Rank Fusion
                              |
                   Cross-encoder fallback top 5
                       |              |
                       | score low   +--> Refusal
                       v
                 Extractive answer
                       |
                 Verbatim span verifier
                       |
                  Cited response

120-query regime evaluation -> CI gate
```

## Ablation and Regime Results

The table values below are generated from `artifacts/eval_results.json` after running `python -m src.eval_harness --ci` against the live Compose stack.

### Overall

| Mode | Recall@5 | MRR | NDCG@10 | Citation span validity | Unanswerable refusal accuracy | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lexical | 0.456 | 0.456 | 0.456 | 59.2% | 100.0% | 28.2 | 78.4 |
| Dense | 0.956 | 0.797 | 0.837 | 80.0% | 93.3% | 24.0 | 88.9 |
| Hybrid RRF | 0.956 | 0.878 | 0.897 | 89.2% | 93.3% | 25.3 | 100.5 |
| Hybrid + Rerank | 0.967 | 0.933 | 0.942 | 91.7% | 90.0% | 38.8 | 79.2 |

### By query regime

| Regime | Mode | Recall@5 | MRR | NDCG@10 | Citation span validity | Unanswerable refusal accuracy | P50 ms | P95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Exact identifier | Lexical | 1.000 | 1.000 | 1.000 | 100.0% | N/A | 26.9 | 69.6 |
| Exact identifier | Dense | 1.000 | 0.819 | 0.864 | 72.5% | N/A | 35.0 | 88.3 |
| Exact identifier | Hybrid RRF | 1.000 | 1.000 | 1.000 | 100.0% | N/A | 34.3 | 90.8 |
| Exact identifier | Hybrid + Rerank | 1.000 | 1.000 | 1.000 | 100.0% | N/A | 28.7 | 126.3 |
| Conceptual paraphrase | Lexical | 0.020 | 0.020 | 0.020 | 2.0% | N/A | 33.5 | 79.3 |
| Conceptual paraphrase | Dense | 0.920 | 0.780 | 0.815 | 74.0% | N/A | 20.4 | 91.9 |
| Conceptual paraphrase | Hybrid RRF | 0.920 | 0.780 | 0.815 | 74.0% | N/A | 24.1 | 122.5 |
| Conceptual paraphrase | Hybrid + Rerank | 0.940 | 0.880 | 0.895 | 80.0% | N/A | 42.6 | 54.7 |
| Unanswerable trap | Lexical | N/A | N/A | N/A | 100.0% | 100.0% | 24.6 | 61.4 |
| Unanswerable trap | Dense | N/A | N/A | N/A | 100.0% | 93.3% | 23.0 | 84.2 |
| Unanswerable trap | Hybrid RRF | N/A | N/A | N/A | 100.0% | 93.3% | 23.4 | 103.1 |
| Unanswerable trap | Hybrid + Rerank | N/A | N/A | N/A | 100.0% | 90.0% | 36.0 | 45.4 |

## Design Trade-offs & Rejected Alternatives

- One PostgreSQL cluster keeps chunk metadata, full-text indexes, and vector indexes transactionally aligned. Separate vector and search clusters add operational drift and cross-store consistency work.
- RRF combines candidate ranks without assuming `ts_rank_cd` and cosine distance share a score scale. Min-max blending changes behavior with each candidate set.
- The offline reranker uses lexical-semantic token interactions and identifier matches, avoiding a model download. It will miss paraphrases outside its synonym map compared with a trained cross-encoder.
- Deterministic span verification is fast and auditable. An LLM judge adds latency and can still approve unsupported text.

## Known Limitations & Failure Modes

- Multi-hop questions spanning four or more documents are not synthesized.
- Hashed 384-dimensional vectors can collide, and deterministic synonym expansion does not capture all semantic relations. Negation may rank a passage that states the opposite policy.
- The confidence threshold is calibrated on this static set. New document types and query distributions can shift its refusal behavior.
- Gold labels can drift as policies change; update corpus and labels together and review CI metric changes.
- Extractive answers quote the best matching sentence and do not reconcile contradictory policies. Ollama synthesis is optional and still uses extracted source spans for citations.

## Quickstart

1. `docker compose up -d --build`
2. `pytest`
3. `python -m src.eval_harness --ci`

Compose publishes the API on `http://localhost:8001` and PostgreSQL on port `5433` to avoid conflicts with services already running on the default ports. The evaluation harness uses port 8001 by default. The API starts with 25 sample internal operations documents. Ingest Markdown or plain text with `POST /v1/documents/ingest`; query with `POST /v1/query` and select a retrieval mode.


## Search console

The API root serves a responsive search console for grounded questions, retrieval mode and metadata filters, passage inspection, and Markdown ingestion. It reads the API directly; displayed citations come from the query response and retain the span verifier result. For a separately hosted console, configure `CORS_ORIGINS` with its exact origin. The UI and API can share one origin without CORS.
