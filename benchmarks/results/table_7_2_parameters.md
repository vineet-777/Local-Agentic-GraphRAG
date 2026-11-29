# Table 7.2: Performance Evaluation Parameters

Evaluation framework parameters covering routing, retrieval accuracy, generation quality, streaming latency, concurrency, and resource footprint.

| ID | Category | Parameter | Formal Definition / Scope | Target / Standard | Measurement Tool |
|---|---|---|---|---|---|
| P-01 | Query Routing | Routing Accuracy & Macro-F1 | Correctness and class-balanced F1 of classify_query ('vector' vs 'graph') against labeled Golden-35 benchmark. | >= 85% Accuracy / >= 0.85 Macro-F1 | benchmarks/metrics.py (LangGraph trace) |
| P-02 | Retrieval Quality (IR) | Recall@5, Precision@5, MRR@5, NDCG@5 | Standard BEIR/TREC rank-aware retrieval metrics on top-5 ChromaDB chunks against gold supporting document IDs. | Recall@5 >= 0.80; MRR@5 >= 0.70 | BEIR SciFact + HotpotQA gold doc_ids |
| P-03 | Graph Retrieval | Graph Entity Coverage & Triple Precision | Fraction of gold HotpotQA entities recovered in 2-hop graph triples; manual triple validity on 50 sampled edges. | >= 0.75 Entity Coverage; >= 80% Triple Precision | GraphRetriever + audit_triples_sample.csv |
| P-04 | Answer Quality (Non-LLM) | Token-F1, Contains-EM & OOS Refusal Rate | Normalized SQuAD Token-F1, answer containment, and Rule #4 abstention rate on out-of-scope queries. | OOS Refusal = 100%; Contains-EM >= 70% | SQuAD/HotpotQA normalizer |
| P-05 | Answer Quality (LLM-Judge) | RAGAS Faithfulness, Relevancy, Context Prec/Recall | Reference-grounded faithfulness, answer relevancy, and context precision/recall evaluated in isolated .venv_eval. | Faithfulness >= 0.80; Context Recall >= 0.75 | Official ragas library (.venv_eval) |
| P-06 | Streaming Latency | TTFT, TPOT, E2E p50/p95/p99 & Throughput (tok/s) | SSE Time-To-First-Token, Time-Per-Output-Token, warm latency percentiles (N=3 trials), and exact tokens/sec. | TTFT <= 3.0s; Warm p50 <= 15s | FastAPI SSE client + API usage telemetry |
| P-07 | Ingestion & Dedup | Stage Latency, Throughput & Chunk Dedup Hit Rate | Per-stage extract/chunk/embed/graph timings across size tiers plus duplicate re-upload embedding skip rate. | 100% Dedup Hit Rate; 0-text PDF skipped | core/ingest.py + core/graph_builder.py |
| P-08 | Concurrency & Reliability | Throughput (req/min), Tail Latency & SQLite Lock Rate | Async concurrent SSE /api/query + /api/conversations load at c=1, 2, 4 measuring errors and SQLite lock safety. | 0% HTTP 5xx / 0 SQLite lock errors | asyncio + httpx.AsyncClient |
| P-09 | System & Storage Footprint | CPU %, RAM, Process RSS, WDDM GPU VRAM & DB Disk Scaling | Peak/mean host & GPU WDDM dedicated VRAM utilization and ChromaDB/graph.json/SQLite storage growth. | Peak VRAM <= 4096 MB (RX 6500M budget) | psutil + Windows PDH typeperf |
