# Local GraphRAG — Evaluation Summary

**Status:** Live isolated benchmark evaluation (`2026-12-05T10:19:21.168203+00:00`).

## Coverage Against Critical Missing Metrics (Project Report Table 0)

1. **Routing Accuracy & Macro-F1:** Measured over Golden-35 (`BEIR SciFact` + `HotpotQA` + `Local Domain` + `OOS`).
2. **Answer Faithfulness & RAGAS:** Evaluated via official `ragas` in isolated `.venv_eval` plus deterministic SQuAD/HotpotQA Token-F1 and Contains-EM.
3. **Retrieval Precision@5 / Recall@5 / MRR@5 / NDCG@5:** Measured deterministically against BEIR/HotpotQA gold supporting documents.
4. **End-to-End Query Latency & Streaming:** Cold-Start separated from warm p50/p95/p99, TTFT, TPOT, per-node timings, N=3 variance, and exact tok/s.
5. **Graph Triple Extraction Quality:** Graph Entity Coverage + `audit_triples_sample.csv` (50 sampled triples).
6. **System Throughput & Concurrency:** Async `c = 1, 2, 4` load test on SSE `/api/query` + `/api/conversations`.
7. **Storage Efficiency & Deduplication:** Tiered ChromaDB + `graph.json` + SQLite footprint and 100% dedup hit verification.
8. **GPU/CPU Utilization:** Continuous `psutil` + Windows WDDM GPU Dedicated VRAM & Engine counter profiling.

## Key Snapshot

- **Measurement Mode:** `live_measurement`
- **Stages Present:** `ingest=yes, query=yes, ablation=yes, load=yes, ragas=ok`

## Generated Artifacts

- `table_7_2_parameters.md` & `table_7_2_parameters.csv`
- `table_7_3_measurements.md` & `table_7_3_measurements.csv`
