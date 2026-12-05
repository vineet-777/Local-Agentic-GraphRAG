# Table 7.3: Actual Performance Measurements

Generated UTC: `2026-12-05T10:19:21.167579+00:00` | Measurement Mode: `live_measurement`

| Section | Metric / Configuration | Measured Value |
|---|---|---|
| 7.3(a) Testbed Config | OS & Python | Windows-11-10.0.26300-SP0 / Python 3.14.0 |
| 7.3(a) Testbed Config | CPU & System RAM | AMD Ryzen 7 5800H with Radeon Graphics (8C/16T), 15.38 GB RAM |
| 7.3(a) Testbed Config | GPU Hardware | AMD Radeon(TM) Graphics (512.0 MB); AMD Radeon RX 6500M (4080.0 MB) |
| 7.3(a) Testbed Config | LLM & Embedding Models | Router=google/gemma-4-e4b; Synth=google/gemma-4-e4b; Embed=text-embedding-nomic-embed-text-v1.5 |
| 7.3(a) Testbed Config | Hyperparameters | ctx=4096, temp=0.2, top_k=5, chunk=1000/200 |
| 7.3(b) Ingestion & Storage | Total Corpus Chunks / Triples | 46 chunks / 271 triples |
| 7.3(b) Ingestion & Storage | Full Ingestion Time & Rate | 1137.22 s (2.43 chunks/min) |
| 7.3(b) Ingestion & Storage | Embedding Throughput | 12.25 chunks/s (3.76 s total) |
| 7.3(b) Ingestion & Storage | Chunk Deduplication Hit Rate | 100.00% (0 new on re-upload) |
| 7.3(b) Ingestion & Storage | 0-Text PDF Edge Case | Gracefully Skipped |
| 7.3(b) Ingestion & Storage | DB Disk Footprint | Total 1.04 MB (Chroma 0.94 MB, Graph 0.10 MB [384N/271E]) |
| 7.3(c) Latency & Streaming | Cold-Start Query #1 | TTFT 24.74 s; E2E 52.60 s; 5.06 tok/s |
| 7.3(c) Latency & Streaming | Warm E2E Latency (All 17) | p50=30.43 s, p95=56.91 s, p99=90.81 s (mean 32.19 s) |
| 7.3(c) Latency & Streaming | Streaming TTFT / TPOT / Speed | TTFT p50=10.12 s; TPOT p50=119.23 ms; 5.90 tok/s |
| 7.3(c) Latency & Streaming | Vector vs Graph Path E2E p50 | Vector p50=31.01 s; Graph p50=29.97 s |
| 7.3(c) Latency & Streaming | Per-Node Latency Breakdown (p50) | Router=2.58 s; Retrieval=0.03 s; Synthesis=25.82 s |
| 7.3(c) Latency & Streaming | Warm Variance Subset (N=3 trials) | n=4 queries x 3; Mean=23.00 s; Mean Std=2.70 s (Max Std=5.00 s) |
| 7.3(d) Retrieval & QA Quality | Router Accuracy & Macro-F1 | Acc=82.35% (14/17); Macro-F1=0.7984 |
| 7.3(d) Retrieval & QA Quality | Router 2x2 Confusion Matrix | True Vector -> (V:10, G:0); True Graph -> (V:3, G:4) |
| 7.3(d) Retrieval & QA Quality | Vector IR (BEIR/HotpotQA) | Recall@5=1.0000; Prec@5=0.2545; MRR@5=1.0000; NDCG@5=0.9815 |
| 7.3(d) Retrieval & QA Quality | Graph Entity Coverage | 0.7500 (n=4 graph queries) |
| 7.3(d) Retrieval & QA Quality | QA Accuracy (Non-OOS) | Token-F1=0.2002; Contains-EM=33.33%; Exact-EM=0.00% |
| 7.3(d) Retrieval & QA Quality | Negative OOS Refusal Rate | 100.00% (n=2) |
| 7.3(d) Retrieval & QA Quality | RAGAS Evaluation | Status=ok; Faith=0.9367, Rel=0.6806, CPrec=0.6894, CRec=0.8000 |
| 7.3(d) Retrieval & QA Quality | Human Ground-Truth Audit | Triple Prec=0.9000 (n=50); Human P@5=0.2941 (n=17) |
| 7.3(e) Ablation (6 Queries) | Vector-Only | Overall F1=0.1817 / Contains=0.5000; SciFact F1=0.2963; HotpotQA F1=0.0671; p50=24.82 s |
| 7.3(e) Ablation (6 Queries) | Graph-Only | Overall F1=0.1117 / Contains=0.1667; SciFact F1=0.2123; HotpotQA F1=0.0111; p50=34.90 s |
| 7.3(e) Ablation (6 Queries) | Auto-Routed | Overall F1=0.1917 / Contains=0.5000; SciFact F1=0.3260; HotpotQA F1=0.0575; p50=28.32 s |
| 7.3(f) Concurrent Load | Concurrency c=1 | Throughput=1.77 req/min; p50=33.73 s, p95=35.19 s; Errors=0/2; SQLite Locks=0 |
| 7.3(f) Concurrent Load | Concurrency c=2 | Throughput=1.58 req/min; p50=70.93 s, p95=83.80 s; Errors=0/4; SQLite Locks=0 |
| 7.3(f) Concurrent Load | Concurrency c=4 | Throughput=1.64 req/min; p50=86.56 s, p95=140.21 s; Errors=0/4; SQLite Locks=0 |
| 7.3(g) Resource Profile | CPU & System RAM | CPU mean=15.45% / peak=38.20%; RAM peak=15428.66 MB |
| 7.3(g) Resource Profile | Process RSS (API / LM Studio) | API=184.82 MB; LM Studio=7684.46 MB |
| 7.3(g) Resource Profile | GPU WDDM VRAM & Utilization | Peak VRAM=3877.84 MB (Delta +93.48 MB); GPU Util peak=100.00% |

## Table 7.3(b-detail): Per-Tier Ingestion Breakdown

| Tier | Artifact | Size (KB) | Pages/Sections | Chunks | Triples | Embed (s) | Graph (s) | Total (s) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| tier1_small_pdf | tier1_scifact.pdf | 13.1 | 8 | 15 | 98 | 2.8855 | 456.1335 | 459.9655 | success |
| tier2_medium_docx | Local GraphRAG - Project Report (Fast Excerpt).docx | 36.0 | 12 | 12 | 54 | 0.2992 | 207.2355 | 207.6773 | success |
| tier3_large_pdf | tier3_hotpotqa.pdf | 14.5 | 18 | 19 | 119 | 0.5716 | 468.959 | 469.5724 | success |
| edge_empty_pdf | edge_scanned_empty.pdf | 0.5 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0024 | skipped |
