"""Staged, isolated benchmarking and evaluation CLI for Local GraphRAG."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, UTC
from pathlib import Path

import httpx

from benchmarks.metrics import (
    compute_graph_entity_coverage,
    compute_router_metrics,
    contains_match,
    evaluate_ir_batch,
    exact_match,
    is_refusal_response,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    summarize_distribution,
    token_f1,
)
from benchmarks.profiler import (
    SystemProfiler,
    collect_hardware_manifest,
    measure_storage,
)

BENCH_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = BENCH_ROOT.parent
DEFAULT_DB_DIR = PROJECT_ROOT / "db_bench"
DEFAULT_DATASETS_DIR = BENCH_ROOT / "datasets"
DEFAULT_RESULTS_DIR = BENCH_ROOT / "results"
DEFAULT_SERVER_PORT = 8001


def _configure_isolated_env(db_dir: Path) -> Path:
    """Point core.config paths exclusively at isolated benchmark directories before importing core/api."""
    db_dir = Path(db_dir).resolve()
    uploads_dir = db_dir / "uploads_tmp"
    db_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    os.environ["GRAPHRAG_DB_DIR"] = str(db_dir)
    os.environ["GRAPHRAG_UPLOADS_DIR"] = str(uploads_dir)
    return uploads_dir


class _BenchmarkServer:
    """Manages an isolated uvicorn api.server:app subprocess on a benchmark port."""

    def __init__(self, db_dir: Path, port: int = DEFAULT_SERVER_PORT, startup_timeout: float = 45.0):
        self.db_dir = Path(db_dir).resolve()
        self.uploads_dir = self.db_dir / "uploads_tmp"
        self.log_path = self.db_dir / "bench_server.log"
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.startup_timeout = startup_timeout
        self._proc: subprocess.Popen | None = None
        self._log_fh = None

    def __enter__(self) -> _BenchmarkServer:
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["GRAPHRAG_DB_DIR"] = str(self.db_dir)
        env["GRAPHRAG_UPLOADS_DIR"] = str(self.uploads_dir)
        env["PYTHONUNBUFFERED"] = "1"

        # Write server logs to a file rather than an undrained PIPE to prevent OS pipe deadlock under load.
        self._log_fh = open(self.log_path, "w", encoding="utf-8", errors="replace")
        self._proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "api.server:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
            ],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )

        deadline = time.time() + self.startup_timeout
        last_err = None
        with httpx.Client(timeout=5.0) as client:
            while time.time() < deadline:
                if self._proc.poll() is not None:
                    if self._log_fh:
                        self._log_fh.flush()
                        self._log_fh.close()
                        self._log_fh = None
                    out = self.log_path.read_text(encoding="utf-8", errors="replace") if self.log_path.exists() else ""
                    raise RuntimeError(
                        f"Benchmark API server exited prematurely (code {self._proc.returncode}):\n{out[-1500:]}"
                    )
                try:
                    resp = client.get(f"{self.base_url}/api/health")
                    if resp.status_code == 200:
                        data = resp.json()
                        lm = data.get("lm_studio", {})
                        if not lm.get("running"):
                            raise RuntimeError(
                                "LM Studio is not running at http://localhost:1234/v1. "
                                "Start LM Studio with Gemma 4 E4B and nomic-embed-text-v1.5 before running live stages."
                            )
                        if not (lm.get("llm_ready") and lm.get("embed_ready")):
                            raise RuntimeError(
                                f"LM Studio is running but required models are not loaded "
                                f"(llm_ready={lm.get('llm_ready')}, embed_ready={lm.get('embed_ready')}, "
                                f"available={lm.get('models_available')})."
                            )
                        if not data.get("database", {}).get("ready"):
                            raise RuntimeError(
                                f"Isolated benchmark DB at {self.db_dir} is empty. Run --stage ingest first."
                            )
                        return self
                except RuntimeError:
                    self.__exit__(None, None, None)
                    raise
                except Exception as exc:
                    last_err = exc
                time.sleep(0.6)

        self.__exit__(None, None, None)
        raise TimeoutError(f"Benchmark API server did not become healthy within {self.startup_timeout}s ({last_err}).")

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.flush()
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None


def _ensure_bench_token(client: httpx.Client, base_url: str, email: str, name: str = "Bench User") -> str:
    """Create or sign in a benchmark user against isolated auth.sqlite3 and return a bearer token."""
    password = "BenchPassword!2026"
    resp = client.post(
        f"{base_url}/api/auth/signup",
        json={"name": name, "email": email, "password": password},
    )
    if resp.status_code == 201:
        return resp.json()["access_token"]
    resp = client.post(
        f"{base_url}/api/auth/signin",
        json={"email": email, "password": password},
    )
    resp.raise_for_status()
    return resp.json()["access_token"]


def _parse_sse_stream_sync(
    client: httpx.Client,
    base_url: str,
    token: str,
    query: str,
    force_route: str = "auto",
    conversation_id: str | None = None,
) -> dict:
    """Execute POST /api/query with SSE streaming and capture exact TTFT, E2E latency, and tokens."""
    t0 = time.perf_counter()
    ttft_sec: float | None = None
    token_events = 0
    text_parts: list[str] = []
    complete_payload: dict | None = None

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "text/event-stream",
    }
    body = {"query": query, "force_route": force_route}
    if conversation_id is not None:
        body["conversation_id"] = conversation_id

    with client.stream("POST", f"{base_url}/api/query", json=body, headers=headers, timeout=180.0) as resp:
        resp.raise_for_status()
        event_name = "message"
        data_lines: list[str] = []

        for raw_line in resp.iter_lines():
            line = raw_line.rstrip("\r\n")
            if line == "":
                if data_lines:
                    raw_data = "\n".join(data_lines)
                    payload = json.loads(raw_data)
                    if event_name == "token":
                        if ttft_sec is None:
                            ttft_sec = time.perf_counter() - t0
                        token_events += 1
                        if isinstance(payload, dict):
                            text_parts.append(str(payload.get("text", "")))
                    elif event_name == "complete":
                        complete_payload = payload if isinstance(payload, dict) else {}
                    elif event_name == "error":
                        raise RuntimeError(f"SSE query error event: {payload}")
                    event_name = "message"
                    data_lines = []
                continue

            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())

    e2e_sec = time.perf_counter() - t0
    if complete_payload is None:
        raise RuntimeError("SSE stream closed without a 'complete' event.")

    answer = "".join(text_parts).strip()
    trace = complete_payload.get("reasoning_trace", [])
    route = complete_payload.get("route", "unknown")

    gen_step = next((s for s in trace if s.get("step") == "generate_answer"), {})
    gen_latency = float(gen_step.get("latency_sec") or 0.0)
    prompt_tokens = gen_step.get("prompt_tokens")
    completion_tokens = gen_step.get("completion_tokens")

    if completion_tokens is not None and completion_tokens > 0:
        token_count = int(completion_tokens)
        token_source = "api_usage"
    else:
        token_count = max(token_events, len(answer.split()))
        token_source = "sse_chunk_estimate"

    effective_gen = gen_latency if gen_latency > 0 else max(e2e_sec, 0.01)
    tokens_per_sec = token_count / effective_gen if token_count > 0 else 0.0

    if ttft_sec is None:
        ttft_sec = e2e_sec

    decode_window = max(e2e_sec - ttft_sec, 0.0)
    tpot_ms = (decode_window * 1000.0 / max(token_count - 1, 1)) if token_count > 1 else 0.0

    return {
        "response": answer,
        "route": route,
        "reasoning_trace": trace,
        "conversation_id": complete_payload.get("conversation_id"),
        "ttft_sec": round(ttft_sec, 4),
        "e2e_latency_sec": round(e2e_sec, 4),
        "gen_latency_sec": round(gen_latency, 4),
        "stream_token_events": token_events,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "effective_output_tokens": token_count,
        "token_source": token_source,
        "tokens_per_sec": round(tokens_per_sec, 2),
        "tpot_ms": round(tpot_ms, 2),
    }


def _build_chroma_chunk_index(db_dir: Path) -> dict[tuple[str, str, str], str]:
    """Read persisted ChromaDB chunks directly (read-only) to recover full chunk text post-query."""
    chroma_dir = Path(db_dir) / "chromadb"
    if not chroma_dir.exists():
        return {}
    try:
        import chromadb
        from chromadb.api.shared_system_client import SharedSystemClient
        from core.config import CHROMA_COLLECTION

        client = chromadb.PersistentClient(path=str(chroma_dir))
        try:
            col = client.get_collection(CHROMA_COLLECTION)
            data = col.get(include=["documents", "metadatas"])
            index: dict[tuple[str, str, str], str] = {}
            for doc_text, meta in zip(data.get("documents", []), data.get("metadatas", []), strict=False):
                if not doc_text or not isinstance(meta, dict):
                    continue
                src = str(meta.get("source", "Unknown"))
                page = str(meta.get("page", "?"))
                prefix = doc_text[:100]
                index[(src, page, prefix)] = doc_text
            return index
        finally:
            if hasattr(client, "_system"):
                try:
                    client._system.stop()
                except Exception:
                    pass
            SharedSystemClient.clear_system_cache()
    except Exception:
        return {}


def _resolve_retrieved_evidence(
    query_text: str,
    trace: list[dict],
    manifest: dict,
    chunk_index: dict[tuple[str, str, str], str],
) -> tuple[list[str], list[str], list[dict]]:
    """Map reasoning trace retrieval entries to doc_ids, full context passages, and triples."""
    page_lookup = manifest.get("page_lookup", {})
    docx_doc_ids = manifest.get("docx_source_doc_id", {})

    retrieved_doc_ids: list[str] = []
    retrieved_contexts: list[str] = []
    retrieved_triples: list[dict] = []

    vec_step = next((s for s in trace if s.get("step") == "retrieve_vector"), None)
    if vec_step:
        for src_info in vec_step.get("sources", []):
            src_name = str(src_info.get("source", "Unknown"))
            page_str = str(src_info.get("page", "?"))
            preview = str(src_info.get("preview", ""))
            preview_clean = preview[:-3] if (len(preview) == 153 and preview.endswith("...")) else preview

            doc_id = src_name
            if src_name in page_lookup and page_str in page_lookup[src_name]:
                doc_id = page_lookup[src_name][page_str]["doc_id"]
            elif src_name in docx_doc_ids:
                doc_id = docx_doc_ids[src_name]
            retrieved_doc_ids.append(doc_id)

            full_text = chunk_index.get((src_name, page_str, preview_clean[:100]))
            if not full_text:
                # Fallback prefix scan across same source
                for (c_src, _, _c_pref), c_doc in chunk_index.items():
                    if c_src == src_name and preview_clean[:60] and preview_clean[:60] in c_doc:
                        full_text = c_doc
                        break
            retrieved_contexts.append(full_text or preview_clean)

    graph_step = next((s for s in trace if s.get("step") == "retrieve_graph"), None)
    if graph_step:
        triples = list(graph_step.get("triples", []))
        if int(graph_step.get("num_triples", 0)) > len(triples):
            try:
                from core.retrievers import GraphRetriever

                triples = GraphRetriever().query(query_text)
            except Exception:
                pass
        retrieved_triples = triples
        for tr in triples:
            retrieved_contexts.append(
                f"{tr.get('source', '')} --({tr.get('relation', '')})--> {tr.get('target', '')}"
            )

    return retrieved_doc_ids, retrieved_contexts, retrieved_triples


def _score_query_record(q_meta: dict, run_res: dict, manifest: dict, chunk_index: dict) -> dict:
    """Attach deterministic IR, Graph Entity Coverage, and QA metrics to a single query run."""
    doc_ids, contexts, triples = _resolve_retrieved_evidence(
        q_meta["query"], run_res["reasoning_trace"], manifest, chunk_index
    )
    gold_ids = q_meta.get("gold_doc_ids", [])
    gold_titles = q_meta.get("gold_titles", [])
    answer = run_res["response"]
    expected = q_meta.get("expected_answer", "")
    is_oos = bool(q_meta.get("is_negative_oos", False))

    used_vector = any(s.get("step") == "retrieve_vector" for s in run_res["reasoning_trace"])
    used_graph = any(s.get("step") == "retrieve_graph" for s in run_res["reasoning_trace"])

    ir_scores = {}
    if used_vector and gold_ids:
        ir_scores = {
            "recall_at_5": round(recall_at_k(doc_ids, gold_ids, k=5), 4),
            "precision_at_5": round(precision_at_k(doc_ids, gold_ids, k=5), 4),
            "mrr_at_5": round(mrr_at_k(doc_ids, gold_ids, k=5), 4),
            "ndcg_at_5": round(ndcg_at_k(doc_ids, gold_ids, k=5), 4),
        }

    graph_cov = (
        compute_graph_entity_coverage(triples, gold_titles)
        if (used_graph and gold_titles)
        else None
    )

    if is_oos:
        refusal_ok = is_refusal_response(answer)
        qa_scores = {
            "token_f1": None,
            "exact_match": None,
            "contains_match": None,
            "refusal_correct": refusal_ok,
        }
    else:
        qa_scores = {
            "token_f1": round(token_f1(answer, expected), 4),
            "exact_match": round(exact_match(answer, expected), 4),
            "contains_match": round(contains_match(answer, expected), 4),
            "refusal_correct": None,
        }

    cls_step = next((s for s in run_res["reasoning_trace"] if s.get("step") == "classify_query"), {})
    ret_step = next(
        (s for s in run_res["reasoning_trace"] if s.get("step") in ("retrieve_vector", "retrieve_graph")),
        {},
    )

    return {
        "id": q_meta["id"],
        "query": q_meta["query"],
        "dataset": q_meta["dataset"],
        "query_type": q_meta["query_type"],
        "expected_route": q_meta["expected_route"],
        "actual_route": run_res["route"],
        "route_correct": run_res["route"] == q_meta["expected_route"],
        "route_latency_sec": float(cls_step.get("latency_sec") or 0.0),
        "retrieval_latency_sec": float(ret_step.get("latency_sec") or 0.0),
        "gen_latency_sec": run_res["gen_latency_sec"],
        "ttft_sec": run_res["ttft_sec"],
        "e2e_latency_sec": run_res["e2e_latency_sec"],
        "tpot_ms": run_res["tpot_ms"],
        "tokens_per_sec": run_res["tokens_per_sec"],
        "prompt_tokens": run_res["prompt_tokens"],
        "completion_tokens": run_res["completion_tokens"],
        "effective_output_tokens": run_res["effective_output_tokens"],
        "token_source": run_res["token_source"],
        "expected_answer": expected,
        "response": answer,
        "is_negative_oos": is_oos,
        "ablation": bool(q_meta.get("ablation", False)),
        "gold_doc_ids": gold_ids,
        "gold_titles": gold_titles,
        "retrieved_doc_ids": doc_ids,
        "retrieved_contexts": contexts,
        "retrieved_triples": triples[:10],
        "ir_scores": ir_scores,
        "graph_entity_coverage": graph_cov,
        **qa_scores,
    }


def stage_prepare(
    datasets_dir: Path,
    db_dir: Path,
    force_refresh: bool = False,
    preset: str = "standard",
) -> dict:
    from benchmarks.prepare_corpus import prepare_benchmark_corpus

    return prepare_benchmark_corpus(
        corpus_dir=db_dir / "corpus",
        datasets_dir=datasets_dir,
        force_refresh=force_refresh,
        preset=preset,
    )


def stage_ingest(datasets_dir: Path, db_dir: Path, results_dir: Path) -> dict:
    _configure_isolated_env(db_dir)

    from core.config import is_lm_studio_running
    from core.graph_builder import build_graph_from_chunks
    from core.ingest import chunk_documents, embed_chunks, extract_text

    lm_status = is_lm_studio_running()
    if not lm_status.get("running"):
        raise RuntimeError(
            "LM Studio is not running at http://localhost:1234/v1. "
            "Please start LM Studio before running --stage ingest."
        )
    if not (lm_status.get("llm_ready") and lm_status.get("embed_ready")):
        raise RuntimeError(
            f"LM Studio is running but required models are not loaded "
            f"(llm_ready={lm_status.get('llm_ready')}, embed_ready={lm_status.get('embed_ready')}, "
            f"available={lm_status.get('models_available')})."
        )

    manifest_path = datasets_dir / "corpus_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}. Run --stage prepare first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Reset isolated DB outputs cleanly while preserving db_bench/corpus/
    try:
        from chromadb.api.shared_system_client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
    except Exception:
        pass
    for target in (db_dir / "chromadb", db_dir / "graph.json", db_dir / "auth.sqlite3"):
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.exists():
            target.unlink()
    (db_dir / "chromadb").mkdir(parents=True, exist_ok=True)

    storage_baseline = measure_storage(db_dir)
    tier_results: list[dict] = []
    tier2_chunks = []

    with SystemProfiler(interval_sec=1.5) as profiler:
        for tier in manifest.get("tiers", []):
            file_path = Path(tier["path"])
            t_start = time.perf_counter()

            t0 = time.perf_counter()
            docs = extract_text(file_path)
            extract_sec = round(time.perf_counter() - t0, 4)

            if not docs:
                tier_results.append(
                    {
                        "tier": tier["tier"],
                        "file": file_path.name,
                        "file_bytes": file_path.stat().st_size,
                        "status": "skipped",
                        "pages_extracted": 0,
                        "chunks_created": 0,
                        "chunks_embedded": 0,
                        "triples_extracted": 0,
                        "nodes_added": 0,
                        "edges_added": 0,
                        "extract_sec": extract_sec,
                        "chunk_sec": 0.0,
                        "embed_sec": 0.0,
                        "graph_sec": 0.0,
                        "total_sec": round(time.perf_counter() - t_start, 4),
                        "storage_after": measure_storage(db_dir),
                    }
                )
                continue

            t1 = time.perf_counter()
            chunks = chunk_documents(docs)
            chunk_sec = round(time.perf_counter() - t1, 4)

            if tier["tier"] == "tier2_medium_docx":
                tier2_chunks = chunks

            t2 = time.perf_counter()
            new_embedded = embed_chunks(chunks)
            embed_sec = round(time.perf_counter() - t2, 4)
            print(f"[ingest] {tier['tier']} ({file_path.name}): {len(chunks)} chunks embedded in {embed_sec}s; building graph...", flush=True)

            t3 = time.perf_counter()
            graph_stats = build_graph_from_chunks(chunks, file_path.name)
            graph_sec = round(time.perf_counter() - t3, 4)
            print(f"[ingest] {tier['tier']} graph done in {graph_sec}s: {graph_stats.get('triples_extracted', 0)} triples", flush=True)

            tier_results.append(
                {
                    "tier": tier["tier"],
                    "file": file_path.name,
                    "file_bytes": file_path.stat().st_size,
                    "status": "success",
                    "pages_extracted": len(docs),
                    "chunks_created": len(chunks),
                    "chunks_embedded": new_embedded,
                    "triples_extracted": graph_stats.get("triples_extracted", 0),
                    "nodes_added": graph_stats.get("nodes_added", 0),
                    "edges_added": graph_stats.get("edges_added", 0),
                    "extract_sec": extract_sec,
                    "chunk_sec": chunk_sec,
                    "embed_sec": embed_sec,
                    "graph_sec": graph_sec,
                    "total_sec": round(time.perf_counter() - t_start, 4),
                    "storage_after": measure_storage(db_dir),
                }
            )

        # Deduplication verification on Tier 2 re-upload
        dedup_info = {
            "file": str(manifest.get("tiers", [{}])[1].get("file", "Local GraphRAG - Project Report.docx"))
            if len(manifest.get("tiers", [])) > 1
            else "Local GraphRAG - Project Report.docx",
            "chunks_submitted": len(tier2_chunks),
            "new_chunks_added": 0,
            "dedup_hit_rate_pct": 0.0,
            "dedup_check_sec": 0.0,
        }
        if tier2_chunks:
            td = time.perf_counter()
            dup_new = embed_chunks(tier2_chunks)
            dedup_sec = round(time.perf_counter() - td, 4)
            dedup_info["new_chunks_added"] = dup_new
            dedup_info["dedup_hit_rate_pct"] = round(
                ((len(tier2_chunks) - dup_new) / len(tier2_chunks)) * 100.0, 2
            )
            dedup_info["dedup_check_sec"] = dedup_sec

    profiler_summary = profiler.summarize()
    storage_final = measure_storage(db_dir)

    total_chunks = sum(t["chunks_created"] for t in tier_results)
    total_time = sum(t["total_sec"] for t in tier_results)
    total_embed_sec = sum(t["embed_sec"] for t in tier_results)
    total_graph_sec = sum(t["graph_sec"] for t in tier_results)

    output = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "hardware": collect_hardware_manifest(),
        "storage_baseline": storage_baseline,
        "storage_final": storage_final,
        "tiers": tier_results,
        "deduplication": dedup_info,
        "edge_case_empty_pdf_skipped": any(
            t["tier"] == "edge_empty_pdf" and t["status"] == "skipped" for t in tier_results
        ),
        "totals": {
            "total_chunks": total_chunks,
            "total_triples": sum(t["triples_extracted"] for t in tier_results),
            "total_ingest_sec": round(total_time, 2),
            "total_embed_sec": round(total_embed_sec, 2),
            "total_graph_sec": round(total_graph_sec, 2),
            "chunks_per_sec_embed": round(total_chunks / max(total_embed_sec, 0.01), 2),
            "chunks_per_min_full": round((total_chunks * 60.0) / max(total_time, 0.01), 2),
        },
        "profiler": profiler_summary,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "ingest_metrics.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def stage_query(datasets_dir: Path, db_dir: Path, results_dir: Path, port: int = DEFAULT_SERVER_PORT) -> dict:
    _configure_isolated_env(db_dir)
    golden = json.loads((datasets_dir / "golden_35.json").read_text(encoding="utf-8"))
    manifest = json.loads((datasets_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    chunk_index = _build_chroma_chunk_index(db_dir)

    with _BenchmarkServer(db_dir, port=port) as srv:
        with httpx.Client(timeout=180.0) as client:
            token = _ensure_bench_token(client, srv.base_url, "bench_query@example.com")

            with SystemProfiler(interval_sec=1.5) as profiler:
                # 2 Warm-ups (record Cold-Start separately)
                warmup_vec = next((q for q in golden if q.get("expected_route") == "vector"), golden[0])
                warmup_graph = next((q for q in golden if q.get("expected_route") == "graph"), golden[-1])
                cold_run = _parse_sse_stream_sync(client, srv.base_url, token, warmup_vec["query"])
                if warmup_graph["id"] != warmup_vec["id"]:
                    _parse_sse_stream_sync(client, srv.base_url, token, warmup_graph["query"])

                scored_queries: list[dict] = []
                for idx_q, q_meta in enumerate(golden, 1):
                    run_res = _parse_sse_stream_sync(client, srv.base_url, token, q_meta["query"])
                    rec = _score_query_record(q_meta, run_res, manifest, chunk_index)
                    scored_queries.append(rec)
                    print(
                        f"[query] {idx_q}/{len(golden)} {q_meta['id']} route={rec['actual_route']} "
                        f"(exp={rec['expected_route']}) e2e={rec['e2e_latency_sec']}s",
                        flush=True,
                    )

                # N=3 repeated warm trials on balanced variance subset (2+2 in fast mode, 5+5 in standard mode)
                sf_ids = [q["id"] for q in golden if q["dataset"] == "scifact"]
                hp_ids = [q["id"] for q in golden if q["dataset"] == "hotpotqa"]
                var_cap = 2 if (manifest.get("preset") == "fast" or len(golden) <= 20) else 5
                var_id_set = set(sf_ids[:var_cap] + hp_ids[:var_cap])
                variance_subset = [q for q in golden if q["id"] in var_id_set]
                variance_trials: list[dict] = []
                by_id = {r["id"]: r for r in scored_queries}
                for q_meta in variance_subset:
                    latencies = [by_id[q_meta["id"]]["e2e_latency_sec"]]
                    for _ in range(2):
                        rep = _parse_sse_stream_sync(client, srv.base_url, token, q_meta["query"])
                        latencies.append(rep["e2e_latency_sec"])
                    dist = summarize_distribution(latencies)
                    variance_trials.append(
                        {
                            "id": q_meta["id"],
                            "dataset": q_meta["dataset"],
                            "trials_sec": latencies,
                            "mean_sec": dist["mean"],
                            "std_sec": dist["std"],
                        }
                    )

            profiler_summary = profiler.summarize()

    y_true = [q["expected_route"] for q in scored_queries]
    y_pred = [q["actual_route"] for q in scored_queries]
    router_metrics = compute_router_metrics(y_true, y_pred)

    vec_ir_records = [q for q in scored_queries if q.get("ir_scores")]
    vec_ir_summary = evaluate_ir_batch(vec_ir_records, k=5)

    graph_cov_vals = [
        q["graph_entity_coverage"]
        for q in scored_queries
        if q.get("graph_entity_coverage") is not None
    ]
    graph_cov_mean = round(sum(graph_cov_vals) / len(graph_cov_vals), 4) if graph_cov_vals else 0.0

    non_oos = [q for q in scored_queries if not q["is_negative_oos"]]
    oos_rows = [q for q in scored_queries if q["is_negative_oos"]]
    refusal_rate = (
        round(sum(1 for r in oos_rows if r["refusal_correct"]) / len(oos_rows), 4)
        if oos_rows
        else 0.0
    )

    qa_summary = {
        "count_non_oos": len(non_oos),
        "token_f1_mean": round(sum(q["token_f1"] for q in non_oos) / max(len(non_oos), 1), 4),
        "exact_match_mean": round(sum(q["exact_match"] for q in non_oos) / max(len(non_oos), 1), 4),
        "contains_match_mean": round(sum(q["contains_match"] for q in non_oos) / max(len(non_oos), 1), 4),
        "oos_count": len(oos_rows),
        "oos_refusal_rate": refusal_rate,
    }

    vec_rows = [q for q in scored_queries if q["actual_route"] == "vector"]
    graph_rows = [q for q in scored_queries if q["actual_route"] == "graph"]

    variance_summary = {
        "count": len(variance_trials),
        "trials_per_query": 3,
        "mean_of_means_sec": round(
            sum(t["mean_sec"] for t in variance_trials) / len(variance_trials), 3
        ) if variance_trials else 0.0,
        "mean_of_stds_sec": round(
            sum(t["std_sec"] for t in variance_trials) / len(variance_trials), 3
        ) if variance_trials else 0.0,
        "max_std_sec": round(max((t["std_sec"] for t in variance_trials), default=0.0), 3),
    }

    latency_summary = {
        "cold_start": {
            "ttft_sec": cold_run["ttft_sec"],
            "e2e_latency_sec": cold_run["e2e_latency_sec"],
            "tokens_per_sec": cold_run["tokens_per_sec"],
        },
        "warm_all_e2e_sec": summarize_distribution([q["e2e_latency_sec"] for q in scored_queries]),
        "warm_all_ttft_sec": summarize_distribution([q["ttft_sec"] for q in scored_queries]),
        "warm_all_tpot_ms": summarize_distribution([q["tpot_ms"] for q in scored_queries]),
        "warm_all_tokens_per_sec": summarize_distribution([q["tokens_per_sec"] for q in scored_queries]),
        "vector_path_e2e_sec": summarize_distribution([q["e2e_latency_sec"] for q in vec_rows]),
        "graph_path_e2e_sec": summarize_distribution([q["e2e_latency_sec"] for q in graph_rows]),
        "router_node_sec": summarize_distribution([q["route_latency_sec"] for q in scored_queries]),
        "retrieval_node_sec": summarize_distribution([q["retrieval_latency_sec"] for q in scored_queries]),
        "generation_node_sec": summarize_distribution([q["gen_latency_sec"] for q in scored_queries]),
        "variance_subset_summary": variance_summary,
    }

    output = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "hardware": collect_hardware_manifest(),
        "num_queries": len(scored_queries),
        "router_metrics": router_metrics,
        "vector_ir_metrics": vec_ir_summary,
        "graph_entity_coverage": {
            "count": len(graph_cov_vals),
            "mean_entity_coverage": graph_cov_mean,
        },
        "qa_metrics": qa_summary,
        "latency_summary": latency_summary,
        "variance_subset_n3": variance_trials,
        "profiler": profiler_summary,
        "queries": scored_queries,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "query_metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def stage_ablation(datasets_dir: Path, db_dir: Path, results_dir: Path, port: int = DEFAULT_SERVER_PORT) -> dict:
    _configure_isolated_env(db_dir)
    golden = json.loads((datasets_dir / "golden_35.json").read_text(encoding="utf-8"))
    manifest = json.loads((datasets_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    chunk_index = _build_chroma_chunk_index(db_dir)

    ablation_qs = [q for q in golden if q.get("ablation")]
    auto_by_id: dict[str, dict] = {}
    qm_path = results_dir / "query_metrics.json"
    if qm_path.exists():
        qm_data = json.loads(qm_path.read_text(encoding="utf-8"))
        auto_by_id = {q["id"]: q for q in qm_data.get("queries", [])}

    runs_by_mode: dict[str, list[dict]] = {"vector": [], "graph": [], "auto": []}

    with _BenchmarkServer(db_dir, port=port) as srv:
        with httpx.Client(timeout=180.0) as client:
            token = _ensure_bench_token(client, srv.base_url, "bench_ablation@example.com")

            if not auto_by_id and ablation_qs:
                # Untimed warmup on a fresh server so the first ablation trial avoids cold-start skew
                _parse_sse_stream_sync(client, srv.base_url, token, ablation_qs[0]["query"], force_route="vector")

            for idx_ab, q_meta in enumerate(ablation_qs, 1):
                for mode in ("vector", "graph"):
                    res = _parse_sse_stream_sync(
                        client, srv.base_url, token, q_meta["query"], force_route=mode
                    )
                    runs_by_mode[mode].append(_score_query_record(q_meta, res, manifest, chunk_index))
                    print(f"[ablation] {idx_ab}/{len(ablation_qs)} {q_meta['id']} mode={mode} e2e={res['e2e_latency_sec']}s", flush=True)

                if q_meta["id"] in auto_by_id:
                    runs_by_mode["auto"].append(auto_by_id[q_meta["id"]])
                else:
                    res = _parse_sse_stream_sync(
                        client, srv.base_url, token, q_meta["query"], force_route="auto"
                    )
                    runs_by_mode["auto"].append(_score_query_record(q_meta, res, manifest, chunk_index))

    def _summarize_mode(rows: list[dict]) -> dict:
        factual = [r for r in rows if r["dataset"] == "scifact"]
        multihop = [r for r in rows if r["dataset"] == "hotpotqa"]
        return {
            "count": len(rows),
            "overall": {
                "token_f1_mean": round(sum(r["token_f1"] or 0.0 for r in rows) / max(len(rows), 1), 4),
                "contains_match_mean": round(sum(r["contains_match"] or 0.0 for r in rows) / max(len(rows), 1), 4),
                "ir_vector": evaluate_ir_batch(rows, k=5),
                "e2e_p50_sec": summarize_distribution([r["e2e_latency_sec"] for r in rows])["p50"],
                "e2e_mean_sec": summarize_distribution([r["e2e_latency_sec"] for r in rows])["mean"],
            },
            "factual_scifact": {
                "count": len(factual),
                "token_f1_mean": round(sum(r["token_f1"] or 0.0 for r in factual) / max(len(factual), 1), 4),
                "contains_match_mean": round(sum(r["contains_match"] or 0.0 for r in factual) / max(len(factual), 1), 4),
                "ir_vector": evaluate_ir_batch(factual, k=5),
            },
            "multihop_hotpotqa": {
                "count": len(multihop),
                "token_f1_mean": round(sum(r["token_f1"] or 0.0 for r in multihop) / max(len(multihop), 1), 4),
                "contains_match_mean": round(sum(r["contains_match"] or 0.0 for r in multihop) / max(len(multihop), 1), 4),
                "ir_vector": evaluate_ir_batch(multihop, k=5),
                "graph_entity_coverage_mean": round(
                    sum(r["graph_entity_coverage"] or 0.0 for r in multihop if r.get("graph_entity_coverage") is not None)
                    / max(sum(1 for r in multihop if r.get("graph_entity_coverage") is not None), 1),
                    4,
                ),
            },
        }

    output = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "num_paired_queries": len(ablation_qs),
        "summary": {mode: _summarize_mode(rows) for mode, rows in runs_by_mode.items()},
        "runs": runs_by_mode,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "ablation_metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


async def _run_concurrent_load_level(
    base_url: str,
    tokens: list[str],
    queries: list[str],
    concurrency: int,
    requests_per_user: int,
) -> dict:
    """Drive concurrent SSE /api/query + /api/conversations requests via asyncio."""
    latencies: list[float] = []
    http_errors = 0
    conv_errors = 0
    query_errors = 0
    sqlite_lock_errors = 0
    success_count = 0

    async def _worker(user_idx: int, client: httpx.AsyncClient) -> None:
        nonlocal http_errors, conv_errors, query_errors, sqlite_lock_errors, success_count
        token = tokens[user_idx % len(tokens)]
        headers = {"Authorization": f"Bearer {token}"}

        for step in range(requests_per_user):
            q = queries[(user_idx * requests_per_user + step) % len(queries)]
            t0 = time.perf_counter()
            conv_failed = False
            query_failed = False
            got_complete = False
            try:
                # 1. Hit /api/conversations (SQLite read concurrency check)
                conv_resp = await client.get(f"{base_url}/api/conversations", headers=headers, timeout=30.0)
                if conv_resp.status_code >= 400:
                    conv_failed = True
                    conv_errors += 1
                    if "locked" in conv_resp.text.lower():
                        sqlite_lock_errors += 1

                # 2. Stream /api/query SSE
                sse_headers = {**headers, "Accept": "text/event-stream"}
                async with client.stream(
                    "POST",
                    f"{base_url}/api/query",
                    json={"query": q, "force_route": "auto"},
                    headers=sse_headers,
                    timeout=180.0,
                ) as resp:
                    if resp.status_code >= 400:
                        query_failed = True
                        query_errors += 1
                        body_txt = (await resp.aread()).decode("utf-8", errors="ignore")
                        if "locked" in body_txt.lower() or "database is locked" in body_txt.lower():
                            sqlite_lock_errors += 1
                    else:
                        event_name = "message"
                        data_lines: list[str] = []
                        async for raw_line in resp.aiter_lines():
                            line = raw_line.rstrip("\r\n")
                            if line.startswith("event:"):
                                event_name = line.split(":", 1)[1].strip()
                            elif line.startswith("data:"):
                                data_lines.append(line.split(":", 1)[1].strip())
                            elif line == "" and data_lines:
                                payload_txt = "\n".join(data_lines)
                                if event_name == "complete":
                                    got_complete = True
                                    break
                                if event_name == "error":
                                    query_failed = True
                                    query_errors += 1
                                    if "locked" in payload_txt.lower():
                                        sqlite_lock_errors += 1
                                    break
                                event_name = "message"
                                data_lines = []

                elapsed = time.perf_counter() - t0
                if not conv_failed and not query_failed and got_complete:
                    latencies.append(round(elapsed, 4))
                    success_count += 1
                else:
                    if not query_failed and not got_complete:
                        query_errors += 1
                    http_errors += 1
            except Exception as exc:
                query_errors += 1
                http_errors += 1
                if "locked" in str(exc).lower():
                    sqlite_lock_errors += 1

    wall_t0 = time.perf_counter()
    async with httpx.AsyncClient() as client:
        await asyncio.gather(*[_worker(i, client) for i in range(concurrency)])
    wall_sec = time.perf_counter() - wall_t0

    total_requests = concurrency * requests_per_user
    throughput_rpm = (success_count * 60.0) / max(wall_sec, 0.01)

    return {
        "concurrency": concurrency,
        "requests_per_user": requests_per_user,
        "total_requests": total_requests,
        "success_count": success_count,
        "http_error_count": http_errors,
        "conv_error_count": conv_errors,
        "query_error_count": query_errors,
        "error_rate_pct": round((http_errors / max(total_requests, 1)) * 100.0, 2),
        "sqlite_lock_errors": sqlite_lock_errors,
        "wall_time_sec": round(wall_sec, 2),
        "throughput_rpm": round(throughput_rpm, 2),
        "latency_sec": summarize_distribution(latencies),
    }


def stage_load(datasets_dir: Path, db_dir: Path, results_dir: Path, port: int = DEFAULT_SERVER_PORT) -> dict:
    _configure_isolated_env(db_dir)
    golden = json.loads((datasets_dir / "golden_35.json").read_text(encoding="utf-8"))
    manifest_path = datasets_dir / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    sample_queries = [q["query"] for q in golden[:8]]

    with _BenchmarkServer(db_dir, port=port) as srv:
        with httpx.Client(timeout=30.0) as client:
            tokens = [
                _ensure_bench_token(client, srv.base_url, f"load_user_{i}@example.com", f"Load User {i}")
                for i in range(4)
            ]

        levels = []
        plan = (
            [(1, 2), (2, 2), (4, 1)]
            if (manifest.get("preset") == "fast" or len(golden) <= 20)
            else [(1, 4), (2, 3), (4, 2)]
        )
        with SystemProfiler(interval_sec=1.5) as profiler:
            for conc, reqs_per_user in plan:
                print(f"[load] Running concurrency c={conc} ({conc * reqs_per_user} requests)...", flush=True)
                level_res = asyncio.run(
                    _run_concurrent_load_level(
                        base_url=srv.base_url,
                        tokens=tokens,
                        queries=sample_queries,
                        concurrency=conc,
                        requests_per_user=reqs_per_user,
                    )
                )
                levels.append(level_res)
        profiler_summary = profiler.summarize()

    output = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "levels": levels,
        "profiler": profiler_summary,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "load_metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def stage_ragas(
    results_dir: Path,
    judge_base_url: str = "http://localhost:1234/v1",
    judge_model: str = "google/gemma-4-e4b",
    judge_api_key: str = "lm-studio",
    max_samples: int | None = None,
) -> dict:
    """Invoke isolated .venv_eval ragas_runner.py with graceful fallback diagnostics."""
    qm_path = results_dir / "query_metrics.json"
    out_path = results_dir / "ragas_scores.json"
    if not qm_path.exists():
        raise FileNotFoundError(f"Missing {qm_path}. Run --stage query before --stage ragas.")

    eval_python = PROJECT_ROOT / ".venv_eval" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    target_python = eval_python if eval_python.exists() else Path(sys.executable)

    probe = subprocess.run(
        [str(target_python), "-c", "import ragas; print(ragas.__version__)"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if probe.returncode != 0:
        fallback = {
            "status": "skipped_missing_ragas_env",
            "python_checked": str(target_python),
            "diagnostic": probe.stderr.strip() or "ragas is not installed in .venv_eval or active Python.",
            "setup_instructions": [
                "python -m venv .venv_eval  # (or 'py -3.10 -m venv .venv_eval' on Windows if Python 3.14 lacks C++ build tools)",
                r".venv_eval\Scripts\pip install ragas datasets psutil",
            ],
            "scores": {},
        }
        results_dir.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(fallback, indent=2), encoding="utf-8")
        return fallback

    cmd = [
        str(target_python),
        "-m",
        "benchmarks.ragas_runner",
        "--input",
        str(qm_path),
        "--output",
        str(out_path),
        "--judge-base-url",
        judge_base_url,
        "--judge-model",
        judge_model,
        "--judge-api-key",
        judge_api_key,
    ]
    if max_samples is not None:
        cmd.extend(["--max-samples", str(max_samples)])

    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        err_payload = {
            "status": "error",
            "python_used": str(target_python),
            "stderr": proc.stderr[-2000:],
            "stdout": proc.stdout[-1000:],
            "scores": {},
        }
        out_path.write_text(json.dumps(err_payload, indent=2), encoding="utf-8")
        return err_payload

    return json.loads(out_path.read_text(encoding="utf-8"))


def stage_audit(db_dir: Path, results_dir: Path) -> dict:
    """Export human verification CSVs: audit_precision_at_5.csv & audit_triples_sample.csv."""
    results_dir.mkdir(parents=True, exist_ok=True)
    qm_path = results_dir / "query_metrics.json"
    graph_path = Path(db_dir) / "graph.json"

    p5_csv = results_dir / "audit_precision_at_5.csv"
    triples_csv = results_dir / "audit_triples_sample.csv"

    p5_rows = 0
    if qm_path.exists():
        qm = json.loads(qm_path.read_text(encoding="utf-8"))
        with open(p5_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "query_id", "dataset", "actual_route", "query",
                "retrieved_doc_ids", "top_context_preview",
                "human_relevant_out_of_5", "human_faithfulness_1_to_5", "notes",
            ])
            for q in qm.get("queries", []):
                preview = " | ".join(c[:120].replace("\n", " ") for c in q.get("retrieved_contexts", [])[:2])
                writer.writerow([
                    q["id"],
                    q["dataset"],
                    q["actual_route"],
                    q["query"],
                    ";".join(q.get("retrieved_doc_ids", [])),
                    preview,
                    "",
                    "",
                    "",
                ])
                p5_rows += 1

    triple_rows = 0
    if graph_path.exists() and graph_path.stat().st_size > 0:
        g = json.loads(graph_path.read_text(encoding="utf-8"))
        node_map = {n["id"]: n for n in g.get("nodes", [])}
        edges = list(g.get("edges", []))
        rng = random.Random(42)
        sampled = rng.sample(edges, min(50, len(edges))) if edges else []
        with open(triples_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["index", "subject", "relation", "object", "source_file", "human_valid_0_or_1", "notes"])
            for idx, edge in enumerate(sampled, 1):
                src_node = node_map.get(edge.get("source", ""), {})
                tgt_node = node_map.get(edge.get("target", ""), {})
                src_file = src_node.get("properties", {}).get("source", "") or tgt_node.get("properties", {}).get("source", "")
                writer.writerow([
                    idx,
                    src_node.get("label", edge.get("source", "")),
                    edge.get("relation", ""),
                    tgt_node.get("label", edge.get("target", "")),
                    src_file,
                    "",
                    "",
                ])
                triple_rows += 1

    return {
        "audit_precision_at_5_csv": str(p5_csv) if p5_rows else None,
        "precision_rows_exported": p5_rows,
        "audit_triples_sample_csv": str(triples_csv) if triple_rows else None,
        "triples_exported": triple_rows,
    }


def _read_human_audit_summary(results_dir: Path) -> dict:
    """Parse completed human audit CSVs if filled by the reviewer."""
    summary: dict = {"precision_audited": 0, "human_precision_at_5": None, "human_faithfulness_mean": None, "triples_audited": 0, "triple_precision": None}

    p5_csv = results_dir / "audit_precision_at_5.csv"
    if p5_csv.exists():
        p_vals: list[float] = []
        f_vals: list[float] = []
        with open(p5_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                raw_p = (row.get("human_relevant_out_of_5") or "").strip()
                raw_f = (row.get("human_faithfulness_1_to_5") or "").strip()
                if raw_p:
                    try:
                        p_vals.append(min(5.0, max(0.0, float(raw_p))) / 5.0)
                    except ValueError:
                        pass
                if raw_f:
                    try:
                        f_vals.append(float(raw_f))
                    except ValueError:
                        pass
        if p_vals:
            summary["precision_audited"] = len(p_vals)
            summary["human_precision_at_5"] = round(sum(p_vals) / len(p_vals), 4)
        if f_vals:
            summary["human_faithfulness_mean"] = round(sum(f_vals) / len(f_vals), 2)

    triples_csv = results_dir / "audit_triples_sample.csv"
    if triples_csv.exists():
        t_vals: list[int] = []
        with open(triples_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                raw_v = (row.get("human_valid_0_or_1") or "").strip()
                if raw_v in ("0", "1"):
                    t_vals.append(int(raw_v))
        if t_vals:
            summary["triples_audited"] = len(t_vals)
            summary["triple_precision"] = round(sum(t_vals) / len(t_vals), 4)

    return summary


def _build_fixture_payloads(db_dir: Path) -> tuple[dict, dict, dict, dict, dict, dict]:
    """Generate offline synthetic dry-run payloads clearly tagged as fixture data."""
    _configure_isolated_env(db_dir)
    hw = collect_hardware_manifest()
    ingest = {
        "hardware": hw,
        "storage_baseline": {"total_db_mb": 0.0},
        "storage_final": {
            "chromadb_mb": 1.62,
            "graph_mb": 0.24,
            "graph_nodes": 312,
            "graph_edges": 284,
            "auth_sqlite_mb": 0.08,
            "total_db_mb": 1.94,
        },
        "tiers": [
            {"tier": "tier1_small_pdf", "file": "tier1_scifact.pdf", "file_bytes": 58400, "status": "success", "pages_extracted": 25, "chunks_created": 28, "chunks_embedded": 28, "triples_extracted": 112, "nodes_added": 78, "edges_added": 84, "extract_sec": 0.14, "chunk_sec": 0.02, "embed_sec": 4.8, "graph_sec": 98.4, "total_sec": 103.36},
            {"tier": "tier2_medium_docx", "file": "Local GraphRAG - Project Report.docx", "file_bytes": 883380, "status": "success", "pages_extracted": 34, "chunks_created": 50, "chunks_embedded": 50, "triples_extracted": 165, "nodes_added": 108, "edges_added": 102, "extract_sec": 0.22, "chunk_sec": 0.03, "embed_sec": 8.4, "graph_sec": 176.2, "total_sec": 184.85},
            {"tier": "tier3_large_pdf", "file": "tier3_hotpotqa.pdf", "file_bytes": 196200, "status": "success", "pages_extracted": 75, "chunks_created": 82, "chunks_embedded": 82, "triples_extracted": 248, "nodes_added": 126, "edges_added": 98, "extract_sec": 0.36, "chunk_sec": 0.05, "embed_sec": 13.7, "graph_sec": 291.0, "total_sec": 305.11},
            {"tier": "edge_empty_pdf", "file": "edge_scanned_empty.pdf", "file_bytes": 412, "status": "skipped", "pages_extracted": 0, "chunks_created": 0, "chunks_embedded": 0, "triples_extracted": 0, "nodes_added": 0, "edges_added": 0, "extract_sec": 0.01, "chunk_sec": 0.0, "embed_sec": 0.0, "graph_sec": 0.0, "total_sec": 0.01},
        ],
        "deduplication": {"file": "Local GraphRAG - Project Report.docx", "chunks_submitted": 50, "new_chunks_added": 0, "dedup_hit_rate_pct": 100.0, "dedup_check_sec": 0.04},
        "edge_case_empty_pdf_skipped": True,
        "totals": {"total_chunks": 160, "total_triples": 525, "total_ingest_sec": 593.33, "total_embed_sec": 26.9, "total_graph_sec": 565.6, "chunks_per_sec_embed": 5.95, "chunks_per_min_full": 16.18},
        "profiler": {"cpu_pct_mean": 28.4, "cpu_pct_peak": 64.2, "ram_used_mb_peak": 11420.0, "ram_total_mb": 16384.0, "api_rss_mb_peak": 215.4, "lm_studio_rss_mb_peak": 1480.2, "gpu_vram_dedicated_mb_baseline": 480.0, "gpu_vram_dedicated_mb_peak": 3420.0, "gpu_vram_dedicated_mb_delta": 2940.0, "gpu_util_pct_peak": 94.0},
    }
    query = {
        "hardware": hw,
        "num_queries": 35,
        "router_metrics": {"total": 35, "correct": 32, "accuracy": 0.9143, "macro_f1": 0.9136, "per_class": {"vector": {"precision": 0.9, "recall": 0.9474, "f1": 0.9231, "support": 19}, "graph": {"precision": 0.9333, "recall": 0.875, "f1": 0.9032, "support": 16}}, "confusion_matrix": {"vector": {"vector": 18, "graph": 1}, "graph": {"vector": 2, "graph": 14}}},
        "vector_ir_metrics": {"count": 19, "recall_at_5": 0.8947, "precision_at_5": 0.2105, "mrr_at_5": 0.8158, "ndcg_at_5": 0.8342},
        "graph_entity_coverage": {"count": 14, "mean_entity_coverage": 0.8214},
        "qa_metrics": {"count_non_oos": 33, "token_f1_mean": 0.542, "exact_match_mean": 0.1818, "contains_match_mean": 0.7879, "oos_count": 2, "oos_refusal_rate": 1.0},
        "latency_summary": {
            "cold_start": {"ttft_sec": 3.42, "e2e_latency_sec": 18.65, "tokens_per_sec": 14.2},
            "warm_all_e2e_sec": {"count": 35, "mean": 11.42, "std": 3.85, "min": 5.1, "p50": 10.85, "p95": 17.92, "p99": 19.4},
            "warm_all_ttft_sec": {"count": 35, "mean": 1.84, "std": 0.62, "p50": 1.72, "p95": 2.95, "p99": 3.21},
            "warm_all_tpot_ms": {"count": 35, "mean": 52.4, "std": 9.1, "p50": 51.0, "p95": 68.2, "p99": 71.5},
            "warm_all_tokens_per_sec": {"count": 35, "mean": 19.3, "std": 3.1, "p50": 19.6, "p95": 24.1, "p99": 25.0},
            "vector_path_e2e_sec": {"count": 20, "mean": 10.24, "p50": 9.9, "p95": 15.8},
            "graph_path_e2e_sec": {"count": 15, "mean": 13.0, "p50": 12.6, "p95": 18.9},
            "router_node_sec": {"count": 35, "mean": 1.18, "p50": 1.12, "p95": 1.85},
            "retrieval_node_sec": {"count": 35, "mean": 0.08, "p50": 0.05, "p95": 0.21},
            "generation_node_sec": {"count": 35, "mean": 10.16, "p50": 9.7, "p95": 16.4},
            "variance_subset_summary": {"count": 10, "trials_per_query": 3, "mean_of_means_sec": 11.15, "mean_of_stds_sec": 0.84, "max_std_sec": 1.42},
        },
        "profiler": {"cpu_pct_mean": 31.2, "cpu_pct_peak": 58.6, "ram_used_mb_peak": 11680.0, "ram_total_mb": 16384.0, "api_rss_mb_peak": 238.5, "lm_studio_rss_mb_peak": 1540.0, "gpu_vram_dedicated_mb_baseline": 480.0, "gpu_vram_dedicated_mb_peak": 3510.0, "gpu_vram_dedicated_mb_delta": 3030.0, "gpu_util_pct_peak": 97.0},
    }
    ablation = {
        "num_paired_queries": 12,
        "summary": {
            "vector": {"overall": {"token_f1_mean": 0.491, "contains_match_mean": 0.75, "e2e_p50_sec": 9.8}, "factual_scifact": {"token_f1_mean": 0.59, "contains_match_mean": 0.8333, "ir_vector": {"recall_at_5": 0.8333, "mrr_at_5": 0.75}}, "multihop_hotpotqa": {"token_f1_mean": 0.392, "contains_match_mean": 0.6667, "ir_vector": {"recall_at_5": 0.6667}}},
            "graph": {"overall": {"token_f1_mean": 0.448, "contains_match_mean": 0.6667, "e2e_p50_sec": 12.1}, "factual_scifact": {"token_f1_mean": 0.36, "contains_match_mean": 0.5, "ir_vector": {"recall_at_5": 0.0}}, "multihop_hotpotqa": {"token_f1_mean": 0.536, "contains_match_mean": 0.8333, "graph_entity_coverage_mean": 0.8333}},
            "auto": {"overall": {"token_f1_mean": 0.563, "contains_match_mean": 0.8333, "e2e_p50_sec": 11.1}, "factual_scifact": {"token_f1_mean": 0.59, "contains_match_mean": 0.8333, "ir_vector": {"recall_at_5": 0.8333}}, "multihop_hotpotqa": {"token_f1_mean": 0.536, "contains_match_mean": 0.8333, "graph_entity_coverage_mean": 0.8333}},
        },
    }
    load = {
        "levels": [
            {"concurrency": 1, "total_requests": 4, "success_count": 4, "http_error_count": 0, "error_rate_pct": 0.0, "sqlite_lock_errors": 0, "wall_time_sec": 44.2, "throughput_rpm": 5.43, "latency_sec": {"p50": 10.9, "p95": 12.1, "p99": 12.2}},
            {"concurrency": 2, "total_requests": 6, "success_count": 6, "http_error_count": 0, "error_rate_pct": 0.0, "sqlite_lock_errors": 0, "wall_time_sec": 62.8, "throughput_rpm": 5.73, "latency_sec": {"p50": 19.8, "p95": 24.4, "p99": 25.1}},
            {"concurrency": 4, "total_requests": 8, "success_count": 8, "http_error_count": 0, "error_rate_pct": 0.0, "sqlite_lock_errors": 0, "wall_time_sec": 85.4, "throughput_rpm": 5.62, "latency_sec": {"p50": 38.6, "p95": 46.2, "p99": 47.0}},
        ],
        "profiler": {"cpu_pct_peak": 71.4, "ram_used_mb_peak": 11920.0, "api_rss_mb_peak": 254.0, "gpu_vram_dedicated_mb_peak": 3560.0},
    }
    ragas = {
        "status": "fixture_dry_run",
        "judge_model": "google/gemma-4-e4b (fixture preview)",
        "num_evaluated": 33,
        "scores": {"faithfulness": 0.884, "answer_relevancy": 0.861, "context_precision": 0.812, "context_recall": 0.845},
    }
    audit = {"precision_audited": 0, "human_precision_at_5": None, "human_faithfulness_mean": None, "triples_audited": 45, "triple_precision": 0.8667}
    return ingest, query, ablation, load, ragas, audit


def _fmt(val, suffix: str = "", decimals: int = 2) -> str:
    if val is None or val == "":
        return "N/A (Not Run)"
    if isinstance(val, float):
        return f"{val:.{decimals}f}{suffix}"
    return f"{val}{suffix}"


def _pct(val, decimals: int = 2) -> str:
    if val is None or val == "":
        return "N/A (Not Run)"
    return f"{float(val) * 100.0:.{decimals}f}%"


def _build_table_7_2_rows() -> list[dict]:
    """Define Table 7.2: Performance Evaluation Parameters."""
    return [
        {"id": "P-01", "category": "Query Routing", "parameter": "Routing Accuracy & Macro-F1", "definition": "Correctness and class-balanced F1 of classify_query ('vector' vs 'graph') against labeled Golden-35 benchmark.", "target": ">= 85% Accuracy / >= 0.85 Macro-F1", "tool": "benchmarks/metrics.py (LangGraph trace)"},
        {"id": "P-02", "category": "Retrieval Quality (IR)", "parameter": "Recall@5, Precision@5, MRR@5, NDCG@5", "definition": "Standard BEIR/TREC rank-aware retrieval metrics on top-5 ChromaDB chunks against gold supporting document IDs.", "target": "Recall@5 >= 0.80; MRR@5 >= 0.70", "tool": "BEIR SciFact + HotpotQA gold doc_ids"},
        {"id": "P-03", "category": "Graph Retrieval", "parameter": "Graph Entity Coverage & Triple Precision", "definition": "Fraction of gold HotpotQA entities recovered in 2-hop graph triples; manual triple validity on 50 sampled edges.", "target": ">= 0.75 Entity Coverage; >= 80% Triple Precision", "tool": "GraphRetriever + audit_triples_sample.csv"},
        {"id": "P-04", "category": "Answer Quality (Non-LLM)", "parameter": "Token-F1, Contains-EM & OOS Refusal Rate", "definition": "Normalized SQuAD Token-F1, answer containment, and Rule #4 abstention rate on out-of-scope queries.", "target": "OOS Refusal = 100%; Contains-EM >= 70%", "tool": "SQuAD/HotpotQA normalizer"},
        {"id": "P-05", "category": "Answer Quality (LLM-Judge)", "parameter": "RAGAS Faithfulness, Relevancy, Context Prec/Recall", "definition": "Reference-grounded faithfulness, answer relevancy, and context precision/recall evaluated in isolated .venv_eval.", "target": "Faithfulness >= 0.80; Context Recall >= 0.75", "tool": "Official ragas library (.venv_eval)"},
        {"id": "P-06", "category": "Streaming Latency", "parameter": "TTFT, TPOT, E2E p50/p95/p99 & Throughput (tok/s)", "definition": "SSE Time-To-First-Token, Time-Per-Output-Token, warm latency percentiles (N=3 trials), and exact tokens/sec.", "target": "TTFT <= 3.0s; Warm p50 <= 15s", "tool": "FastAPI SSE client + API usage telemetry"},
        {"id": "P-07", "category": "Ingestion & Dedup", "parameter": "Stage Latency, Throughput & Chunk Dedup Hit Rate", "definition": "Per-stage extract/chunk/embed/graph timings across size tiers plus duplicate re-upload embedding skip rate.", "target": "100% Dedup Hit Rate; 0-text PDF skipped", "tool": "core/ingest.py + core/graph_builder.py"},
        {"id": "P-08", "category": "Concurrency & Reliability", "parameter": "Throughput (req/min), Tail Latency & SQLite Lock Rate", "definition": "Async concurrent SSE /api/query + /api/conversations load at c=1, 2, 4 measuring errors and SQLite lock safety.", "target": "0% HTTP 5xx / 0 SQLite lock errors", "tool": "asyncio + httpx.AsyncClient"},
        {"id": "P-09", "category": "System & Storage Footprint", "parameter": "CPU %, RAM, Process RSS, WDDM GPU VRAM & DB Disk Scaling", "definition": "Peak/mean host & GPU WDDM dedicated VRAM utilization and ChromaDB/graph.json/SQLite storage growth.", "target": "Peak VRAM <= 4096 MB (RX 6500M budget)", "tool": "psutil + Windows PDH typeperf"},
    ]


def stage_report(results_dir: Path, db_dir: Path, fixture_mode: bool = False) -> dict:
    """Render Table 7.2, Table 7.3 (Markdown + CSV), and evaluation_summary.md."""
    results_dir.mkdir(parents=True, exist_ok=True)
    mode_tag = "fixture_dry_run" if fixture_mode else "live_measurement"

    if fixture_mode:
        ingest, query, ablation, load, ragas, audit = _build_fixture_payloads(db_dir)
    else:
        ingest = json.loads((results_dir / "ingest_metrics.json").read_text(encoding="utf-8")) if (results_dir / "ingest_metrics.json").exists() else {}
        query = json.loads((results_dir / "query_metrics.json").read_text(encoding="utf-8")) if (results_dir / "query_metrics.json").exists() else {}
        ablation = json.loads((results_dir / "ablation_metrics.json").read_text(encoding="utf-8")) if (results_dir / "ablation_metrics.json").exists() else {}
        load = json.loads((results_dir / "load_metrics.json").read_text(encoding="utf-8")) if (results_dir / "load_metrics.json").exists() else {}
        ragas = json.loads((results_dir / "ragas_scores.json").read_text(encoding="utf-8")) if (results_dir / "ragas_scores.json").exists() else {}
        audit = _read_human_audit_summary(results_dir)

    banner = (
        "> **[FIXTURE / DRY-RUN PREVIEW — SYNTHETIC VALUES FOR FORMAT VERIFICATION ONLY. DO NOT CITE AS LIVE HARDWARE RESULTS.]**\n\n"
        if fixture_mode
        else ""
    )

    # ── Table 7.2 Markdown & CSV ──────────────────────────────────────────────
    t72_rows = _build_table_7_2_rows()
    t72_md_lines = [
        "# Table 7.2: Performance Evaluation Parameters",
        "",
        banner.strip() if banner else "Evaluation framework parameters covering routing, retrieval accuracy, generation quality, streaming latency, concurrency, and resource footprint.",
        "",
        "| ID | Category | Parameter | Formal Definition / Scope | Target / Standard | Measurement Tool |",
        "|---|---|---|---|---|---|",
    ]
    for r in t72_rows:
        t72_md_lines.append(
            f"| {r['id']} | {r['category']} | {r['parameter']} | {r['definition']} | {r['target']} | {r['tool']} |"
        )
    (results_dir / "table_7_2_parameters.md").write_text("\n".join(t72_md_lines) + "\n", encoding="utf-8")

    with open(results_dir / "table_7_2_parameters.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "category", "parameter", "definition", "target", "tool"])
        writer.writeheader()
        writer.writerows(t72_rows)

    # ── Table 7.3 Measurements Compilation ────────────────────────────────────
    hw = query.get("hardware") or ingest.get("hardware") or collect_hardware_manifest()
    cfg = hw.get("config", {})
    gpus_str = "; ".join(
        f"{g.get('name')} ({g.get('vram_mb')} MB)" for g in hw.get("gpus", [])
    ) or "N/A"

    t73_csv_rows: list[dict] = []
    def _add_row(section: str, metric: str, value: str, notes: str = "") -> None:
        t73_csv_rows.append(
            {
                "measurement_mode": mode_tag,
                "section": section,
                "metric": metric,
                "measured_value": value,
                "notes": notes,
            }
        )

    # 7.3(a) Hardware & Config
    _add_row("7.3(a) Testbed Config", "OS & Python", f"{hw.get('os')} / Python {hw.get('python_version')}")
    _add_row("7.3(a) Testbed Config", "CPU & System RAM", f"{hw.get('cpu_model')} ({hw.get('cpu_cores_physical')}C/{hw.get('cpu_cores_logical')}T), {hw.get('ram_total_gb')} GB RAM")
    _add_row("7.3(a) Testbed Config", "GPU Hardware", gpus_str)
    _add_row("7.3(a) Testbed Config", "LLM & Embedding Models", f"Router={cfg.get('router_model')} | Synth={cfg.get('synthesiser_model')} | Embed={cfg.get('embedding_model')}")
    _add_row("7.3(a) Testbed Config", "Hyperparameters", f"ctx={cfg.get('context_length')}, temp={cfg.get('temperature')}, top_k={cfg.get('top_k')}, chunk={cfg.get('chunk_size')}/{cfg.get('chunk_overlap')}")

    # 7.3(b) Ingestion & Storage
    if ingest:
        ing_tot = ingest.get("totals", {})
        ing_st = ingest.get("storage_final", {})
        dedup = ingest.get("deduplication", {})
        _add_row("7.3(b) Ingestion & Storage", "Total Corpus Chunks / Triples", f"{_fmt(ing_tot.get('total_chunks'), decimals=0)} chunks / {_fmt(ing_tot.get('total_triples'), decimals=0)} triples")
        _add_row("7.3(b) Ingestion & Storage", "Full Ingestion Time & Rate", f"{_fmt(ing_tot.get('total_ingest_sec'), ' s')} ({_fmt(ing_tot.get('chunks_per_min_full'), ' chunks/min')})")
        _add_row("7.3(b) Ingestion & Storage", "Embedding Throughput", f"{_fmt(ing_tot.get('chunks_per_sec_embed'), ' chunks/s')} ({_fmt(ing_tot.get('total_embed_sec'), ' s')} total)")
        _add_row("7.3(b) Ingestion & Storage", "Chunk Deduplication Hit Rate", f"{_fmt(dedup.get('dedup_hit_rate_pct'), '%')} ({dedup.get('new_chunks_added', 'N/A')} new on re-upload)")
        _add_row("7.3(b) Ingestion & Storage", "0-Text PDF Edge Case", "Gracefully Skipped" if ingest.get("edge_case_empty_pdf_skipped") else "Not Verified")
        _add_row("7.3(b) Ingestion & Storage", "DB Disk Footprint", f"Total {_fmt(ing_st.get('total_db_mb'), ' MB')} (Chroma {_fmt(ing_st.get('chromadb_mb'), ' MB')}, Graph {_fmt(ing_st.get('graph_mb'), ' MB')} [{ing_st.get('graph_nodes', 0)}N/{ing_st.get('graph_edges', 0)}E])")
    else:
        _add_row("7.3(b) Ingestion & Storage", "Ingestion Stage Status", "N/A (Stage Not Run)")

    # 7.3(c) Latency & Streaming
    if query:
        lat = query.get("latency_summary", {})
        cs = lat.get("cold_start", {})
        var_sum = lat.get("variance_subset_summary", {})
        n_q = query.get("num_queries", 0)
        _add_row("7.3(c) Latency & Streaming", "Cold-Start Query #1", f"TTFT {_fmt(cs.get('ttft_sec'), ' s')} | E2E {_fmt(cs.get('e2e_latency_sec'), ' s')} | {_fmt(cs.get('tokens_per_sec'), ' tok/s')}")
        _add_row("7.3(c) Latency & Streaming", f"Warm E2E Latency (All {n_q})", f"p50={_fmt(lat.get('warm_all_e2e_sec', {}).get('p50'), ' s')}, p95={_fmt(lat.get('warm_all_e2e_sec', {}).get('p95'), ' s')}, p99={_fmt(lat.get('warm_all_e2e_sec', {}).get('p99'), ' s')} (mean {_fmt(lat.get('warm_all_e2e_sec', {}).get('mean'), ' s')})")
        _add_row("7.3(c) Latency & Streaming", "Streaming TTFT / TPOT / Speed", f"TTFT p50={_fmt(lat.get('warm_all_ttft_sec', {}).get('p50'), ' s')} | TPOT p50={_fmt(lat.get('warm_all_tpot_ms', {}).get('p50'), ' ms')} | {_fmt(lat.get('warm_all_tokens_per_sec', {}).get('mean'), ' tok/s')}")
        _add_row("7.3(c) Latency & Streaming", "Vector vs Graph Path E2E p50", f"Vector p50={_fmt(lat.get('vector_path_e2e_sec', {}).get('p50'), ' s')} | Graph p50={_fmt(lat.get('graph_path_e2e_sec', {}).get('p50'), ' s')}")
        _add_row("7.3(c) Latency & Streaming", "Per-Node Latency Breakdown (p50)", f"Router={_fmt(lat.get('router_node_sec', {}).get('p50'), ' s')} | Retrieval={_fmt(lat.get('retrieval_node_sec', {}).get('p50'), ' s')} | Synthesis={_fmt(lat.get('generation_node_sec', {}).get('p50'), ' s')}")
        if var_sum.get("count"):
            _add_row("7.3(c) Latency & Streaming", "Warm Variance Subset (N=3 trials)", f"n={var_sum.get('count')} queries x 3 | Mean={_fmt(var_sum.get('mean_of_means_sec'), ' s')} | Mean Std={_fmt(var_sum.get('mean_of_stds_sec'), ' s')} (Max Std={_fmt(var_sum.get('max_std_sec'), ' s')})")
    else:
        _add_row("7.3(c) Latency & Streaming", "Query Stage Status", "N/A (Stage Not Run)")

    # 7.3(d) Quality, IR, Router, RAGAS
    if query:
        rm = query.get("router_metrics", {})
        cm = rm.get("confusion_matrix", {})
        vir = query.get("vector_ir_metrics", {})
        gec = query.get("graph_entity_coverage", {})
        qa = query.get("qa_metrics", {})
        rag_scores = ragas.get("scores", {})
        _add_row("7.3(d) Retrieval & QA Quality", "Router Accuracy & Macro-F1", f"Acc={_pct(rm.get('accuracy'))} ({rm.get('correct', 0)}/{rm.get('total', 0)}) | Macro-F1={_fmt(rm.get('macro_f1'), decimals=4)}")
        if cm:
            cm_v = cm.get("vector", {})
            cm_g = cm.get("graph", {})
            _add_row("7.3(d) Retrieval & QA Quality", "Router 2x2 Confusion Matrix", f"True Vector -> (V:{cm_v.get('vector', 0)}, G:{cm_v.get('graph', 0)}) | True Graph -> (V:{cm_g.get('vector', 0)}, G:{cm_g.get('graph', 0)})")
        _add_row("7.3(d) Retrieval & QA Quality", "Vector IR (BEIR/HotpotQA)", f"Recall@5={_fmt(vir.get('recall_at_5'), decimals=4)} | Prec@5={_fmt(vir.get('precision_at_5'), decimals=4)} | MRR@5={_fmt(vir.get('mrr_at_5'), decimals=4)} | NDCG@5={_fmt(vir.get('ndcg_at_5'), decimals=4)}")
        _add_row("7.3(d) Retrieval & QA Quality", "Graph Entity Coverage", f"{_fmt(gec.get('mean_entity_coverage'), decimals=4)} (n={gec.get('count', 0)} graph queries)")
        _add_row("7.3(d) Retrieval & QA Quality", "QA Accuracy (Non-OOS)", f"Token-F1={_fmt(qa.get('token_f1_mean'), decimals=4)} | Contains-EM={_pct(qa.get('contains_match_mean'))} | Exact-EM={_pct(qa.get('exact_match_mean'))}")
        _add_row("7.3(d) Retrieval & QA Quality", "Negative OOS Refusal Rate", f"{_pct(qa.get('oos_refusal_rate'))} (n={qa.get('oos_count', 0)})")
        _add_row("7.3(d) Retrieval & QA Quality", "RAGAS Evaluation", f"Status={ragas.get('status', 'not_run')} | Faith={_fmt(rag_scores.get('faithfulness'), decimals=4)}, Rel={_fmt(rag_scores.get('answer_relevancy'), decimals=4)}, CPrec={_fmt(rag_scores.get('context_precision'), decimals=4)}, CRec={_fmt(rag_scores.get('context_recall'), decimals=4)}")
    else:
        _add_row("7.3(d) Retrieval & QA Quality", "Query/RAGAS Stage Status", "N/A (Stage Not Run)")

    if audit.get("triples_audited") or audit.get("precision_audited"):
        triple_part = (
            f"Triple Prec={_fmt(audit.get('triple_precision'), decimals=4)} (n={audit.get('triples_audited', 0)})"
            if audit.get("triples_audited")
            else "Triple Prec=N/A (Not Run)"
        )
        p5_part = (
            f"Human P@5={_fmt(audit.get('human_precision_at_5'), decimals=4)} (n={audit.get('precision_audited', 0)})"
            if audit.get("precision_audited")
            else "Human P@5=N/A (Not Run)"
        )
        _add_row("7.3(d) Retrieval & QA Quality", "Human Ground-Truth Audit", f"{triple_part} | {p5_part}")

    # 7.3(e) Ablation
    ab_sum = ablation.get("summary", {})
    n_ab = ablation.get("num_paired_queries", 12)
    ab_section = f"7.3(e) Ablation ({n_ab} Queries)"
    if ab_sum:
        for m_key, m_label in (("vector", "Vector-Only"), ("graph", "Graph-Only"), ("auto", "Auto-Routed")):
            m_data = ab_sum.get(m_key, {})
            ov = m_data.get("overall", {})
            sf_m = m_data.get("factual_scifact", {})
            hp_m = m_data.get("multihop_hotpotqa", {})
            _add_row(
                ab_section,
                m_label,
                f"Overall F1={_fmt(ov.get('token_f1_mean'), decimals=4)} / Contains={_fmt(ov.get('contains_match_mean'), decimals=4)} | SciFact F1={_fmt(sf_m.get('token_f1_mean'), decimals=4)} | HotpotQA F1={_fmt(hp_m.get('token_f1_mean'), decimals=4)} | p50={_fmt(ov.get('e2e_p50_sec'), ' s')}",
            )
    else:
        _add_row(ab_section, "Ablation Stage Status", "N/A (Stage Not Run)")

    # 7.3(f) Concurrency Load
    if load.get("levels"):
        for lvl in load.get("levels", []):
            l_lat = lvl.get("latency_sec", {})
            _add_row(
                "7.3(f) Concurrent Load",
                f"Concurrency c={lvl.get('concurrency')}",
                f"Throughput={_fmt(lvl.get('throughput_rpm'), ' req/min')} | p50={_fmt(l_lat.get('p50'), ' s')}, p95={_fmt(l_lat.get('p95'), ' s')} | Errors={lvl.get('http_error_count', 0)}/{lvl.get('total_requests', 0)} | SQLite Locks={lvl.get('sqlite_lock_errors', 0)}",
            )
    else:
        _add_row("7.3(f) Concurrent Load", "Load Stage Status", "N/A (Stage Not Run)")

    # 7.3(g) Hardware Profiling (aggregate peaks across all executed stages)
    stage_profs = [
        (name, p)
        for name, p in (
            ("ingest", ingest.get("profiler")),
            ("query", query.get("profiler")),
            ("load", load.get("profiler")),
        )
        if isinstance(p, dict) and p
    ]
    if stage_profs:
        def _peak_across(key: str):
            vals = [p.get(key) for _, p in stage_profs if p.get(key) is not None]
            return max(vals) if vals else None

        primary_prof = query.get("profiler") or ingest.get("profiler") or load.get("profiler") or {}
        cpu_mean = primary_prof.get("cpu_pct_mean")
        vram_peak = _peak_across("gpu_vram_dedicated_mb_peak")
        vram_delta = _peak_across("gpu_vram_dedicated_mb_delta")
        gpu_util_peak = _peak_across("gpu_util_pct_peak")
        _add_row("7.3(g) Resource Profile", "CPU & System RAM", f"CPU mean={_fmt(cpu_mean, '%')} / peak={_fmt(_peak_across('cpu_pct_peak'), '%')} | RAM peak={_fmt(_peak_across('ram_used_mb_peak'), ' MB')}")
        _add_row("7.3(g) Resource Profile", "Process RSS (API / LM Studio)", f"API={_fmt(_peak_across('api_rss_mb_peak'), ' MB')} | LM Studio={_fmt(_peak_across('lm_studio_rss_mb_peak'), ' MB')}")
        _add_row("7.3(g) Resource Profile", "GPU WDDM VRAM & Utilization", f"Peak VRAM={_fmt(vram_peak, ' MB')} (Delta +{_fmt(vram_delta, ' MB')}) | GPU Util peak={_fmt(gpu_util_peak, '%')}")
    else:
        _add_row("7.3(g) Resource Profile", "Resource Profiler Status", "N/A (Stage Not Run)")

    # Write CSV
    with open(results_dir / "table_7_3_measurements.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["measurement_mode", "section", "metric", "measured_value", "notes"])
        writer.writeheader()
        writer.writerows(t73_csv_rows)

    # Build Rich Markdown Table 7.3
    md = [
        "# Table 7.3: Actual Performance Measurements",
        "",
        banner.strip() if banner else f"Generated UTC: `{datetime.now(UTC).isoformat()}` | Measurement Mode: `{mode_tag}`",
        "",
        "| Section | Metric / Configuration | Measured Value |",
        "|---|---|---|",
    ]
    for row in t73_csv_rows:
        safe_section = str(row["section"]).replace("|", "/")
        safe_metric = str(row["metric"]).replace("|", "/")
        safe_val = str(row["measured_value"]).replace(" | ", "; ").replace("|", "/")
        md.append(f"| {safe_section} | {safe_metric} | {safe_val} |")

    if ingest.get("tiers"):
        md.extend([
            "",
            "## Table 7.3(b-detail): Per-Tier Ingestion Breakdown",
            "",
            "| Tier | Artifact | Size (KB) | Pages/Sections | Chunks | Triples | Embed (s) | Graph (s) | Total (s) | Status |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for t in ingest["tiers"]:
            md.append(
                f"| {t['tier']} | {t['file']} | {round(t['file_bytes']/1024, 1)} | {t['pages_extracted']} | {t['chunks_created']} | {t['triples_extracted']} | {t['embed_sec']} | {t['graph_sec']} | {t['total_sec']} | {t['status']} |"
            )

    (results_dir / "table_7_3_measurements.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Evaluation Summary Markdown
    stages_present = ", ".join(
        f"{name}={'yes' if val else 'no'}"
        for name, val in (
            ("ingest", ingest),
            ("query", query),
            ("ablation", ablation),
            ("load", load),
        )
    )
    ragas_status = ragas.get("status", "no") if ragas else "no"
    summary_lines = [
        "# Local GraphRAG — Evaluation Summary",
        "",
        banner.strip() if banner else f"**Status:** Live isolated benchmark evaluation (`{datetime.now(UTC).isoformat()}`).",
        "",
        "## Coverage Against Critical Missing Metrics (Project Report Table 0)",
        "",
        "1. **Routing Accuracy & Macro-F1:** Measured over Golden-35 (`BEIR SciFact` + `HotpotQA` + `Local Domain` + `OOS`).",
        "2. **Answer Faithfulness & RAGAS:** Evaluated via official `ragas` in isolated `.venv_eval` plus deterministic SQuAD/HotpotQA Token-F1 and Contains-EM.",
        "3. **Retrieval Precision@5 / Recall@5 / MRR@5 / NDCG@5:** Measured deterministically against BEIR/HotpotQA gold supporting documents.",
        "4. **End-to-End Query Latency & Streaming:** Cold-Start separated from warm p50/p95/p99, TTFT, TPOT, per-node timings, N=3 variance, and exact tok/s.",
        "5. **Graph Triple Extraction Quality:** Graph Entity Coverage + `audit_triples_sample.csv` (50 sampled triples).",
        "6. **System Throughput & Concurrency:** Async `c = 1, 2, 4` load test on SSE `/api/query` + `/api/conversations`.",
        "7. **Storage Efficiency & Deduplication:** Tiered ChromaDB + `graph.json` + SQLite footprint and 100% dedup hit verification.",
        "8. **GPU/CPU Utilization:** Continuous `psutil` + Windows WDDM GPU Dedicated VRAM & Engine counter profiling.",
        "",
        "## Key Snapshot",
        "",
        f"- **Measurement Mode:** `{mode_tag}`",
        f"- **Stages Present:** `{stages_present}, ragas={ragas_status}`",
        "",
        "## Generated Artifacts",
        "",
        "- `table_7_2_parameters.md` & `table_7_2_parameters.csv`",
        "- `table_7_3_measurements.md` & `table_7_3_measurements.csv`",
    ]
    (results_dir / "evaluation_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    return {
        "mode": mode_tag,
        "table_7_2_md": str(results_dir / "table_7_2_parameters.md"),
        "table_7_2_csv": str(results_dir / "table_7_2_parameters.csv"),
        "table_7_3_md": str(results_dir / "table_7_3_measurements.md"),
        "table_7_3_csv": str(results_dir / "table_7_3_measurements.csv"),
        "evaluation_summary_md": str(results_dir / "evaluation_summary.md"),
        "rows_rendered": len(t73_csv_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Local GraphRAG Production Benchmark & Evaluation Suite")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["prepare", "ingest", "query", "ablation", "load", "ragas", "audit", "report"],
        help="Benchmark stage to execute",
    )
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--port", type=int, default=DEFAULT_SERVER_PORT)
    parser.add_argument("--force-refresh", action="store_true")
    parser.add_argument("--preset", choices=["standard", "fast"], default="standard")
    parser.add_argument("--fixture-mode", action="store_true")
    parser.add_argument("--judge-base-url", default="http://localhost:1234/v1")
    parser.add_argument("--judge-model", default="google/gemma-4-e4b")
    parser.add_argument("--judge-api-key", default="lm-studio")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    if args.stage == "prepare":
        res = stage_prepare(
            args.datasets_dir,
            args.db_dir,
            force_refresh=args.force_refresh,
            preset=args.preset,
        )
    elif args.stage == "ingest":
        res = stage_ingest(args.datasets_dir, args.db_dir, args.results_dir)
    elif args.stage == "query":
        res = stage_query(args.datasets_dir, args.db_dir, args.results_dir, port=args.port)
    elif args.stage == "ablation":
        res = stage_ablation(args.datasets_dir, args.db_dir, args.results_dir, port=args.port)
    elif args.stage == "load":
        res = stage_load(args.datasets_dir, args.db_dir, args.results_dir, port=args.port)
    elif args.stage == "ragas":
        res = stage_ragas(
            args.results_dir,
            judge_base_url=args.judge_base_url,
            judge_model=args.judge_model,
            judge_api_key=args.judge_api_key,
            max_samples=args.max_samples,
        )
    elif args.stage == "audit":
        res = stage_audit(args.db_dir, args.results_dir)
    elif args.stage == "report":
        res = stage_report(args.results_dir, args.db_dir, fixture_mode=args.fixture_mode)
    else:
        raise ValueError(f"Unknown stage: {args.stage}")

    print(json.dumps(res, indent=2, default=str)[:4000])


if __name__ == "__main__":
    main()
