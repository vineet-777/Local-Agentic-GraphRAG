"""Offline API security/contract regression suite and benchmark unit tests."""

from __future__ import annotations

import asyncio
import csv
import gc
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient
from pypdf import PdfReader

from benchmarks import metrics, pdf_builder
from benchmarks.prepare_corpus import _build_local_and_oos_queries
from benchmarks.profiler import SystemProfiler, measure_storage
from benchmarks.ragas_runner import run_ragas_evaluation
from benchmarks.run_benchmarks import (
    _parse_sse_stream_sync,
    _read_human_audit_summary,
    _run_concurrent_load_level,
    stage_audit,
    stage_ragas,
    stage_report,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestMetricsAndPdfBuilder(unittest.TestCase):
    """Verify IR, QA, Router, Distribution metrics and pure-Python PDF builder."""

    def test_ir_metrics_exact_and_edge_cases(self):
        retrieved = ["d2", "d2", "d1", "d3", "d4"]
        gold = ["d1", "d5"]
        # Deduped top-5: ["d2", "d1", "d3", "d4"] -> 1 hit ("d1") at rank 2
        self.assertAlmostEqual(metrics.recall_at_k(retrieved, gold, k=5), 0.5)
        self.assertAlmostEqual(metrics.precision_at_k(retrieved, gold, k=5), 0.2)
        self.assertAlmostEqual(metrics.mrr_at_k(retrieved, gold, k=5), 0.5)
        # DCG = 1/log2(3) = 0.63093; IDCG for 2 gold = 1/log2(2) + 1/log2(3) = 1.63093
        expected_ndcg = (1.0 / 1.5849625007211563) / (1.0 + 1.0 / 1.5849625007211563)
        self.assertAlmostEqual(metrics.ndcg_at_k(retrieved, gold, k=5), expected_ndcg, places=4)

        self.assertEqual(metrics.recall_at_k([], gold, k=5), 0.0)
        self.assertEqual(metrics.recall_at_k(retrieved, [], k=5), 0.0)
        with self.assertRaises(ValueError):
            metrics.recall_at_k(retrieved, gold, k=0)

    def test_qa_metrics_and_refusal(self):
        self.assertEqual(metrics.exact_match("The quick, brown fox!", "quick brown fox"), 1.0)
        self.assertEqual(metrics.contains_match("Knowledge graph retrieval", "no"), 0.0)
        self.assertEqual(metrics.contains_match("There is no information in the provided documents.", "no"), 0.0)
        self.assertEqual(metrics.contains_match("Yes, both were American filmmakers.", "yes"), 1.0)
        self.assertAlmostEqual(metrics.token_f1("a cat sat", "cat sat on mat"), 0.6667, places=3)
        self.assertEqual(metrics.token_f1("", ""), 1.0)
        self.assertEqual(metrics.token_f1("hello", ""), 0.0)
        self.assertTrue(
            metrics.is_refusal_response("I don't have enough information in the provided documents to answer this.")
        )
        self.assertFalse(metrics.is_refusal_response("Gemma 4 E4B uses 4096 context length."))

    def test_router_and_distribution_metrics(self):
        rm = metrics.compute_router_metrics(
            ["vector", "vector", "graph", "graph"],
            ["vector", "graph", "graph", "graph"],
        )
        self.assertEqual(rm["accuracy"], 0.75)
        self.assertEqual(rm["confusion_matrix"]["vector"]["graph"], 1)
        self.assertAlmostEqual(rm["macro_f1"], (0.6667 + 0.8) / 2, places=3)

        empty_dist = metrics.summarize_distribution([])
        self.assertEqual(empty_dist["count"], 0)
        self.assertEqual(empty_dist["p95"], 0.0)

        single_dist = metrics.summarize_distribution([4.2])
        self.assertEqual(single_dist["p50"], 4.2)
        self.assertEqual(single_dist["std"], 0.0)

        multi_dist = metrics.summarize_distribution([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(multi_dist["p50"], 3.0)
        self.assertGreaterEqual(multi_dist["p95"], 4.5)

    def test_graph_entity_coverage(self):
        triples = [
            {"source": "Scott Derrickson", "relation": "nationality", "target": "American"},
            {"source": "Big Stone Gap", "relation": "directed_by", "target": "Adriana Trigiani"},
        ]
        cov = metrics.compute_graph_entity_coverage(triples, ["Scott Derrickson", "Big Stone Gap (film)"])
        self.assertEqual(cov, 1.0)
        self.assertEqual(
            metrics.compute_graph_entity_coverage([{"source": "directed", "relation": "r", "target": "movie"}], ["Ed"]),
            0.0,
        )
        self.assertEqual(metrics.compute_graph_entity_coverage([], ["Scott Derrickson"]), 0.0)

    def test_pdf_builder_roundtrip_and_empty_edge_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            text_pdf = tmp_path / "sample.pdf"
            mappings = pdf_builder.build_pdf_from_documents(
                [
                    {
                        "doc_id": "sf_10",
                        "title": "Beta-cell study (alpha/beta)",
                        "text": "Concentration was 10 \u03bcM with backslash \\ and (parens) \u2014 verified.",
                    },
                    {
                        "doc_id": "hp_01",
                        "title": "Second Page Entity",
                        "text": "Entity two connects cleanly across hops.",
                    },
                ],
                text_pdf,
            )
            self.assertEqual(len(mappings), 2)
            self.assertEqual(mappings[0]["pages"], [1])
            self.assertEqual(mappings[1]["pages"], [2])

            reader = PdfReader(str(text_pdf))
            self.assertEqual(len(reader.pages), 2)
            p1_txt = reader.pages[0].extract_text()
            self.assertIn("Beta-cell study", p1_txt)
            self.assertIn("10 uM", p1_txt)

            empty_pdf = tmp_path / "edge_empty.pdf"
            pdf_builder.create_empty_pdf(empty_pdf)
            empty_reader = PdfReader(str(empty_pdf))
            self.assertEqual(len(empty_reader.pages), 1)
            self.assertEqual((empty_reader.pages[0].extract_text() or "").strip(), "")

            from core.ingest import ingest_file

            stats = ingest_file(empty_pdf)
            self.assertEqual(stats["status"], "skipped")
            self.assertEqual(stats["pages_extracted"], 0)


class TestIsolationAndEngineHooks(unittest.TestCase):
    """Verify GRAPHRAG_DB_DIR isolation, force_route, and token usage capture."""

    def test_env_isolation_in_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_db = Path(tmp) / "isolated_db"
            tmp_up = Path(tmp) / "isolated_uploads"
            env = os.environ.copy()
            env["GRAPHRAG_DB_DIR"] = str(tmp_db)
            env["GRAPHRAG_UPLOADS_DIR"] = str(tmp_up)
            code = (
                "import json; from core import config; from api import auth; "
                "print(json.dumps({'db': str(config.DB_DIR), 'chroma': str(config.CHROMA_DIR), "
                "'graph': str(config.GRAPH_PATH), 'uploads': str(config.UPLOADS_DIR), 'auth': str(auth.AUTH_DB_PATH)}))"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(PROJECT_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            paths = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(Path(paths["db"]).resolve(), tmp_db.resolve())
            self.assertEqual(Path(paths["uploads"]).resolve(), tmp_up.resolve())
            self.assertEqual(Path(paths["auth"]).resolve(), (tmp_db / "auth.sqlite3").resolve())

    def test_engine_force_route_and_usage_capture(self):
        from core import engine

        mock_doc = SimpleNamespace(
            page_content="Local GraphRAG uses nomic-embed-text-v1.5.",
            metadata={"source": "doc.pdf", "page": 1, "relevance_score": 0.91},
        )
        mock_vec_cls = MagicMock()
        mock_vec_cls.return_value.query.return_value = [mock_doc]
        mock_vec_cls.return_value.format_context.return_value = "Vector context"

        mock_graph_cls = MagicMock()
        mock_graph_cls.return_value.query.return_value = [
            {"source": "A", "relation": "relates_to", "target": "B", "source_type": "concept", "target_type": "concept"}
        ]
        mock_graph_cls.return_value.format_context.return_value = "Graph context"

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Grounded answer"))],
            usage=SimpleNamespace(prompt_tokens=42, completion_tokens=18, total_tokens=60),
        )

        with (
            patch.object(engine, "client", mock_client),
            patch.object(engine, "VectorRetriever", mock_vec_cls),
            patch.object(engine, "GraphRetriever", mock_graph_cls),
        ):
            res_vec = engine.run_query("What is X?", force_route="vector")
            self.assertEqual(res_vec["route"], "vector")
            self.assertEqual(res_vec["reasoning_trace"][0]["route_source"], "forced")
            self.assertEqual(res_vec["reasoning_trace"][0]["latency_sec"], 0.0)
            self.assertEqual(res_vec["reasoning_trace"][-1]["completion_tokens"], 18)
            mock_client.chat.completions.create.assert_called_once()

            mock_client.reset_mock()
            res_graph = engine.run_query("How does A relate to B?", force_route="graph")
            self.assertEqual(res_graph["route"], "graph")
            self.assertEqual(res_graph["reasoning_trace"][0]["route_source"], "forced")
            mock_graph_cls.return_value.query.assert_called_once()

            with self.assertRaises(ValueError):
                engine.run_query("Bad route", force_route="hybrid")

    def test_engine_streaming_usage_and_stream_options_fallback(self):
        from core import engine

        class FakeStream:
            def __init__(self, chunks):
                self._chunks = chunks
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def __iter__(self):
                return iter(self._chunks)

        mock_vec_cls = MagicMock()
        mock_vec_cls.return_value.query.return_value = []
        mock_vec_cls.return_value.format_context.return_value = "ctx"

        def fake_create(**kwargs):
            if "stream_options" in kwargs:
                raise TypeError("unexpected keyword argument 'stream_options'")
            return FakeStream([
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))], usage=None),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world"))], usage=None),
                SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12)),
            ])

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = fake_create

        emitted: list[str] = []
        with (
            patch.object(engine, "client", mock_client),
            patch.object(engine, "VectorRetriever", mock_vec_cls),
        ):
            res = engine.run_query("Hi", on_chunk=lambda t: emitted.append(t) or False, force_route="vector")

        self.assertEqual("".join(emitted), "Hello world")
        self.assertEqual(res["response"], "Hello world")
        gen_trace = res["reasoning_trace"][-1]
        self.assertEqual(gen_trace["prompt_tokens"], 10)
        self.assertEqual(gen_trace["completion_tokens"], 2)


class TestApiSecurityAndContracts(unittest.TestCase):
    """Offline FastAPI TestClient regression tests for auth, isolation, error codes, and SSE."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db_dir = Path(self._tmp.name) / "db"
        self.uploads_dir = Path(self._tmp.name) / "uploads"
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.auth_db = self.db_dir / "auth.sqlite3"

        from api import auth, chats, server
        from core import config

        self.config = config
        self.auth = auth
        self.chats = chats
        self.server = server

        self._stack = ExitStack()
        self._stack.enter_context(patch.object(config, "DB_DIR", self.db_dir))
        self._stack.enter_context(patch.object(config, "CHROMA_DIR", self.db_dir / "chromadb"))
        self._stack.enter_context(patch.object(config, "GRAPH_PATH", self.db_dir / "graph.json"))
        self._stack.enter_context(patch.object(config, "UPLOADS_DIR", self.uploads_dir))
        self._stack.enter_context(patch.object(auth, "AUTH_DB_PATH", self.auth_db))
        self._stack.enter_context(patch.object(chats, "AUTH_DB_PATH", self.auth_db))
        self._stack.enter_context(patch.object(server, "UPLOADS_DIR", self.uploads_dir))
        self._stack.enter_context(
            patch.object(server, "is_lm_studio_running", return_value={"running": False, "error": "offline-test"})
        )

        self.client = self._stack.enter_context(TestClient(server.app))

    def tearDown(self):
        self._stack.close()
        self.client = None
        gc.collect()
        self._tmp.cleanup()

    def _signup(self, email: str, name: str = "User") -> str:
        resp = self.client.post(
            "/api/auth/signup",
            json={"name": name, "email": email, "password": "StrongPassword!1"},
        )
        self.assertEqual(resp.status_code, 201, resp.text)
        return resp.json()["access_token"]

    def test_unauthenticated_endpoints_return_401(self):
        self.assertEqual(self.client.get("/api/conversations").status_code, 401)
        self.assertEqual(self.client.get("/api/auth/me").status_code, 401)
        self.assertEqual(self.client.post("/api/query", json={"query": "hello"}).status_code, 401)
        self.assertEqual(
            self.client.post("/api/upload", files={"files": ("a.pdf", b"%PDF", "application/pdf")}).status_code,
            401,
        )

    def test_cross_user_isolation_and_query_contracts(self):
        tok_a = self._signup("alice@example.com", "Alice")
        tok_b = self._signup("bob@example.com", "Bob")
        headers_a = {"Authorization": f"Bearer {tok_a}"}
        headers_b = {"Authorization": f"Bearer {tok_b}"}

        # 1. Cold-start / empty DB returns 503
        with (
            patch.object(self.server, "is_lm_studio_running", return_value={"running": True}),
            patch.object(self.server, "is_db_ready", return_value={"ready": False}),
        ):
            r_empty = self.client.post("/api/query", json={"query": "Test?"}, headers=headers_a)
            self.assertEqual(r_empty.status_code, 503)

        # 2. LM Studio down returns 503
        with patch.object(self.server, "is_lm_studio_running", return_value={"running": False, "error": "down"}):
            r_down = self.client.post("/api/query", json={"query": "Test?"}, headers=headers_a)
            self.assertEqual(r_down.status_code, 503)

        # 3. Valid query creates conversation owned by Alice; force_route forwards cleanly
        def fake_run_query(query, on_chunk=None, cancel_event=None, force_route=None):
            if on_chunk:
                on_chunk("Mock ")
                on_chunk("Answer")
            return {
                "response": "Mock Answer",
                "route": force_route or "vector",
                "reasoning_trace": [{"step": "classify_query", "route_chosen": force_route or "vector", "latency_sec": 0.0}],
            }

        with (
            patch.object(self.server, "is_lm_studio_running", return_value={"running": True}),
            patch.object(self.server, "is_db_ready", return_value={"ready": True}),
            patch.object(self.server, "run_query", side_effect=fake_run_query),
        ):
            r_ok = self.client.post(
                "/api/query",
                json={"query": "How does A relate to B?", "force_route": "graph"},
                headers=headers_a,
            )
            self.assertEqual(r_ok.status_code, 200)
            self.assertEqual(r_ok.json()["route"], "graph")

            # SSE streaming contract check
            r_sse = self.client.post(
                "/api/query",
                json={"query": "Stream test", "force_route": "vector"},
                headers={**headers_a, "Accept": "text/event-stream"},
            )
            self.assertEqual(r_sse.status_code, 200)
            self.assertIn("event: token", r_sse.text)
            self.assertIn("event: complete", r_sse.text)

        convs_a = self.client.get("/api/conversations", headers=headers_a).json()
        self.assertGreaterEqual(len(convs_a), 1)
        cid = convs_a[0]["id"]

        # Bob cannot view, rename, delete, or append to Alice's conversation -> 404
        self.assertEqual(self.client.get(f"/api/conversations/{cid}", headers=headers_b).status_code, 404)
        self.assertEqual(
            self.client.patch(f"/api/conversations/{cid}", json={"title": "Hack"}, headers=headers_b).status_code,
            404,
        )
        self.assertEqual(self.client.delete(f"/api/conversations/{cid}", headers=headers_b).status_code, 404)
        with (
            patch.object(self.server, "is_lm_studio_running", return_value={"running": True}),
            patch.object(self.server, "is_db_ready", return_value={"ready": True}),
        ):
            self.assertEqual(
                self.client.post("/api/query", json={"query": "Hi", "conversation_id": cid}, headers=headers_b).status_code,
                404,
            )

        # Invalid force_route rejected by Pydantic -> 422
        self.assertEqual(
            self.client.post("/api/query", json={"query": "Hi", "force_route": "invalid"}, headers=headers_a).status_code,
            422,
        )

    def test_upload_guards_and_logout(self):
        tok = self._signup("uploader@example.com", "Uploader")
        headers = {"Authorization": f"Bearer {tok}"}

        # Concurrent processing guard -> 409
        with patch.object(self.server.processing_status, "get", return_value={"is_processing": True}):
            r_409 = self.client.post(
                "/api/upload",
                files={"files": ("doc.pdf", b"%PDF-1.4", "application/pdf")},
                headers=headers,
            )
            self.assertEqual(r_409.status_code, 409)

        # Invalid file extension -> 400
        with (
            patch.object(self.server.processing_status, "get", return_value={"is_processing": False}),
            patch.object(self.server, "is_lm_studio_running", return_value={"running": True}),
        ):
            r_400 = self.client.post(
                "/api/upload",
                files={"files": ("bad.xlsx", b"1234", "application/octet-stream")},
                headers=headers,
            )
            self.assertEqual(r_400.status_code, 400)

            # Path-traversal filename must be sanitized to basename inside UPLOADS_DIR
            with patch.object(self.server, "_process_uploaded_files") as mock_bg:
                r_trav = self.client.post(
                    "/api/upload",
                    files={"files": ("../../nested/escaped.pdf", b"%PDF-1.4", "application/pdf")},
                    headers=headers,
                )
                self.assertEqual(r_trav.status_code, 200)
                self.assertEqual(r_trav.json()["files_accepted"], ["escaped.pdf"])
                saved_arg = mock_bg.call_args[0][0][0]
                self.assertEqual(saved_arg.parent.resolve(), self.server.UPLOADS_DIR.resolve())
                self.assertEqual(saved_arg.name, "escaped.pdf")
                if saved_arg.exists():
                    saved_arg.unlink()

        # Logout revokes token
        self.assertEqual(self.client.post("/api/auth/logout", headers=headers).status_code, 204)
        self.assertEqual(self.client.get("/api/auth/me", headers=headers).status_code, 401)


class TestProfilerAuditAndReportInfrastructure(unittest.TestCase):
    """Verify SystemProfiler, measure_storage, audit CSVs, ragas dry-run, and Table 7.2/7.3 rendering."""

    def test_profiler_and_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_dir = Path(tmp) / "db_test"
            self.assertEqual(measure_storage(db_dir)["total_db_bytes"], 0)
            (db_dir / "chromadb").mkdir(parents=True)
            (db_dir / "chromadb" / "data.bin").write_bytes(b"x" * 2048)
            (db_dir / "graph.json").write_text(json.dumps({"nodes": [{"id": "1"}], "edges": []}), encoding="utf-8")
            st = measure_storage(db_dir)
            self.assertEqual(st["chromadb_bytes"], 2048)
            self.assertEqual(st["graph_nodes"], 1)

        with SystemProfiler(interval_sec=0.2, enable_gpu_counters=False) as prof:
            time.sleep(0.3)
        summary = prof.summarize()
        self.assertGreaterEqual(summary["sample_count"], 1)
        self.assertGreater(summary["duration_sec"], 0.1)

        # Multi-LUID GPU sampling isolates discrete GPU baseline/peak/shared from iGPU
        samples = [
            {
                "gpu_vram_dedicated_mb": 400.0,
                "gpu_vram_shared_mb": 3000.0,
                "gpu_util_pct": 12.0,
                "by_luid": {
                    "luid_igpu": {"dedicated_mb": 400.0, "shared_mb": 3000.0, "util_pct": 12.0},
                    "luid_dgpu": {"dedicated_mb": 100.0, "shared_mb": 150.0, "util_pct": 2.0},
                },
            },
            {
                "gpu_vram_dedicated_mb": 3200.0,
                "gpu_vram_shared_mb": 3000.0,
                "gpu_util_pct": 92.0,
                "by_luid": {
                    "luid_igpu": {"dedicated_mb": 400.0, "shared_mb": 3000.0, "util_pct": 10.0},
                    "luid_dgpu": {"dedicated_mb": 3200.0, "shared_mb": 220.0, "util_pct": 92.0},
                },
            },
        ]
        with patch("benchmarks.profiler.sample_windows_gpu_counters", side_effect=samples + [samples[-1]] * 5):
            with SystemProfiler(interval_sec=0.2, enable_gpu_counters=True) as gpu_prof:
                time.sleep(0.25)
        gpu_summary = gpu_prof.summarize()
        self.assertEqual(gpu_summary["gpu_vram_dedicated_mb_baseline"], 100.0)
        self.assertEqual(gpu_summary["gpu_vram_dedicated_mb_peak"], 3200.0)
        self.assertEqual(gpu_summary["gpu_vram_dedicated_mb_delta"], 3100.0)
        self.assertEqual(gpu_summary["gpu_vram_shared_mb_peak"], 220.0)

    def test_report_fixture_mode_and_empty_live_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            res_fixture = tmp_path / "results_fix"
            db_dir = tmp_path / "db_bench"
            out = stage_report(res_fixture, db_dir, fixture_mode=True)
            self.assertEqual(out["mode"], "fixture_dry_run")
            t72 = Path(out["table_7_2_md"]).read_text(encoding="utf-8")
            t73 = Path(out["table_7_3_md"]).read_text(encoding="utf-8")
            self.assertIn("FIXTURE / DRY-RUN PREVIEW", t72)
            self.assertIn("FIXTURE / DRY-RUN PREVIEW", t73)
            self.assertIn("Table 7.2", t72)
            self.assertIn("Table 7.3", t73)

            # Verify every Markdown table row has exact expected column count (no stray '|')
            for line in t72.splitlines():
                if line.startswith("|"):
                    self.assertEqual(line.count("|"), 7, f"Malformed Table 7.2 row: {line}")
            in_detail = False
            for line in t73.splitlines():
                if "## Table 7.3(b-detail)" in line:
                    in_detail = True
                    continue
                if line.startswith("|"):
                    expected_pipes = 11 if in_detail else 4
                    self.assertEqual(line.count("|"), expected_pipes, f"Malformed Table 7.3 row: {line}")

            with open(out["table_7_3_csv"], encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertGreater(len(rows), 15)
            self.assertTrue(all(r["measurement_mode"] == "fixture_dry_run" for r in rows))

            # Empty live mode (no JSONs yet) degrades cleanly without crashing
            res_empty = tmp_path / "results_empty"
            out_empty = stage_report(res_empty, db_dir, fixture_mode=False)
            self.assertEqual(out_empty["mode"], "live_measurement")
            t73_empty = Path(out_empty["table_7_3_md"]).read_text(encoding="utf-8")
            self.assertIn("N/A (Stage Not Run)", t73_empty)

            # Partial live query_metrics with None values must render N/A instead of 0.00%
            res_partial = tmp_path / "results_partial"
            res_partial.mkdir()
            (res_partial / "query_metrics.json").write_text(
                json.dumps(
                    {
                        "num_queries": 1,
                        "router_metrics": {"total": 0, "correct": 0, "accuracy": None, "macro_f1": None},
                        "qa_metrics": {
                            "count_non_oos": 0,
                            "token_f1_mean": None,
                            "contains_match_mean": None,
                            "exact_match_mean": None,
                            "oos_count": 0,
                            "oos_refusal_rate": None,
                        },
                    }
                ),
                encoding="utf-8",
            )
            out_partial = stage_report(res_partial, db_dir, fixture_mode=False)
            t73_partial = Path(out_partial["table_7_3_md"]).read_text(encoding="utf-8")
            self.assertIn("Acc=N/A (Not Run)", t73_partial)
            self.assertIn("Contains-EM=N/A (Not Run)", t73_partial)

    def test_load_error_accounting_and_real_uvicorn_sse_concurrency(self):
        # 1. Verify _run_concurrent_load_level never double-counts SSE error events or hides /api/conversations 500
        class FakeResp:
            def __init__(self, status_code=200, text="", lines=None):
                self.status_code = status_code
                self.text = text
                self._lines = lines or []

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def aread(self):
                return self.text.encode("utf-8")

            async def aiter_lines(self):
                for line in self._lines:
                    yield line

        class FakeAsyncClient:
            def __init__(self, conv_status=200, sse_lines=None):
                self.conv_status = conv_status
                self.sse_lines = sse_lines or []

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def get(self, *args, **kwargs):
                return FakeResp(
                    status_code=self.conv_status,
                    text="database is locked" if self.conv_status >= 500 else "[]",
                )

            def stream(self, *args, **kwargs):
                return FakeResp(status_code=200, lines=self.sse_lines)

        with patch(
            "benchmarks.run_benchmarks.httpx.AsyncClient",
            return_value=FakeAsyncClient(
                conv_status=200,
                sse_lines=["event: error", 'data: "Engine error: database is locked"', ""],
            ),
        ):
            res_err = asyncio.run(_run_concurrent_load_level("http://x", ["t"], ["q"], concurrency=1, requests_per_user=1))
        self.assertEqual(res_err["http_error_count"], 1)
        self.assertEqual(res_err["error_rate_pct"], 100.0)
        self.assertEqual(res_err["sqlite_lock_errors"], 1)
        self.assertEqual(res_err["success_count"], 0)

        with patch(
            "benchmarks.run_benchmarks.httpx.AsyncClient",
            return_value=FakeAsyncClient(
                conv_status=500,
                sse_lines=["event: complete", 'data: {"route":"vector"}', ""],
            ),
        ):
            res_conv = asyncio.run(_run_concurrent_load_level("http://x", ["t"], ["q"], concurrency=1, requests_per_user=1))
        self.assertEqual(res_conv["success_count"], 0)
        self.assertEqual(res_conv["conv_error_count"], 1)
        self.assertEqual(res_conv["error_rate_pct"], 100.0)

        # 2. End-to-end real uvicorn + SQLite WAL + SSE streaming + c=4 concurrency offline test
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_dir = tmp_path / "db_live_shim"
            up_dir = tmp_path / "up_live_shim"
            db_dir.mkdir()
            up_dir.mkdir()
            env = os.environ.copy()
            env["GRAPHRAG_DB_DIR"] = str(db_dir)
            env["GRAPHRAG_UPLOADS_DIR"] = str(up_dir)

            shim_code = (
                "import uvicorn\n"
                "from api import server\n"
                "server.is_lm_studio_running = lambda: {'running': True, 'llm_ready': True, 'embed_ready': True, 'router_ready': True}\n"
                "server.is_db_ready = lambda: {'ready': True}\n"
                "def fake_rq(q, on_chunk=None, cancel_event=None, force_route=None):\n"
                "    if on_chunk:\n"
                "        on_chunk('Hello ')\n"
                "        on_chunk('world')\n"
                "    return {'response': 'Hello world', 'route': force_route or 'vector', 'reasoning_trace': [{'step': 'classify_query', 'route_chosen': force_route or 'vector', 'latency_sec': 0.0}, {'step': 'generate_answer', 'latency_sec': 0.05, 'prompt_tokens': 12, 'completion_tokens': 2}]}\n"
                "server.run_query = fake_rq\n"
                f"uvicorn.run(server.app, host='127.0.0.1', port={port}, log_level='warning')\n"
            )
            log_file = tmp_path / "uvicorn_shim.log"
            with open(log_file, "w", encoding="utf-8") as log_fh:
                proc = subprocess.Popen(
                    [sys.executable, "-c", shim_code],
                    cwd=str(PROJECT_ROOT),
                    env=env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                )
                try:
                    base_url = f"http://127.0.0.1:{port}"
                    deadline = time.time() + 45.0
                    ready = False
                    with httpx.Client(timeout=5.0) as client:
                        while time.time() < deadline:
                            if proc.poll() is not None:
                                break
                            try:
                                if client.get(f"{base_url}/api/health").status_code == 200:
                                    ready = True
                                    break
                            except Exception:
                                pass
                            time.sleep(0.3)

                        self.assertTrue(ready, f"uvicorn shim failed to start:\n{log_file.read_text(encoding='utf-8', errors='replace')}")

                        tokens = []
                        for idx in range(4):
                            r = client.post(
                                f"{base_url}/api/auth/signup",
                                json={"name": f"U{idx}", "email": f"u{idx}@example.com", "password": "Password!123"},
                            )
                            self.assertEqual(r.status_code, 201, r.text)
                            tokens.append(r.json()["access_token"])

                        sse_res = _parse_sse_stream_sync(client, base_url, tokens[0], "Test query", force_route="graph")
                        self.assertEqual(sse_res["response"], "Hello world")
                        self.assertEqual(sse_res["route"], "graph")
                        self.assertEqual(sse_res["token_source"], "api_usage")
                        self.assertEqual(sse_res["completion_tokens"], 2)

                    load_res = asyncio.run(
                        _run_concurrent_load_level(
                            base_url=base_url,
                            tokens=tokens,
                            queries=["Q1", "Q2", "Q3", "Q4"],
                            concurrency=4,
                            requests_per_user=2,
                        )
                    )
                    self.assertEqual(load_res["success_count"], 8)
                    self.assertEqual(load_res["http_error_count"], 0)
                    self.assertEqual(load_res["sqlite_lock_errors"], 0)
                finally:
                    proc.terminate()
                    proc.wait(timeout=8.0)

    def test_local_queries_grounded_in_extracted_docx(self):
        from core.ingest import extract_text

        report_path = PROJECT_ROOT / "uploads" / "Local GraphRAG - Project Report.docx"
        if not report_path.exists():
            self.skipTest("Local GraphRAG - Project Report.docx not present")
        extracted = "\n".join(d.page_content for d in extract_text(report_path)).lower()
        local_qs = [q for q in _build_local_and_oos_queries() if q["dataset"] == "local_report"]
        self.assertEqual(len(local_qs), 3)
        expected_terms = [
            ("gemma-4-e4b", "nomic-embed-text-v1.5", "4096", "rx 6500m"),
            ("classify_query", "retrieve_vector", "retrieve_graph", "generate_answer"),
            ("localhost:1234", "chromadb", "top_k", "2 hops"),
        ]
        for q, terms in zip(local_qs, expected_terms, strict=True):
            for term in terms:
                self.assertIn(term, extracted, f"Missing term {term!r} for {q['id']} in extracted DOCX text")

    def test_audit_and_ragas_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_dir = tmp_path / "db_bench"
            res_dir = tmp_path / "results"
            db_dir.mkdir()
            res_dir.mkdir()

            qm = {
                "queries": [
                    {
                        "id": "sf_01",
                        "dataset": "scifact",
                        "actual_route": "vector",
                        "query": "What is X?",
                        "expected_answer": "X is Y.",
                        "response": "X is Y.",
                        "retrieved_doc_ids": ["scifact_1"],
                        "retrieved_contexts": ["Full context for X."],
                        "is_negative_oos": False,
                    }
                ]
            }
            qm_path = res_dir / "query_metrics.json"
            qm_path.write_text(json.dumps(qm), encoding="utf-8")
            (db_dir / "graph.json").write_text(
                json.dumps(
                    {
                        "nodes": [
                            {"id": "n1", "label": "X", "properties": {"source": "doc.pdf"}},
                            {"id": "n2", "label": "Y", "properties": {"source": "doc.pdf"}},
                        ],
                        "edges": [{"source": "n1", "relation": "is_a", "target": "n2"}],
                    }
                ),
                encoding="utf-8",
            )

            audit_res = stage_audit(db_dir, res_dir)
            self.assertEqual(audit_res["precision_rows_exported"], 1)
            self.assertEqual(audit_res["triples_exported"], 1)

            # Simulate human completing audit CSVs
            triples_csv = Path(audit_res["audit_triples_sample_csv"])
            with triples_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            rows[0]["human_valid_0_or_1"] = "1"
            with open(triples_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            parsed_audit = _read_human_audit_summary(res_dir)
            self.assertEqual(parsed_audit["triples_audited"], 1)
            self.assertEqual(parsed_audit["triple_precision"], 1.0)

            rag_dry = run_ragas_evaluation(qm_path, res_dir / "ragas_dry.json", dry_run=True)
            self.assertEqual(rag_dry["status"], "dry_run")
            self.assertEqual(rag_dry["num_evaluated"], 1)

            # Graceful missing .venv_eval diagnostic
            with patch("benchmarks.run_benchmarks.PROJECT_ROOT", tmp_path):
                rag_skip = stage_ragas(res_dir)
            self.assertEqual(rag_skip["status"], "skipped_missing_ragas_env")


if __name__ == "__main__":
    unittest.main()
