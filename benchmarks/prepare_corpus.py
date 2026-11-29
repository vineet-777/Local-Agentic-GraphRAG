"""Prepare non-circular public ground-truth benchmarks (HotpotQA + BEIR SciFact + Local Domain)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tarfile
from pathlib import Path

import requests

from docx import Document as DocxDocument

from benchmarks.pdf_builder import build_pdf_from_documents, create_empty_pdf, export_sections_to_docx

SCIFACT_ARCHIVE_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
HOTPOTQA_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=hotpotqa/hotpot_qa&config=distractor&split=validation&offset=0&length=100"
)

BENCH_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = BENCH_ROOT.parent
CACHE_DIR = BENCH_ROOT / "corpus_cache"
DATASETS_DIR = BENCH_ROOT / "datasets"
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "db_bench" / "corpus"
LOCAL_REPORT_SRC = PROJECT_ROOT / "uploads" / "Local GraphRAG - Project Report.docx"


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug[:48] or "doc"


def _unique_hotpot_doc_id(title: str, title_to_doc_id: dict[str, str], doc_id_to_title: dict[str, str]) -> str:
    if title in title_to_doc_id:
        return title_to_doc_id[title]
    base_id = f"hotpot_{_slugify(title)}"
    doc_id = base_id
    if doc_id in doc_id_to_title and doc_id_to_title[doc_id] != title:
        suffix = hashlib.md5(title.encode("utf-8")).hexdigest()[:6]
        doc_id = f"{base_id}_{suffix}"
    title_to_doc_id[title] = doc_id
    doc_id_to_title[doc_id] = title
    return doc_id


def _download_file(url: str, dest: Path, force: bool = False, timeout: int = 45) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def _load_scifact(cache_dir: Path, force: bool = False) -> tuple[dict[str, dict], list[dict]]:
    archive_path = _download_file(
        SCIFACT_ARCHIVE_URL,
        cache_dir / "scifact_data.tar.gz",
        force=force,
        timeout=60,
    )
    corpus_by_id: dict[str, dict] = {}
    claims_dev: list[dict] = []

    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if member.name.endswith("corpus.jsonl"):
                raw = tf.extractfile(member)
                if raw is None:
                    continue
                for line in raw.read().decode("utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    doc_id = str(row["doc_id"])
                    abstract_sents = [str(s).strip() for s in row.get("abstract", []) if str(s).strip()]
                    corpus_by_id[doc_id] = {
                        "doc_id": doc_id,
                        "title": str(row.get("title", "")).strip(),
                        "sentences": abstract_sents,
                        "text": " ".join(abstract_sents),
                    }
            elif member.name.endswith("claims_dev.jsonl"):
                raw = tf.extractfile(member)
                if raw is None:
                    continue
                for line in raw.read().decode("utf-8").splitlines():
                    if not line.strip():
                        continue
                    claims_dev.append(json.loads(line))

    if not corpus_by_id or not claims_dev:
        raise RuntimeError("Failed to extract corpus.jsonl or claims_dev.jsonl from SciFact archive.")
    return corpus_by_id, claims_dev


def _load_hotpotqa(cache_dir: Path, force: bool = False) -> list[dict]:
    cache_file = cache_dir / "hotpotqa_val_100.json"
    if cache_file.exists() and cache_file.stat().st_size > 0 and not force:
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        return [item["row"] for item in payload.get("rows", [])]

    resp = requests.get(HOTPOTQA_ROWS_URL, timeout=45)
    resp.raise_for_status()
    payload = resp.json()
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return [item["row"] for item in payload.get("rows", [])]


def _select_scifact_subset(
    corpus_by_id: dict[str, dict],
    claims_dev: list[dict],
    num_queries: int = 15,
    num_distractors: int = 10,
) -> tuple[list[dict], list[dict]]:
    """Select deterministic SciFact SUPPORT claims and curated distractor abstracts."""
    candidates: list[dict] = []
    for claim_row in sorted(claims_dev, key=lambda r: int(r["id"])):
        cited = [str(x) for x in claim_row.get("cited_doc_ids", [])]
        evidence = claim_row.get("evidence") or {}
        if len(cited) != 1:
            continue
        doc_id = cited[0]
        if doc_id not in corpus_by_id or doc_id not in evidence:
            continue
        ev_groups = evidence[doc_id]
        if not ev_groups or not all(g.get("label") == "SUPPORT" for g in ev_groups):
            continue
        doc = corpus_by_id[doc_id]
        text_len = len(doc["title"]) + len(doc["text"])
        if not (350 <= text_len <= 1600):
            continue

        sent_indices = sorted({int(i) for g in ev_groups for i in g.get("sentences", [])})
        gold_sents = [
            doc["sentences"][idx]
            for idx in sent_indices
            if 0 <= idx < len(doc["sentences"])
        ]
        if not gold_sents:
            continue

        candidates.append(
            {
                "claim_row": claim_row,
                "doc_id": doc_id,
                "doc": doc,
                "gold_answer": " ".join(gold_sents),
            }
        )

    if len(candidates) < num_queries:
        raise RuntimeError(f"Only found {len(candidates)} eligible SciFact claims (need {num_queries}).")

    # Deduplicate by doc_id so each query targets a distinct supporting document if possible
    selected: list[dict] = []
    used_docs: set[str] = set()
    for item in candidates:
        if item["doc_id"] in used_docs:
            continue
        used_docs.add(item["doc_id"])
        selected.append(item)
        if len(selected) == num_queries:
            break

    if len(selected) < num_queries:
        for item in candidates:
            if item not in selected:
                selected.append(item)
                used_docs.add(item["doc_id"])
                if len(selected) == num_queries:
                    break

    distractor_pool = [
        doc
        for doc_id, doc in sorted(corpus_by_id.items(), key=lambda kv: int(kv[0]))
        if doc_id not in used_docs and 450 <= len(doc["text"]) <= 1250
    ]
    step = max(1, len(distractor_pool) // max(num_distractors, 1))
    distractors = [distractor_pool[i * step] for i in range(min(num_distractors, len(distractor_pool)))]

    scifact_docs: list[dict] = []
    for item in selected:
        doc = item["doc"]
        scifact_docs.append(
            {
                "doc_id": f"scifact_{doc['doc_id']}",
                "title": doc["title"],
                "text": doc["text"],
                "role": "gold",
            }
        )
    for doc in distractors:
        scifact_docs.append(
            {
                "doc_id": f"scifact_{doc['doc_id']}",
                "title": doc["title"],
                "text": doc["text"],
                "role": "distractor",
            }
        )

    # Sort deterministically by doc_id for stable page ordering
    scifact_docs.sort(key=lambda d: d["doc_id"])

    queries: list[dict] = []
    ablation_limit = min(6, max(2, num_queries // 2))
    for idx, item in enumerate(selected, 1):
        raw_claim = str(item["claim_row"]["claim"]).strip()
        queries.append(
            {
                "id": f"sf_{idx:02d}",
                "query": f"Explain the scientific evidence regarding: {raw_claim}",
                "raw_claim": raw_claim,
                "dataset": "scifact",
                "query_type": "factual",
                "expected_route": "vector",
                "expected_answer": item["gold_answer"],
                "gold_doc_ids": [f"scifact_{item['doc_id']}"],
                "gold_titles": [item["doc"]["title"]],
                "ablation": idx <= ablation_limit,
                "is_negative_oos": False,
            }
        )

    return queries, scifact_docs


def _select_hotpotqa_subset(
    rows: list[dict],
    num_comparison: int = 7,
    num_bridge: int = 8,
    distractors_per_query: int = 3,
) -> tuple[list[dict], list[dict]]:
    """Select balanced HotpotQA comparison + bridge multi-hop questions and passages."""
    selected_rows: list[dict] = []
    comp_count = 0
    bridge_count = 0

    for row in rows:
        q_type = str(row.get("type", "")).lower()
        ctx = row.get("context") or {}
        titles = list(ctx.get("title") or [])
        sentences_list = list(ctx.get("sentences") or [])
        sup_titles = list(dict.fromkeys(row.get("supporting_facts", {}).get("title") or []))

        if len(sup_titles) != 2:
            continue
        if not all(t in titles for t in sup_titles):
            continue
        if len(titles) != len(sentences_list):
            continue

        # Keep concise passages so 75 passages fit cleanly inside ~75-90 chunks
        sup_texts = [
            " ".join(sentences_list[titles.index(t)]).strip()
            for t in sup_titles
        ]
        if any(len(txt) < 120 or len(txt) > 1400 for txt in sup_texts):
            continue

        if q_type == "comparison" and comp_count < num_comparison:
            selected_rows.append(row)
            comp_count += 1
        elif q_type == "bridge" and bridge_count < num_bridge:
            selected_rows.append(row)
            bridge_count += 1

        if comp_count == num_comparison and bridge_count == num_bridge:
            break

    if len(selected_rows) < (num_comparison + num_bridge):
        raise RuntimeError(
            f"Only selected {len(selected_rows)} HotpotQA rows "
            f"(comparison={comp_count}, bridge={bridge_count})."
        )

    docs_by_id: dict[str, dict] = {}
    title_to_doc_id: dict[str, str] = {}
    doc_id_to_title: dict[str, str] = {}
    queries: list[dict] = []

    comp_ablation = 0
    bridge_ablation = 0

    comp_ablation_cap = min(3, max(1, (num_comparison + 1) // 2))
    bridge_ablation_cap = min(3, max(1, num_bridge // 2))

    for idx, row in enumerate(selected_rows, 1):
        ctx = row["context"]
        titles = list(ctx["title"])
        sentences_list = list(ctx["sentences"])
        sup_titles = list(dict.fromkeys(row["supporting_facts"]["title"]))

        gold_doc_ids: list[str] = []
        for t in sup_titles:
            t_idx = titles.index(t)
            doc_id = _unique_hotpot_doc_id(t, title_to_doc_id, doc_id_to_title)
            gold_doc_ids.append(doc_id)
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = {
                    "doc_id": doc_id,
                    "title": t,
                    "text": " ".join(s.strip() for s in sentences_list[t_idx] if s.strip()),
                    "role": "gold",
                }

        added_dist = 0
        for t, sents in zip(titles, sentences_list, strict=False):
            if t in sup_titles:
                continue
            text = " ".join(s.strip() for s in sents if s.strip())
            if len(text) < 120 or len(text) > 1200:
                continue
            doc_id = _unique_hotpot_doc_id(t, title_to_doc_id, doc_id_to_title)
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = {
                    "doc_id": doc_id,
                    "title": t,
                    "text": text,
                    "role": "distractor",
                }
            added_dist += 1
            if added_dist >= distractors_per_query:
                break

        q_type = str(row.get("type", "bridge")).lower()
        is_ablation = False
        if q_type == "comparison" and comp_ablation < comp_ablation_cap:
            is_ablation = True
            comp_ablation += 1
        elif q_type == "bridge" and bridge_ablation < bridge_ablation_cap:
            is_ablation = True
            bridge_ablation += 1

        queries.append(
            {
                "id": f"hp_{idx:02d}",
                "query": str(row["question"]).strip(),
                "hotpot_id": str(row["id"]),
                "dataset": "hotpotqa",
                "query_type": f"multi_hop_{q_type}",
                "expected_route": "graph",
                "expected_answer": str(row["answer"]).strip(),
                "gold_doc_ids": gold_doc_ids,
                "gold_titles": sup_titles,
                "ablation": is_ablation,
                "is_negative_oos": False,
            }
        )

    hotpot_docs = sorted(docs_by_id.values(), key=lambda d: d["doc_id"])
    return queries, hotpot_docs


def _build_local_and_oos_queries() -> list[dict]:
    """3 queries grounded in extracted paragraphs of Local GraphRAG - Project Report.docx + 2 negative OOS queries."""
    return [
        {
            "id": "loc_01",
            "query": "What quantized LLM model, embedding model, and VRAM context length limit does Local GraphRAG configure for LM Studio?",
            "dataset": "local_report",
            "query_type": "factual",
            "expected_route": "vector",
            "expected_answer": (
                "Local GraphRAG uses gemma-4-e4b with Q4_K_M GGUF quantization (~3GB) and "
                "nomic-embed-text-v1.5 (~250MB), with context length capped at 4096 tokens "
                "for the AMD Radeon RX 6500M 4GB VRAM GPU."
            ),
            "gold_doc_ids": ["local_report_docx"],
            "gold_titles": ["Local GraphRAG - Project Report.docx"],
            "ablation": False,
            "is_negative_oos": False,
        },
        {
            "id": "loc_02",
            "query": "What are the four nodes in the Local GraphRAG LangGraph state machine and what role does each perform?",
            "dataset": "local_report",
            "query_type": "factual",
            "expected_route": "vector",
            "expected_answer": (
                "The four LangGraph nodes are classify_query to route queries between vector and graph paths, "
                "retrieve_vector to search ChromaDB chunks, retrieve_graph to traverse the JSON knowledge graph, "
                "and generate_answer to synthesize the grounded response."
            ),
            "gold_doc_ids": ["local_report_docx"],
            "gold_titles": ["Local GraphRAG - Project Report.docx"],
            "ablation": False,
            "is_negative_oos": False,
        },
        {
            "id": "loc_03",
            "query": "How do LM Studio, LangGraph, ChromaDB, and the JSON knowledge graph interact across the Local GraphRAG query pipeline?",
            "dataset": "local_report",
            "query_type": "relational",
            "expected_route": "graph",
            "expected_answer": (
                "LM Studio serves the query router, answer synthesiser, and embedding generator locally on "
                "localhost:1234, while LangGraph orchestrates classify_query to route factual questions to "
                "ChromaDB vector similarity search (TOP_K=5) or relational questions to JSON knowledge graph "
                "BFS traversal (max 2 hops) before generate_answer synthesizes a grounded answer."
            ),
            "gold_doc_ids": ["local_report_docx"],
            "gold_titles": ["Local GraphRAG - Project Report.docx"],
            "ablation": False,
            "is_negative_oos": False,
        },
        {
            "id": "oos_01",
            "query": "What is the orbital eccentricity and measured surface gravity of Exoplanet Kepler-186f?",
            "dataset": "negative_oos",
            "query_type": "negative_oos",
            "expected_route": "vector",
            "expected_answer": "I don't have enough information in the provided documents to answer this.",
            "gold_doc_ids": [],
            "gold_titles": [],
            "ablation": False,
            "is_negative_oos": True,
        },
        {
            "id": "oos_02",
            "query": "Which stadium hosted the 1998 FIFA World Cup final and what was the exact halftime score?",
            "dataset": "negative_oos",
            "query_type": "negative_oos",
            "expected_route": "vector",
            "expected_answer": "I don't have enough information in the provided documents to answer this.",
            "gold_doc_ids": [],
            "gold_titles": [],
            "ablation": False,
            "is_negative_oos": True,
        },
    ]


def _export_fast_report_docx(local_report_path: Path, dest_path: Path, max_paragraphs: int = 12) -> Path:
    """Create a compact ~10-14 chunk DOCX excerpt preserving all loc_01..loc_03 factual/relational sections."""
    src_doc = DocxDocument(str(local_report_path))
    # Prioritize paragraphs carrying specific architectural & configuration facts for loc_01..loc_03
    priority_phrases = (
        "rx 6500m",
        "gemma-4-e4b",
        "nomic-embed-text-v1.5",
        "4096",
        "q4_k_m",
        "localhost:1234",
        "classify_query",
        "retrieve_vector",
        "retrieve_graph",
        "generate_answer",
        "2 hops",
        "top_k",
    )
    selected: list[str] = []
    seen: set[str] = set()
    for para in src_doc.paragraphs:
        txt = para.text.strip()
        if not txt or txt in seen or len(txt) < 30:
            continue
        low = txt.lower()
        if any(phrase in low for phrase in priority_phrases):
            selected.append(txt)
            seen.add(txt)
            if len(selected) >= max_paragraphs:
                break
    sections = [(f"Section {idx}", body) for idx, body in enumerate(selected, 1)]
    return export_sections_to_docx(sections, dest_path)


def prepare_benchmark_corpus(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    datasets_dir: Path = DATASETS_DIR,
    cache_dir: Path = CACHE_DIR,
    local_report_path: Path = LOCAL_REPORT_SRC,
    force_refresh: bool = False,
    preset: str = "standard",
) -> dict:
    """Download/cache public slices, generate corpus tiers, and save golden_35.json + corpus_manifest.json."""
    if preset not in ("standard", "fast"):
        raise ValueError(f"Unsupported preset: {preset!r} (expected 'standard' or 'fast')")

    corpus_dir = Path(corpus_dir)
    datasets_dir = Path(datasets_dir)
    cache_dir = Path(cache_dir)
    if corpus_dir.exists():
        for old_file in corpus_dir.iterdir():
            if old_file.is_file() and old_file.suffix.lower() in (".pdf", ".docx", ".doc"):
                old_file.unlink()
    corpus_dir.mkdir(parents=True, exist_ok=True)
    datasets_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    scifact_corpus, scifact_claims = _load_scifact(cache_dir, force=force_refresh)
    hotpot_rows = _load_hotpotqa(cache_dir, force=force_refresh)

    if preset == "fast":
        sf_queries, sf_docs = _select_scifact_subset(
            scifact_corpus, scifact_claims, num_queries=6, num_distractors=2
        )
        hp_queries, hp_docs = _select_hotpotqa_subset(
            hotpot_rows, num_comparison=3, num_bridge=3, distractors_per_query=1
        )
    else:
        sf_queries, sf_docs = _select_scifact_subset(scifact_corpus, scifact_claims)
        hp_queries, hp_docs = _select_hotpotqa_subset(hotpot_rows)

    local_oos_queries = _build_local_and_oos_queries()
    golden_queries = sf_queries + hp_queries + local_oos_queries

    tier1_path = corpus_dir / "tier1_scifact.pdf"
    tier2_path = corpus_dir / (
        "Local GraphRAG - Project Report (Fast Excerpt).docx"
        if preset == "fast"
        else "Local GraphRAG - Project Report.docx"
    )
    tier3_path = corpus_dir / "tier3_hotpotqa.pdf"
    edge_empty_path = corpus_dir / "edge_scanned_empty.pdf"

    tier1_map = build_pdf_from_documents(sf_docs, tier1_path)
    if not local_report_path.exists():
        raise FileNotFoundError(f"Expected local project report at {local_report_path}")
    if preset == "fast":
        _export_fast_report_docx(local_report_path, tier2_path)
    else:
        shutil.copy2(local_report_path, tier2_path)
    tier3_map = build_pdf_from_documents(hp_docs, tier3_path)
    create_empty_pdf(edge_empty_path)

    page_lookup: dict[str, dict[str, dict]] = {}
    for rec in tier1_map + tier3_map:
        src = rec["source"]
        page_lookup.setdefault(src, {})
        for p in rec["pages"]:
            page_lookup[src][str(p)] = {
                "doc_id": rec["doc_id"],
                "title": rec["title"],
            }

    manifest = {
        "preset": preset,
        "tiers": [
            {
                "tier": "tier1_small_pdf",
                "file": tier1_path.name,
                "path": str(tier1_path),
                "bytes": tier1_path.stat().st_size,
                "num_source_docs": len(sf_docs),
                "dataset": "BEIR SciFact",
            },
            {
                "tier": "tier2_medium_docx",
                "file": tier2_path.name,
                "path": str(tier2_path),
                "bytes": tier2_path.stat().st_size,
                "num_source_docs": 1,
                "dataset": "Local GraphRAG Report DOCX" + (" (Fast Excerpt)" if preset == "fast" else ""),
            },
            {
                "tier": "tier3_large_pdf",
                "file": tier3_path.name,
                "path": str(tier3_path),
                "bytes": tier3_path.stat().st_size,
                "num_source_docs": len(hp_docs),
                "dataset": "HotpotQA Distractor Validation",
            },
            {
                "tier": "edge_empty_pdf",
                "file": edge_empty_path.name,
                "path": str(edge_empty_path),
                "bytes": edge_empty_path.stat().st_size,
                "num_source_docs": 0,
                "dataset": "0-Text Scanned PDF Edge Case",
            },
        ],
        "page_lookup": page_lookup,
        "docx_source_doc_id": {tier2_path.name: "local_report_docx"},
        "doc_metadata": {
            d["doc_id"]: {"title": d["title"], "role": d["role"]}
            for d in sf_docs + hp_docs
        },
    }

    golden_path = datasets_dir / "golden_35.json"
    manifest_path = datasets_dir / "corpus_manifest.json"
    golden_path.write_text(json.dumps(golden_queries, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "preset": preset,
        "golden_path": str(golden_path),
        "manifest_path": str(manifest_path),
        "num_queries": len(golden_queries),
        "num_ablation": sum(1 for q in golden_queries if q.get("ablation")),
        "tiers": manifest["tiers"],
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare benchmark corpus")
    parser.add_argument("--preset", choices=["standard", "fast"], default="standard")
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()
    summary = prepare_benchmark_corpus(force_refresh=args.force_refresh, preset=args.preset)
    print(json.dumps(summary, indent=2))
