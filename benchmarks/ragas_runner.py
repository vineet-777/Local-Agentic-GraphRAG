"""Standalone RAGAS evaluation runner (designed for isolated .venv_eval)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _build_ragas_components(
    judge_base_url: str,
    judge_model: str,
    judge_api_key: str,
    embed_model: str,
    answer_relevancy_strictness: int | None = None,
):
    """Instantiate RAGAS LLM, embeddings, and the 4 core metrics cleanly across ragas 0.2-0.4."""
    from ragas.metrics import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    llm = None
    embeddings = None

    try:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper

        llm = LangchainLLMWrapper(
            ChatOpenAI(
                model=judge_model,
                base_url=judge_base_url,
                api_key=judge_api_key,
                temperature=0.0,
            )
        )
        embeddings = LangchainEmbeddingsWrapper(
            OpenAIEmbeddings(
                model=embed_model,
                base_url=judge_base_url,
                api_key=judge_api_key,
                check_embedding_ctx_length=False,
            )
        )
    except ImportError:
        from openai import OpenAI
        from ragas.embeddings import OpenAIEmbeddings as RagasOpenAIEmbeddings
        from ragas.llms import llm_factory

        sync_client = OpenAI(base_url=judge_base_url, api_key=judge_api_key)
        llm = llm_factory(judge_model, client=sync_client)
        embeddings = RagasOpenAIEmbeddings(client=sync_client, model=embed_model)

    strictness = (
        answer_relevancy_strictness
        if answer_relevancy_strictness is not None
        else (1 if "generativelanguage.googleapis.com" in judge_base_url else 3)
    )
    metrics = [
        Faithfulness(),
        AnswerRelevancy(strictness=strictness),
        ContextPrecision(),
        ContextRecall(),
    ]
    return llm, embeddings, metrics


def run_ragas_evaluation(
    input_path: Path,
    output_path: Path,
    judge_base_url: str = "http://localhost:1234/v1",
    judge_model: str = "google/gemma-4-e4b",
    judge_api_key: str = "lm-studio",
    embed_model: str = "text-embedding-nomic-embed-text-v1.5",
    max_samples: int | None = None,
    max_workers: int = 2,
    answer_relevancy_strictness: int | None = None,
    dry_run: bool = False,
) -> dict:
    """Evaluate query_metrics.json using official RAGAS metrics and save JSON results."""
    raw = json.loads(Path(input_path).read_text(encoding="utf-8"))
    records = raw.get("queries", raw if isinstance(raw, list) else [])
    eval_rows = [
        r for r in records
        if not r.get("is_negative_oos") and r.get("response") and r.get("retrieved_contexts")
    ]
    if max_samples is not None and max_samples > 0:
        eval_rows = eval_rows[:max_samples]

    dataset_items = [
        {
            "user_input": r["query"],
            "retrieved_contexts": list(r["retrieved_contexts"]),
            "response": r["response"],
            "reference": r.get("expected_answer", ""),
        }
        for r in eval_rows
    ]

    if dry_run:
        result = {
            "status": "dry_run",
            "judge_model": judge_model,
            "judge_base_url": judge_base_url,
            "num_evaluated": len(dataset_items),
            "scores": {
                "faithfulness": None,
                "answer_relevancy": None,
                "context_precision": None,
                "context_recall": None,
            },
            "per_query": [],
        }
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    if not dataset_items:
        result = {
            "status": "no_evaluable_rows",
            "judge_model": judge_model,
            "judge_base_url": judge_base_url,
            "num_evaluated": 0,
            "scores": {},
            "per_query": [],
        }
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    from ragas import EvaluationDataset, RunConfig, evaluate

    llm, embeddings, metrics = _build_ragas_components(
        judge_base_url=judge_base_url,
        judge_model=judge_model,
        judge_api_key=judge_api_key,
        embed_model=embed_model,
        answer_relevancy_strictness=answer_relevancy_strictness,
    )
    eval_dataset = EvaluationDataset.from_list(dataset_items)
    eval_res = evaluate(
        dataset=eval_dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=max_workers, max_retries=8, timeout=90),
        raise_exceptions=False,
    )
    df = eval_res.to_pandas()

    metric_cols = {
        "faithfulness": ["faithfulness"],
        "answer_relevancy": ["answer_relevancy", "response_relevancy"],
        "context_precision": ["context_precision", "llm_context_precision_with_reference"],
        "context_recall": ["context_recall", "llm_context_recall"],
    }
    agg_scores: dict[str, float | None] = {}
    for canonical, candidates in metric_cols.items():
        col = next((c for c in candidates if c in df.columns), None)
        if col is not None:
            vals = df[col].dropna()
            agg_scores[canonical] = round(float(vals.mean()), 4) if len(vals) > 0 else None
        else:
            agg_scores[canonical] = None

    per_query = []
    for idx, row in enumerate(eval_rows):
        q_scores = {"id": row.get("id", f"q_{idx}"), "route": row.get("actual_route") or row.get("route")}
        for canonical, candidates in metric_cols.items():
            col = next((c for c in candidates if c in df.columns), None)
            if col is not None and idx < len(df):
                val = df.iloc[idx][col]
                q_scores[canonical] = None if val != val else round(float(val), 4)
        per_query.append(q_scores)

    result = {
        "status": "ok",
        "judge_model": judge_model,
        "judge_base_url": judge_base_url,
        "self_judging_bias_note": (
            "Independent external judge used."
            if "localhost:1234" not in judge_base_url
            else "Local LM Studio judge used (note same-family model bias if judge == generator)."
        ),
        "num_evaluated": len(eval_rows),
        "scores": agg_scores,
        "per_query": per_query,
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run official RAGAS evaluation on query_metrics.json")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--judge-base-url", default="http://localhost:1234/v1")
    parser.add_argument("--judge-model", default="google/gemma-4-e4b")
    parser.add_argument("--judge-api-key", default="lm-studio")
    parser.add_argument("--embed-model", default="text-embedding-nomic-embed-text-v1.5")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--strictness", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    res = run_ragas_evaluation(
        input_path=args.input,
        output_path=args.output,
        judge_base_url=args.judge_base_url,
        judge_model=args.judge_model,
        judge_api_key=args.judge_api_key,
        embed_model=args.embed_model,
        max_samples=args.max_samples,
        max_workers=args.max_workers,
        answer_relevancy_strictness=args.strictness,
        dry_run=args.dry_run,
    )
    print(json.dumps({"status": res["status"], "scores": res["scores"]}, indent=2))


if __name__ == "__main__":
    main()
