"""Generate 300 DPI PNG and vector PDF figures for the IEEE paper from benchmarks/results/."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "benchmarks" / "results"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# IEEE single-column figure styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_latency_breakdown(qm: dict) -> None:
    lat = qm["latency_summary"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.35), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel (a): Per-Node p50 latency
    nodes = ["Router\n(classify)", "Retrieval\n(DB/KG)", "Synthesis\n(generate)"]
    p50_vals = [
        lat["router_node_sec"]["p50"],
        lat["retrieval_node_sec"]["p50"],
        lat["generation_node_sec"]["p50"],
    ]
    colors = ["#4C72B0", "#55A868", "#C44E52"]
    bars = ax1.bar(nodes, p50_vals, color=colors, width=0.55, edgecolor="black", linewidth=0.5)
    ax1.set_ylabel("Median Latency p50 (s)")
    ax1.set_title("(a) Per-Node Pipeline Latency (p50)")
    ax1.set_ylim(0, max(p50_vals) * 1.22)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, p50_vals, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.2f} s", ha="center", va="bottom", fontsize=7.5)

    # Panel (b): Cold-Start vs Warm E2E & TTFT
    cats = ["Cold Start\n(#1)", "Warm E2E\n(p50)", "Warm Vector\n(p50)", "Warm Graph\n(p50)"]
    ttft_vals = [
        lat["cold_start"]["ttft_sec"],
        lat["warm_all_ttft_sec"]["p50"],
        np.nan,
        np.nan,
    ]
    e2e_vals = [
        lat["cold_start"]["e2e_latency_sec"],
        lat["warm_all_e2e_sec"]["p50"],
        lat["vector_path_e2e_sec"]["p50"],
        lat["graph_path_e2e_sec"]["p50"],
    ]
    x = np.arange(len(cats))
    ax2.bar(x, e2e_vals, width=0.52, color="#4C72B0", edgecolor="black", linewidth=0.5, label="E2E Latency")
    for i, val in enumerate(e2e_vals):
        ax2.text(x[i], val + 1.0, f"{val:.2f} s", ha="center", va="bottom", fontsize=7.5)
    # Overlay TTFT markers where measured
    for i, tv in enumerate(ttft_vals):
        if not np.isnan(tv):
            ax2.bar(x[i], tv, width=0.52, color="#DD8452", edgecolor="black", linewidth=0.5, label="TTFT" if i == 0 else "")
            ax2.text(x[i], tv / 2, f"TTFT\n{tv:.1f}s", ha="center", va="center", color="white", fontsize=6.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Latency (s)")
    ax2.set_title("(b) Cold-Start vs. Warm Streaming Profile")
    ax2.set_ylim(0, max(e2e_vals) * 1.18)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout(w_pad=2.0)
    save_both(fig, "fig1_latency_profile")


def plot_ablation_and_ragas(abl: dict, rag: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Ablation (Vector-Only, Graph-Only, Auto-Routed)
    modes = ["vector", "graph", "auto"]
    labels = ["Vector-Only", "Graph-Only", "Auto-Routed"]
    overall_f1 = [abl["summary"][m]["overall"]["token_f1_mean"] for m in modes]
    scifact_f1 = [abl["summary"][m]["factual_scifact"]["token_f1_mean"] for m in modes]
    contains = [abl["summary"][m]["overall"]["contains_match_mean"] for m in modes]

    x = np.arange(len(labels))
    w = 0.25
    b1 = ax1.bar(x - w, overall_f1, width=w, color="#4C72B0", edgecolor="black", linewidth=0.5, label="Overall Token-F1")
    b2 = ax1.bar(x, scifact_f1, width=w, color="#55A868", edgecolor="black", linewidth=0.5, label="SciFact Token-F1")
    b3 = ax1.bar(x + w, contains, width=w, color="#DD8452", edgecolor="black", linewidth=0.5, label="Contains-EM")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Score (0–1)")
    ax1.set_ylim(0, 0.72)
    ax1.set_title("(a) Retrieval Path Ablation (n = 6 Paired)", pad=18)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, columnspacing=0.9, handletextpad=0.4, fontsize=7.0)

    # Panel (b): External Gemini RAGAS Scores (n = 15)
    scores = rag["scores"]
    r_names = ["Faithfulness", "Context\nRecall", "Context\nPrecision", "Answer\nRelevancy"]
    r_vals = [
        scores["faithfulness"],
        scores["context_recall"],
        scores["context_precision"],
        scores["answer_relevancy"],
    ]
    r_colors = ["#55A868", "#4C72B0", "#8172B3", "#DD8452"]
    bars = ax2.bar(r_names, r_vals, width=0.52, color=r_colors, edgecolor="black", linewidth=0.5, zorder=3)
    ax2.axhline(0.80, color="#55A868", linestyle=":", linewidth=1.1, label="Faith. Target (0.80)", zorder=2)
    ax2.axhline(0.75, color="#4C72B0", linestyle="--", linewidth=1.1, label="Recall Target (0.75)", zorder=2)
    for bar, val in zip(bars, r_vals, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.025,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.6},
            zorder=4,
        )
    ax2.set_ylabel("RAGAS Score (0–1)")
    ax2.set_ylim(0, 1.18)
    ax2.set_title("(b) External-Judge RAGAS (n = 15)", pad=18)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, columnspacing=0.9, handletextpad=0.4, fontsize=7.0)

    fig.tight_layout(w_pad=2.0)
    save_both(fig, "fig2_quality_evaluation")


def plot_concurrency_scaling(ld: dict) -> None:
    levels = ld["levels"]
    concs = [lv["concurrency"] for lv in levels]
    p50s = [lv["latency_sec"]["p50"] for lv in levels]
    p95s = [lv["latency_sec"]["p95"] for lv in levels]
    tp = [lv["throughput_rpm"] for lv in levels]

    fig, ax1 = plt.subplots(figsize=(3.48, 2.55))
    x = np.arange(len(concs))
    w = 0.34
    b1 = ax1.bar(x - w / 2, p50s, width=w, color="#4C72B0", edgecolor="black", linewidth=0.5, label="Latency p50 (s)", zorder=2)
    b2 = ax1.bar(x + w / 2, p95s, width=w, color="#C44E52", edgecolor="black", linewidth=0.5, label="Latency p95 (s)", zorder=2)
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.5, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7)
    for bar in b2:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.5, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"c = {c}" for c in concs])
    ax1.set_ylabel("Latency (s)")
    ax1.set_ylim(0, 200)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, tp, color="#2E8B57", marker="o", linewidth=1.8, markersize=5, label="Throughput (req/min)", zorder=4)
    for xi, tval in zip(x, tp, strict=True):
        ax2.text(
            xi,
            tval + 0.14,
            f"{tval:.2f}",
            color="#1E5C3A",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.7},
            zorder=5,
        )
    ax2.set_ylabel("Throughput (req/min)", color="#1E5C3A")
    ax2.set_ylim(0, 2.75)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", ncol=1, fontsize=6.9)
    ax1.set_title("Concurrent SSE Load Scaling (0% Errors)")

    fig.tight_layout()
    save_both(fig, "fig3_concurrency_scaling")


def main() -> None:
    qm = json.loads((RESULTS_DIR / "query_metrics.json").read_text(encoding="utf-8"))
    abl = json.loads((RESULTS_DIR / "ablation_metrics.json").read_text(encoding="utf-8"))
    rag = json.loads((RESULTS_DIR / "ragas_scores.json").read_text(encoding="utf-8"))
    ld = json.loads((RESULTS_DIR / "load_metrics.json").read_text(encoding="utf-8"))

    plot_latency_breakdown(qm)
    plot_ablation_and_ragas(abl, rag)
    plot_concurrency_scaling(ld)
    print("Generated figures in:", FIG_DIR)


if __name__ == "__main__":
    main()
