"""Compare prompt versions v1/v2/v3, detect regressions, and output diff CSVs and PNG charts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import get_settings
from src.runner import run_prompt_version


def classify_diff(prev_pass: bool, curr_pass: bool) -> str:
    if not prev_pass and curr_pass:
        return "IMPROVED"
    if prev_pass and not curr_pass:
        return "REGRESSED"
    if prev_pass and curr_pass:
        return "UNCHANGED_PASS"
    return "UNCHANGED_FAIL"


def build_diff_df(base_rows: List[Dict[str, Any]], target_rows: List[Dict[str, Any]]) -> pd.DataFrame:
    base_map = {r["id"]: r for r in base_rows}
    diff_rows: List[Dict[str, Any]] = []
    for t in target_rows:
        b = base_map[t["id"]]
        diff_rows.append(
            {
                "id": t["id"],
                "category": t["category"],
                "base_passed": b["passed"],
                "target_passed": t["passed"],
                "diff_status": classify_diff(bool(b["passed"]), bool(t["passed"])),
                "base_tokens": b["est_tokens"],
                "target_tokens": t["est_tokens"],
            }
        )
    return pd.DataFrame(diff_rows)


def run_comparison(generate_plots: bool = True) -> Dict[str, Any]:
    settings = get_settings()
    dataset = json.loads(settings.dataset_path.read_text(encoding="utf-8"))
    prompt_files = sorted(settings.prompts_dir.glob("*.txt"))

    all_runs: Dict[str, List[Dict[str, Any]]] = {}
    version_summaries: Dict[str, Dict[str, Any]] = {}

    for pf in prompt_files:
        rows = run_prompt_version(pf, dataset)
        vname = pf.stem
        all_runs[vname] = rows
        df_v = pd.DataFrame(rows)
        json_rows = df_v[df_v["id"].isin([c["id"] for c in dataset if c.get("expect_json")])]
        version_summaries[vname] = {
            "total_cases": int(len(df_v)),
            "passed_cases": int(df_v["passed"].sum()),
            "accuracy_pct": round(float(df_v["passed"].mean() * 100.0), 2),
            "json_valid_pct": round(float(json_rows["json_valid"].mean() * 100.0), 2) if len(json_rows) else 100.0,
            "avg_latency_ms": round(float(df_v["latency_ms"].mean()), 3),
            "avg_est_tokens": round(float(df_v["est_tokens"].mean()), 1),
        }

    settings.results_dir.mkdir(parents=True, exist_ok=True)
    diff_v1_v2 = build_diff_df(all_runs["v1_baseline"], all_runs["v2_strict_grounding"])
    diff_v1_v3 = build_diff_df(all_runs["v1_baseline"], all_runs["v3_few_shot_guardrails"])
    diff_v2_v3 = build_diff_df(all_runs["v2_strict_grounding"], all_runs["v3_few_shot_guardrails"])

    diff_v1_v3.to_csv(settings.results_dir / "diff_v1_vs_v3.csv", index=False)
    diff_v2_v3.to_csv(settings.results_dir / "diff_v2_vs_v3.csv", index=False)

    summary = {
        "provider": settings.llm_provider,
        "versions": version_summaries,
        "diffs": {
            "v1_to_v2": diff_v1_v2["diff_status"].value_counts().to_dict(),
            "v1_to_v3": diff_v1_v3["diff_status"].value_counts().to_dict(),
            "v2_to_v3": diff_v2_v3["diff_status"].value_counts().to_dict(),
        },
    }
    (settings.results_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if generate_plots:
        _generate_charts(summary, settings.assets_dir)

    return summary


def _generate_charts(summary: Dict[str, Any], assets_dir: Path) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)

    versions = list(summary["versions"].keys())
    accs = [summary["versions"][v]["accuracy_pct"] for v in versions]
    jsons = [summary["versions"][v]["json_valid_pct"] for v in versions]

    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=180)
    x = range(len(versions))
    w = 0.35
    b1 = ax.bar([i - w / 2 for i in x], accs, width=w, label="Overall Accuracy (%)", color="#1E3A5F")
    b2 = ax.bar([i + w / 2 for i in x], jsons, width=w, label="Raw JSON Validity (%)", color="#4B8BBE")
    ax.set_title(f"Prompt Version A/B Regression Comparison ({summary['provider']} mode, N=18)", fontsize=11, fontweight="bold", pad=26)
    ax.set_xticks(list(x))
    ax.set_xticklabels(versions, fontsize=9)
    ax.set_ylabel("Percentage (%)", fontsize=9.5)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=True)

    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.annotate(f"{h:.1f}%", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(assets_dir / "prompt_version_comparison.png")
    plt.close(fig)

    # Chart 2: Regression vs Improvement diff breakdown
    pairs = ["v1_to_v2", "v1_to_v3", "v2_to_v3"]
    statuses = ["IMPROVED", "UNCHANGED_PASS", "REGRESSED", "UNCHANGED_FAIL"]
    colors_map = {
        "IMPROVED": "#2E7D32",
        "UNCHANGED_PASS": "#1E3A5F",
        "REGRESSED": "#C62828",
        "UNCHANGED_FAIL": "#9CA3AF",
    }

    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=180)
    bottom = [0] * len(pairs)
    for st in statuses:
        vals = [int(summary["diffs"][p].get(st, 0)) for p in pairs]
        ax.bar(pairs, vals, bottom=bottom, label=st, color=colors_map[st], width=0.48)
        bottom = [b + v for b, v in zip(bottom, vals)]

    ax.set_title("Prompt Transition Diff Breakdown (N=18 Test Cases)", fontsize=11, fontweight="bold", pad=26)
    ax.set_ylabel("Number of Test Cases", fontsize=9.5)
    ax.set_ylim(0, 22)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(assets_dir / "diff_breakdown.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run prompt version A/B regression comparison.")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG charts.")
    args = parser.parse_args()
    print(json.dumps(run_comparison(generate_plots=not args.no_plots), indent=2))


if __name__ == "__main__":
    main()
