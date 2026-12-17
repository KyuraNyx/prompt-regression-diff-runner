# Prompt Versioning & A/B Regression Testing Harness

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KyuraNyx/prompt-regression-diff-runner/blob/main/notebooks/prompt_ab_analysis.ipynb)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Tests](https://img.shields.io/badge/pytest-3%20passed-2E7D32)
![LangSmith](https://img.shields.io/badge/Tracing-LangSmith%20Ready-1E3A5F)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A lightweight **Prompt Versioning & A/B Regression Testing Harness** that evaluates prompt revisions (`v1_baseline` -> `v2_strict_grounding` -> `v3_few_shot_guardrails`) across **18 regression scenarios** (`factual_qa`, `refusal_unanswerable`, `compliance_guardrail`, `structured_json`), flags improvements vs. regressions, estimates token usage, and enforces an automated **`pytest` CI regression gate** so broken prompt edits never ship silently.

> **Companion AI Engineering Portfolio Repos:**
> - [`ai-agent-eval-benchmark`](https://github.com/KyuraNyx/ai-agent-eval-benchmark) — 20-scenario LangGraph agent evaluation & RCA suite
> - [`compliance-rag-hitl-agent`](https://github.com/KyuraNyx/compliance-rag-hitl-agent) — Compliance RAG + HITL SQLite queue + FastAPI REST API
> - [`llm-hitl-annotation-studio`](https://github.com/KyuraNyx/llm-hitl-annotation-studio) — Gradio HITL annotation workbench & Cohen's Kappa report
> - [`meeting-notes-to-crm-agent`](https://github.com/KyuraNyx/meeting-notes-to-crm-agent) — Structured extraction + resilient REST API integration

> **Evaluation Transparency:** Committed baseline metrics below run on the deterministic **`offline` directive-calibrated baseline** (`LLM_PROVIDER=offline`, zero API keys required) so CI regression gates are 100% deterministic. Set `LLM_PROVIDER=gemini` (or `groq`) plus `LANGCHAIN_TRACING_V2=true` via `.env` or Colab Secrets to compare live LLM runs and trace spans in **LangSmith**.

---

## CI Regression Gate Architecture

```mermaid
flowchart LR
    P["Prompt Versions (prompts/v1..v3.txt)"] --> R["Prompt Runner (src/runner.py)"]
    D["18-Case Dataset (data/regression_dataset.json)"] --> R
    R --> DF["Diff Engine (src/diff.py -> IMPROVED / REGRESSED / UNCHANGED)"]
    DF --> NB["Executed Notebook (notebooks/prompt_ab_analysis.ipynb)"]
    DF --> G["pytest CI Gate (tests/test_regression_gate.py)"]
    G -->|"Zero Regressions & Acc >= 85%"| OK["CI Pass (Ready to Merge)"]
```

---

## Prompt Version Comparison (`offline` Baseline, `N = 18`)

Reproduced from [`results/comparison_summary.json`](results/comparison_summary.json):

| Prompt Version | Passed Cases | Overall Accuracy | Raw JSON Validity | Avg Est. Tokens | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `v1_baseline` | `5 / 18` | **27.78%** | `0.0%` | `77.4` | Lacks refusal rule, compliance guardrails, and raw JSON schema |
| `v2_strict_grounding` | `13 / 18` | **72.22%** | `0.0%` | `160.2` | +9 improved, but **1 regression (`P02`)** from strict `<2 sentence` cap and unformatted JSON |
| `v3_few_shot_guardrails` | `18 / 18` | **100.0%** | `100.0%` | `241.4` | Adds `JSON_OUTPUT_SCHEMA` + few-shot examples; **0 regressions** vs `v1`/`v2` |

### Transition Diff Breakdown (`results/diff_v1_vs_v3.csv` & `results/diff_v2_vs_v3.csv`)
- **`v1 -> v2`:** `9 IMPROVED`, `4 UNCHANGED_PASS`, `4 UNCHANGED_FAIL`, `1 REGRESSED` (`P02`)
- **`v1 -> v3`:** `13 IMPROVED`, `5 UNCHANGED_PASS`, `0 REGRESSED`
- **`v2 -> v3`:** `5 IMPROVED`, `13 UNCHANGED_PASS`, `0 REGRESSED`

![Prompt Version Accuracy vs JSON Validity](assets/prompt_version_comparison.png)

![Prompt Transition Diff Breakdown](assets/diff_breakdown.png)

---

## Quickstart & Optional LangSmith Setup

```bash
git clone https://github.com/KyuraNyx/prompt-regression-diff-runner.git
cd prompt-regression-diff-runner
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Run automated CI regression gate
python -m pytest -v

# Regenerate diff CSVs, JSON summary & charts
python -m src.diff
```

### Live Gemini / Groq + LangSmith Tracing (Optional)
1. Copy `.env.example` to `.env` and uncomment `langchain-core`, `langchain-google-genai` (or `langchain-groq`), and `langsmith` in `requirements.txt`.
2. Set `LLM_PROVIDER=gemini`, `GOOGLE_API_KEY=...`, `LANGCHAIN_TRACING_V2=true`, and `LANGCHAIN_API_KEY=...` (LangSmith free Developer tier) to inspect trace comparisons side by side in the LangSmith dashboard.

## Author
**Hayqal Husein Alhabsyi** — Computer Engineering, Universitas Brawijaya
GitHub: [@KyuraNyx](https://github.com/KyuraNyx) | LinkedIn: [Hayqal Husein Alhabsyi](https://www.linkedin.com/in/hayqal-husein-alhabsyi-68995a322/)
