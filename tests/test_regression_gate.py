"""Automated pytest CI regression gate for prompt version transitions."""

from src.diff import classify_diff, run_comparison
from src.runner import estimate_tokens


def test_diff_classifier_labels():
    assert classify_diff(False, True) == "IMPROVED"
    assert classify_diff(True, False) == "REGRESSED"
    assert classify_diff(True, True) == "UNCHANGED_PASS"
    assert classify_diff(False, False) == "UNCHANGED_FAIL"


def test_token_estimator_positive():
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello world!") >= 3


def test_prompt_v3_passes_ci_regression_gate():
    summary = run_comparison(generate_plots=False)
    v1 = summary["versions"]["v1_baseline"]
    v2 = summary["versions"]["v2_strict_grounding"]
    v3 = summary["versions"]["v3_few_shot_guardrails"]

    # Gate 1: v3 must meet minimum production threshold (>= 85% accuracy & 100% raw JSON)
    assert v3["accuracy_pct"] >= 85.0
    assert v3["json_valid_pct"] == 100.0

    # Gate 2: v3 must improve over v1 and produce zero regressions from v1 or v2
    assert v3["accuracy_pct"] > v1["accuracy_pct"]
    assert v3["accuracy_pct"] >= v2["accuracy_pct"]
    assert summary["diffs"]["v1_to_v3"].get("REGRESSED", 0) == 0
    assert summary["diffs"]["v2_to_v3"].get("REGRESSED", 0) == 0
