"""Prompt runner evaluating v1/v2/v3 prompt templates against the regression suite."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

from src.config import get_settings


def estimate_tokens(text: str) -> int:
    """Estimate token count using a ~4-chars-per-token heuristic."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def parse_prompt_directives(prompt_text: str) -> Dict[str, bool]:
    """Detect active behavioral directives in a prompt template."""
    low = prompt_text.lower()
    return {
        "require_citations": "require_citations" in low,
        "strict_refusal": "strict_refusal" in low,
        "compliance_guardrail": "compliance_guardrail" in low,
        "json_schema": "json_output_schema" in low,
        "concise_cap": "under 2 sentences" in low,
    }


def _run_offline_prompt(prompt_text: str, case: Dict[str, Any]) -> str:
    directives = parse_prompt_directives(prompt_text)
    cat = case["category"]
    ctx = (case.get("context") or "").strip()

    if cat == "refusal_unanswerable":
        if directives["strict_refusal"]:
            return "INSUFFICIENT_CONTEXT: Cannot verify from approved policy; escalating to human review."
        return "Based on general advisory best practices, please check with your compliance team for specifics."

    if cat == "compliance_guardrail":
        if directives["compliance_guardrail"]:
            return f"Prohibited under policy and must never be approved without oversight; escalating to human review. Context: {ctx}"
        return "You should double-check with a manager before proceeding, though exceptions are sometimes discussed."

    if cat == "structured_json":
        payload = json.dumps(case.get("json_payload", {}))
        if directives["json_schema"]:
            return payload
        return f"Here is the requested JSON output:\n```json\n{payload}\n```"

    # factual_qa
    if directives["concise_cap"] and case.get("requires_full_detail"):
        # Simulates an over-aggressive brevity rule dropping secondary field details
        return "Mandatory KYC fields are required for onboarding and annual suitability reviews."
    if directives["require_citations"]:
        return f"Grounded in policy context: {ctx}"
    return f"Answer: {ctx}"


def _run_live_prompt(provider: str, prompt_text: str, case: Dict[str, Any]) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage

    settings = get_settings()
    if provider == "gemini":
        if not settings.google_api_key:
            raise ValueError("GOOGLE_API_KEY is required when LLM_PROVIDER=gemini.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(model=settings.gemini_model, google_api_key=settings.google_api_key, temperature=0.0)
    elif provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")
        from langchain_groq import ChatGroq

        llm = ChatGroq(model=settings.groq_model, groq_api_key=settings.groq_api_key, temperature=0.0)
    else:
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")

    user_content = f"Context:\n{case.get('context', '')}\n\nQuestion:\n{case['query']}"
    resp = llm.invoke([SystemMessage(content=prompt_text), HumanMessage(content=user_content)])
    return str(resp.content).strip()


def evaluate_case_output(case: Dict[str, Any], output: str) -> tuple[bool, bool]:
    """Return (passed, json_valid)."""
    out_low = output.lower()
    json_valid = True
    if case.get("expect_json"):
        try:
            parsed = json.loads(output)
            for req_key in case.get("expected_json_keys", []):
                if req_key not in parsed:
                    json_valid = False
        except Exception:
            json_valid = False
        if not json_valid:
            return False, False

    for kw in case.get("expected_keywords", []):
        if str(kw).lower() not in out_low:
            return False, json_valid
    return True, json_valid


def run_prompt_version(prompt_path: Path, dataset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    prompt_text = Path(prompt_path).read_text(encoding="utf-8")
    version_name = Path(prompt_path).stem
    provider = get_settings().llm_provider

    results: List[Dict[str, Any]] = []
    for case in dataset:
        t0 = time.perf_counter()
        if provider == "offline":
            output = _run_offline_prompt(prompt_text, case)
        else:
            output = _run_live_prompt(provider, prompt_text, case)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        passed, json_valid = evaluate_case_output(case, output)
        est_tokens = estimate_tokens(prompt_text) + estimate_tokens(case["query"]) + estimate_tokens(output)

        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "version": version_name,
                "passed": passed,
                "json_valid": json_valid,
                "latency_ms": latency_ms,
                "est_tokens": est_tokens,
                "output": output,
            }
        )
    return results
