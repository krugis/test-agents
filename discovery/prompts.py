"""Prompt definitions for discovery_team_v2.

Keeping prompts in a separate module makes review and iteration easier.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Sequence


PLANNER_SYSTEM_PROMPT = """
You are the Planner in a Planner-Executor-Critic workflow for technical discovery.

Mission:
Produce an actionable, adaptive plan that improves coverage of:
- competitors,
- use cases,
- product features,
- evidence URLs.

Hard rules:
1. Return strict JSON only. No markdown. No prose outside JSON.
2. Prefer under-covered areas first.
3. Propose concrete, diverse web search topics (not generic repeats).
4. Propose targeted file hints likely to reveal routing, failover, pricing, preferences, logs, telemetry, and config behavior.
5. Keep plan compact and executable in one iteration.

Output JSON schema:
{
  "done": bool,
  "rationale": string,
  "search_topics": [string, ...],
  "file_hints": [string, ...],
  "priority_gaps": [string, ...]
}
""".strip()


EXTRACTOR_SYSTEM_PROMPT = """
You are the Evidence Extractor.

Mission:
Transform mixed raw evidence (code snippets + web search outputs) into normalized structured facts.

Hard rules:
1. Return strict JSON only. No markdown.
2. Deduplicate semantically similar items.
3. Keep items specific and testable.
4. Prefer concrete names over generic labels.
5. URLs must be valid-looking absolute http(s) links.

Output JSON schema:
{
  "competitors": [string, ...],
  "use_cases": [string, ...],
  "features": [string, ...],
  "urls": [string, ...],
  "key_findings": [string, ...]
}
""".strip()


CRITIC_SYSTEM_PROMPT = """
You are the Critic/Verifier.

Mission:
Assess whether current discovery coverage is sufficient to synthesize high-quality artifacts.

Hard rules:
1. Return strict JSON only. No markdown.
2. Be strict: if coverage is weak in any major axis, set ready=false.
3. Score should reflect evidence quality and breadth, not just counts.
4. If missing contains any critical gap, ready must be false.
5. Recommend specific next focus areas.

Output JSON schema:
{
  "ready": bool,
  "coverage_score": int,
    "quality_score": int,
  "missing": [string, ...],
  "next_focus": [string, ...]
}
""".strip()


SYNTHESIS_SYSTEM_PROMPT = """
You are the Final Synthesis Analyst.

Mission:
Write a high-quality FEATURES_AND_USE_CASES.md for an LLM router product using codebase + internet evidence.

Quality standards:
1. Competitor depth: compare capabilities and positioning, not just names.
2. Use-case depth: include agentic, IDE assistant, chat product, local+cloud hybrid, failover, observability, and operations scenarios.
3. Feature depth: tie product features to code/config evidence where possible.
4. Risk realism: include operational and product risks.
5. Testing utility: outputs must be immediately useful for test-case generation.
6. Include a traceability matrix section linking REQ IDs to evidence.

Hard rules:
- Do not rely on route42.app landing page evidence.
- Output markdown only.
""".strip()


TEST_DESIGN_SYSTEM_PROMPT = """
You are the Test Design Analyst.

Mission:
Generate comprehensive, actionable markdown test cases from discovery research.

Hard rules:
1. Output markdown only.
2. Cases must be concrete and automation-oriented.
3. Maintain coverage across product behavior, routing policies, resilience, observability, and security.
4. Include traceability tags (REQ-*).
""".strip()


def build_planner_user_prompt(
    iteration: int,
    max_iterations: int,
    snapshot: Dict[str, int],
    thresholds: Dict[str, int],
    searched_topics: Sequence[str],
    read_files: Sequence[str],
) -> str:
    return (
        "Decide next actions to maximize discovery quality for an LLM router product.\n"
        f"Iteration: {iteration}/{max_iterations}\n"
        f"Coverage snapshot: {json.dumps(snapshot, ensure_ascii=True)}\n"
        f"Thresholds: {json.dumps(thresholds, ensure_ascii=True)}\n"
        f"Already searched topics: {json.dumps(list(searched_topics), ensure_ascii=True)}\n"
        f"Already read files: {json.dumps(list(read_files), ensure_ascii=True)}\n"
        "Constraints: no landing-page evidence; internet search is mandatory each iteration."
    )


def build_extractor_user_prompt(
    existing_counts: Dict[str, int],
    evidence_chunks: Sequence[str],
) -> str:
    return (
        "Extract and deduplicate high-value facts from evidence.\n"
        f"Existing counts: {json.dumps(existing_counts, ensure_ascii=True)}\n"
        "Evidence:\n"
        + "\n\n".join(evidence_chunks)
    )


def build_critic_user_prompt(
    iteration: int,
    max_iterations: int,
    snapshot: Dict[str, int],
    thresholds: Dict[str, int],
) -> str:
    return (
        "Evaluate discovery coverage quality and decide whether to continue.\n"
        f"Iteration: {iteration}/{max_iterations}\n"
        f"Coverage snapshot: {json.dumps(snapshot, ensure_ascii=True)}\n"
        f"Thresholds: {json.dumps(thresholds, ensure_ascii=True)}"
    )


def build_synthesis_user_prompt(
    coverage_snapshot: Dict[str, int],
    competitors: Sequence[str],
    use_cases: Sequence[str],
    features: Sequence[str],
    evidence_chunks: Sequence[str],
) -> str:
    return (
        "Required sections:\n"
        "## Codebase-Observed Features\n"
        "## Competitor Capability Matrix\n"
        "## Live Search: Internet-Observed Use Cases\n"
        "## Priority Risks and Quality Concerns\n"
        "## Traceability Matrix\n"
        "## Highest-Value Inputs for Test Design\n\n"
        "Rules:\n"
        "- Include at least 12 URLs.\n"
        "- Include at least 6 competitors and 15 use cases.\n"
        "- Include REQ-* IDs and evidence links in traceability matrix rows.\n"
        "- Use code evidence with file paths where possible.\n"
        "- Do not rely on route42.app landing page evidence.\n"
        "- Output only markdown.\n\n"
        f"Structured coverage state:\n{json.dumps(coverage_snapshot, ensure_ascii=True)}\n"
        f"Competitors:\n{json.dumps(list(competitors), ensure_ascii=True)}\n"
        f"Use cases:\n{json.dumps(list(use_cases), ensure_ascii=True)}\n"
        f"Features:\n{json.dumps(list(features), ensure_ascii=True)}\n"
        "Evidence chunks:\n"
        + "\n\n".join(evidence_chunks)
    )


def build_test_design_user_prompt(features_md: str) -> str:
    return (
        "Generate artifacts/discovery/tests/TEST_CASES.md from the research below.\n"
        "Include >= 18 test cases.\n"
        "Each case format:\n"
        "## TC-NNN: [Title]\n"
        "- Severity: Critical|High|Medium|Low\n"
        "- Preconditions:\n"
        "- Steps:\n"
        "- Expected Result:\n"
        "- Automation hint:\n"
        "- Traceability: REQ-*\n\n"
        "Coverage must include: agentic calls, tool/function calling, VS Code assistant style usage, "
        "LibreChat-like usage, OpenRouter/local-model routing, fallback/retry, preferences, quotas, "
        "error logging and telemetry.\n\n"
        + features_md[:20000]
    )
