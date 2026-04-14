"""Testing Phase Orchestrator — multi-agent test generation, execution, and bug fixing.

Usage:
    cd /path/to/route42-agents
    python -m testing.team          # or: python testing/team.py
"""

import asyncio
import json
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from autogen_core.models import SystemMessage, UserMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient

try:
    from .prompts import (
        ANALYST_SYSTEM_PROMPT,
        DEBUGGER_SYSTEM_PROMPT,
        FIXER_SYSTEM_PROMPT,
        STRATEGIST_SYSTEM_PROMPT,
        SUMMARIZER_SYSTEM_PROMPT,
        TEST_REVIEWER_SYSTEM_PROMPT,
        TEST_WRITER_SYSTEM_PROMPT,
        build_analyst_answer_prompt,
        build_analyst_scan_prompt,
        build_debugger_prompt,
        build_fixer_prompt,
        build_strategist_coverage_prompt,
        build_strategist_enrich_prompt,
        build_strategist_followup_prompt,
        build_strategist_initial_prompt,
        build_strategist_synthesize_prompt,
        build_summarize_artifact_prompt,
        build_test_reviewer_prompt,
        build_test_writer_prompt,
        build_test_writer_revise_prompt,
    )
    from .metrics import MetricsTracker, update_tokens
    from .executor import (
        build_package_listing,
        diff_results,
        git_commit,
        git_create_branch,
        git_current_branch,
        read_go_file,
        read_sample_files,
        run_go_tests,
        scan_go_packages,
        write_go_file,
    )
except ImportError:
    from prompts import (
        ANALYST_SYSTEM_PROMPT,
        DEBUGGER_SYSTEM_PROMPT,
        FIXER_SYSTEM_PROMPT,
        STRATEGIST_SYSTEM_PROMPT,
        SUMMARIZER_SYSTEM_PROMPT,
        TEST_REVIEWER_SYSTEM_PROMPT,
        TEST_WRITER_SYSTEM_PROMPT,
        build_analyst_answer_prompt,
        build_analyst_scan_prompt,
        build_debugger_prompt,
        build_fixer_prompt,
        build_strategist_coverage_prompt,
        build_strategist_enrich_prompt,
        build_strategist_followup_prompt,
        build_strategist_initial_prompt,
        build_strategist_synthesize_prompt,
        build_summarize_artifact_prompt,
        build_test_reviewer_prompt,
        build_test_writer_prompt,
        build_test_writer_revise_prompt,
    )
    from metrics import MetricsTracker, update_tokens
    from executor import (
        build_package_listing,
        diff_results,
        git_commit,
        git_create_branch,
        git_current_branch,
        read_go_file,
        read_sample_files,
        run_go_tests,
        scan_go_packages,
        write_go_file,
    )


# ─────────────────────────────────────────────────────────────
# Environment Loading (same pattern as discovery/team_v2.py)
# ─────────────────────────────────────────────────────────────

def _load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists() or not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or key in os.environ:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ[key] = value


_load_dotenv(Path(__file__).resolve().parents[1] / ".env")


# ─────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────

def _resolve(path_str: str) -> Path:
    return Path(path_str).expanduser().resolve()


TARGET_ROOT = _resolve(
    os.getenv("TESTING_TARGET_ROOT", os.getenv("DISCOVERY_TARGET_ROOT", "/mnt/c/Users/a_esk/source/llmrouter"))
)
OUTPUT_ROOT = _resolve(os.getenv("TESTING_OUTPUT_ROOT", os.getcwd()))
ARTIFACTS_DIR = "artifacts/testing"
FIX_BACKLOG_FILE = "FIX_BACKLOG.json"

# Discovery artifacts (input)
DISCOVERY_FEATURES_PATH = os.getenv(
    "TESTING_DISCOVERY_FEATURES_PATH",
    "artifacts/discovery/FEATURES_AND_USE_CASES.md",
)
DISCOVERY_TESTS_PATH = os.getenv(
    "TESTING_DISCOVERY_TESTS_PATH",
    "artifacts/discovery/tests/TEST_CASES.md",
)

# Supplementary discovery artifacts (older, richer test docs)
_OLD_ARTIFACTS_DIR = os.getenv(
    "TESTING_OLD_ARTIFACTS_DIR",
    "artifacts/discovery_artifacts_old/20260412_190337",
)
SUPPLEMENTARY_ARTIFACT_NAMES = [
    "tests/TEST_PLAN.md",
    "tests/SECURITY_TEST_CASES.md",
    "tests/NON_FUNCTIONAL_TEST_CASES.md",
    "tests/REGRESSION_MATRIX.md",
    "tests/STREAMING_AND_TOOLS_TESTS.md",
    "tests/COMPETITOR_PARITY_TESTS.md",
]

# Cloud LLM
REMOTE_MODEL = os.getenv("TESTING_REMOTE_MODEL", os.getenv("DISCOVERY_REMOTE_MODEL", "glm-5.1"))
REMOTE_BASE_URL = os.getenv("TESTING_REMOTE_BASE_URL", os.getenv("DISCOVERY_REMOTE_BASE_URL", "https://api.z.ai/api/paas/v4"))
REMOTE_API_KEY = os.getenv("TESTING_REMOTE_API_KEY") or os.getenv("DISCOVERY_REMOTE_API_KEY") or os.getenv("ZAI_API_KEY") or os.getenv("OPENAI_API_KEY")
REMOTE_TIMEOUT = float(os.getenv("TESTING_REMOTE_TIMEOUT", "240"))
REMOTE_MAX_RETRIES = int(os.getenv("TESTING_REMOTE_MAX_RETRIES", "2"))
REMOTE_TEMPERATURE = float(os.getenv("TESTING_REMOTE_TEMPERATURE", "0.2"))
REMOTE_TOP_P = float(os.getenv("TESTING_REMOTE_TOP_P", "0.95"))
REMOTE_MAX_TOKENS = int(os.getenv("TESTING_REMOTE_MAX_TOKENS", "8192"))

# Local LLM
LOCAL_MODEL = os.getenv("TESTING_LOCAL_MODEL", os.getenv("DISCOVERY_LOCAL_MODEL", "gemma-4-26B-A4B-APEX-I-Mini.gguf"))
LOCAL_BASE_URL = os.getenv("TESTING_LOCAL_BASE_URL", os.getenv("DISCOVERY_LOCAL_BASE_URL", "http://localhost:8080/v1"))
LOCAL_API_KEY = os.getenv("TESTING_LOCAL_API_KEY", os.getenv("DISCOVERY_LOCAL_API_KEY", "none"))
LOCAL_PROVIDER = os.getenv("TESTING_LOCAL_PROVIDER", os.getenv("DISCOVERY_LOCAL_PROVIDER", "llama.cpp")).strip().lower()
LOCAL_ENABLE_THINKING = os.getenv("TESTING_LOCAL_ENABLE_THINKING", os.getenv("DISCOVERY_LOCAL_ENABLE_THINKING", "0")).lower() in {"1", "true"}
LOCAL_TIMEOUT = float(os.getenv("TESTING_LOCAL_TIMEOUT", "300"))
LOCAL_MAX_RETRIES = int(os.getenv("TESTING_LOCAL_MAX_RETRIES", "2"))
LOCAL_TEMPERATURE = float(os.getenv("TESTING_LOCAL_TEMPERATURE", os.getenv("DISCOVERY_LOCAL_TEMPERATURE", "0.1")))
LOCAL_TOP_P = float(os.getenv("TESTING_LOCAL_TOP_P", os.getenv("DISCOVERY_LOCAL_TOP_P", "0.95")))
LOCAL_SEED = int(os.getenv("TESTING_LOCAL_SEED", "42"))
LOCAL_MAX_TOKENS = int(os.getenv("TESTING_LOCAL_MAX_TOKENS", "8192"))

# Workflow
BRANCH_PREFIX = os.getenv("TESTING_BRANCH_PREFIX", "testing/auto")
MAX_FIX_ROUNDS = int(os.getenv("TESTING_MAX_FIX_ROUNDS", "3"))
FIX_BATCH_SIZE = int(os.getenv("TESTING_FIX_BATCH_SIZE", "5"))
MAX_CONV_TURNS = int(os.getenv("TESTING_MAX_CONV_TURNS", "3"))
MAX_WRITER_REVISIONS = int(os.getenv("TESTING_MAX_WRITER_REVISIONS", "3"))
CLOUD_TOKEN_BUDGET = int(os.getenv("TESTING_CLOUD_TOKEN_BUDGET", "300000"))
LOCAL_TOKEN_BUDGET = int(os.getenv("TESTING_LOCAL_TOKEN_BUDGET", "200000"))
TEST_TIMEOUT = int(os.getenv("TESTING_GO_TEST_TIMEOUT", "300"))
LLM_CALL_MAX_ATTEMPTS = int(os.getenv("TESTING_LLM_CALL_MAX_ATTEMPTS", "3"))
LLM_CALL_BACKOFF_SECONDS = float(os.getenv("TESTING_LLM_CALL_BACKOFF_SECONDS", "2.0"))

# Agent → model assignments (cloud or local)
AGENT_MODELS = {
    "strategist": os.getenv("TESTING_STRATEGIST_MODEL", "cloud"),
    "analyst": os.getenv("TESTING_ANALYST_MODEL", "local"),
    "writer": os.getenv("TESTING_WRITER_MODEL", "local"),
    "reviewer": os.getenv("TESTING_REVIEWER_MODEL", "cloud"),
    "debugger": os.getenv("TESTING_DEBUGGER_MODEL", "cloud"),
    "fixer": os.getenv("TESTING_FIXER_MODEL", "local"),
}

# Debug
DEBUG_LEVEL = os.getenv("TESTING_DEBUG_LEVEL", os.getenv("DISCOVERY_DEBUG_LEVEL", "high")).strip().lower()
if DEBUG_LEVEL not in {"off", "low", "high"}:
    DEBUG_LEVEL = "high"
DEBUG_RANK = {"off": 0, "low": 1, "high": 2}[DEBUG_LEVEL]


# ─────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────

def _log(stage: str, message: str, level: str = "low") -> None:
    rank = 1 if level == "low" else 2
    if DEBUG_RANK >= rank:
        ts = datetime.now(UTC).strftime("%H:%M:%S")
        print(f"[testing-{level}][{ts}][{stage}] {message}")


def _progress(stage: str, message: str) -> None:
    _log(stage, message, "low")


def _trace(stage: str, message: str) -> None:
    _log(stage, message, "high")


# ─────────────────────────────────────────────────────────────
# LLM Clients & Helpers
# ─────────────────────────────────────────────────────────────

def _get_local_extra_body() -> dict:
    if LOCAL_PROVIDER in {"llama.cpp", "llamacpp", "llama"}:
        return {
            "parse_tool_calls": True,
            "parallel_tool_calls": False,
            "chat_template_kwargs": {"enable_thinking": LOCAL_ENABLE_THINKING},
        }
    return {}


def build_clients() -> tuple[OpenAIChatCompletionClient, OpenAIChatCompletionClient]:
    cloud = OpenAIChatCompletionClient(
        model=REMOTE_MODEL,
        base_url=REMOTE_BASE_URL,
        api_key=REMOTE_API_KEY or "",
        timeout=REMOTE_TIMEOUT,
        max_retries=REMOTE_MAX_RETRIES,
        temperature=REMOTE_TEMPERATURE,
        top_p=REMOTE_TOP_P,
        max_tokens=REMOTE_MAX_TOKENS,
        model_info={
            "vision": False, "function_calling": True,
            "json_output": False, "structured_output": True, "family": "unknown",
        },
    )
    kwargs = {
        "model": LOCAL_MODEL,
        "base_url": LOCAL_BASE_URL,
        "api_key": LOCAL_API_KEY,
        "timeout": LOCAL_TIMEOUT,
        "max_retries": LOCAL_MAX_RETRIES,
        "temperature": LOCAL_TEMPERATURE,
        "top_p": LOCAL_TOP_P,
        "seed": LOCAL_SEED,
        "max_tokens": LOCAL_MAX_TOKENS,
        "model_info": {
            "vision": False, "function_calling": True,
            "json_output": False, "structured_output": True, "family": "unknown",
        },
    }
    extra = _get_local_extra_body()
    if extra:
        kwargs["extra_body"] = extra
    local = OpenAIChatCompletionClient(**kwargs)
    return cloud, local


def _pick_client(
    agent: str,
    cloud: OpenAIChatCompletionClient,
    local: OpenAIChatCompletionClient,
) -> tuple[OpenAIChatCompletionClient, str]:
    """Return (client, source_label) for an agent based on AGENT_MODELS config."""
    source = AGENT_MODELS.get(agent, "local")
    return (cloud, "cloud") if source == "cloud" else (local, "local")


async def llm_call_text(
    client: OpenAIChatCompletionClient,
    metrics: MetricsTracker,
    source: str,
    system_prompt: str,
    user_prompt: str,
) -> str:
    _progress("llm", f"call source={source} json_mode=false")

    last_exc: Optional[Exception] = None
    attempts = max(1, LLM_CALL_MAX_ATTEMPTS)
    for attempt in range(1, attempts + 1):
        try:
            result = await client.create(
                messages=[
                    SystemMessage(content=system_prompt),
                    UserMessage(content=user_prompt, source="user"),
                ]
            )
            stats = metrics.cloud_tokens if source == "cloud" else metrics.local_tokens
            update_tokens(stats, result)
            text = result.content if isinstance(result.content, str) else str(result.content)
            _trace("llm", f"response source={source} chars={len(text)}")
            return text
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            is_transient = (
                "internalservererror" in msg
                or "error code: 500" in msg
                or "network error" in msg
                or "timeout" in msg
                or "temporar" in msg
                or "connection" in msg
                or "rate limit" in msg
                or "429" in msg
            )
            if attempt >= attempts or not is_transient:
                _progress(
                    "llm",
                    f"call failed source={source} attempt={attempt}/{attempts} transient={is_transient}",
                )
                break

            backoff = LLM_CALL_BACKOFF_SECONDS * attempt
            _progress(
                "llm",
                f"transient call error source={source} attempt={attempt}/{attempts}; retrying in {backoff:.1f}s",
            )
            await asyncio.sleep(backoff)

    raise RuntimeError(
        f"LLM call failed after {attempts} attempt(s) source={source}: {last_exc}"
    ) from last_exc


async def llm_call_json(
    client: OpenAIChatCompletionClient,
    metrics: MetricsTracker,
    source: str,
    system_prompt: str,
    user_prompt: str,
) -> Dict[str, Any]:
    text = await llm_call_text(client, metrics, source, system_prompt, user_prompt)
    return _safe_json_parse(text)


def _safe_json_parse(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Try extracting JSON from markdown fences
    for m in re.finditer(r"```(?:json)?\s*\n?([\s\S]*?)```", text):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    # Try finding any JSON object
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


# ─────────────────────────────────────────────────────────────
# Discovery Artifact Loading
# ─────────────────────────────────────────────────────────────

def _find_discovery_artifact(relative_path: str) -> Optional[str]:
    """Try several locations for discovery artifacts."""
    candidates = [
        OUTPUT_ROOT / relative_path,
        Path(__file__).resolve().parents[1] / relative_path,
        # Handle the nested-path issue from discovery V2
        OUTPUT_ROOT / "discovery" / relative_path,
        Path(__file__).resolve().parents[1] / "discovery" / relative_path,
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            _progress("discovery", f"found artifact: {candidate}")
            return candidate.read_text(encoding="utf-8", errors="replace")
    _progress("discovery", f"artifact NOT found: {relative_path}, tried {len(candidates)} locations")
    return None


def _load_supplementary_artifacts() -> Dict[str, str]:
    """Load supplementary discovery artifacts. Returns {name: content}."""
    loaded: Dict[str, str] = {}
    for name in SUPPLEMENTARY_ARTIFACT_NAMES:
        path_str = os.path.join(_OLD_ARTIFACTS_DIR, name)
        content = _find_discovery_artifact(path_str)
        if content:
            loaded[name] = content
    _progress("discovery", f"loaded {len(loaded)}/{len(SUPPLEMENTARY_ARTIFACT_NAMES)} supplementary artifacts")
    return loaded


# ─────────────────────────────────────────────────────────────
# Preflight Checks
# ─────────────────────────────────────────────────────────────

def preflight_checks() -> tuple[bool, List[str]]:
    errors: List[str] = []
    _progress("preflight", "running checks")

    if not TARGET_ROOT.exists() or not TARGET_ROOT.is_dir():
        errors.append(f"TARGET_ROOT invalid: {TARGET_ROOT}")

    if not REMOTE_API_KEY:
        errors.append("Missing cloud API key (ZAI_API_KEY / OPENAI_API_KEY)")

    # Check Go is available (native or Windows interop)
    try:
        from .executor import _find_go_binary
    except ImportError:
        from executor import _find_go_binary
    import subprocess
    try:
        go_bin = _find_go_binary()
        result = subprocess.run([go_bin, "version"], capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            errors.append("'go version' failed")
        else:
            _progress("preflight", f"go: {result.stdout.strip()} (binary={go_bin})")
    except FileNotFoundError:
        errors.append("Go is not installed — not found natively or via /mnt/c/Program Files/Go/bin/go.exe")
    except Exception as e:
        errors.append(f"Go check failed: {e}")

    # Check git
    try:
        result = subprocess.run(
            ["git", "-C", str(TARGET_ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            errors.append(f"Target repo is not a git repository: {TARGET_ROOT}")
        else:
            _progress("preflight", f"git: repo OK, branch={git_current_branch(TARGET_ROOT)}")
    except Exception as e:
        errors.append(f"Git check failed: {e}")

    # Check discovery artifacts exist
    features = _find_discovery_artifact(DISCOVERY_FEATURES_PATH)
    tests = _find_discovery_artifact(DISCOVERY_TESTS_PATH)
    if not features:
        errors.append(f"Discovery features not found: {DISCOVERY_FEATURES_PATH}")
    if not tests:
        errors.append(f"Discovery test cases not found: {DISCOVERY_TESTS_PATH}")

    # Check local LLM reachable
    import httpx
    try:
        resp = httpx.get(f"{LOCAL_BASE_URL.rstrip('/')}/models", timeout=5)
        if resp.status_code == 200:
            _progress("preflight", f"local LLM: reachable at {LOCAL_BASE_URL}")
        else:
            errors.append(f"Local LLM returned HTTP {resp.status_code} at {LOCAL_BASE_URL}/models")
    except httpx.ConnectError:
        errors.append(f"Local LLM not reachable at {LOCAL_BASE_URL} — is llama-server running?")
    except Exception as e:
        errors.append(f"Local LLM check failed: {e}")

    # Check cloud LLM reachable (GET /models is lightweight; fall back to HEAD on base)
    try:
        cloud_base = REMOTE_BASE_URL.rstrip("/")
        resp = httpx.get(
            f"{cloud_base}/models",
            headers={"Authorization": f"Bearer {REMOTE_API_KEY}"},
            timeout=10,
        )
        if resp.status_code in (200, 201):
            _progress("preflight", f"cloud LLM: reachable at {REMOTE_BASE_URL} (model={REMOTE_MODEL})")
        elif resp.status_code == 401:
            errors.append(f"Cloud LLM auth failed (401) — check ZAI_API_KEY")
        elif resp.status_code == 404:
            # /models not supported by this API — try a simple connectivity check
            resp2 = httpx.head(cloud_base, headers={"Authorization": f"Bearer {REMOTE_API_KEY}"}, timeout=10)
            if resp2.status_code < 500:
                _progress("preflight", f"cloud LLM: reachable at {REMOTE_BASE_URL} (model={REMOTE_MODEL}, /models not available)")
            else:
                errors.append(f"Cloud LLM returned HTTP {resp2.status_code} at {REMOTE_BASE_URL}")
        else:
            _progress("preflight", f"cloud LLM: HTTP {resp.status_code} (may still work, non-fatal)")
    except httpx.ConnectError:
        errors.append(f"Cloud LLM not reachable at {REMOTE_BASE_URL}")
    except Exception as e:
        errors.append(f"Cloud LLM check failed: {e}")

    # Output dir
    try:
        (OUTPUT_ROOT / ARTIFACTS_DIR).mkdir(parents=True, exist_ok=True)
    except Exception as e:
        errors.append(f"Cannot create output dir: {e}")

    if errors:
        for e in errors:
            print(f"[preflight][ERROR] {e}")
        return False, errors

    print(f"[preflight] target_root = {TARGET_ROOT}")
    print(f"[preflight] output_root = {OUTPUT_ROOT}")
    print(f"[preflight] cloud_model = {REMOTE_MODEL}")
    print(f"[preflight] local_model = {LOCAL_MODEL}")
    print(f"[preflight] agent_models = {AGENT_MODELS}")
    print(f"[preflight] debug_level = {DEBUG_LEVEL}")
    print(f"[preflight] PASSED")
    return True, []


# ─────────────────────────────────────────────────────────────
# Phase 1: Strategy (Analyst + Strategist conversation)
# ─────────────────────────────────────────────────────────────

async def phase_1_strategy(
    cloud: OpenAIChatCompletionClient,
    local: OpenAIChatCompletionClient,
    metrics: MetricsTracker,
) -> tuple[str, Dict[str, Any]]:
    """Run codebase analysis + 3 strategist sub-calls → (strategy_md, assignments_json).

    Split into manageable sub-tasks to avoid oversized prompts:
      1a. Analyst scans codebase (local)
      1b. Summarize supplementary artifacts (local, parallel-sequential)
      1c. Strategist Call 1: Coverage analysis (cloud, ~8K input)
      1d. Optional: Analyst answers strategist questions (multi-turn)
      1e. Strategist Call 2: Enrich with supplementary (cloud, ~10K input)
      1f. Strategist Call 3: Synthesize final strategy + JSON (cloud, ~8K input)
    """
    metrics.start_phase("strategy")
    conv = metrics.conversation_log

    # 1a. Scan target codebase (no LLM)
    _progress("phase1", "scanning target codebase")
    packages = scan_go_packages(TARGET_ROOT)
    listing = build_package_listing(packages)
    source_samples, test_samples = read_sample_files(TARGET_ROOT, packages)
    _progress("phase1", f"scanned {len(packages)} packages")

    # 1b. Analyst produces codebase report (local LLM)
    _progress("phase1", "analyst analysing codebase")
    analyst_client, analyst_source = _pick_client("analyst", cloud, local)
    analyst_prompt = build_analyst_scan_prompt(listing, source_samples, test_samples)
    analyst_report = await llm_call_text(
        analyst_client, metrics, analyst_source, ANALYST_SYSTEM_PROMPT, analyst_prompt,
    )
    conv.record("analyst", "strategist", analyst_report, "strategy",
                metrics.cloud_tokens, metrics.local_tokens)

    # 1c. Load and summarize supplementary artifacts (local LLM)
    features_md = _find_discovery_artifact(DISCOVERY_FEATURES_PATH) or "No discovery features found."
    tests_md = _find_discovery_artifact(DISCOVERY_TESTS_PATH) or "No discovery test cases found."
    supplementary_raw = _load_supplementary_artifacts()

    supplementary_summaries = ""
    if supplementary_raw:
        _progress("phase1", f"summarizing {len(supplementary_raw)} supplementary artifacts (local)")
        summary_parts: List[str] = []
        for name, content in supplementary_raw.items():
            sum_prompt = build_summarize_artifact_prompt(name, content)
            summary = await llm_call_text(
                local, metrics, "local", SUMMARIZER_SYSTEM_PROMPT, sum_prompt,
            )
            summary_parts.append(f"### {name}\n{summary}")
            conv.record("summarizer", "strategist", f"Summarized {name} ({len(summary)} chars)",
                         "strategy", metrics.cloud_tokens, metrics.local_tokens)
        supplementary_summaries = "\n\n".join(summary_parts)
        _progress("phase1", f"summarized {len(summary_parts)} artifacts → {len(supplementary_summaries)} chars")

    # 1d. Strategist Call 1: Coverage Analysis (cloud)
    _progress("phase1", "strategist call 1/3: coverage analysis")
    strat_client, strat_source = _pick_client("strategist", cloud, local)
    coverage_prompt = build_strategist_coverage_prompt(features_md, tests_md, analyst_report)
    _trace("phase1", f"coverage prompt size: {len(coverage_prompt)} chars")
    coverage_matrix = await llm_call_text(
        strat_client, metrics, strat_source, STRATEGIST_SYSTEM_PROMPT, coverage_prompt,
    )
    conv.record("strategist", "analyst", coverage_matrix, "strategy",
                metrics.cloud_tokens, metrics.local_tokens)

    # 1e. Optional multi-turn: strategist asks questions, analyst answers
    questions = _extract_questions(coverage_matrix)
    if questions:
        _progress("phase1", f"strategist asked {len(questions)} questions")
        answers: List[str] = []
        for q in questions:
            relevant_files = _find_relevant_files_for_question(q, packages, TARGET_ROOT)
            answer_prompt = build_analyst_answer_prompt(q, relevant_files)
            answer = await llm_call_text(
                analyst_client, metrics, analyst_source, ANALYST_SYSTEM_PROMPT, answer_prompt,
            )
            conv.record("analyst", "strategist", f"Q: {q}\nA: {answer}", "strategy",
                        metrics.cloud_tokens, metrics.local_tokens)
            answers.append(f"Q: {q}\nA: {answer}")

        # Feed answers back into coverage matrix
        all_answers = "\n\n---\n\n".join(answers)
        followup = build_strategist_followup_prompt(coverage_matrix, all_answers)
        coverage_matrix = await llm_call_text(
            strat_client, metrics, strat_source, STRATEGIST_SYSTEM_PROMPT, followup,
        )
        conv.record("strategist", "analyst", coverage_matrix, "strategy",
                    metrics.cloud_tokens, metrics.local_tokens)

    # 1f. Strategist Call 2: Enrich with supplementary requirements (cloud)
    if supplementary_summaries:
        _progress("phase1", "strategist call 2/3: enriching with supplementary requirements")
        enrich_prompt = build_strategist_enrich_prompt(coverage_matrix, supplementary_summaries)
        _trace("phase1", f"enrich prompt size: {len(enrich_prompt)} chars")
        enriched_requirements = await llm_call_text(
            strat_client, metrics, strat_source, STRATEGIST_SYSTEM_PROMPT, enrich_prompt,
        )
        conv.record("strategist", "", enriched_requirements, "strategy",
                    metrics.cloud_tokens, metrics.local_tokens)
    else:
        _progress("phase1", "no supplementary artifacts — skipping enrichment")
        enriched_requirements = coverage_matrix

    # 1g. Strategist Call 3: Synthesize final strategy + Assignments JSON (cloud)
    _progress("phase1", "strategist call 3/3: synthesizing final strategy")
    synthesize_prompt = build_strategist_synthesize_prompt(enriched_requirements, analyst_report)
    _trace("phase1", f"synthesize prompt size: {len(synthesize_prompt)} chars")
    strategist_response = await llm_call_text(
        strat_client, metrics, strat_source, STRATEGIST_SYSTEM_PROMPT, synthesize_prompt,
    )
    conv.record("strategist", "", strategist_response, "strategy",
                metrics.cloud_tokens, metrics.local_tokens)

    # Extract strategy + assignments
    strategy_md = _extract_after_marker(strategist_response, "STRATEGY_COMPLETE") or strategist_response
    assignments = _extract_assignments_json(strategy_md)

    # Write TEST_STRATEGY.md
    strategy_path = OUTPUT_ROOT / ARTIFACTS_DIR / "TEST_STRATEGY.md"
    strategy_path.parent.mkdir(parents=True, exist_ok=True)
    strategy_path.write_text(strategy_md, encoding="utf-8")
    _progress("phase1", f"strategy written: {strategy_path} ({strategy_path.stat().st_size} bytes)")

    metrics.end_phase("strategy")
    return strategy_md, assignments


def _extract_questions(text: str) -> List[str]:
    """Extract QUESTION: lines from strategist output."""
    questions = []
    for line in text.splitlines():
        line = line.strip()
        if line.upper().startswith("QUESTION:"):
            q = line[len("QUESTION:"):].strip()
            if q:
                questions.append(q)
    return questions


def _extract_after_marker(text: str, marker: str) -> Optional[str]:
    """Return text after a marker line."""
    idx = text.find(marker)
    if idx < 0:
        return None
    return text[idx + len(marker):].strip()


def _extract_assignments_json(strategy_md: str) -> Dict[str, Any]:
    """Extract the Assignments JSON block from the strategy markdown."""
    # Look for JSON in code fences after "Assignments JSON"
    pattern = r"##\s*Assignments\s*JSON.*?```(?:json)?\s*\n?([\s\S]*?)```"
    m = re.search(pattern, strategy_md, re.IGNORECASE)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    # Fallback: try any JSON block with "assignments" key
    for m in re.finditer(r"```(?:json)?\s*\n?([\s\S]*?)```", strategy_md):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and "assignments" in obj:
                return obj
        except Exception:
            continue
    _progress("phase1", "WARNING: could not parse assignments JSON from strategy")
    return {"assignments": [], "framework": "stdlib testing", "environment_notes": ""}


def _find_relevant_files_for_question(
    question: str,
    packages: Dict[str, Dict[str, List[str]]],
    target_root: Path,
) -> str:
    """Find and read Go files relevant to a strategist question."""
    q_lower = question.lower()
    relevant_packages: List[str] = []

    for pkg in packages:
        # Match package names mentioned in the question
        pkg_parts = pkg.replace("/", " ").replace("\\", " ").split()
        if any(part.lower() in q_lower for part in pkg_parts if len(part) > 2):
            relevant_packages.append(pkg)

    if not relevant_packages:
        # Fallback: pick first few packages
        relevant_packages = sorted(packages.keys())[:3]
    else:
        relevant_packages = relevant_packages[:3]

    file_contents: List[str] = []
    for pkg in relevant_packages:
        files = packages[pkg]
        for rel in (files["source"][:2] + files["test"][:1]):
            content = read_go_file(target_root, rel, max_chars=6000)
            file_contents.append(f"### {rel}\n\n{content}")

    return "\n\n".join(file_contents) if file_contents else "No relevant files found."


# ─────────────────────────────────────────────────────────────
# Phase 2: Test Generation (Writer + Reviewer conversation)
# ─────────────────────────────────────────────────────────────

async def phase_2_generation(
    cloud: OpenAIChatCompletionClient,
    local: OpenAIChatCompletionClient,
    metrics: MetricsTracker,
    assignments: Dict[str, Any],
    branch_name: str,
) -> List[Dict[str, Any]]:
    """Generate test files for each assignment, reviewed by cloud. Returns list of generated file info."""
    metrics.start_phase("generation")
    conv = metrics.conversation_log
    generated: List[Dict[str, Any]] = []

    assignment_list = assignments.get("assignments", [])
    framework_notes = assignments.get("framework", "stdlib testing")
    _progress("phase2", f"generating tests for {len(assignment_list)} assignments")

    # Load discovery artifacts for writer context
    features_md = _find_discovery_artifact(DISCOVERY_FEATURES_PATH) or ""
    tests_md = _find_discovery_artifact(DISCOVERY_TESTS_PATH) or ""

    writer_client, writer_source = _pick_client("writer", cloud, local)
    reviewer_client, reviewer_source = _pick_client("reviewer", cloud, local)

    for i, assignment in enumerate(assignment_list):
        aid = assignment.get("id", f"TA-{i + 1:02d}")
        pkg = assignment.get("package", "")
        test_filename = assignment.get("test_filename", f"{aid.lower()}_generated_test.go")
        _progress("phase2", f"[{i + 1}/{len(assignment_list)}] generating {aid}: {pkg}/{test_filename}")

        # Read source files for the package — reduce raw source for E2E
        # (the public API listing is more useful than raw code for the writer)
        test_type = assignment.get("test_type", "unit")
        is_e2e = test_type in ("e2e", "functional", "integration")
        src_max_chars = 12000 if is_e2e else 20000
        source_code = _read_package_sources(pkg, max_chars=src_max_chars)
        existing_tests = _read_package_tests(pkg, max_chars=6000 if is_e2e else 10000)
        test_helpers = _read_test_helpers(pkg)

        # Extract public API listing for the package (compact, no implementation)
        public_api = _extract_public_api(pkg)

        # For E2E/functional assignments targeting internal/api, also read
        # the server setup code so the writer knows the wiring patterns
        if is_e2e and "api" not in pkg:
            api_helpers = _read_test_helpers("internal/api")
            api_source = _read_package_sources("internal/api", max_files=3, max_chars=8000)
            api_api = _extract_public_api("internal/api")
            if api_helpers:
                test_helpers = (test_helpers + "\n\n" + api_helpers).strip()
            if api_source and "Package directory not found" not in api_source:
                source_code = (source_code + "\n\n// === Server setup (internal/api) ===\n" + api_source).strip()
            if api_api:
                public_api = (public_api + "\n\n// --- internal/api exports ---\n" + api_api).strip()

        # Build discovery context: extract relevant test cases for this assignment
        tc_refs = assignment.get("test_cases", [])
        uc_refs = assignment.get("use_cases", [])
        all_refs = tc_refs + uc_refs
        discovery_context = _build_discovery_context(all_refs, features_md, tests_md)

        # Writer generates test
        writer_prompt = build_test_writer_prompt(
            assignment, source_code, existing_tests, framework_notes,
            discovery_context, test_helpers, public_api,
        )
        test_code = await llm_call_text(
            writer_client, metrics, writer_source, TEST_WRITER_SYSTEM_PROMPT, writer_prompt,
        )
        test_code = _clean_code_output(test_code)
        conv.record("writer", "reviewer",
                     f"Generated {test_filename} for {aid} ({len(test_code)} chars)",
                     "generation", metrics.cloud_tokens, metrics.local_tokens)

        # Reviewer reviews
        review_prompt = build_test_reviewer_prompt(test_code, source_code, assignment)
        review = await llm_call_json(
            reviewer_client, metrics, reviewer_source, TEST_REVIEWER_SYSTEM_PROMPT, review_prompt,
        )
        verdict = review.get("verdict", "APPROVE")
        summary = review.get("summary", "no summary")
        conv.record("reviewer", "writer", f"Verdict: {verdict} — {summary}",
                     "generation", metrics.cloud_tokens, metrics.local_tokens)

        # Revision loop if REVISE
        revision_count = 0
        while verdict == "REVISE" and revision_count < MAX_WRITER_REVISIONS:
            revision_count += 1
            _progress("phase2", f"  revision {revision_count} for {aid}")
            revision_instructions = review.get("revision_instructions", summary)
            revise_prompt = build_test_writer_revise_prompt(test_code, revision_instructions)
            test_code = await llm_call_text(
                writer_client, metrics, writer_source, TEST_WRITER_SYSTEM_PROMPT, revise_prompt,
            )
            test_code = _clean_code_output(test_code)
            conv.record("writer", "reviewer",
                         f"Revised {test_filename} (revision {revision_count})",
                         "generation", metrics.cloud_tokens, metrics.local_tokens)

            # Re-review
            review_prompt = build_test_reviewer_prompt(test_code, source_code, assignment)
            review = await llm_call_json(
                reviewer_client, metrics, reviewer_source, TEST_REVIEWER_SYSTEM_PROMPT, review_prompt,
            )
            verdict = review.get("verdict", "APPROVE")
            summary = review.get("summary", "no summary")
            conv.record("reviewer", "writer", f"Re-review: {verdict} — {summary}",
                         "generation", metrics.cloud_tokens, metrics.local_tokens)

        # Write test file (unless REJECT)
        if verdict == "REJECT":
            _progress("phase2", f"  REJECTED {aid} — skipping")
            conv.record("reviewer", "", f"REJECTED {aid}: {summary}", "generation")
            generated.append({
                "assignment_id": aid, "package": pkg, "filename": test_filename, "status": "rejected",
                "review": review,
            })
            continue

        rel_path = os.path.join(pkg, test_filename) if pkg else test_filename
        write_go_file(TARGET_ROOT, rel_path, test_code)
        _progress("phase2", f"  wrote {rel_path} ({len(test_code)} chars)")
        generated.append({
            "assignment_id": aid, "package": pkg, "filename": test_filename, "status": "written",
            "rel_path": rel_path, "review": review, "revisions": revision_count,
        })

    # Git commit generated tests
    git_commit(TARGET_ROOT, f"testing: add auto-generated tests ({len(generated)} files)")
    _progress("phase2", f"committed {len(generated)} test files to branch {branch_name}")

    metrics.end_phase("generation")
    return generated


def _read_package_sources(package: str, max_files: int = 8, max_chars: int = 20000) -> str:
    """Read source files for a package."""
    pkg_path = TARGET_ROOT / package
    if not pkg_path.exists():
        return f"Package directory not found: {package}"
    files = sorted(f for f in pkg_path.iterdir()
                   if f.suffix == ".go" and not f.name.endswith("_test.go"))[:max_files]
    parts = []
    total = 0
    for f in files:
        rel = str(f.relative_to(TARGET_ROOT))
        content = read_go_file(TARGET_ROOT, rel, max_chars=max_chars - total)
        parts.append(f"// === {rel} ===\n{content}")
        total += len(content)
        if total >= max_chars:
            break
    return "\n\n".join(parts) if parts else "No source files found."


def _read_package_tests(package: str, max_files: int = 5, max_chars: int = 10000) -> str:
    """Read existing test files for a package (to learn conventions)."""
    pkg_path = TARGET_ROOT / package
    if not pkg_path.exists():
        return ""
    files = sorted(f for f in pkg_path.iterdir()
                   if f.name.endswith("_test.go"))[:max_files]
    parts = []
    total = 0
    for f in files:
        rel = str(f.relative_to(TARGET_ROOT))
        content = read_go_file(TARGET_ROOT, rel, max_chars=max_chars - total)
        parts.append(f"// === {rel} ===\n{content}")
        total += len(content)
        if total >= max_chars:
            break
    return "\n\n".join(parts) if parts else ""


def _read_test_helpers(package: str, max_chars: int = 8000) -> str:
    """Read test helper files from the package and related packages.

    Looks for test_helpers_test.go, testutil files, and setup patterns
    in the same package and parent package (e.g. internal/api for internal/api/foo).
    """
    helper_names = {"test_helpers_test.go", "testutil_test.go", "helpers_test.go", "setup_test.go"}
    parts: List[str] = []
    total = 0
    seen: set = set()

    # Packages to scan: the target package + its parent (for shared helpers)
    pkg_path = TARGET_ROOT / package
    scan_dirs = [pkg_path]
    if pkg_path.parent != TARGET_ROOT:
        scan_dirs.append(pkg_path.parent)

    for d in scan_dirs:
        if not d.exists():
            continue
        for f in sorted(d.iterdir()):
            if f.name in helper_names and f not in seen:
                seen.add(f)
                rel = str(f.relative_to(TARGET_ROOT))
                content = read_go_file(TARGET_ROOT, rel, max_chars=max_chars - total)
                parts.append(f"// === {rel} (test helper) ===\n{content}")
                total += len(content)
                if total >= max_chars:
                    break
        if total >= max_chars:
            break

    return "\n\n".join(parts) if parts else ""


def _extract_public_api(package: str, max_chars: int = 4000) -> str:
    """Extract exported function/method/type signatures from a Go package.

    Parses source files with regex to find exported symbols (capitalized names).
    Returns a compact listing the writer can use to know what's callable.
    """
    pkg_path = TARGET_ROOT / package
    if not pkg_path.exists():
        return ""

    # Patterns for exported Go declarations
    re_func = re.compile(
        r"^func\s+(?:\([^)]+\)\s+)?([A-Z]\w*)\s*\([^)]*\)(?:\s*(?:\([^)]*\)|[^{]*))?",
        re.MULTILINE,
    )
    re_type = re.compile(
        r"^type\s+([A-Z]\w*)\s+(struct|interface)\s*\{",
        re.MULTILINE,
    )
    re_const_var = re.compile(
        r"^(?:const|var)\s+([A-Z]\w*)\s",
        re.MULTILINE,
    )

    types: List[str] = []
    funcs: List[str] = []

    files = sorted(
        f for f in pkg_path.iterdir()
        if f.suffix == ".go" and not f.name.endswith("_test.go")
    )

    for f in files:
        try:
            src = f.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue

        # Extract type declarations
        for m in re_type.finditer(src):
            types.append(f"type {m.group(1)} {m.group(2)}")

        # Extract exported functions (full signature line)
        for m in re_func.finditer(src):
            sig = m.group(0).rstrip()
            funcs.append(sig)

        # Extract exported consts/vars
        for m in re_const_var.finditer(src):
            types.append(m.group(0).rstrip())

    if not types and not funcs:
        return ""

    parts: List[str] = []
    if types:
        parts.append("Types:\n  " + "\n  ".join(sorted(set(types))))
    if funcs:
        parts.append("Functions:\n  " + "\n  ".join(sorted(set(funcs))))

    result = "\n".join(parts)
    return result[:max_chars]


def _build_discovery_context(
    tc_refs: List[str],
    features_md: str,
    tests_md: str,
    max_chars: int = 6000,
) -> str:
    """Extract relevant sections from discovery artifacts for a test assignment.

    Pulls paragraphs/sections that mention any of the referenced test case IDs (TC-xxx)
    or use case IDs (UC-xx), plus a truncated summary of features for broader context.
    """
    if not tc_refs and not features_md and not tests_md:
        return ""

    parts: List[str] = []

    # Extract test case sections that match the assignment's TC refs
    tc_ids = [r for r in tc_refs if r.startswith("TC-")]
    uc_ids = [r for r in tc_refs if r.startswith("UC-")]

    if tc_ids and tests_md:
        for tc_id in tc_ids:
            # Find lines around each TC reference
            for i, line in enumerate(tests_md.splitlines()):
                if tc_id in line:
                    # Grab surrounding context (the test case block)
                    start = max(0, i - 1)
                    end = min(len(tests_md.splitlines()), i + 15)
                    block = "\n".join(tests_md.splitlines()[start:end])
                    parts.append(f"### Referenced: {tc_id}\n{block}")
                    break

    # Extract use case sections from features doc
    if uc_ids and features_md:
        for uc_id in uc_ids:
            for i, line in enumerate(features_md.splitlines()):
                if uc_id in line:
                    start = max(0, i - 1)
                    end = min(len(features_md.splitlines()), i + 12)
                    block = "\n".join(features_md.splitlines()[start:end])
                    parts.append(f"### Referenced: {uc_id}\n{block}")
                    break

    # Add a brief features summary for broader context
    if features_md:
        parts.append(f"### Features Summary (truncated)\n{features_md[:1500]}")

    result = "\n\n".join(parts)
    return result[:max_chars]


def _clean_code_output(text: str) -> str:
    """Strip markdown fences from LLM code output."""
    text = text.strip()
    # Remove leading/trailing code fences
    if text.startswith("```"):
        first_newline = text.find("\n")
        if first_newline > 0:
            text = text[first_newline + 1:]
    if text.endswith("```"):
        text = text[:-3].rstrip()
    return text


# ─────────────────────────────────────────────────────────────
# Phase 3: Test Execution
# ─────────────────────────────────────────────────────────────

def phase_3_execution(metrics: MetricsTracker) -> Dict[str, Any]:
    """Run go test and return structured results."""
    metrics.start_phase("execution")
    _progress("phase3", f"running go test in {TARGET_ROOT}")

    results = run_go_tests(TARGET_ROOT, timeout_seconds=TEST_TIMEOUT)

    _progress("phase3", (
        f"results: total={results['total']} passed={results['passed']} "
        f"failed={results['failed']} skipped={results['skipped']} "
        f"elapsed={results['elapsed_seconds']}s"
    ))

    # Write results
    results_path = OUTPUT_ROOT / ARTIFACTS_DIR / "TEST_RESULTS.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    # Serialize with output truncated to keep file size reasonable
    serializable = _truncate_test_outputs(results)
    results_path.write_text(json.dumps(serializable, indent=2, ensure_ascii=True), encoding="utf-8")
    _progress("phase3", f"results written: {results_path}")

    metrics.end_phase("execution")
    return results


def _truncate_test_outputs(results: Dict[str, Any], max_output_lines: int = 50) -> Dict[str, Any]:
    """Truncate per-test output for JSON serialization."""
    copy = dict(results)
    copy["tests"] = {}
    for k, v in results.get("tests", {}).items():
        tv = dict(v)
        output = tv.get("output", [])
        if len(output) > max_output_lines:
            tv["output"] = output[:max_output_lines] + [f"...[{len(output) - max_output_lines} more lines]"]
        copy["tests"][k] = tv
    copy["failed_tests"] = {k: copy["tests"].get(k, v) for k, v in results.get("failed_tests", {}).items()}
    return copy


def _fix_backlog_path() -> Path:
    return OUTPUT_ROOT / ARTIFACTS_DIR / FIX_BACKLOG_FILE


def _load_fix_backlog() -> Dict[str, Any]:
    path = _fix_backlog_path()
    if not path.exists():
        return {"items": [], "history": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("items", [])
            data.setdefault("history", [])
            return data
    except Exception:
        pass
    return {"items": [], "history": []}


def _save_fix_backlog(backlog: Dict[str, Any]) -> Path:
    path = _fix_backlog_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(backlog, indent=2, ensure_ascii=True), encoding="utf-8")
    return path


def _make_backlog_items(selected_failures: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for failure in selected_failures:
        items.append({
            "key": failure.get("key"),
            "test": failure.get("test"),
            "package": failure.get("package"),
            "status": "pending",
            "attempts": 0,
            "last_action": "",
            "last_round": None,
            "notes": "",
        })
    return items


def _merge_backlog_items(existing: List[Dict[str, Any]], selected_failures: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged = {item.get("key"): dict(item) for item in existing if item.get("key")}
    for item in _make_backlog_items(selected_failures):
        key = item["key"]
        if key not in merged:
            merged[key] = item
        elif merged[key].get("status") in {"resolved", "dropped"}:
            merged[key]["status"] = "pending"
            merged[key]["notes"] = "re-added from latest failing set"
    return [merged[k] for k in sorted(merged)]


def _backlog_pending_items(backlog: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [item for item in backlog.get("items", []) if item.get("status") in {"pending", "retry"}]


def _next_fix_batch(backlog: Dict[str, Any], batch_size: int) -> List[Dict[str, Any]]:
    batch: List[Dict[str, Any]] = []
    for item in backlog.get("items", []):
        if item.get("status") in {"pending", "retry"}:
            batch.append(item)
            if len(batch) >= batch_size:
                break
    return batch


def _mark_batch_in_progress(backlog: Dict[str, Any], batch: List[Dict[str, Any]], fix_round: int) -> None:
    batch_keys = {item.get("key") for item in batch}
    for item in backlog.get("items", []):
        if item.get("key") in batch_keys:
            item["status"] = "in_progress"
            item["last_round"] = fix_round
            item["attempts"] = int(item.get("attempts", 0)) + 1


def _update_backlog_after_fix_round(
    backlog: Dict[str, Any],
    batch: List[Dict[str, Any]],
    fix_results: List[Dict[str, Any]],
    fix_round: int,
) -> None:
    result_map = {result.get("test_key"): result for result in fix_results}
    batch_keys = {item.get("key") for item in batch}
    for item in backlog.get("items", []):
        key = item.get("key")
        if key not in batch_keys:
            continue
        result = result_map.get(key)
        if not result:
            item["status"] = "retry"
            item["last_action"] = "no_result"
            item["notes"] = "No fix result recorded for this batch item"
            item["last_round"] = fix_round
            continue

        action = result.get("action", "unknown")
        item["last_action"] = action
        item["last_round"] = fix_round
        item["notes"] = result.get("error") or result.get("classification", "")
        if action == "fixed":
            item["status"] = "attempted_fix"
        elif action in {"skipped_low_confidence", "skipped_debugger_call_failed"}:
            item["status"] = "retry"
        elif action == "skipped":
            item["status"] = "backlog_environment"
        else:
            item["status"] = "retry"

    backlog.setdefault("history", []).append({
        "round": fix_round,
        "processed": sorted(batch_keys),
        "actions": {
            item.get("key"): result_map.get(item.get("key"), {}).get("action", "missing")
            for item in batch
        },
    })


def _reconcile_backlog_with_regression(backlog: Dict[str, Any], regression_diff: Dict[str, Any]) -> None:
    fixed_keys = set(regression_diff.get("fixed", []))
    still_failing = set(regression_diff.get("still_failing", []))
    removed = set(regression_diff.get("removed_tests", []))
    unverified = set(regression_diff.get("unverified_removed_failures", []))

    for item in backlog.get("items", []):
        key = item.get("key")
        if key in fixed_keys:
            item["status"] = "resolved"
            item["notes"] = "Passed in final regression"
        elif key in still_failing:
            item["status"] = "still_failing"
            item["notes"] = "Still failing in final regression"
        elif key in removed or key in unverified:
            item["status"] = "unverified"
            item["notes"] = "Missing from final regression scope"


def _backlog_summary(backlog: Dict[str, Any]) -> Dict[str, int]:
    summary: Dict[str, int] = {}
    for item in backlog.get("items", []):
        status = item.get("status", "unknown")
        summary[status] = summary.get(status, 0) + 1
    return summary


# ─────────────────────────────────────────────────────────────
# Phase 4: Bug Fix (Debugger + Fixer conversation)
# ─────────────────────────────────────────────────────────────

async def phase_4_fix(
    cloud: OpenAIChatCompletionClient,
    local: OpenAIChatCompletionClient,
    metrics: MetricsTracker,
    selected_failures: List[Dict[str, Any]],
    fix_round: int,
) -> List[Dict[str, Any]]:
    """Analyse and fix selected test failures. Returns list of fix results."""
    metrics.start_phase(f"fix_round_{fix_round}")
    conv = metrics.conversation_log
    fix_results: List[Dict[str, Any]] = []

    # Load regression matrix for debugger context (if available)
    regression_matrix = _find_discovery_artifact(
        os.path.join(_OLD_ARTIFACTS_DIR, "tests/REGRESSION_MATRIX.md")
    ) or ""

    debugger_client, debugger_source = _pick_client("debugger", cloud, local)
    fixer_client, fixer_source = _pick_client("fixer", cloud, local)

    for i, failure in enumerate(selected_failures):
        test_key = failure.get("key", f"unknown-{i}")
        test_name = failure.get("test", "?")
        package = failure.get("package", "?")
        output_text = "".join(failure.get("output", []))

        _progress("phase4", f"[{i + 1}/{len(selected_failures)}] debugging {test_name} in {package}")

        # Read test and source files
        test_code = _read_test_file_for_failure(failure)
        source_code = _read_source_for_failure(failure)

        # Debugger analyses
        debug_prompt = build_debugger_prompt(output_text, test_code, source_code, regression_matrix)
        try:
            analysis = await llm_call_json(
                debugger_client, metrics, debugger_source, DEBUGGER_SYSTEM_PROMPT, debug_prompt,
            )
        except Exception as exc:
            err = f"Debugger call failed for {test_name}: {exc}"
            _progress("phase4", f"  {err}")
            conv.record("debugger", "", err, "fix")
            fix_results.append({
                "test_key": test_key,
                "classification": "llm_call_failure",
                "action": "skipped_debugger_call_failed",
                "error": str(exc),
            })
            continue
        classification = analysis.get("classification", "unknown")
        root_cause = analysis.get("root_cause", "unknown")
        confidence = analysis.get("confidence", "low")
        conv.record("debugger", "fixer",
                     f"[{test_name}] {classification} (confidence={confidence}): {root_cause[:200]}",
                     "fix", metrics.cloud_tokens, metrics.local_tokens)

        if classification == "environment_issue":
            _progress("phase4", f"  environment issue — skipping fix for {test_name}")
            fix_results.append({
                "test_key": test_key, "classification": classification,
                "action": "skipped", "analysis": analysis,
            })
            continue

        if confidence == "low":
            _progress("phase4", f"  low confidence — skipping fix for {test_name}")
            conv.record("debugger", "",
                         f"Low confidence for {test_name}, skipping automatic fix",
                         "fix")
            fix_results.append({
                "test_key": test_key, "classification": classification,
                "action": "skipped_low_confidence", "analysis": analysis,
            })
            continue

        # Fixer applies changes
        suggested_changes = analysis.get("suggested_changes", [])
        affected_files = analysis.get("affected_files", [])
        files_to_fix = [c.get("file", "") for c in suggested_changes] if suggested_changes else affected_files

        for file_path in files_to_fix:
            if not file_path:
                continue
            file_content = read_go_file(TARGET_ROOT, file_path)
            if file_content.startswith("READ_ERROR"):
                _progress("phase4", f"  cannot read {file_path}: {file_content}")
                continue

            fix_prompt = build_fixer_prompt(analysis, file_content, file_path)
            try:
                fixed_code = await llm_call_text(
                    fixer_client, metrics, fixer_source, FIXER_SYSTEM_PROMPT, fix_prompt,
                )
            except Exception as exc:
                err = f"Fixer call failed for {test_name} file={file_path}: {exc}"
                _progress("phase4", f"  {err}")
                conv.record("fixer", "", err, "fix")
                continue
            fixed_code = _clean_code_output(fixed_code)
            conv.record("fixer", "",
                         f"Fixed {file_path} for {test_name} ({len(fixed_code)} chars)",
                         "fix", metrics.cloud_tokens, metrics.local_tokens)

            write_go_file(TARGET_ROOT, file_path, fixed_code)
            _progress("phase4", f"  wrote fix to {file_path}")

        fix_results.append({
            "test_key": test_key, "classification": classification,
            "action": "fixed", "analysis": analysis, "files_changed": files_to_fix,
        })

    # Commit fixes
    git_commit(TARGET_ROOT, f"testing: fixes round {fix_round} ({len(fix_results)} issues analysed)")

    # Write bug analysis
    analysis_path = OUTPUT_ROOT / ARTIFACTS_DIR / f"BUG_ANALYSIS_round{fix_round}.md"
    analysis_path.parent.mkdir(parents=True, exist_ok=True)
    analysis_md = _render_bug_analysis(fix_results, fix_round)
    analysis_path.write_text(analysis_md, encoding="utf-8")
    _progress("phase4", f"bug analysis written: {analysis_path}")

    metrics.end_phase(f"fix_round_{fix_round}")
    return fix_results


def _read_test_file_for_failure(failure: Dict[str, Any]) -> str:
    """Read the test file that contains a failing test."""
    package = failure.get("package", "")
    if not package:
        return "Could not determine test file."
    # Find test files in the package
    pkg_rel = package.replace(str(TARGET_ROOT) + "/", "").replace(str(TARGET_ROOT), "")
    # Handle Go module path: strip module prefix
    # Go test output uses module-qualified package paths
    # Try to map back to filesystem paths
    pkg_dir = _go_pkg_to_dir(pkg_rel)
    pkg_path = TARGET_ROOT / pkg_dir
    if not pkg_path.exists():
        return f"Package directory not found: {pkg_dir}"
    test_files = sorted(f for f in pkg_path.iterdir() if f.name.endswith("_test.go"))
    if not test_files:
        return "No test files found in package."
    parts = []
    for tf in test_files[:3]:
        rel = str(tf.relative_to(TARGET_ROOT))
        content = read_go_file(TARGET_ROOT, rel, max_chars=8000)
        parts.append(f"// === {rel} ===\n{content}")
    return "\n\n".join(parts)


def _read_source_for_failure(failure: Dict[str, Any]) -> str:
    """Read source files for the package of a failing test."""
    package = failure.get("package", "")
    pkg_dir = _go_pkg_to_dir(package)
    return _read_package_sources(pkg_dir, max_files=3, max_chars=10000)


def _go_pkg_to_dir(go_pkg: str) -> str:
    """Convert a Go module package path to a filesystem relative path."""
    # Go test outputs module-qualified paths like "llmrouter-poc/internal/router"
    # We need to strip the module name prefix
    parts = go_pkg.split("/")
    # Try removing the first part (module name) and check if that directory exists
    for start in range(len(parts)):
        candidate = "/".join(parts[start:])
        if (TARGET_ROOT / candidate).exists():
            return candidate
    # Fallback: return as-is
    return go_pkg


def _render_bug_analysis(fix_results: List[Dict[str, Any]], fix_round: int) -> str:
    """Render fix results as markdown."""
    lines = [f"# Bug Analysis — Round {fix_round}\n"]
    for r in fix_results:
        lines.append(f"## {r['test_key']}\n")
        lines.append(f"- Classification: {r['classification']}")
        lines.append(f"- Action: {r['action']}")
        analysis = r.get("analysis", {})
        lines.append(f"- Root cause: {analysis.get('root_cause', 'N/A')}")
        lines.append(f"- Fix hypothesis: {analysis.get('fix_hypothesis', 'N/A')}")
        lines.append(f"- Confidence: {analysis.get('confidence', 'N/A')}")
        if r.get("files_changed"):
            lines.append(f"- Files changed: {', '.join(r['files_changed'])}")
        lines.append("")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
# Phase 5: Regression
# ─────────────────────────────────────────────────────────────

def phase_5_regression(
    metrics: MetricsTracker,
    baseline_results: Dict[str, Any],
    fix_round: int,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Re-run tests and diff against baseline. Returns (new_results, diff)."""
    metrics.start_phase(f"regression_round_{fix_round}")
    _progress("phase5", "running regression tests")

    new_results = run_go_tests(TARGET_ROOT, timeout_seconds=TEST_TIMEOUT)
    regression_diff = diff_results(baseline_results, new_results)

    _progress("phase5", (
        f"regression: passed={new_results['passed']} (Δ{regression_diff['delta_passed']:+d}) "
        f"failed={new_results['failed']} (Δ{regression_diff['delta_failed']:+d}) "
        f"fixed={len(regression_diff['fixed'])} new_failures={len(regression_diff['new_failures'])} "
        f"invalid={regression_diff['invalid_regression']}"
    ))

    # Write regression report
    report_path = OUTPUT_ROOT / ARTIFACTS_DIR / f"REGRESSION_REPORT_round{fix_round}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_data = {
        "round": fix_round,
        "results": _truncate_test_outputs(new_results),
        "diff": regression_diff,
    }
    report_path.write_text(json.dumps(report_data, indent=2, ensure_ascii=True), encoding="utf-8")
    _progress("phase5", f"regression report written: {report_path}")

    metrics.end_phase(f"regression_round_{fix_round}")
    return new_results, regression_diff


# ─────────────────────────────────────────────────────────────
# Human Gates
# ─────────────────────────────────────────────────────────────

def _separator(title: str) -> str:
    bar = "═" * 64
    return f"\n{bar}\n{'':>20}{title}\n{bar}\n"


def gate_1_strategy(
    strategy_md: str,
    assignments: Dict[str, Any],
    metrics: MetricsTracker,
) -> str:
    """Gate 1: Human reviews test strategy. Returns 'approve', 'skip', or 'quit'."""
    assignment_list = assignments.get("assignments", [])
    priorities = {}
    for a in assignment_list:
        p = a.get("priority", "P3")
        priorities[p] = priorities.get(p, 0) + 1

    print(_separator("GATE 1: STRATEGY REVIEW"))
    print(f"  Strategy file: {OUTPUT_ROOT / ARTIFACTS_DIR / 'TEST_STRATEGY.md'}")
    print(f"  Assignments: {len(assignment_list)}")
    for p in sorted(priorities):
        print(f"    {p}: {priorities[p]}")
    print(f"  Framework: {assignments.get('framework', 'N/A')}")
    budget = metrics.budget_status(CLOUD_TOKEN_BUDGET, LOCAL_TOKEN_BUDGET)
    print(f"  Tokens used so far: cloud={budget['cloud_used']} local={budget['local_used']}")
    print()
    print("  [a]pprove  — proceed with test generation")
    print("  [s]kip     — skip generation, jump to execution with existing tests")
    print("  [q]uit     — exit")
    print()

    while True:
        choice = input("  Your choice [a/s/q]: ").strip().lower()
        if choice in {"a", "approve"}:
            decision = "approve"
            break
        elif choice in {"s", "skip"}:
            decision = "skip"
            break
        elif choice in {"q", "quit"}:
            decision = "quit"
            break
        else:
            print("  Invalid choice. Enter a, s, or q.")

    metrics.record_gate("G1", "strategy", decision, {
        "assignments_count": len(assignment_list),
        "priorities": priorities,
    })
    return decision


def gate_2_test_results(
    results: Dict[str, Any],
    metrics: MetricsTracker,
    fix_backlog: Optional[Dict[str, Any]] = None,
) -> tuple[str, List[Dict[str, Any]]]:
    """Gate 2: Human reviews test results and selects failures to fix.
    Returns ('fix', selected_failures) or ('skip'/'quit', [])."""
    failed = results.get("failed_tests", {})

    print(_separator("GATE 2: TEST RESULTS REVIEW"))
    print(f"  PASSED:  {results['passed']}")
    print(f"  FAILED:  {results['failed']}")
    print(f"  SKIPPED: {results['skipped']}")
    print(f"  TOTAL:   {results['total']}")
    print(f"  Elapsed: {results['elapsed_seconds']}s")

    if results.get("error"):
        print(f"  ERROR:   {results['error']}")

    budget = metrics.budget_status(CLOUD_TOKEN_BUDGET, LOCAL_TOKEN_BUDGET)
    print(f"  Tokens: cloud={budget['cloud_used']} local={budget['local_used']}")
    print()

    pending_backlog = _backlog_pending_items(fix_backlog or {"items": []})
    if pending_backlog:
        print(f"  Existing backlog pending: {len(pending_backlog)} item(s)")
        print(f"  Backlog file: {_fix_backlog_path()}")
        print()

    if not failed:
        print("  No failures — nothing to fix!")
        metrics.record_gate("G2", "test_results", "no_failures")
        return "skip", []

    print("  Failed tests:")
    fail_list = sorted(failed.items())
    for idx, (key, info) in enumerate(fail_list, 1):
        test_name = info.get("test", key.split("/")[-1])
        package = info.get("package", "?")
        print(f"    {idx}. [F] {test_name}  ({package})")

    print()
    print("  Results file:", OUTPUT_ROOT / ARTIFACTS_DIR / "TEST_RESULTS.json")
    print(f"  Fix batch size: {FIX_BATCH_SIZE} (selected failures go into persistent backlog)")
    print()
    if pending_backlog:
        print("  Enter numbers to backlog (e.g. '1,3,5'), 'all', 'backlog', 'none', or 'q' to quit:")
    else:
        print("  Enter numbers to backlog (e.g. '1,3,5'), 'all', 'none', or 'q' to quit:")
    print()

    while True:
        choice = input("  Select failures: ").strip().lower()
        if choice in {"q", "quit"}:
            metrics.record_gate("G2", "test_results", "quit")
            return "quit", []
        elif choice == "none":
            metrics.record_gate("G2", "test_results", "skip")
            return "skip", []
        elif choice == "backlog" and pending_backlog:
            selected = []
            break
        elif choice == "all":
            selected = [{"key": k, **v} for k, v in fail_list]
            break
        else:
            try:
                indices = [int(x.strip()) for x in choice.split(",") if x.strip()]
                selected = []
                for idx in indices:
                    if 1 <= idx <= len(fail_list):
                        key, info = fail_list[idx - 1]
                        selected.append({"key": key, **info})
                    else:
                        print(f"  Invalid index: {idx}")
                if selected:
                    break
                print("  No valid selections. Try again.")
            except ValueError:
                print("  Invalid input. Enter numbers, 'all', 'none', or 'q'.")

    metrics.record_gate("G2", "test_results", "fix", {
        "total_failed": len(failed),
        "selected_count": len(selected),
        "continuing_backlog": bool(pending_backlog and not selected),
        "selected": [s["key"] for s in selected],
    })
    return "fix", selected


def gate_3_fix_backlog(
    backlog: Dict[str, Any],
    fix_round: int,
    metrics: MetricsTracker,
) -> str:
    """Gate 3: Human reviews fix backlog progress. Returns 'continue', 'regress', or 'quit'."""
    pending = _backlog_pending_items(backlog)
    summary = _backlog_summary(backlog)

    print(_separator(f"GATE 3: FIX BACKLOG (Round {fix_round})"))
    print(f"  Batch size: {FIX_BATCH_SIZE}")
    print(f"  Pending backlog items: {len(pending)}")
    for status in sorted(summary):
        print(f"    {status}: {summary[status]}")

    budget = metrics.budget_status(CLOUD_TOKEN_BUDGET, LOCAL_TOKEN_BUDGET)
    print(f"\n  Tokens: cloud={budget['cloud_used']} ({budget['cloud_pct']}%) "
          f"local={budget['local_used']} ({budget['local_pct']}%)")
    remaining_rounds = MAX_FIX_ROUNDS - fix_round
    print(f"  Fix rounds remaining: {remaining_rounds}")
    print(f"  Backlog file: {_fix_backlog_path()}")
    print()
    print("  [c]ontinue with next batch")
    print("  [r]un final regression now")
    print("  [q]uit")
    print()

    while True:
        choice = input("  Your choice [c/r/q]: ").strip().lower()
        if choice in {"c", "continue"} and remaining_rounds > 0 and pending:
            decision = "continue"
            break
        elif choice in {"r", "regress", "run"}:
            decision = "regress"
            break
        elif choice in {"q", "quit"}:
            decision = "quit"
            break
        else:
            print("  Invalid choice. Enter c, r, or q.")

    metrics.record_gate("G3", f"fix_backlog_round_{fix_round}", decision, {
        "pending": len(pending),
        "summary": summary,
    })
    return decision


# ─────────────────────────────────────────────────────────────
# Final Report
# ─────────────────────────────────────────────────────────────

def write_final_report(
    metrics: MetricsTracker,
    baseline_results: Optional[Dict[str, Any]],
    latest_results: Optional[Dict[str, Any]],
    branch_name: str,
    generated_files: List[Dict[str, Any]],
    fix_branch_name: str = "",
    fix_backlog: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write the final RUN_REPORT.json."""
    now_utc = datetime.now(UTC)
    report = {
        "run_id": now_utc.strftime("%Y%m%dT%H%M%SZ"),
        "timestamp_utc": now_utc.isoformat(),
        "phase": "testing",
        "branch": branch_name,
        "fix_branch": fix_branch_name,
        "target_root": str(TARGET_ROOT),
        "agent_models": AGENT_MODELS,
        "generated_files": [
            {"id": g.get("assignment_id"), "path": g.get("rel_path"), "status": g.get("status")}
            for g in generated_files
        ],
        "test_results": {
            "initial": {
                "passed": baseline_results.get("passed", 0) if baseline_results else 0,
                "failed": baseline_results.get("failed", 0) if baseline_results else 0,
                "total": baseline_results.get("total", 0) if baseline_results else 0,
            } if baseline_results else None,
            "final": {
                "passed": latest_results.get("passed", 0) if latest_results else 0,
                "failed": latest_results.get("failed", 0) if latest_results else 0,
                "total": latest_results.get("total", 0) if latest_results else 0,
            } if latest_results else None,
        },
        "metrics": metrics.to_report(CLOUD_TOKEN_BUDGET, LOCAL_TOKEN_BUDGET),
    }
    if fix_backlog is not None:
        report["fix_backlog"] = {
            "path": str(_fix_backlog_path()),
            "summary": _backlog_summary(fix_backlog),
        }

    report_path = OUTPUT_ROOT / ARTIFACTS_DIR / "RUN_REPORT.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")

    # Also write full conversation log
    conv_log_path = OUTPUT_ROOT / ARTIFACTS_DIR / "CONVERSATION_LOG.txt"
    metrics.save_conversation_log(conv_log_path)

    # And metrics JSON
    metrics_path = OUTPUT_ROOT / ARTIFACTS_DIR / "METRICS.json"
    metrics.save_metrics_json(metrics_path, CLOUD_TOKEN_BUDGET, LOCAL_TOKEN_BUDGET)

    _progress("report", f"final report: {report_path}")
    _progress("report", f"conversation log: {conv_log_path}")
    _progress("report", f"metrics: {metrics_path}")
    return report_path


# ─────────────────────────────────────────────────────────────
# Main Orchestrator
# ─────────────────────────────────────────────────────────────

async def run() -> None:
    """Main entry point — orchestrates all phases with human gates."""
    print("\n" + "═" * 64)
    print("  TESTING PHASE — Multi-Agent Test Generation & Bug Fixing")
    print("═" * 64 + "\n")

    # Preflight
    ok, errors = preflight_checks()
    if not ok:
        print("\nPreflight checks failed. Fix the errors above and retry.")
        sys.exit(1)

    metrics = MetricsTracker(debug_print=(DEBUG_LEVEL != "off"))
    cloud, local = build_clients()
    branch_name = ""
    generated_files: List[Dict[str, Any]] = []
    baseline_results: Optional[Dict[str, Any]] = None
    latest_results: Optional[Dict[str, Any]] = None

    # ──────── Phase 1: Strategy ────────
    _progress("main", "=== PHASE 1: STRATEGY ===")
    strategy_md, assignments = await phase_1_strategy(cloud, local, metrics)

    # Gate 1
    g1 = gate_1_strategy(strategy_md, assignments, metrics)
    if g1 == "quit":
        write_final_report(metrics, None, None, "", [])
        return
    if g1 == "skip":
        _progress("main", "skipping test generation, jumping to execution")
    else:
        # ──────── Phase 2: Test Generation ────────
        _progress("main", "=== PHASE 2: TEST GENERATION ===")

        # Create branch
        original_branch = git_current_branch(TARGET_ROOT)
        branch_name = git_create_branch(TARGET_ROOT, BRANCH_PREFIX)
        _progress("main", f"created branch: {branch_name} (was: {original_branch})")

        generated_files = await phase_2_generation(cloud, local, metrics, assignments, branch_name)
        _progress("main", f"generated {len(generated_files)} test files")

    # ──────── Phase 3: Execution ────────
    _progress("main", "=== PHASE 3: TEST EXECUTION ===")
    baseline_results = phase_3_execution(metrics)
    latest_results = baseline_results
    fix_backlog = _load_fix_backlog()

    # Gate 2
    g2_decision, selected_failures = gate_2_test_results(baseline_results, metrics, fix_backlog)
    if g2_decision == "quit":
        write_final_report(metrics, baseline_results, latest_results, branch_name, generated_files)
        return

    if g2_decision == "fix" and selected_failures:
        fix_backlog["items"] = _merge_backlog_items(fix_backlog.get("items", []), selected_failures)
        fix_backlog["updated_at"] = datetime.now(UTC).isoformat()
        _save_fix_backlog(fix_backlog)

    # ──────── Phase 4: Fix Backlog Loop ────────
    fix_round = 0
    fix_branch_name = ""
    run_regression = False
    while g2_decision == "fix" and fix_round < MAX_FIX_ROUNDS:
        pending = _backlog_pending_items(fix_backlog)
        if not pending:
            run_regression = True
            break

        fix_round += 1

        # Create a dedicated fix branch on first fix round
        if fix_round == 1:
            fix_branch_name = git_create_branch(TARGET_ROOT, f"{BRANCH_PREFIX}-fix")
            print(_separator("FIX BRANCH CREATED"))
            print(f"  Branch:  {fix_branch_name}")
            print(f"  Parent:  {branch_name or 'current'}")
            print(f"  Backlog: {len(fix_backlog.get('items', []))} total item(s)")
            print(f"  Max rounds: {MAX_FIX_ROUNDS}")
            print(f"  Batch size: {FIX_BATCH_SIZE}")
            print()
            _progress("main", f"created fix branch: {fix_branch_name}")

        batch = _next_fix_batch(fix_backlog, FIX_BATCH_SIZE)
        _mark_batch_in_progress(fix_backlog, batch, fix_round)
        _save_fix_backlog(fix_backlog)

        _progress("main", f"=== PHASE 4: BUG FIX (Round {fix_round}) ===")
        fix_results = await phase_4_fix(cloud, local, metrics, batch, fix_round)
        _update_backlog_after_fix_round(fix_backlog, batch, fix_results, fix_round)
        _save_fix_backlog(fix_backlog)

        # Gate 3: continue batching or run one final regression
        g3 = gate_3_fix_backlog(fix_backlog, fix_round, metrics)
        if g3 == "quit":
            break
        if g3 == "regress":
            run_regression = True
            break
        if g3 == "continue":
            g2_decision = "fix"

    if g2_decision == "fix" and (run_regression or not _backlog_pending_items(fix_backlog)):
        _progress("main", "=== PHASE 5: FINAL REGRESSION ===")
        latest_results, regression_diff = phase_5_regression(metrics, baseline_results, fix_round or 1)
        _reconcile_backlog_with_regression(fix_backlog, regression_diff)
        fix_backlog["last_regression_at"] = datetime.now(UTC).isoformat()
        _save_fix_backlog(fix_backlog)

    # ──────── Final Report ────────
    _progress("main", "=== FINALIZING ===")
    report_path = write_final_report(
        metrics,
        baseline_results,
        latest_results,
        branch_name,
        generated_files,
        fix_branch_name=fix_branch_name,
        fix_backlog=fix_backlog if g2_decision == "fix" else None,
    )

    budget = metrics.budget_status(CLOUD_TOKEN_BUDGET, LOCAL_TOKEN_BUDGET)
    print(_separator("RUN COMPLETE"))
    print(f"  Branch:   {branch_name or 'N/A'}")
    if fix_branch_name:
        print(f"  Fix branch: {fix_branch_name}")
    if g2_decision == "fix":
        print(f"  Backlog:  {_fix_backlog_path()}")
        print(f"  Backlog summary: {_backlog_summary(fix_backlog)}")
    print(f"  Tests:    {generated_files and len(generated_files) or 0} generated")
    if baseline_results:
        print(f"  Initial:  {baseline_results['passed']} passed / {baseline_results['failed']} failed")
    if latest_results and latest_results is not baseline_results:
        print(f"  Final:    {latest_results['passed']} passed / {latest_results['failed']} failed")
    print(f"  Tokens:   cloud={budget['cloud_used']} local={budget['local_used']}")
    print(f"  Elapsed:  {round(time.time() - metrics.started_at, 1)}s")
    print(f"  Report:   {report_path}")
    print(f"  Conv log: {OUTPUT_ROOT / ARTIFACTS_DIR / 'CONVERSATION_LOG.txt'}")
    print()


if __name__ == "__main__":
    asyncio.run(run())
