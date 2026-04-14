import argparse
import asyncio
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from autogen_core.models import SystemMessage, UserMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient

try:
    from .prompts import (
        CRITIC_SYSTEM_PROMPT,
        EXTRACTOR_SYSTEM_PROMPT,
        PLANNER_SYSTEM_PROMPT,
        SYNTHESIS_SYSTEM_PROMPT,
        TEST_DESIGN_SYSTEM_PROMPT,
        build_critic_user_prompt,
        build_extractor_user_prompt,
        build_planner_user_prompt,
        build_synthesis_user_prompt,
        build_test_design_user_prompt,
    )
except ImportError:
    from prompts import (
        CRITIC_SYSTEM_PROMPT,
        EXTRACTOR_SYSTEM_PROMPT,
        PLANNER_SYSTEM_PROMPT,
        SYNTHESIS_SYSTEM_PROMPT,
        TEST_DESIGN_SYSTEM_PROMPT,
        build_critic_user_prompt,
        build_extractor_user_prompt,
        build_planner_user_prompt,
        build_synthesis_user_prompt,
        build_test_design_user_prompt,
    )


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


DEBUG_LEVEL = os.getenv("DISCOVERY_DEBUG_LEVEL", "high").strip().lower()
if DEBUG_LEVEL not in {"off", "low", "high", "dev", "test"}:
    DEBUG_LEVEL = "high"
if DEBUG_LEVEL == "dev":
    DEBUG_LEVEL = "high"
if DEBUG_LEVEL == "test":
    DEBUG_LEVEL = "low"

DEBUG_RANK = {"off": 0, "low": 1, "high": 2}[DEBUG_LEVEL]


def _log(stage: str, message: str, level: str = "low") -> None:
    rank = 1 if level == "low" else 2
    if DEBUG_RANK >= rank:
        ts = datetime.now(UTC).strftime("%H:%M:%S")
        print(f"[debug-{level}][{ts}][{stage}] {message}")


def _progress(stage: str, message: str) -> None:
    _log(stage, message, level="low")


def _trace(stage: str, message: str) -> None:
    _log(stage, message, level="high")


def _resolve_root(path_value: str) -> Path:
    return Path(path_value).expanduser().resolve()


def _is_subpath(candidate: Path, root: Path) -> bool:
    try:
        candidate.relative_to(root)
        return True
    except ValueError:
        return False


TARGET_ROOT = _resolve_root(
    os.getenv("DISCOVERY_TARGET_ROOT", "/mnt/c/Users/a_esk/source/llmrouter")
)
OUTPUT_ROOT = _resolve_root(os.getenv("DISCOVERY_OUTPUT_ROOT", os.getcwd()))

ARTIFACTS_DIR = "artifacts/discovery"

REMOTE_MODEL = os.getenv("DISCOVERY_REMOTE_MODEL", "glm-5.1")
REMOTE_BASE_URL = os.getenv("DISCOVERY_REMOTE_BASE_URL", "https://api.z.ai/api/paas/v4")
REMOTE_API_KEY = (
    os.getenv("DISCOVERY_REMOTE_API_KEY")
    or os.getenv("ZAI_API_KEY")
    or os.getenv("OPENAI_API_KEY")
)
REMOTE_TIMEOUT = float(os.getenv("DISCOVERY_REMOTE_TIMEOUT", "240"))
REMOTE_MAX_RETRIES = int(os.getenv("DISCOVERY_REMOTE_MAX_RETRIES", "2"))
REMOTE_TEMPERATURE = float(os.getenv("DISCOVERY_REMOTE_TEMPERATURE", "0.2"))
REMOTE_TOP_P = float(os.getenv("DISCOVERY_REMOTE_TOP_P", "0.95"))
REMOTE_MAX_TOKENS = int(os.getenv("DISCOVERY_REMOTE_MAX_TOKENS", "8192"))

LOCAL_MODEL = os.getenv("DISCOVERY_LOCAL_MODEL", "gemma-4-26B-A4B-APEX-I-Mini.gguf")
LOCAL_BASE_URL = os.getenv("DISCOVERY_LOCAL_BASE_URL", "http://localhost:8080/v1")
LOCAL_API_KEY = os.getenv("DISCOVERY_LOCAL_API_KEY", "none")
LOCAL_PROVIDER = os.getenv("DISCOVERY_LOCAL_PROVIDER", "llama.cpp").strip().lower()
LOCAL_ENABLE_THINKING = os.getenv("DISCOVERY_LOCAL_ENABLE_THINKING", "0").lower() in {"1", "true", "yes", "on"}
LOCAL_TIMEOUT = float(os.getenv("DISCOVERY_LOCAL_TIMEOUT", "300"))
LOCAL_MAX_RETRIES = int(os.getenv("DISCOVERY_LOCAL_MAX_RETRIES", "2"))
LOCAL_TEMPERATURE = float(os.getenv("DISCOVERY_LOCAL_TEMPERATURE", "0.1"))
LOCAL_TOP_P = float(os.getenv("DISCOVERY_LOCAL_TOP_P", "0.95"))
LOCAL_SEED = int(os.getenv("DISCOVERY_LOCAL_SEED", "42"))
LOCAL_MAX_TOKENS = int(os.getenv("DISCOVERY_LOCAL_MAX_TOKENS", "8192"))

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
TAVILY_SEARCH_DEPTH = os.getenv("DISCOVERY_TAVILY_SEARCH_DEPTH", "advanced").strip() or "advanced"
TAVILY_TIMEOUT = float(os.getenv("DISCOVERY_TAVILY_TIMEOUT", "25"))

DISABLE_LANDING_PAGE = os.getenv("DISCOVERY_DISABLE_LANDING_PAGE", "1").lower() in {"1", "true", "yes", "on"}

MAX_ITERATIONS = int(os.getenv("DISCOVERY_V2_MAX_ITERATIONS", "4"))
MAX_SEARCH_CALLS = int(os.getenv("DISCOVERY_V2_MAX_SEARCH_CALLS", "12"))
MAX_FILE_READS = int(os.getenv("DISCOVERY_V2_MAX_FILE_READS", "20"))

MIN_COMPETITORS = int(os.getenv("DISCOVERY_V2_MIN_COMPETITORS", "6"))
MIN_USE_CASES = int(os.getenv("DISCOVERY_V2_MIN_USE_CASES", "15"))
MIN_FEATURES = int(os.getenv("DISCOVERY_V2_MIN_FEATURES", "10"))
MIN_URLS = int(os.getenv("DISCOVERY_V2_MIN_URLS", "12"))

STRICT_CRITIC_GATE = os.getenv("DISCOVERY_V2_STRICT_CRITIC_GATE", "1").lower() in {"1", "true", "yes", "on"}
STRICT_EVIDENCE_GATE = os.getenv("DISCOVERY_V2_STRICT_EVIDENCE_GATE", "1").lower() in {"1", "true", "yes", "on"}
MIN_EVIDENCE_QUALITY = int(os.getenv("DISCOVERY_V2_MIN_EVIDENCE_QUALITY", "65"))

CLOUD_TOKEN_BUDGET = int(os.getenv("DISCOVERY_V2_CLOUD_TOKEN_BUDGET", "220000"))
LOCAL_TOKEN_BUDGET = int(os.getenv("DISCOVERY_V2_LOCAL_TOKEN_BUDGET", "60000"))

FEATURES_PATH = f"{ARTIFACTS_DIR}/FEATURES_AND_USE_CASES.md"
TESTS_PATH = f"{ARTIFACTS_DIR}/tests/TEST_CASES.md"
RUN_REPORT_PATH = f"{ARTIFACTS_DIR}/RUN_REPORT_V2.json"


@dataclass
class TokenStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class CoverageState:
    competitors: set[str] = field(default_factory=set)
    use_cases: set[str] = field(default_factory=set)
    features: set[str] = field(default_factory=set)
    urls: set[str] = field(default_factory=set)
    files_read: set[str] = field(default_factory=set)
    search_topics_done: set[str] = field(default_factory=set)
    evidence_chunks: List[str] = field(default_factory=list)
    iteration_log: List[Dict[str, Any]] = field(default_factory=list)
    search_calls: int = 0
    quality_scores: List[int] = field(default_factory=list)


@dataclass
class RunState:
    cloud_tokens: TokenStats = field(default_factory=TokenStats)
    local_tokens: TokenStats = field(default_factory=TokenStats)
    started_at: float = field(default_factory=time.time)


def _normalize_key(value: str) -> str:
    lowered = value.lower().strip()
    lowered = re.sub(r"\s+", " ", lowered)
    lowered = re.sub(r"[^a-z0-9 ./:_-]", "", lowered)
    return lowered.strip(" .-_")


def _extract_domain(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower().strip()
    except Exception:
        return ""


def _extract_urls(text: str) -> List[str]:
    raw_urls = re.findall(r"https?://[^\s\]\[\)\(\}\{\"'<>]+", text)
    cleaned: List[str] = []
    seen: set[str] = set()
    for url in raw_urls:
        normalized = url.rstrip(".,;:!?)]}")
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        cleaned.append(normalized)
    return cleaned


def _safe_json_parse(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    except Exception:
        return {}
    return {}


def _extract_usage_fields(result: Any) -> tuple[int, int, int]:
    prompt = 0
    completion = 0
    total = 0

    usage = getattr(result, "usage", None)
    if usage is None:
        usage = getattr(result, "models_usage", None)

    if usage is None:
        return prompt, completion, total

    if isinstance(usage, dict):
        prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        total = int(usage.get("total_tokens") or (prompt + completion))
        return prompt, completion, total

    prompt = int(getattr(usage, "prompt_tokens", 0) or getattr(usage, "input_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or getattr(usage, "output_tokens", 0) or 0)
    total = int(getattr(usage, "total_tokens", 0) or (prompt + completion))
    return prompt, completion, total


def _update_tokens(stats: TokenStats, result: Any) -> None:
    p, c, t = _extract_usage_fields(result)
    stats.calls += 1
    stats.prompt_tokens += p
    stats.completion_tokens += c
    stats.total_tokens += t


def _coverage_ok(state: CoverageState) -> bool:
    return (
        len(state.competitors) >= MIN_COMPETITORS
        and len(state.use_cases) >= MIN_USE_CASES
        and len(state.features) >= MIN_FEATURES
        and len(state.urls) >= MIN_URLS
    )


def _evidence_quality_score(state: CoverageState, critic: Dict[str, Any] | None = None) -> tuple[int, Dict[str, int]]:
    domains = {_extract_domain(url) for url in state.urls if _extract_domain(url)}
    long_features = sum(1 for f in state.features if len(f.split()) >= 4)
    long_use_cases = sum(1 for u in state.use_cases if len(u.split()) >= 4)
    file_signal = min(20, len(state.files_read))
    url_signal = min(20, len(domains))
    feature_signal = min(20, long_features)
    use_case_signal = min(20, long_use_cases)

    critic_signal = 0
    if isinstance(critic, dict):
        try:
            critic_signal = max(0, min(20, int(critic.get("coverage_score") or 0) // 5))
        except Exception:
            critic_signal = 0

    score = file_signal + url_signal + feature_signal + use_case_signal + critic_signal
    breakdown = {
        "file_signal": file_signal,
        "url_signal": url_signal,
        "feature_signal": feature_signal,
        "use_case_signal": use_case_signal,
        "critic_signal": critic_signal,
    }
    return score, breakdown


def _critic_missing_items(critic: Dict[str, Any]) -> List[str]:
    missing = critic.get("missing") if isinstance(critic, dict) else []
    if not isinstance(missing, list):
        return []
    out: List[str] = []
    for item in missing:
        text = str(item).strip()
        if text:
            out.append(text)
    return out


def _token_budget_exhausted(run_state: RunState) -> Dict[str, bool]:
    return {
        "cloud": run_state.cloud_tokens.total_tokens >= CLOUD_TOKEN_BUDGET,
        "local": run_state.local_tokens.total_tokens >= LOCAL_TOKEN_BUDGET,
    }


def _budget_status(run_state: RunState) -> Dict[str, int]:
    return {
        "cloud_used": run_state.cloud_tokens.total_tokens,
        "cloud_budget": CLOUD_TOKEN_BUDGET,
        "cloud_remaining": max(0, CLOUD_TOKEN_BUDGET - run_state.cloud_tokens.total_tokens),
        "local_used": run_state.local_tokens.total_tokens,
        "local_budget": LOCAL_TOKEN_BUDGET,
        "local_remaining": max(0, LOCAL_TOKEN_BUDGET - run_state.local_tokens.total_tokens),
    }


def _build_traceability_matrix(state: CoverageState) -> str:
    def item_tokens(item: str) -> List[str]:
        return [t for t in re.findall(r"[a-z0-9]+", item.lower()) if len(t) >= 4][:8]

    def refs_for_item(item: str) -> tuple[List[str], List[str]]:
        tokens = item_tokens(item)
        if not tokens:
            return [], []

        file_scores: List[tuple[int, str]] = []
        for rel in sorted(state.files_read):
            low = rel.lower()
            score = sum(1 for t in tokens if t in low)
            if score > 0:
                file_scores.append((score, rel))

        url_scores: List[tuple[int, str]] = []
        for url in sorted(state.urls):
            low = url.lower()
            score = sum(1 for t in tokens if t in low)
            if score > 0:
                url_scores.append((score, url))

        file_scores.sort(key=lambda x: (-x[0], x[1]))
        url_scores.sort(key=lambda x: (-x[0], x[1]))
        return [x[1] for x in file_scores[:3]], [x[1] for x in url_scores[:3]]

    lines: List[str] = []
    lines.append("## Traceability Matrix")
    lines.append("")
    lines.append("| ID | Type | Item | Evidence |")
    lines.append("|---|---|---|---|")

    sample_files = sorted(state.files_read)[:15]
    sample_urls = sorted(state.urls)[:20]
    default_files = ", ".join(sample_files[:3]) if sample_files else "n/a"
    default_urls = ", ".join(sample_urls[:3]) if sample_urls else "n/a"

    for idx, name in enumerate(sorted(state.features)[:20], start=1):
        files, urls = refs_for_item(name)
        file_refs = ", ".join(files) if files else default_files
        url_refs = ", ".join(urls) if urls else default_urls
        lines.append(f"| REQ-F-{idx:03d} | feature | {name} | files: {file_refs}; urls: {url_refs} |")
    for idx, name in enumerate(sorted(state.use_cases)[:20], start=1):
        _, urls = refs_for_item(name)
        url_refs = ", ".join(urls) if urls else default_urls
        lines.append(f"| REQ-U-{idx:03d} | use_case | {name} | urls: {url_refs} |")
    for idx, name in enumerate(sorted(state.competitors)[:15], start=1):
        _, urls = refs_for_item(name)
        url_refs = ", ".join(urls) if urls else default_urls
        lines.append(f"| REQ-C-{idx:03d} | competitor | {name} | urls: {url_refs} |")

    return "\n".join(lines)


def _coverage_snapshot(state: CoverageState) -> Dict[str, int]:
    return {
        "competitors": len(state.competitors),
        "use_cases": len(state.use_cases),
        "features": len(state.features),
        "urls": len(state.urls),
        "files_read": len(state.files_read),
        "search_topics": len(state.search_topics_done),
        "search_calls": state.search_calls,
    }


def scan_local_codebase(root: Path) -> str:
    _progress("scan", f"start root={root}")
    if not root.exists() or not root.is_dir():
        return f"CODE_SCAN_ERROR: invalid base path: {root}"

    ext_count: Dict[str, int] = {}
    interesting: List[str] = []
    max_list = 300

    for current_root, dirs, files in os.walk(root):
        dirs[:] = [
            d
            for d in dirs
            if d not in {".git", "node_modules", ".venv", "build", "dist", "__pycache__"}
        ]
        for name in files:
            suffix = Path(name).suffix.lower()
            ext_count[suffix] = ext_count.get(suffix, 0) + 1
            if suffix in {".py", ".js", ".ts", ".go", ".json", ".yml", ".yaml", ".md", ".toml"}:
                if len(interesting) < max_list:
                    rel = str((Path(current_root) / name).resolve().relative_to(root))
                    interesting.append(rel)

    top_ext = sorted(ext_count.items(), key=lambda kv: kv[1], reverse=True)[:20]
    _progress("scan", f"done files_sampled={len(interesting)} ext_types={len(ext_count)}")
    return f"CODE_STRUCTURE: root={root}\ntop_extensions={top_ext}\nsample_files={interesting}"


def read_project_file(root: Path, relative_path: str, max_chars: int = 16000) -> str:
    _trace("read", f"request path={relative_path} max_chars={max_chars}")
    try:
        file_path = (root / relative_path).resolve()
        if not _is_subpath(file_path, root):
            return f"READ_ERROR: path escapes target root: {relative_path}"
        if not file_path.exists() or not file_path.is_file():
            return f"READ_ERROR: file not found: {relative_path}"
        data = file_path.read_text(encoding="utf-8", errors="replace")
        if len(data) > max_chars:
            data = data[:max_chars] + "\n\n...[truncated]..."
        _progress("read", f"success path={relative_path} chars={len(data)}")
        return f"FILE_CONTENT path={relative_path}\n{data}"
    except Exception as e:
        return f"READ_ERROR: {e}"


async def deep_market_search(topic: str, max_results: int = 8) -> str:
    _progress("search", f"start topic={topic!r} max_results={max_results}")
    started = time.time()
    try:
        if not TAVILY_API_KEY:
            elapsed_ms = int((time.time() - started) * 1000)
            return f"LIVE_SEARCH_ERROR: TAVILY_API_KEY is missing. elapsed_ms={elapsed_ms}"

        primary_query = f"{topic} llm router openrouter litellm librechat agentic calls local llm"
        fallback_query = topic

        attempted_queries: List[str] = []
        all_results: list = []
        seen_urls: set[str] = set()

        for query in [primary_query, fallback_query]:
            attempted_queries.append(query)
            _trace("search", f"dispatch query={query!r}")
            payload = {
                "api_key": TAVILY_API_KEY,
                "query": query,
                "search_depth": TAVILY_SEARCH_DEPTH,
                "max_results": max_results,
                "include_answer": False,
                "include_raw_content": False,
            }
            request = Request(
                "https://api.tavily.com/search",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            with urlopen(request, timeout=TAVILY_TIMEOUT) as response:
                body = json.loads(response.read().decode("utf-8", errors="replace"))

            normalized_results = []
            for item in body.get("results") or []:
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or "").strip()
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                normalized_results.append(
                    {
                        "title": str(item.get("title") or "").strip(),
                        "url": url,
                        "content": str(item.get("content") or "").strip(),
                    }
                )

            all_results.extend(normalized_results)
            _progress(
                "search",
                f"query_done query={query!r} new_results={len(normalized_results)} total={len(all_results)}",
            )
            if len(all_results) >= 1:
                break

        elapsed_ms = int((time.time() - started) * 1000)
        if len(all_results) < 1:
            return (
                "LIVE_SEARCH_ERROR: insufficient results "
                f"attempted_queries={attempted_queries} result_count={len(all_results)} elapsed_ms={elapsed_ms}"
            )

        return (
            f"LIVE_RESEARCH_DATA:\nattempted_queries={attempted_queries}\n"
            f"result_count={len(all_results)}\nresults={all_results}"
        )
    except Exception as e:
        elapsed_ms = int((time.time() - started) * 1000)
        return (
            "LIVE_SEARCH_ERROR: live internet search failed. "
            f"type={type(e).__name__} elapsed_ms={elapsed_ms} reason={e}"
        )


async def llm_call_json(
    client: OpenAIChatCompletionClient,
    run_state: RunState,
    source: str,
    system_prompt: str,
    user_prompt: str,
) -> Dict[str, Any]:
    _progress("llm", f"call source={source} json_mode=true")
    result = await client.create(
        messages=[
            SystemMessage(content=system_prompt),
            UserMessage(content=user_prompt, source="user"),
        ]
    )

    if source == "cloud":
        _update_tokens(run_state.cloud_tokens, result)
    else:
        _update_tokens(run_state.local_tokens, result)

    text = result.content if isinstance(result.content, str) else str(result.content)
    _trace("llm", f"response source={source} chars={len(text)}")
    return _safe_json_parse(text)


async def llm_call_text(
    client: OpenAIChatCompletionClient,
    run_state: RunState,
    source: str,
    system_prompt: str,
    user_prompt: str,
) -> str:
    _progress("llm", f"call source={source} json_mode=false")
    result = await client.create(
        messages=[
            SystemMessage(content=system_prompt),
            UserMessage(content=user_prompt, source="user"),
        ]
    )

    if source == "cloud":
        _update_tokens(run_state.cloud_tokens, result)
    else:
        _update_tokens(run_state.local_tokens, result)

    text = result.content if isinstance(result.content, str) else str(result.content)
    _trace("llm", f"response source={source} chars={len(text)}")
    return text


def _get_local_extra_body() -> dict:
    if LOCAL_PROVIDER in {"llama.cpp", "llamacpp", "llama"}:
        return {
            "parse_tool_calls": True,
            "parallel_tool_calls": False,
            "chat_template_kwargs": {"enable_thinking": LOCAL_ENABLE_THINKING},
        }
    if LOCAL_PROVIDER in {"z.ai", "zai", "zai-local"}:
        return {"chat_template_kwargs": {"enable_thinking": LOCAL_ENABLE_THINKING}}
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
            "vision": False,
            "function_calling": True,
            "json_output": False,
            "structured_output": True,
            "family": "unknown",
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
            "vision": False,
            "function_calling": True,
            "json_output": False,
            "structured_output": True,
            "family": "unknown",
        },
    }
    extra = _get_local_extra_body()
    if extra:
        kwargs["extra_body"] = extra

    local = OpenAIChatCompletionClient(**kwargs)
    return cloud, local


def startup_checks() -> tuple[bool, List[str]]:
    errors: List[str] = []
    _progress("startup", "running startup checks")

    if not TARGET_ROOT.exists() or not TARGET_ROOT.is_dir():
        errors.append(f"TARGET_ROOT is invalid: {TARGET_ROOT}")

    try:
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        (OUTPUT_ROOT / "discovery/tests").mkdir(parents=True, exist_ok=True)
    except Exception as e:
        errors.append(f"Cannot create output folders: {e}")

    if not REMOTE_API_KEY:
        errors.append("Missing cloud API key: set DISCOVERY_REMOTE_API_KEY, ZAI_API_KEY or OPENAI_API_KEY")

    if not TAVILY_API_KEY:
        errors.append("TAVILY_API_KEY is required for internet research")

    if errors:
        for e in errors:
            print("[startup-check][error]", e)
        return False, errors

    print("[startup-check] target_root=", TARGET_ROOT)
    print("[startup-check] output_root=", OUTPUT_ROOT)
    print("[startup-check] cloud_model=", REMOTE_MODEL)
    print("[startup-check] local_model=", LOCAL_MODEL)
    print("[startup-check] debug_level=", DEBUG_LEVEL)
    print("[startup-check] landing_disabled=", DISABLE_LANDING_PAGE)
    print("[startup-check] PASSED")
    return True, []


async def planner_step(
    cloud: OpenAIChatCompletionClient,
    run_state: RunState,
    state: CoverageState,
    iteration: int,
) -> Dict[str, Any]:
    snapshot = _coverage_snapshot(state)
    user_prompt = build_planner_user_prompt(
        iteration=iteration,
        max_iterations=MAX_ITERATIONS,
        snapshot=snapshot,
        thresholds={
            "min_competitors": MIN_COMPETITORS,
            "min_use_cases": MIN_USE_CASES,
            "min_features": MIN_FEATURES,
            "min_urls": MIN_URLS,
        },
        searched_topics=sorted(state.search_topics_done),
        read_files=sorted(state.files_read),
    )
    plan = await llm_call_json(cloud, run_state, "cloud", PLANNER_SYSTEM_PROMPT, user_prompt)
    if "search_topics" not in plan or not isinstance(plan.get("search_topics"), list):
        plan["search_topics"] = []
    if "file_hints" not in plan or not isinstance(plan.get("file_hints"), list):
        plan["file_hints"] = []
    if "done" not in plan:
        plan["done"] = False
    return plan


async def extractor_step(
    cloud: OpenAIChatCompletionClient,
    run_state: RunState,
    state: CoverageState,
    new_evidence: List[str],
) -> Dict[str, Any]:
    user_prompt = build_extractor_user_prompt(
        existing_counts={
            "competitors": len(state.competitors),
            "use_cases": len(state.use_cases),
            "features": len(state.features),
            "urls": len(state.urls),
        },
        evidence_chunks=new_evidence[:12],
    )
    return await llm_call_json(cloud, run_state, "cloud", EXTRACTOR_SYSTEM_PROMPT, user_prompt)


async def critic_step(
    cloud: OpenAIChatCompletionClient,
    run_state: RunState,
    state: CoverageState,
    iteration: int,
) -> Dict[str, Any]:
    snapshot = _coverage_snapshot(state)
    user_prompt = build_critic_user_prompt(
        iteration=iteration,
        max_iterations=MAX_ITERATIONS,
        snapshot=snapshot,
        thresholds={
            "min_competitors": MIN_COMPETITORS,
            "min_use_cases": MIN_USE_CASES,
            "min_features": MIN_FEATURES,
            "min_urls": MIN_URLS,
        },
    )
    result = await llm_call_json(cloud, run_state, "cloud", CRITIC_SYSTEM_PROMPT, user_prompt)
    if "ready" not in result:
        result["ready"] = False
    return result


def _merge_extraction(state: CoverageState, extracted: Dict[str, Any]) -> None:
    index_maps = {
        "competitors": {_normalize_key(v): v for v in state.competitors},
        "use_cases": {_normalize_key(v): v for v in state.use_cases},
        "features": {_normalize_key(v): v for v in state.features},
        "urls": {_normalize_key(v): v for v in state.urls},
    }

    for key, target in [
        ("competitors", state.competitors),
        ("use_cases", state.use_cases),
        ("features", state.features),
        ("urls", state.urls),
    ]:
        arr = extracted.get(key) or []
        if not isinstance(arr, list):
            continue
        for item in arr:
            value = str(item).strip()
            if not value:
                continue

            if key == "urls":
                if not re.match(r"^https?://", value, flags=re.IGNORECASE):
                    continue
                value = value.rstrip(".,;:!?)]}")

            norm = _normalize_key(value)
            if not norm:
                continue
            if norm in index_maps[key]:
                continue

            target.add(value)
            index_maps[key][norm] = value


def _pick_candidate_files(scan_text: str, planner_hints: Sequence[str], already_read: set[str]) -> List[str]:
    m = re.search(r"sample_files=\[(.*)\]", scan_text, flags=re.DOTALL)
    sample = []
    if m:
        raw = m.group(1)
        sample = re.findall(r"'([^']+)'", raw)

    keywords = [
        "route", "router", "model", "provider", "openrouter", "local", "preference",
        "scoring", "quota", "latency", "fallback", "retry", "log", "error", "update", "config",
        "telemetry", "metrics", "policy",
    ]

    scored: List[tuple[int, str]] = []
    for rel in sample:
        rel_lower = rel.lower()
        score = 0
        for kw in keywords:
            if kw in rel_lower:
                score += 1
        for hint in planner_hints:
            hint_l = str(hint).lower().strip()
            if hint_l and hint_l in rel_lower:
                score += 3
        if score > 0 and rel not in already_read:
            scored.append((score, rel))

    scored.sort(key=lambda x: (-x[0], x[1]))
    return [rel for _, rel in scored[:MAX_FILE_READS]]


async def run_v2(retry_missing_passes: int = 1) -> bool:
    ok, errors = startup_checks()
    if not ok:
        return False

    cloud, local = build_clients()
    run_state = RunState()
    state = CoverageState()

    pre_snapshot = {
        FEATURES_PATH: (OUTPUT_ROOT / FEATURES_PATH).stat().st_mtime if (OUTPUT_ROOT / FEATURES_PATH).exists() else 0.0,
        TESTS_PATH: (OUTPUT_ROOT / TESTS_PATH).stat().st_mtime if (OUTPUT_ROOT / TESTS_PATH).exists() else 0.0,
    }

    _progress("loop", f"starting planner-executor-critic loop max_iterations={MAX_ITERATIONS}")

    for iteration in range(1, MAX_ITERATIONS + 1):
        _progress("loop", f"iteration {iteration}/{MAX_ITERATIONS} start")

        budgets = _token_budget_exhausted(run_state)
        if budgets["cloud"]:
            _progress("budget", "cloud token budget exhausted before planning; stopping iterative loop")
            break

        # 1) planner decides next move
        plan = await planner_step(cloud, run_state, state, iteration)
        _progress("plan", f"done={plan.get('done')} search_topics={len(plan.get('search_topics', []))} file_hints={len(plan.get('file_hints', []))}")
        _trace("plan", f"payload={json.dumps(plan, ensure_ascii=True)[:1500]}")

        # 2) execute actions
        new_evidence: List[str] = []

        scan_text = scan_local_codebase(TARGET_ROOT)
        new_evidence.append(scan_text)

        file_hints = [str(x) for x in (plan.get("file_hints") or []) if str(x).strip()]
        candidate_files = _pick_candidate_files(scan_text, file_hints, state.files_read)
        _progress("exec", f"candidate_files={len(candidate_files)}")

        for rel in candidate_files[:MAX_FILE_READS]:
            content = read_project_file(TARGET_ROOT, rel)
            if content.startswith("FILE_CONTENT"):
                state.files_read.add(rel)
                new_evidence.append(content)

        topics = [str(x).strip() for x in (plan.get("search_topics") or []) if str(x).strip()]
        if not topics:
            topics = [
                "OpenRouter alternatives and local LLM routing",
                "LiteLLM router enterprise use cases",
                "LibreChat multi-model routing and tool calling",
            ]

        remaining_search_budget = max(0, MAX_SEARCH_CALLS - state.search_calls)
        if remaining_search_budget <= 0:
            _progress("exec", "search budget exhausted; skipping additional search calls")
            topics = []
        else:
            topics = [t for t in topics if t not in state.search_topics_done][:remaining_search_budget]

        for topic in topics:
            state.search_topics_done.add(topic)
            state.search_calls += 1
            result = await deep_market_search(topic, max_results=8)
            new_evidence.append(f"=== WEB SEARCH: {topic} ===\n{result}")
            for url in _extract_urls(result):
                state.urls.add(url)

        state.evidence_chunks.extend(new_evidence)
        _progress("exec", f"evidence_chunks_added={len(new_evidence)} total_evidence_chunks={len(state.evidence_chunks)}")

        # 3) extract structured facts
        budgets = _token_budget_exhausted(run_state)
        if budgets["cloud"]:
            _progress("budget", "cloud token budget exhausted before extraction; stopping iterative loop")
            break

        extracted = await extractor_step(cloud, run_state, state, new_evidence)
        _trace("extract", f"payload={json.dumps(extracted, ensure_ascii=True)[:1500]}")
        _merge_extraction(state, extracted)

        # 4) critic decides stop/continue
        budgets = _token_budget_exhausted(run_state)
        if budgets["cloud"]:
            _progress("budget", "cloud token budget exhausted before critic; stopping iterative loop")
            break

        critic = await critic_step(cloud, run_state, state, iteration)
        coverage = _coverage_snapshot(state)
        quality_score, quality_breakdown = _evidence_quality_score(state, critic)
        state.quality_scores.append(quality_score)
        _progress(
            "critic",
            (
                f"ready={critic.get('ready')} score={critic.get('coverage_score')} "
                f"quality={quality_score} coverage={coverage}"
            ),
        )
        _trace("critic", f"payload={json.dumps(critic, ensure_ascii=True)[:1200]}")

        state.iteration_log.append(
            {
                "iteration": iteration,
                "plan": plan,
                "critic": critic,
                "coverage": coverage,
                "quality_score": quality_score,
                "quality_breakdown": quality_breakdown,
                "budget": _budget_status(run_state),
            }
        )

        missing_items = _critic_missing_items(critic)
        strict_missing_ok = not STRICT_CRITIC_GATE or len(missing_items) == 0
        strict_quality_ok = not STRICT_EVIDENCE_GATE or quality_score >= MIN_EVIDENCE_QUALITY

        if critic.get("ready") and _coverage_ok(state) and strict_missing_ok and strict_quality_ok:
            _progress("loop", f"stopping early at iteration={iteration} coverage goals met")
            break

        if iteration >= MAX_ITERATIONS:
            _progress("loop", "reached max iterations; stopping to avoid infinite loops")
            break

    # Final synthesis with stronger cloud model
    _progress("synthesis", "building final FEATURES_AND_USE_CASES.md")
    synth_user = build_synthesis_user_prompt(
        coverage_snapshot=_coverage_snapshot(state),
        competitors=sorted(state.competitors),
        use_cases=sorted(state.use_cases),
        features=sorted(state.features),
        evidence_chunks=state.evidence_chunks[-18:],
    )

    if _token_budget_exhausted(run_state)["cloud"]:
        _progress("synthesis", "cloud budget exhausted; using local model for final synthesis")
        features_md = await llm_call_text(local, run_state, "local", SYNTHESIS_SYSTEM_PROMPT, synth_user)
    else:
        features_md = await llm_call_text(cloud, run_state, "cloud", SYNTHESIS_SYSTEM_PROMPT, synth_user)

    for url in sorted(state.urls):
        if url not in features_md:
            if "## Live Search References" not in features_md:
                features_md += "\n\n## Live Search References\n\n"
            features_md += f"- {url}\n"

    quality_score, quality_breakdown = _evidence_quality_score(state)
    features_md += "\n\n## Evidence Quality Score\n\n"
    features_md += f"- Score: {quality_score}/100\n"
    features_md += f"- Breakdown: {json.dumps(quality_breakdown, ensure_ascii=True)}\n"
    features_md += f"- Strict critic gate: {STRICT_CRITIC_GATE}\n"
    features_md += f"- Strict evidence gate: {STRICT_EVIDENCE_GATE} (min={MIN_EVIDENCE_QUALITY})\n"

    traceability_md = _build_traceability_matrix(state)
    features_md += "\n\n" + traceability_md + "\n"

    features_target = (OUTPUT_ROOT / FEATURES_PATH).resolve()
    features_target.parent.mkdir(parents=True, exist_ok=True)
    features_target.write_text(features_md, encoding="utf-8")
    _progress("write", f"features written path={features_target} bytes={features_target.stat().st_size}")

    # Test generation with local model from final research artifact
    _progress("testgen", "building TEST_CASES.md")
    test_user = build_test_design_user_prompt(features_md)
    if _token_budget_exhausted(run_state)["local"]:
        _progress("testgen", "local token budget exhausted; using cloud model for tests")
        tests_md = await llm_call_text(cloud, run_state, "cloud", TEST_DESIGN_SYSTEM_PROMPT, test_user)
    else:
        tests_md = await llm_call_text(local, run_state, "local", TEST_DESIGN_SYSTEM_PROMPT, test_user)

    tests_target = (OUTPUT_ROOT / TESTS_PATH).resolve()
    tests_target.parent.mkdir(parents=True, exist_ok=True)
    tests_target.write_text(tests_md, encoding="utf-8")
    _progress("write", f"tests written path={tests_target} bytes={tests_target.stat().st_size}")

    # Build run report
    now_utc = datetime.now(UTC)
    report = {
        "run_id": now_utc.strftime("%Y%m%dT%H%M%SZ"),
        "timestamp_utc": now_utc.isoformat(),
        "success": True,
        "mode": "v2_planner_executor_critic",
        "max_iterations": MAX_ITERATIONS,
        "coverage": _coverage_snapshot(state),
        "thresholds": {
            "min_competitors": MIN_COMPETITORS,
            "min_use_cases": MIN_USE_CASES,
            "min_features": MIN_FEATURES,
            "min_urls": MIN_URLS,
        },
        "coverage_ok": _coverage_ok(state),
        "quality": {
            "latest_score": quality_score,
            "score_history": state.quality_scores,
            "minimum_required": MIN_EVIDENCE_QUALITY,
            "strict_critic_gate": STRICT_CRITIC_GATE,
            "strict_evidence_gate": STRICT_EVIDENCE_GATE,
            "breakdown": quality_breakdown,
        },
        "iterations": state.iteration_log,
        "token_usage": {
            "cloud": {
                "calls": run_state.cloud_tokens.calls,
                "prompt_tokens": run_state.cloud_tokens.prompt_tokens,
                "completion_tokens": run_state.cloud_tokens.completion_tokens,
                "total_tokens": run_state.cloud_tokens.total_tokens,
            },
            "local": {
                "calls": run_state.local_tokens.calls,
                "prompt_tokens": run_state.local_tokens.prompt_tokens,
                "completion_tokens": run_state.local_tokens.completion_tokens,
                "total_tokens": run_state.local_tokens.total_tokens,
            },
        },
        "token_budgets": _budget_status(run_state),
        "artifacts": {
            "features_path": str(features_target),
            "features_bytes": features_target.stat().st_size,
            "tests_path": str(tests_target),
            "tests_bytes": tests_target.stat().st_size,
        },
        "elapsed_seconds": round(time.time() - run_state.started_at, 2),
        "pre_snapshot": pre_snapshot,
    }

    report_path = (OUTPUT_ROOT / RUN_REPORT_PATH).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")

    if DEBUG_LEVEL == "high":
        _progress(
            "summary",
            (
                "final coverage="
                f"{json.dumps(report['coverage'], ensure_ascii=True)} "
                f"cloud_tokens={report['token_usage']['cloud']['total_tokens']} "
                f"local_tokens={report['token_usage']['local']['total_tokens']}"
            ),
        )

    print("[run-report] saved=", report_path)
    print("[run-report]", json.dumps(report, ensure_ascii=True))

    await cloud.close()
    await local.close()
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Route42 discovery workflow v2 (planner-executor-critic).")
    parser.add_argument(
        "--retry-missing-passes",
        type=int,
        default=1,
        help="Kept for compatibility; v2 uses bounded iterations and critic gating.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    success = asyncio.run(run_v2(retry_missing_passes=args.retry_missing_passes))
    raise SystemExit(0 if success else 1)
