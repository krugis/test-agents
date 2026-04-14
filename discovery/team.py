import argparse
import asyncio
from dataclasses import dataclass, field
import html as html_module
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.base import TaskResult
from autogen_agentchat.messages import ToolCallRequestEvent
from autogen_agentchat.ui import Console
from autogen_core.model_context import UnboundedChatCompletionContext
from autogen_core.models import AssistantMessage, LLMMessage, SystemMessage, UserMessage
from autogen_core.tools import FunctionTool
from autogen_ext.models.openai import OpenAIChatCompletionClient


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


# Ensure env-based config works when users run discovery scripts
# without exporting variables in the shell.
_load_dotenv(Path(__file__).resolve().parents[1] / ".env")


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
FEATURES_DOC_PATH = f"{ARTIFACTS_DIR}/FEATURES_AND_USE_CASES.md"
TEST_CASES_DOC_PATH = f"{ARTIFACTS_DIR}/tests/TEST_CASES.md"

REQUIRED_OUTPUTS = [
    FEATURES_DOC_PATH,
    TEST_CASES_DOC_PATH,
]

RESEARCH_FILES = {FEATURES_DOC_PATH}
TEST_FILES = {TEST_CASES_DOC_PATH}


@dataclass
class RunContext:
    """Mutable state for a single discovery run — replaces module-level globals."""

    write_log: List[Dict[str, str]] = field(default_factory=list)
    phase_log: List[Dict[str, str]] = field(default_factory=list)
    active_write_targets: List[str] = field(default_factory=list)

    def reset(self) -> None:
        self.write_log.clear()
        self.phase_log.clear()
        self.active_write_targets.clear()


run_ctx = RunContext()

SKIP_SEARCH_PROBE = os.getenv("DISCOVERY_SKIP_SEARCH_PROBE", "0").lower() in {"1", "true", "yes", "on"}
SEARCH_DEBUG = os.getenv("DISCOVERY_SEARCH_DEBUG", "0").lower() in {"1", "true", "yes", "on"}
SEARCH_MIN_RESULTS = int(os.getenv("DISCOVERY_SEARCH_MIN_RESULTS", "1"))
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
TAVILY_SEARCH_DEPTH = os.getenv("DISCOVERY_TAVILY_SEARCH_DEPTH", "advanced").strip() or "advanced"
TAVILY_TIMEOUT = float(os.getenv("DISCOVERY_TAVILY_TIMEOUT", "25"))
STREAM_PREVIEW_CHARS = int(os.getenv("DISCOVERY_STREAM_PREVIEW_CHARS", "200"))

REMOTE_MODEL = os.getenv("DISCOVERY_REMOTE_MODEL", "glm-5.1")
REMOTE_BASE_URL = os.getenv("DISCOVERY_REMOTE_BASE_URL", "https://api.z.ai/api/paas/v4")
REMOTE_API_KEY = (
    os.getenv("DISCOVERY_REMOTE_API_KEY")
    or os.getenv("ZAI_API_KEY")
    or os.getenv("OPENAI_API_KEY")
)
REMOTE_TIMEOUT = float(os.getenv("DISCOVERY_REMOTE_TIMEOUT", "240"))
REMOTE_MAX_RETRIES = int(os.getenv("DISCOVERY_REMOTE_MAX_RETRIES", "2"))
REMOTE_TEMPERATURE = float(os.getenv("DISCOVERY_REMOTE_TEMPERATURE", "0.3"))
REMOTE_TOP_P = float(os.getenv("DISCOVERY_REMOTE_TOP_P", "1.0"))
REMOTE_MAX_TOKENS = int(os.getenv("DISCOVERY_REMOTE_MAX_TOKENS", "8192"))
PHASE_TIMEOUT_SECONDS = int(os.getenv("DISCOVERY_PHASE_TIMEOUT_SECONDS", "420"))
RATE_LIMIT_RETRY_ATTEMPTS = int(os.getenv("DISCOVERY_RATE_LIMIT_RETRY_ATTEMPTS", "3"))
RATE_LIMIT_BACKOFF_SECONDS = float(os.getenv("DISCOVERY_RATE_LIMIT_BACKOFF_SECONDS", "4"))

LOCAL_MODEL = os.getenv("DISCOVERY_LOCAL_MODEL", "gemma-4-26B-A4B-APEX-I-Mini.gguf")
LOCAL_BASE_URL = os.getenv("DISCOVERY_LOCAL_BASE_URL", "http://localhost:8080/v1")
LOCAL_API_KEY = os.getenv("DISCOVERY_LOCAL_API_KEY", "none")
LOCAL_PROVIDER = os.getenv("DISCOVERY_LOCAL_PROVIDER", "llama.cpp").strip().lower()
LOCAL_ENABLE_THINKING = os.getenv("DISCOVERY_LOCAL_ENABLE_THINKING", "0").lower() in {"1", "true", "yes", "on"}
SKIP_LOCAL_MODEL_PROBE = os.getenv("DISCOVERY_SKIP_LOCAL_MODEL_PROBE", "0").lower() in {"1", "true", "yes", "on"}
LOCAL_TIMEOUT = float(os.getenv("DISCOVERY_LOCAL_TIMEOUT", "300"))
LOCAL_MAX_RETRIES = int(os.getenv("DISCOVERY_LOCAL_MAX_RETRIES", "2"))
LOCAL_TEMPERATURE = float(os.getenv("DISCOVERY_LOCAL_TEMPERATURE", "0.1"))
LOCAL_TOP_P = float(os.getenv("DISCOVERY_LOCAL_TOP_P", "0.95"))
LOCAL_SEED = int(os.getenv("DISCOVERY_LOCAL_SEED", "42"))
LOCAL_MAX_TOKENS = int(os.getenv("DISCOVERY_LOCAL_MAX_TOKENS", "8192"))

RUN_REPORT_PATH = f"{ARTIFACTS_DIR}/RUN_REPORT.json"

CONTENT_CONTRACTS: Dict[str, Dict[str, object]] = {
    FEATURES_DOC_PATH: {
        "must_contain": [
            "##",
            "Features",
            "Use Cases",
            "Live Search",
            "Codebase",
            "Priority Risks",
        ],
        "min_chars": 2200,
        "min_urls": 4,
    },
    TEST_CASES_DOC_PATH: {
        "must_contain": ["##", "TC-", "Severity", "Preconditions", "Expected Result"],
        "min_chars": 2200,
        "min_urls": 0,
    },
}


def _search_debug(message: str) -> None:
    if SEARCH_DEBUG:
        print(f"[search-debug] {message}")


def _normalize_text(value: str) -> str:
    return " ".join(value.upper().replace("_", " ").replace("-", " ").split())


def _normalize_model_source(value: str | None, default: str) -> str:
    normalized = (value or default).strip().lower()
    if normalized in {"cloud", "remote"}:
        return "cloud"
    if normalized in {"local", "onprem", "on-prem"}:
        return "local"
    return default


RESEARCH_MODEL_SOURCE_DEFAULT = _normalize_model_source(
    os.getenv("DISCOVERY_RESEARCH_MODEL_SOURCE"), "cloud"
)
TEST_MODEL_SOURCE_DEFAULT = _normalize_model_source(
    os.getenv("DISCOVERY_TEST_MODEL_SOURCE"), "local"
)
_raw_debug_level = os.getenv("DISCOVERY_DEBUG_LEVEL", "high").strip().lower()
if _raw_debug_level not in {"off", "low", "high", "dev", "test"}:
    _raw_debug_level = "high"
if _raw_debug_level == "dev":
    _raw_debug_level = "high"
if _raw_debug_level == "test":
    _raw_debug_level = "low"

_legacy_debug_logs = os.getenv("DISCOVERY_DEBUG_LOGS")
if _legacy_debug_logs is not None and _legacy_debug_logs.lower() in {"0", "false", "no", "off"}:
    _raw_debug_level = "off"

DEBUG_LEVEL_NAME = _raw_debug_level
DEBUG_LEVEL_RANK = {"off": 0, "low": 1, "high": 2}[DEBUG_LEVEL_NAME]
DISCOVERY_DISABLE_LANDING_PAGE = os.getenv("DISCOVERY_DISABLE_LANDING_PAGE", "1").lower() in {"1", "true", "yes", "on"}


def _log(stage: str, message: str, level: str = "low") -> None:
    rank = 1 if level == "low" else 2
    if DEBUG_LEVEL_RANK >= rank:
        ts = datetime.now(UTC).strftime("%H:%M:%S")
        print(f"[debug-{level}][{ts}][{stage}] {message}")


def _progress(stage: str, message: str) -> None:
    _log(stage, message, level="low")


def _trace(stage: str, message: str) -> None:
    _log(stage, message, level="high")


def _preview_text(value: str) -> str:
    if STREAM_PREVIEW_CHARS <= 0:
        return value
    if len(value) <= STREAM_PREVIEW_CHARS:
        return value
    remaining = len(value) - STREAM_PREVIEW_CHARS
    return value[:STREAM_PREVIEW_CHARS] + f" ...[truncated {remaining} chars]"


def _validate_content_contract(relative_path: str, content: str) -> Tuple[bool, List[str]]:
    contract = CONTENT_CONTRACTS.get(relative_path)
    if not contract:
        return True, []

    failures: List[str] = []
    normalized_content = _normalize_text(content)

    min_chars = int(contract.get("min_chars", 0))
    if len(content) < min_chars:
        failures.append(f"content too short: {len(content)} < {min_chars}")

    for marker in contract.get("must_contain", []):
        if _normalize_text(str(marker)) not in normalized_content:
            failures.append(f"missing marker: {marker}")

    min_urls = int(contract.get("min_urls", 0))
    url_count = len(re.findall(r"https?://", content))
    if url_count < min_urls:
        failures.append(f"insufficient URLs: {url_count} < {min_urls}")

    return len(failures) == 0, failures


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


def _ensure_research_doc_urls(content: str, source_data: str, min_urls: int = 4) -> str:
    if len(re.findall(r"https?://", content)) >= min_urls:
        return content

    urls = _extract_urls(source_data)
    if not urls:
        return content

    needed = max(0, min_urls - len(re.findall(r"https?://", content)))
    if needed == 0:
        return content

    appendix_lines = ["## Live Search References", ""]
    for url in urls[: max(needed, min_urls)]:
        appendix_lines.append(f"- {url}")

    return content.rstrip() + "\n\n" + "\n".join(appendix_lines) + "\n"


async def deep_market_search(topic: str, max_results: int = 8) -> str:
    started = time.time()
    _progress("search", f"start topic={topic!r} max_results={max_results}")
    try:
        if not TAVILY_API_KEY:
            elapsed_ms = int((time.time() - started) * 1000)
            return (
                "LIVE_SEARCH_ERROR: TAVILY_API_KEY is missing. "
                f"elapsed_ms={elapsed_ms}"
            )

        search_backend = "tavily"

        primary_query = (
            f"{topic} llm router use cases testing failure modes routing streaming tool calling"
        )
        fallback_query = topic

        _search_debug(
            "start "
            f"topic={topic!r} max_results={max_results} backend={search_backend} "
            f"primary_query={primary_query!r} fallback_query={fallback_query!r}"
        )

        attempted_queries: List[str] = []
        all_results: list = []
        seen_urls: set[str] = set()
        for query in [primary_query, fallback_query]:
            _trace("search", f"query dispatch query={query!r}")
            attempted_queries.append(query)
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

            results = body.get("results") or []
            normalized_results = []
            for item in results:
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
                f"query complete query={query!r} new_results={len(normalized_results)} total_results={len(all_results)}",
            )
            _search_debug(f"query_done query={query!r} result_count={len(normalized_results)}")
            if len(all_results) >= SEARCH_MIN_RESULTS:
                break

        elapsed_ms = int((time.time() - started) * 1000)
        if len(all_results) < SEARCH_MIN_RESULTS:
            return (
                "LIVE_SEARCH_ERROR: live internet search returned insufficient results. "
                f"attempted_queries={attempted_queries} result_count={len(all_results)} "
                f"required_min={SEARCH_MIN_RESULTS} elapsed_ms={elapsed_ms}"
            )

        return (
            f"LIVE_RESEARCH_DATA:\nattempted_queries={attempted_queries}\n"
            f"result_count={len(all_results)}\nresults={all_results}"
        )
    except Exception as e:
        elapsed_ms = int((time.time() - started) * 1000)
        _progress("search", f"failed type={type(e).__name__} elapsed_ms={elapsed_ms} reason={e}")
        return (
            "LIVE_SEARCH_ERROR: live internet search failed. "
            f"type={type(e).__name__} elapsed_ms={elapsed_ms} reason={e}"
        )


def _strip_html(raw_html: str) -> str:
    text = re.sub(r"<script[\s\S]*?</script>", " ", raw_html, flags=re.IGNORECASE)
    text = re.sub(r"<style[\s\S]*?</style>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_module.unescape(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def fetch_route42_landing_page() -> str:
    url = "https://route42.app"
    try:
        request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(request, timeout=30) as response:
            raw_html = response.read().decode("utf-8", errors="replace")
        text = _strip_html(raw_html)
        if len(text) > 14000:
            text = text[:14000] + " ...[truncated]..."
        return f"LANDING_PAGE_CONTENT url={url}\n{text}"
    except (HTTPError, URLError, TimeoutError) as e:
        return f"LANDING_PAGE_ERROR: type={type(e).__name__} reason={e}"
    except Exception as e:
        return f"LANDING_PAGE_ERROR: type={type(e).__name__} reason={e}"


def scan_local_codebase(base_path: str = "") -> str:
    root = TARGET_ROOT if not base_path else _resolve_root(base_path)
    _progress("scan", f"starting codebase scan root={root}")
    if not root.exists() or not root.is_dir():
        return f"CODE_SCAN_ERROR: invalid base path: {root}"

    ext_count: Dict[str, int] = {}
    interesting: List[str] = []
    max_list = 100

    for current_root, dirs, files in os.walk(root):
        dirs[:] = [
            d
            for d in dirs
            if d not in {".git", "node_modules", ".venv", "build", "dist", "__pycache__"}
        ]
        for name in files:
            suffix = Path(name).suffix.lower()
            ext_count[suffix] = ext_count.get(suffix, 0) + 1
            if suffix in {".py", ".js", ".ts", ".go", ".json", ".yml", ".yaml", ".md"}:
                if len(interesting) < max_list:
                    rel = str((Path(current_root) / name).resolve().relative_to(root))
                    interesting.append(rel)

    top_ext = sorted(ext_count.items(), key=lambda kv: kv[1], reverse=True)[:12]
    _progress("scan", f"completed codebase scan files_sampled={len(interesting)} ext_types={len(ext_count)}")
    return f"CODE_STRUCTURE: root={root}\ntop_extensions={top_ext}\nsample_files={interesting}"


def read_project_file(relative_path: str, max_chars: int = 14000) -> str:
    try:
        _progress("read", f"reading file relative_path={relative_path} max_chars={max_chars}")
        file_path = (TARGET_ROOT / relative_path).resolve()
        if not _is_subpath(file_path, TARGET_ROOT):
            return f"READ_ERROR: path escapes target root: {relative_path}"
        if not file_path.exists() or not file_path.is_file():
            return f"READ_ERROR: file not found: {relative_path}"
        data = file_path.read_text(encoding="utf-8", errors="replace")
        if len(data) > max_chars:
            data = data[:max_chars] + "\n\n...[truncated]..."
        _progress("read", f"read success relative_path={relative_path} chars={len(data)}")
        return f"FILE_CONTENT path={relative_path}\n{data}"
    except Exception as e:
        return f"READ_ERROR: {e}"


def _infer_relative_path_from_content(content: str) -> str | None:
    normalized = _normalize_text(content)
    alias_map = {
        FEATURES_DOC_PATH: [
            "FEATURES AND USE CASES",
            "USE CASES",
            "FEATURES",
            "CODEBASE OBSERVED",
            "PRIORITY RISKS",
        ],
        TEST_CASES_DOC_PATH: [
            "TEST CASES",
            "TC-",
            "PRECONDITIONS",
            "EXPECTED RESULT",
        ],
    }

    for path, aliases in alias_map.items():
        for alias in aliases:
            if _normalize_text(alias) in normalized:
                return path

    return None


def write_to_project(relative_path: str | None = None, content: str = "", overwrite: bool = True) -> str:
    try:
        _progress("write", f"write request relative_path={relative_path} chars={len(content)} overwrite={overwrite}")
        if not relative_path:
            relative_path = _infer_relative_path_from_content(content)
            if not relative_path and len(run_ctx.active_write_targets) == 1:
                relative_path = run_ctx.active_write_targets[0]
            if not relative_path:
                preview = " ".join(content.split())[:160]
                msg = (
                    "WRITE_ERROR: relative_path missing and could not infer target file from content "
                    f"(preview={preview!r})"
                )
                run_ctx.write_log.append(
                    {
                        "status": "error",
                        "relative_path": "",
                        "target_path": "",
                        "message": msg,
                    }
                )
                print(f"[write-receipt] {msg}")
                return msg

        target_path = (OUTPUT_ROOT / relative_path).resolve()
        if not _is_subpath(target_path, OUTPUT_ROOT):
            msg = f"WRITE_ERROR: path escapes output root: {relative_path}"
            run_ctx.write_log.append(
                {
                    "status": "error",
                    "relative_path": relative_path,
                    "target_path": str(target_path),
                    "message": msg,
                }
            )
            print(f"[write-receipt] {msg}")
            return msg

        valid, failures = _validate_content_contract(relative_path, content)
        if not valid:
            msg = f"WRITE_ERROR: content contract failed for {relative_path}: {'; '.join(failures)}"
            run_ctx.write_log.append(
                {
                    "status": "error",
                    "relative_path": relative_path,
                    "target_path": str(target_path),
                    "message": msg,
                }
            )
            print(f"[write-receipt] {msg}")
            return msg

        target_path.parent.mkdir(parents=True, exist_ok=True)
        if target_path.exists() and not overwrite:
            msg = f"WRITE_SKIPPED: file exists and overwrite=false: {target_path}"
            run_ctx.write_log.append(
                {
                    "status": "skipped",
                    "relative_path": relative_path,
                    "target_path": str(target_path),
                    "message": msg,
                }
            )
            print(f"[write-receipt] {msg}")
            return msg

        target_path.write_text(content, encoding="utf-8")
        size_bytes = target_path.stat().st_size
        msg = f"WRITE_OK: {target_path} ({size_bytes} bytes)"
        run_ctx.write_log.append(
            {
                "status": "ok",
                "relative_path": relative_path,
                "target_path": str(target_path),
                "bytes": str(size_bytes),
                "message": msg,
            }
        )
        print(f"[write-receipt] {msg}")
        return msg
    except Exception as e:
        msg = f"WRITE_ERROR: {e}"
        run_ctx.write_log.append(
            {
                "status": "error",
                "relative_path": relative_path or "",
                "target_path": "",
                "message": msg,
            }
        )
        print(f"[write-receipt] {msg}")
        return msg


def snapshot_outputs() -> Dict[str, float]:
    snapshot: Dict[str, float] = {}
    for rel in REQUIRED_OUTPUTS:
        path = (OUTPUT_ROOT / rel).resolve()
        if path.exists() and path.is_file():
            snapshot[rel] = path.stat().st_mtime
    return snapshot


def assess_file_set(expected_files: Sequence[str], pre_snapshot: Dict[str, float], started_at: float, already_valid: set | None = None) -> Dict[str, object]:
    missing: List[str] = []
    stale: List[str] = []
    weak: List[str] = []

    for rel in expected_files:
        if already_valid and rel in already_valid:
            continue  # pre-validated before this run; skip stale/missing checks
        path = (OUTPUT_ROOT / rel).resolve()
        if not path.exists() or not path.is_file():
            missing.append(rel)
            continue

        mtime = path.stat().st_mtime
        prev = pre_snapshot.get(rel)
        if prev is not None:
            if mtime <= prev:
                stale.append(rel)
        else:
            if mtime < started_at:
                stale.append(rel)

        try:
            content = path.read_text(encoding="utf-8", errors="replace")
            valid, _ = _validate_content_contract(rel, content)
            if not valid:
                weak.append(rel)
        except Exception:
            weak.append(rel)

    return {
        "missing": missing,
        "stale": stale,
        "weak": weak,
        "ok": (not missing and not stale and not weak),
    }


def assess_outputs(pre_snapshot: Dict[str, float], started_at: float, already_valid: set | None = None) -> Dict[str, object]:
    return assess_file_set(REQUIRED_OUTPUTS, pre_snapshot, started_at, already_valid=already_valid)


def print_output_assessment(assessment: Dict[str, object]) -> None:
    missing = assessment["missing"]  # type: ignore[index]
    stale = assessment["stale"]  # type: ignore[index]
    weak = assessment["weak"]  # type: ignore[index]
    print("[output-check] required_files=", len(REQUIRED_OUTPUTS))
    print("[output-check] missing_files=", len(missing))
    print("[output-check] stale_files=", len(stale))
    print("[output-check] weak_quality_files=", len(weak))
    for rel in missing:
        print("[output-check][missing]", rel)
    for rel in stale:
        print("[output-check][stale]", rel)
    for rel in weak:
        print("[output-check][weak]", rel)
    print("[output-check]", "PASSED" if assessment["ok"] else "FAILED")


def probe_local_model_server() -> tuple[bool, str]:
    """Validate local OpenAI-compatible model endpoint and model id visibility."""
    base_url = LOCAL_BASE_URL.rstrip("/")
    models_url = f"{base_url}/models"
    headers = {
        "User-Agent": "route42-agents-startup-check/1.0",
        "Content-Type": "application/json",
    }

    local_key = (LOCAL_API_KEY or "").strip()
    if local_key and local_key.lower() not in {"none", "null", "no-key"}:
        headers["Authorization"] = f"Bearer {local_key}"

    try:
        _progress("startup", f"probing local model endpoint={models_url}")
        request = Request(models_url, headers=headers, method="GET")
        with urlopen(request, timeout=max(5.0, min(LOCAL_TIMEOUT, 30.0))) as response:
            body = json.loads(response.read().decode("utf-8", errors="replace"))
    except Exception as e:
        return False, f"models probe failed at {models_url}: {type(e).__name__}: {e}"

    if not isinstance(body, dict):
        return False, f"models probe returned unexpected payload type: {type(body).__name__}"

    data = body.get("data")
    if not isinstance(data, list) or not data:
        return False, f"models probe returned empty model list: payload={str(body)[:220]}"

    model_ids = [str(item.get("id") or "").strip() for item in data if isinstance(item, dict)]
    model_ids = [model_id for model_id in model_ids if model_id]
    if not model_ids:
        return False, "models probe found no valid model id entries"

    expected = LOCAL_MODEL.strip().lower()
    expected_name = Path(LOCAL_MODEL).name.lower()
    matched = any(
        model_id.lower() == expected
        or Path(model_id).name.lower() == expected_name
        for model_id in model_ids
    )
    if not matched:
        return (
            False,
            "local model mismatch: "
            f"requested={LOCAL_MODEL!r} available_ids={model_ids[:5]}",
        )

    return True, f"local model probe ok: requested={LOCAL_MODEL!r} available_count={len(model_ids)}"


async def run_startup_checks(
    remote_api_key: str | None,
    skip_search_probe: bool = False,
    require_remote_api_key: bool = True,
    require_local_model: bool = False,
) -> bool:
    errors: List[str] = []
    _progress("startup", f"starting checks landing_disabled={DISCOVERY_DISABLE_LANDING_PAGE} require_remote_api_key={require_remote_api_key} require_local_model={require_local_model}")

    if not TARGET_ROOT.exists() or not TARGET_ROOT.is_dir():
        errors.append(
            f"TARGET_ROOT is not a valid directory: {TARGET_ROOT}. "
            "Set DISCOVERY_TARGET_ROOT to a valid path."
        )

    try:
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        (OUTPUT_ROOT / "discovery/tests").mkdir(parents=True, exist_ok=True)
    except Exception as e:
        errors.append(f"Cannot create OUTPUT_ROOT directory: {OUTPUT_ROOT}. reason={e}")

    if require_remote_api_key and not remote_api_key:
        errors.append(
            "Missing remote Z.ai API key. Set DISCOVERY_REMOTE_API_KEY, ZAI_API_KEY, or OPENAI_API_KEY, "
            "or pass --remote-api-key."
        )

    has_search_dependency = bool(TAVILY_API_KEY)
    if not has_search_dependency:
        errors.append("TAVILY_API_KEY is required; live internet search is mandatory.")

    if has_search_dependency and not skip_search_probe:
        probe = await deep_market_search(
            "Route42 LLM router use cases competitor features testing",
            max_results=4,
        )
        if not probe.startswith("LIVE_RESEARCH_DATA"):
            errors.append(
                "Live search probe failed; deep_market_search did not return LIVE_RESEARCH_DATA. "
                f"probe={probe[:220]}"
            )

    if require_local_model and not SKIP_LOCAL_MODEL_PROBE:
        local_ok, local_message = probe_local_model_server()
        if not local_ok:
            errors.append(
                "Local model startup probe failed. "
                "Ensure llama-server is running and serving the configured model. "
                f"details={local_message}"
            )
        else:
            print("[startup-check]", local_message)

    if not DISCOVERY_DISABLE_LANDING_PAGE:
        landing_probe = fetch_route42_landing_page()
        if landing_probe.startswith("LANDING_PAGE_ERROR"):
            print("[startup-check][warning] route42.app landing page probe failed", landing_probe)

    print("[startup-check] target_root=", TARGET_ROOT)
    print("[startup-check] output_root=", OUTPUT_ROOT)
    print("[startup-check] remote_model=", REMOTE_MODEL)
    print("[startup-check] local_model=", LOCAL_MODEL)
    print("[startup-check] local_provider=", LOCAL_PROVIDER)
    print("[startup-check] local_base_url=", LOCAL_BASE_URL)
    for error in errors:
        print("[startup-check][error]", error)

    if errors:
        print("[startup-check] FAILED")
        return False

    print("[startup-check] PASSED")
    return True


search_tool = FunctionTool(deep_market_search, description="Live internet research for product features, competitor behavior, and risks.")
scan_tool = FunctionTool(scan_local_codebase, description="Scan repository structure and list important files.")
read_tool = FunctionTool(read_project_file, description="Read files relative to the target repository root.")
landing_tool = FunctionTool(fetch_route42_landing_page, description="Fetch and summarize the route42.app landing page.")
write_tool = FunctionTool(write_to_project, description="Write discovery outputs under the output root.")


class ToolChoiceOverrideClient:
    """Wrapper around a model client that forces tool_choice='required' when the
    agent leaves it at the default ('auto').  Reflection passes tool_choice='none'
    explicitly and that value is preserved."""

    def __init__(self, inner: OpenAIChatCompletionClient, override: str = "required"):
        self._inner = inner
        self._override = override

    # Delegate attribute access to the inner client.
    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    async def create(self, *args, **kwargs):
        if kwargs.get("tool_choice", "auto") == "auto":
            kwargs["tool_choice"] = self._override
        return await self._inner.create(*args, **kwargs)

    async def create_stream(self, *args, **kwargs):
        if kwargs.get("tool_choice", "auto") == "auto":
            kwargs["tool_choice"] = self._override
        async for chunk in self._inner.create_stream(*args, **kwargs):
            yield chunk

    async def close(self) -> None:
        await self._inner.close()


class LocalServerSafeContext(UnboundedChatCompletionContext):
    """Prevent consecutive text-only AssistantMessages that some local servers reject.

    Preserves AssistantMessages that contain tool calls (FunctionCall content)
    and the FunctionExecutionResultMessages that follow them — only strips
    consecutive *text-only* assistant messages at the tail of the conversation.
    """

    async def get_messages(self) -> List[LLMMessage]:
        messages = list(await super().get_messages())
        if len(messages) < 2:
            return messages

        # Walk backwards and find consecutive text-only AssistantMessages at the tail.
        consecutive_text_assistant = 0
        for message in reversed(messages):
            if isinstance(message, AssistantMessage) and isinstance(message.content, str):
                consecutive_text_assistant += 1
            else:
                break

        # Keep at most one trailing text-only assistant message.
        if consecutive_text_assistant > 1:
            messages = messages[: len(messages) - (consecutive_text_assistant - 1)]
        return messages


RESEARCH_SYSTEM_MESSAGE = """
You are the Route42 research agent.

Goal:
Produce artifacts/discovery/FEATURES_AND_USE_CASES.md with evidence-backed inputs for test design.

Hard requirements:
1. First action must be a tool call.
2. Gather evidence from:
    - codebase scan and targeted file reads,
    - at least 3 web searches on distinct topics.
3. Write the final markdown via:
    write_to_project(relative_path='artifacts/discovery/FEATURES_AND_USE_CASES.md', content=...)

Required sections:
## Codebase-Observed Features
## Live Search: Internet-Observed Use Cases
## Priority Risks and Quality Concerns
## Highest-Value Inputs for Test Design

Quality bar:
- Each section must cite concrete evidence (paths, snippets, and URLs).
- Do not rely on route42.app landing page evidence.
- Do not end the run before write_to_project succeeds.
- After successful write, finish with: PHASE_DONE
"""

TEST_DESIGN_SYSTEM_MESSAGE = """
You are the Route42 test-design agent.

Goal:
Produce artifacts/discovery/tests/TEST_CASES.md from provided research context.

Hard requirements:
1. First action must be a tool call.
2. Do not re-read research from files when research text is already in the user input.
3. Write final markdown using:
    write_to_project(relative_path='artifacts/discovery/tests/TEST_CASES.md', content=...)

Coverage scope:
- Chat completion
- Streaming
- Tool/function calling
- Routing, failover, retries
- Conversation/memory state
- Security misuse/abuse
- Cost/quota/latency/reliability

Per-test format:
## TC-NNN: [Title]
- Severity: Critical|High|Medium|Low
- Preconditions:
- Steps:
- Expected Result:
- Automation hint:

Quality bar:
- Include REQ-* traceability references.
- Do not end the run before write_to_project succeeds.
- After successful write, finish with: PHASE_DONE
"""


def _resolve_remote_api_key(cli_remote_api_key: str | None = None) -> str | None:
    candidates = [
        cli_remote_api_key,
        os.getenv("DISCOVERY_REMOTE_API_KEY"),
        os.getenv("ZAI_API_KEY"),
        os.getenv("OPENAI_API_KEY"),
    ]
    for value in candidates:
        if value and value.strip():
            return value.strip()
    return None


def _build_local_request_options() -> tuple[dict, bool]:
    """Build local-model request options with provider-aware compatibility flags.

    Returns a tuple of (extra_body, use_seed).
    """
    provider = LOCAL_PROVIDER
    if provider in {"llama.cpp", "llamacpp", "llama"}:
        extra_body = {
            "parse_tool_calls": True,
            "parallel_tool_calls": False,
            "chat_template_kwargs": {"enable_thinking": LOCAL_ENABLE_THINKING},
        }
        return extra_body, True

    if provider in {"z.ai", "zai", "zai-local"}:
        # Keep z.ai-local specific behavior isolated from llama.cpp settings.
        extra_body = {
            "chat_template_kwargs": {"enable_thinking": LOCAL_ENABLE_THINKING},
        }
        return extra_body, False

    return {}, True


def build_agents(
    remote_api_key: str,
    research_model_source: str = RESEARCH_MODEL_SOURCE_DEFAULT,
    test_model_source: str = TEST_MODEL_SOURCE_DEFAULT,
) -> tuple[AssistantAgent, AssistantAgent, OpenAIChatCompletionClient, OpenAIChatCompletionClient]:
    _progress("agents", f"building model clients research_source={research_model_source} test_source={test_model_source}")
    remote_model_client = OpenAIChatCompletionClient(
        model=REMOTE_MODEL,
        base_url=REMOTE_BASE_URL,
        api_key=remote_api_key,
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

    local_extra_body, use_local_seed = _build_local_request_options()
    _trace("agents", f"local provider={LOCAL_PROVIDER} use_seed={use_local_seed} extra_body_keys={list(local_extra_body.keys())}")
    local_client_kwargs = {
        "model": LOCAL_MODEL,
        "base_url": LOCAL_BASE_URL,
        "api_key": LOCAL_API_KEY,
        "timeout": LOCAL_TIMEOUT,
        "max_retries": LOCAL_MAX_RETRIES,
        "temperature": LOCAL_TEMPERATURE,
        "top_p": LOCAL_TOP_P,
        "max_tokens": LOCAL_MAX_TOKENS,
        "model_info": {
            "vision": False,
            "function_calling": True,
            "json_output": False,
            "structured_output": True,
            "family": "unknown",
        },
    }
    if local_extra_body:
        local_client_kwargs["extra_body"] = local_extra_body
    if use_local_seed:
        local_client_kwargs["seed"] = LOCAL_SEED
    local_model_client = OpenAIChatCompletionClient(**local_client_kwargs)

    research_source = _normalize_model_source(research_model_source, "cloud")
    test_source = _normalize_model_source(test_model_source, "local")
    _progress("agents", f"resolved model sources research={research_source} test={test_source}")
    research_model_for_agent = remote_model_client if research_source == "cloud" else local_model_client
    test_model_for_agent = local_model_client if test_source == "local" else remote_model_client

    research_agent = AssistantAgent(
        name="research_agent",
        model_client=ToolChoiceOverrideClient(research_model_for_agent),
        model_context=LocalServerSafeContext(),
        tools=[search_tool, scan_tool, read_tool, write_tool],
        system_message=RESEARCH_SYSTEM_MESSAGE,
        reflect_on_tool_use=True,
    )

    test_design_agent = AssistantAgent(
        name="test_design_agent",
        model_client=ToolChoiceOverrideClient(test_model_for_agent),
        model_context=LocalServerSafeContext(),
        tools=[scan_tool, read_tool, write_tool],
        system_message=TEST_DESIGN_SYSTEM_MESSAGE,
        reflect_on_tool_use=True,
    )

    return research_agent, test_design_agent, remote_model_client, local_model_client


def map_files_to_agents(files: List[str]) -> Dict[str, List[str]]:
    mapped = {"research_agent": [], "test_design_agent": []}
    for rel in files:
        if rel in RESEARCH_FILES:
            mapped["research_agent"].append(rel)
        else:
            mapped["test_design_agent"].append(rel)
    return mapped


async def run_phase(
    agent: AssistantAgent,
    phase_name: str,
    task: str,
    expected_targets: List[str],
    phase_timeout_seconds: int,
    rate_limit_retry_attempts: int,
    rate_limit_backoff_seconds: float,
) -> bool:

    writes_before = len(run_ctx.write_log)
    run_ctx.active_write_targets = expected_targets
    phase_ok = True
    phase_error = ""

    print(f"[phase] start name={phase_name} expected_targets={expected_targets}")
    _progress("phase", f"start name={phase_name} timeout={phase_timeout_seconds}s attempts={max(1, rate_limit_retry_attempts + 1)}")

    attempts = max(1, rate_limit_retry_attempts + 1)
    run_ok = False
    made_tool_calls = False
    for attempt in range(1, attempts + 1):
        _progress("phase", f"attempt name={phase_name} attempt={attempt}/{attempts}")
        try:
            async def _consume_stream():
                nonlocal made_tool_calls
                stream = agent.run_stream(task=task)
                try:
                    async for event in stream:
                        _trace("phase-event", f"name={phase_name} event_type={type(event).__name__}")
                        if hasattr(event, "source") and hasattr(event, "content"):
                            src = getattr(event, "source", "")
                            content = getattr(event, "content", "")
                            if isinstance(content, str) and content.strip():
                                print(f"[{src}] {_preview_text(content)}")
                        if isinstance(event, ToolCallRequestEvent):
                            made_tool_calls = True
                            event_content = getattr(event, "content", None)
                            _progress("tool-call", f"phase={phase_name} requested={_preview_text(str(event_content))}")
                        if isinstance(event, TaskResult):
                            # TaskResult is terminal for this run; return promptly so
                            # phase-level timeout does not wait on extra stream events.
                            return
                finally:
                    # Explicit close avoids generator finalization in a different
                    # context, which can trip OpenTelemetry detach errors.
                    close = getattr(stream, "aclose", None)
                    if callable(close):
                        await close()

            await asyncio.wait_for(_consume_stream(), timeout=phase_timeout_seconds)
            run_ok = True
            _progress("phase", f"attempt success name={phase_name} attempt={attempt}/{attempts}")
            break
        except TimeoutError:
            phase_ok = False
            phase_error = f"phase timed out after {phase_timeout_seconds}s"
            print(f"[phase][timeout] name={phase_name} error={phase_error}")
            break
        except Exception as e:
            error_text = f"{type(e).__name__}: {e}"
            lowered = error_text.lower()
            is_rate_limited = "ratelimit" in lowered or "rate limit" in lowered or "429" in lowered
            if is_rate_limited and attempt < attempts:
                delay = rate_limit_backoff_seconds * (2 ** (attempt - 1))
                print(
                    f"[phase][retry] name={phase_name} "
                    f"attempt={attempt}/{attempts} delay={delay:.1f}s reason={error_text}"
                )
                await asyncio.sleep(delay)
                continue
            phase_ok = False
            phase_error = error_text
            print(f"[phase][error] name={phase_name} error={phase_error}")
            break

    writes_after = len(run_ctx.write_log)
    phase_writes = writes_after - writes_before

    # Detect text-only response (agent never called any tools).
    if run_ok and phase_ok and not made_tool_calls:
        phase_ok = False
        phase_error = "agent responded with text only — no tool calls were made"
        print(f"[phase][text-only] name={phase_name} error={phase_error}")

    # Treat silent completion with no writes as a failure so retries trigger.
    if run_ok and phase_ok and expected_targets:
        written = {
            item.get("relative_path", "")
            for item in run_ctx.write_log[writes_before:]
            if item.get("status") == "ok"
        }
        missing_writes = [t for t in expected_targets if t not in written]
        if missing_writes:
            phase_ok = False
            phase_error = f"agent finished without writing expected files: {missing_writes}"
            print(f"[phase][incomplete] name={phase_name} missing_writes={missing_writes}")

    run_ctx.phase_log.append(
        {
            "phase": phase_name,
            "status": "done" if phase_ok else "failed",
            "write_attempts": str(phase_writes),
            "error": phase_error,
            "expected_targets": ",".join(expected_targets),
        }
    )
    run_ctx.active_write_targets = []
    print(f"[phase] end name={phase_name} status={'done' if phase_ok else 'failed'} write_attempts={phase_writes}")
    _progress("phase", f"end name={phase_name} status={'done' if phase_ok else 'failed'} writes={phase_writes} tool_calls={made_tool_calls}")
    return phase_ok


def build_retry_task(agent_name: str, missing_files: List[str], attempt: int) -> str:
    files_text = "\n".join(f"- {file_path}" for file_path in missing_files)
    is_research = any("FEATURES_AND_USE_CASES" in f for f in missing_files)
    if is_research:
        return (
            f"RETRY PASS {attempt}: missing outputs from previous run:\n"
            f"{files_text}\n\n"
            "First action must be a tool call.\n"
            "Required sequence:\n"
            "1. scan_local_codebase\n"
            "2. read_project_file on key files\n"
            "3. deep_market_search on 3+ distinct topics\n"
            f"4. write_to_project('{FEATURES_DOC_PATH}', ...)\n"
        )
    return (
        f"RETRY PASS {attempt}: missing outputs from previous run:\n"
        f"{files_text}\n\n"
        "First action must be a tool call.\n"
        "Required sequence:\n"
        f"1. read_project_file('{FEATURES_DOC_PATH}')\n"
        "2. write_to_project for each missing target\n"
    )


def _is_rate_limited_error(error_text: str) -> bool:
    lowered = (error_text or "").lower()
    return "ratelimit" in lowered or "rate limit" in lowered or "429" in lowered


def _has_research_rate_limit(phase_log: List[Dict[str, str]]) -> bool:
    for entry in phase_log:
        phase_name = entry.get("phase", "")
        if not phase_name.startswith("research") and not phase_name.startswith("retry-research"):
            continue
        if _is_rate_limited_error(entry.get("error", "")):
            return True
    return False


async def _generate_test_cases_direct(
    local_model_client: OpenAIChatCompletionClient,
    research_content: str,
    phase_name: str,
    max_attempts: int = 2,
) -> bool:
    """Call the local model directly (no tool loop) and write TEST_CASES.md ourselves."""
    system_prompt = (
        "You are a senior software test engineer. "
        "Write a complete TEST_CASES.md document for the Route42 LLM router product. "
        "Include at least 15 test cases. "
        "Each test case must follow this exact format:\n"
        "## TC-NNN: [Title]\n"
        "- **Severity**: Critical|High|Medium|Low\n"
        "- **Preconditions**: ...\n"
        "- **Steps**: numbered list\n"
        "- **Expected Result**: ...\n"
        "- **Automation hint**: ...\n\n"
        "Add REQ-* traceability references. "
        "Cover: chat completion, streaming, tool/function calling, routing and failover, "
        "memory and conversation state, security and abuse cases, cost and quota limits. "
        "Output ONLY the markdown document content — no preamble, no explanation."
    )
    user_prompt = (
        "Generate the TEST_CASES.md document based on this Route42 research:\n\n"
        + research_content[:12000]
    )

    print(f"[phase] start name={phase_name} mode=direct_llm_call expected_targets=['{TEST_CASES_DOC_PATH}']")
    _progress("test-direct", f"start phase={phase_name} max_attempts={max_attempts} research_chars={len(research_content)}")

    for attempt in range(1, max_attempts + 1):
        _progress("test-direct", f"attempt={attempt}/{max_attempts}")
        try:
            result = await local_model_client.create(
                messages=[
                    SystemMessage(content=system_prompt),
                    UserMessage(content=user_prompt, source="user"),
                ]
            )
            text = result.content if isinstance(result.content, str) else ""
            _trace("test-direct", f"model response chars={len(text)}")
            if not text.strip():
                print(f"[phase][warn] name={phase_name} attempt={attempt} model returned empty response")
                continue
            outcome = write_to_project(TEST_CASES_DOC_PATH, text)
            if outcome.startswith("WRITE_OK"):
                run_ctx.phase_log.append({
                    "phase": phase_name,
                    "status": "done",
                    "write_attempts": "1",
                    "error": "",
                    "expected_targets": TEST_CASES_DOC_PATH,
                })
                print(f"[phase] end name={phase_name} status=done write_attempts=1")
                _progress("test-direct", "write success TEST_CASES.md")
                return True
            print(f"[phase][warn] name={phase_name} attempt={attempt} write failed: {outcome}")
        except Exception as e:
            print(f"[phase][error] name={phase_name} attempt={attempt} error={type(e).__name__}: {e}")

    run_ctx.phase_log.append({
        "phase": phase_name,
        "status": "failed",
        "write_attempts": str(max_attempts),
        "error": f"all {max_attempts} direct LLM attempts failed",
        "expected_targets": TEST_CASES_DOC_PATH,
    })
    print(f"[phase] end name={phase_name} status=failed")
    return False


async def _generate_research_direct(
    model_client: OpenAIChatCompletionClient,
    phase_name: str,
    max_attempts: int = 2,
) -> bool:
    """Programmatic tool orchestration: call tools directly in Python, then ask
    the LLM to synthesize into FEATURES_AND_USE_CASES.md.  Used as a fallback
    when the agent-based approach fails to produce tool calls."""

    print(f"[phase] start name={phase_name} mode=direct_pipeline expected_targets=['{FEATURES_DOC_PATH}']")
    _progress("research-direct", f"phase={phase_name} starting direct pipeline")

    # Step 1: Programmatic tool calls
    gathered: List[str] = []

    scan_result = scan_local_codebase()
    gathered.append(f"=== CODEBASE SCAN ===\n{scan_result}")
    _progress("research-direct", "codebase scan complete")

    # Read a deterministic set of likely high-value files for traceability.
    for candidate in [
        "README.md",
        "README",
        "docker-compose.yml",
        "docker-compose.yaml",
        "config.yaml",
        "config.yml",
        "main.go",
        "package.json",
    ]:
        content = read_project_file(candidate)
        if not content.startswith("READ_ERROR"):
            gathered.append(f"=== FILE: {candidate} ===\n{content}")
            _progress("research-direct", f"included file={candidate}")

    # Mandatory web-use-case evidence for feature/use-case synthesis.
    search_topics = [
        "Route42 LLM router features use cases",
        "LLM router competitors failure modes streaming",
        "LLM proxy tool calling reliability testing",
    ]
    for topic in search_topics:
        _progress("research-direct", f"web search topic={topic}")
        search_result = await deep_market_search(topic, max_results=6)
        gathered.append(f"=== WEB SEARCH: {topic} ===\n{search_result}")

    combined_data = "\n\n".join(gathered)
    if len(combined_data) > 24000:
        combined_data = combined_data[:24000] + "\n\n...[truncated]..."
    _progress("research-direct", f"combined evidence chars={len(combined_data)} sections={len(gathered)}")

    # Step 2: LLM synthesis
    system_prompt = (
        "You are a senior research analyst. Write a complete FEATURES_AND_USE_CASES.md "
        "document for the Route42 LLM router product based on the research data provided.\n\n"
        "Required sections:\n"
        "## Codebase-Observed Features\n"
        "## Live Search: Internet-Observed Use Cases\n"
        "## Priority Risks and Quality Concerns\n"
        "## Highest-Value Inputs for Test Design\n\n"
        "Rules:\n"
        "- Every section must have concrete evidence from scanned code and web results.\n"
        "- Do not rely on route42.app landing page evidence.\n"
        "- Output ONLY the markdown document content — no preamble, no explanation."
    )

    for attempt in range(1, max_attempts + 1):
        _progress("research-direct", f"llm synthesis attempt={attempt}/{max_attempts}")
        try:
            result = await model_client.create(
                messages=[
                    SystemMessage(content=system_prompt),
                    UserMessage(content=f"Research data:\n\n{combined_data}", source="user"),
                ]
            )
            text = result.content if isinstance(result.content, str) else ""
            _trace("research-direct", f"llm response chars={len(text)}")
            if not text.strip():
                print(f"[phase][warn] name={phase_name} attempt={attempt} model returned empty response")
                continue
            min_urls = int(CONTENT_CONTRACTS[FEATURES_DOC_PATH].get("min_urls", 4))
            text = _ensure_research_doc_urls(text, combined_data, min_urls=min_urls)
            outcome = write_to_project(FEATURES_DOC_PATH, text)
            if outcome.startswith("WRITE_OK"):
                run_ctx.phase_log.append({
                    "phase": phase_name,
                    "status": "done",
                    "write_attempts": "1",
                    "error": "",
                    "expected_targets": FEATURES_DOC_PATH,
                })
                print(f"[phase] end name={phase_name} status=done write_attempts=1")
                _progress("research-direct", "write success FEATURES_AND_USE_CASES.md")
                return True
            print(f"[phase][warn] name={phase_name} attempt={attempt} write failed: {outcome}")
        except Exception as e:
            print(f"[phase][error] name={phase_name} attempt={attempt} error={type(e).__name__}: {e}")

    run_ctx.phase_log.append({
        "phase": phase_name,
        "status": "failed",
        "write_attempts": str(max_attempts),
        "error": f"all {max_attempts} direct pipeline attempts failed",
        "expected_targets": FEATURES_DOC_PATH,
    })
    print(f"[phase] end name={phase_name} status=failed")
    return False


def persist_run_report(report: Dict[str, object]) -> None:
    report_path = (OUTPUT_ROOT / RUN_REPORT_PATH).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"[run-report] saved={report_path}")


async def launch_phase_1(
    retry_missing_passes: int,
    remote_api_key: str | None = None,
    phase_timeout_seconds: int = PHASE_TIMEOUT_SECONDS,
    rate_limit_retry_attempts: int = RATE_LIMIT_RETRY_ATTEMPTS,
    rate_limit_backoff_seconds: float = RATE_LIMIT_BACKOFF_SECONDS,
    skip_search_probe: bool = SKIP_SEARCH_PROBE,
    research_model_source: str = RESEARCH_MODEL_SOURCE_DEFAULT,
    test_model_source: str = TEST_MODEL_SOURCE_DEFAULT,
) -> bool:

    run_ctx.reset()
    _progress("launch", "starting launch_phase_1")

    effective_research_source = _normalize_model_source(research_model_source, "cloud")
    effective_test_source = _normalize_model_source(test_model_source, "local")
    require_remote_api_key = (
        effective_research_source == "cloud" or effective_test_source == "cloud"
    )
    require_local_model = (
        effective_research_source == "local" or effective_test_source == "local"
    )

    resolved_remote_api_key = _resolve_remote_api_key(remote_api_key)
    checks_ok = await run_startup_checks(
        resolved_remote_api_key,
        skip_search_probe=skip_search_probe,
        require_remote_api_key=require_remote_api_key,
        require_local_model=require_local_model,
    )
    if not checks_ok:
        _progress("launch", "startup checks failed; aborting run")
        return False

    research_agent, test_design_agent, remote_model_client, local_model_client = build_agents(
        resolved_remote_api_key or "",
        research_model_source=research_model_source,
        test_model_source=test_model_source,
    )
    test_model_client = local_model_client if effective_test_source == "local" else remote_model_client

    started_at = time.time()
    pre_snapshot = snapshot_outputs()

    print(f"Launching simplified discovery flow (target_root={TARGET_ROOT}, output_root={OUTPUT_ROOT})")
    _progress("launch", f"research_source={effective_research_source} test_source={effective_test_source} landing_disabled={DISCOVERY_DISABLE_LANDING_PAGE}")

    # Track files that were pre-validated before this run — exempt from stale checks.
    already_valid_files: set = set()
    _research_path = OUTPUT_ROOT / FEATURES_DOC_PATH
    if _research_path.exists():
        try:
            _existing = _research_path.read_text(encoding="utf-8", errors="replace")
            _valid, _ = _validate_content_contract(FEATURES_DOC_PATH, _existing)
            if _valid:
                already_valid_files.add(FEATURES_DOC_PATH)
                print("[research-check] skipping — valid FEATURES_AND_USE_CASES.md already exists on disk")
        except Exception:
            pass

    if FEATURES_DOC_PATH not in already_valid_files:
        if effective_research_source == "local":
            print("[research-mode] local selected; using direct pipeline for faster and more stable run")
            await _generate_research_direct(local_model_client, "research-direct-primary-local")
            research_assessment = assess_file_set(sorted(RESEARCH_FILES), pre_snapshot, started_at)
            print("[research-check]", json.dumps(research_assessment, ensure_ascii=True))
            if research_assessment["ok"]:
                already_valid_files.add(FEATURES_DOC_PATH)

        if FEATURES_DOC_PATH in already_valid_files:
            pass
        else:
            research_phase_failed = False

            # Sub-phase 1: Codebase scan + read
            research_phase_failed = not await run_phase(
                research_agent,
                "research-scan",
                (
                    "SUB-PHASE 1 (SCAN):\n"
                    "- First action must be a tool call.\n"
                    "- Call scan_local_codebase().\n"
                    "- Call read_project_file on key files (README/config/main entry points).\n"
                    "- Summarize only evidence gathered in this phase.\n"
                    "- End with PHASE_DONE."
                ),
                [],  # no write expected
                phase_timeout_seconds,
                rate_limit_retry_attempts,
                rate_limit_backoff_seconds,
            )

            if not research_phase_failed:
                # Sub-phase 2: Web search
                research_phase_failed = not await run_phase(
                    research_agent,
                    "research-web",
                    (
                        "SUB-PHASE 2 (WEB):\n"
                        "- First action must be a tool call.\n"
                        "- Call deep_market_search on at least 3 distinct topics.\n"
                        "- Summarize web evidence and URLs only.\n"
                        "- End with PHASE_DONE."
                    ),
                    [],  # no write expected
                    phase_timeout_seconds,
                    rate_limit_retry_attempts,
                    rate_limit_backoff_seconds,
                )

            if not research_phase_failed:
                # Sub-phase 3: Synthesize and write
                research_phase_failed = not await run_phase(
                    research_agent,
                    "research-write",
                    (
                        "SUB-PHASE 3 (WRITE):\n"
                        "- First action must be a tool call.\n"
                        "- Synthesize scan + web findings into the final report.\n"
                        "- Required sections: Codebase-Observed Features; Live Search: Internet-Observed Use Cases; "
                        "Priority Risks and Quality Concerns; "
                        "Highest-Value Inputs for Test Design.\n"
                        "- Do not rely on route42.app landing page evidence.\n"
                        f"- Write via write_to_project('{FEATURES_DOC_PATH}', ...)."
                    ),
                    sorted(RESEARCH_FILES),
                    phase_timeout_seconds,
                    rate_limit_retry_attempts,
                    rate_limit_backoff_seconds,
                )

            if research_phase_failed:
                print("[research-check] research sub-phases failed; skipping remaining agent research passes")

            research_assessment = assess_file_set(sorted(RESEARCH_FILES), pre_snapshot, started_at)
            print("[research-check]", json.dumps(research_assessment, ensure_ascii=True))

            research_rate_limited = _has_research_rate_limit(run_ctx.phase_log)

            for attempt in range(1, retry_missing_passes + 1):
                if research_assessment["ok"]:
                    break
                if research_rate_limited:
                    print("[research-check] skipping retry-research passes due to remote rate limit")
                    break
                retry_targets = sorted(
                    set(
                        research_assessment["missing"]
                        + research_assessment["stale"]
                        + research_assessment["weak"]
                    )
                )
                await run_phase(
                    research_agent,
                    f"retry-research-{attempt}",
                    build_retry_task("research_agent", retry_targets, attempt),
                    retry_targets,
                    phase_timeout_seconds,
                    rate_limit_retry_attempts,
                    rate_limit_backoff_seconds,
                )
                research_assessment = assess_file_set(sorted(RESEARCH_FILES), pre_snapshot, started_at)
                print("[research-check]", json.dumps(research_assessment, ensure_ascii=True))
                research_rate_limited = research_rate_limited or _has_research_rate_limit(run_ctx.phase_log)

            # Fallback: if agent-based approach still failed, use direct pipeline
            if not research_assessment["ok"]:
                use_local_fallback = research_rate_limited or effective_research_source == "local"
                fallback_client = local_model_client if use_local_fallback else remote_model_client
                fallback_mode = "local" if use_local_fallback else "remote"
                print(
                    "[research-fallback] agent-based approach failed — "
                    f"falling back to direct pipeline using {fallback_mode} model"
                )
                await _generate_research_direct(fallback_client, f"research-direct-fallback-{fallback_mode}")
                research_assessment = assess_file_set(sorted(RESEARCH_FILES), pre_snapshot, started_at)
                print("[research-check]", json.dumps(research_assessment, ensure_ascii=True))

            if research_assessment["ok"]:
                already_valid_files.add(FEATURES_DOC_PATH)

    if _research_path.exists():
        research_content = _research_path.read_text(encoding="utf-8", errors="replace")
        await _generate_test_cases_direct(test_model_client, research_content, "test-design")

    assessment = assess_outputs(pre_snapshot=pre_snapshot, started_at=started_at, already_valid=already_valid_files)
    print_output_assessment(assessment)

    features_path = _research_path
    for attempt in range(1, retry_missing_passes + 1):
        if assessment["ok"]:
            break
        missing = assessment["missing"]
        stale = assessment["stale"]
        weak = assessment["weak"]
        retry_targets = sorted(set(missing + stale + weak))
        file_map = map_files_to_agents(retry_targets)
        research_rate_limited = _has_research_rate_limit(run_ctx.phase_log)

        if file_map["research_agent"] and FEATURES_DOC_PATH not in already_valid_files:
            if research_rate_limited:
                print("[research-check] skipping retry-research-full due to remote rate limit")
                await _generate_research_direct(local_model_client, f"retry-research-direct-local-{attempt}")
            else:
                await run_phase(
                    research_agent,
                    f"retry-research-full-{attempt}",
                    build_retry_task("research_agent", file_map["research_agent"], attempt),
                    file_map["research_agent"],
                    phase_timeout_seconds,
                    rate_limit_retry_attempts,
                    rate_limit_backoff_seconds,
                )
            if features_path.exists():
                _rc, _rv_fails = _validate_content_contract(
                    FEATURES_DOC_PATH,
                    features_path.read_text(encoding="utf-8", errors="replace"),
                )
                if _rc:
                    already_valid_files.add(FEATURES_DOC_PATH)

        if file_map["test_design_agent"] and features_path.exists():
            research_content = features_path.read_text(encoding="utf-8", errors="replace")
            await _generate_test_cases_direct(
                test_model_client, research_content, f"retry-test-design-{attempt}"
            )

        assessment = assess_outputs(pre_snapshot=pre_snapshot, started_at=started_at, already_valid=already_valid_files)
        print_output_assessment(assessment)

    await remote_model_client.close()
    await local_model_client.close()

    success = bool(assessment["ok"])
    now_utc = datetime.now(UTC)
    report = {
        "run_id": now_utc.strftime("%Y%m%dT%H%M%SZ"),
        "timestamp_utc": now_utc.isoformat(),
        "success": success,
        "required_output_count": len(REQUIRED_OUTPUTS),
        "write_attempt_count": len(run_ctx.write_log),
        "phase_count": len(run_ctx.phase_log),
        "assessment": assessment,
        "phase_log": run_ctx.phase_log,
        "write_log": run_ctx.write_log,
    }
    persist_run_report(report)
    print("[run-report]", json.dumps(report, ensure_ascii=True))
    return success


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the simplified Route42 discovery workflow.")
    parser.add_argument(
        "--retry-missing-passes",
        type=int,
        default=2,
        help="Number of targeted retry passes for missing outputs.",
    )
    parser.add_argument(
        "--search-debug",
        action="store_true",
        help="Enable verbose debug logs for live internet search probes.",
    )
    parser.add_argument(
        "--remote-api-key",
        type=str,
        default=None,
        help="Override remote API key for this run without exported shell vars.",
    )
    parser.add_argument(
        "--phase-timeout-seconds",
        type=int,
        default=PHASE_TIMEOUT_SECONDS,
        help="Hard timeout for each phase stream before forced failure/retry.",
    )
    parser.add_argument(
        "--rate-limit-retry-attempts",
        type=int,
        default=RATE_LIMIT_RETRY_ATTEMPTS,
        help="Extra retries for transient 429/rate-limit failures per phase step.",
    )
    parser.add_argument(
        "--rate-limit-backoff-seconds",
        type=float,
        default=RATE_LIMIT_BACKOFF_SECONDS,
        help="Base backoff in seconds used for exponential retry on 429/rate-limit failures.",
    )
    parser.add_argument(
        "--skip-search-probe",
        action="store_true",
        default=SKIP_SEARCH_PROBE,
        help="Skip the live DuckDuckGo search probe during startup checks to save rate-limited queries.",
    )
    parser.add_argument(
        "--research-model-source",
        type=str,
        choices=["cloud", "local"],
        default=RESEARCH_MODEL_SOURCE_DEFAULT,
        help="Model source for research/search phase LLM orchestration.",
    )
    parser.add_argument(
        "--test-model-source",
        type=str,
        choices=["local", "cloud"],
        default=TEST_MODEL_SOURCE_DEFAULT,
        help="Model source for test-case generation LLM.",
    )
    parser.add_argument(
        "--stream-preview-chars",
        type=int,
        default=STREAM_PREVIEW_CHARS,
        help="How many characters to print per streamed model message; 0 disables truncation.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    SEARCH_DEBUG = SEARCH_DEBUG or args.search_debug
    STREAM_PREVIEW_CHARS = args.stream_preview_chars
    success = asyncio.run(
        launch_phase_1(
            retry_missing_passes=args.retry_missing_passes,
            remote_api_key=args.remote_api_key,
            phase_timeout_seconds=args.phase_timeout_seconds,
            rate_limit_retry_attempts=args.rate_limit_retry_attempts,
            rate_limit_backoff_seconds=args.rate_limit_backoff_seconds,
            skip_search_probe=args.skip_search_probe,
            research_model_source=args.research_model_source,
            test_model_source=args.test_model_source,
        )
    )
    raise SystemExit(0 if success else 1)
