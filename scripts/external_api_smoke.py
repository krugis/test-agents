import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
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

        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ[key] = value


def mask_secret(value: str | None, keep: int = 4) -> str:
    if not value:
        return "<missing>"
    if len(value) <= keep * 2:
        return "*" * len(value)
    return f"{value[:keep]}...{value[-keep:]}"


def get_env(*names: str) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return None


def test_zai(query: str, timeout: int) -> tuple[bool, str]:
    api_key = get_env("DISCOVERY_REMOTE_API_KEY", "ZAI_API_KEY", "OPENAI_API_KEY")
    base_url = os.getenv("DISCOVERY_REMOTE_BASE_URL", "https://api.z.ai/api/paas/v4").rstrip("/")
    model = os.getenv("DISCOVERY_REMOTE_MODEL", "glm-5.1")

    if not api_key:
        return False, "Z.ai key missing. Expected DISCOVERY_REMOTE_API_KEY, ZAI_API_KEY, or OPENAI_API_KEY."

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": f"Answer in one short sentence: {query}",
            }
        ],
        "temperature": 0,
        "max_tokens": 512,
    }
    request = Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        return False, f"request failed: {type(exc).__name__}: {exc}"

    choices = body.get("choices") or []
    message = choices[0].get("message", {}) if choices else {}
    content = message.get("content", "") or message.get("reasoning_content", "")
    if not content:
        return False, f"no content returned. response={body}"

    return True, (
        f"ok model={model} key={mask_secret(api_key)} "
        f"reply={content.strip()[:160]}"
    )


def test_google_cse(query: str, timeout: int) -> tuple[bool, str]:
    api_key = get_env("GOOGLE_API_KEY", "GOOGLE_CUSTOM_SEARCH_API_KEY")
    cx = get_env("GOOGLE_CSE_ID", "GOOGLE_CX", "GOOGLE_SEARCH_ENGINE_ID")

    if not api_key:
        return False, "Google API key missing. Expected GOOGLE_API_KEY or GOOGLE_CUSTOM_SEARCH_API_KEY."
    if not cx:
        return False, "Google CSE id missing. Expected GOOGLE_CSE_ID, GOOGLE_CX, or GOOGLE_SEARCH_ENGINE_ID."

    params = urlencode({
        "key": api_key,
        "cx": cx,
        "q": query,
        "num": 3,
    })
    request = Request(
        f"https://www.googleapis.com/customsearch/v1?{params}",
        headers={"User-Agent": "route42-agents-api-test/1.0"},
        method="GET",
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        return False, f"request failed: {type(exc).__name__}: {exc}"

    items = body.get("items") or []
    if not items:
        return False, f"no search results returned. response={body}"

    first = items[0]
    return True, (
        f"ok cx={mask_secret(cx)} key={mask_secret(api_key)} "
        f"first_title={first.get('title', '')[:120]} first_link={first.get('link', '')}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test Z.ai and Google Custom Search credentials from .env.")
    parser.add_argument("--dotenv", default=".env", help="Path to .env file.")
    parser.add_argument("--zai-query", default="What is Route42 in one sentence?", help="Prompt for Z.ai test.")
    parser.add_argument("--google-query", default="Route42 LLM router", help="Query for Google Custom Search test.")
    parser.add_argument("--timeout", type=int, default=30, help="HTTP timeout in seconds.")
    parser.add_argument("--skip-zai", action="store_true", help="Skip the Z.ai API test.")
    parser.add_argument("--skip-google", action="store_true", help="Skip the Google Custom Search test.")
    args = parser.parse_args()

    load_dotenv(Path(args.dotenv))

    overall_ok = True

    if not args.skip_zai:
        ok, message = test_zai(args.zai_query, args.timeout)
        print(f"[zai] {'PASS' if ok else 'FAIL'} {message}")
        overall_ok = overall_ok and ok

    if not args.skip_google:
        ok, message = test_google_cse(args.google_query, args.timeout)
        print(f"[google-cse] {'PASS' if ok else 'FAIL'} {message}")
        overall_ok = overall_ok and ok

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())