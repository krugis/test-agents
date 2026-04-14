"""Go test executor, result parser, and git helpers for the testing phase."""

import json
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


# ─────────────────────────────────────────────────────────────
# Go Binary Detection (WSL → Windows interop)
# ─────────────────────────────────────────────────────────────

_GO_BIN: Optional[str] = None


def _find_go_binary() -> str:
    """Find the Go binary — prefers native, falls back to Windows go.exe via WSL interop."""
    global _GO_BIN
    if _GO_BIN is not None:
        return _GO_BIN

    # 1. Native go in PATH (Linux/macOS)
    native = shutil.which("go")
    if native:
        _GO_BIN = native
        return _GO_BIN

    # 2. Windows go.exe via WSL interop
    win_go = Path("/mnt/c/Program Files/Go/bin/go.exe")
    if win_go.exists():
        _GO_BIN = str(win_go)
        return _GO_BIN

    # 3. Try locating via cmd.exe
    try:
        result = subprocess.run(
            ["/mnt/c/Windows/System32/cmd.exe", "/c", "where go"],
            capture_output=True, text=True, timeout=10,
        )
        for line in result.stdout.strip().splitlines():
            line = line.strip()
            if line.endswith("go.exe"):
                # Convert Windows path to WSL path
                wsl_path = _win_to_wsl_path(line)
                if wsl_path and Path(wsl_path).exists():
                    _GO_BIN = wsl_path
                    return _GO_BIN
    except Exception:
        pass

    _GO_BIN = "go"  # Fallback — will fail with FileNotFoundError
    return _GO_BIN


def _win_to_wsl_path(win_path: str) -> Optional[str]:
    """Convert a Windows path like C:\\Program Files\\Go\\bin\\go.exe to /mnt/c/..."""
    win_path = win_path.strip().replace("\\", "/")
    if len(win_path) >= 2 and win_path[1] == ":":
        drive = win_path[0].lower()
        return f"/mnt/{drive}{win_path[2:]}"
    return None


# ─────────────────────────────────────────────────────────────
# Go Test Runner
# ─────────────────────────────────────────────────────────────

def run_go_tests(
    target_root: Path,
    packages: str = "./...",
    timeout_seconds: int = 300,
    verbose: bool = True,
    cover: bool = False,
) -> Dict[str, Any]:
    """Run `go test` with JSON output and return structured results."""
    go_bin = _find_go_binary()
    cmd = [go_bin, "test", "-json", "-count=1", f"-timeout={timeout_seconds}s"]
    if verbose:
        cmd.append("-v")
    if cover:
        cmd.append("-cover")
    cmd.extend(packages.split())

    env = os.environ.copy()
    env["CGO_ENABLED"] = env.get("CGO_ENABLED", "0")

    started = time.time()
    try:
        result = subprocess.run(
            cmd,
            cwd=str(target_root),
            capture_output=True,
            text=True,
            timeout=timeout_seconds + 60,
            env=env,
        )
        elapsed = round(time.time() - started, 2)
        return _parse_test_output(result.stdout, result.stderr, result.returncode, elapsed)
    except subprocess.TimeoutExpired:
        return {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "returncode": -1,
            "elapsed_seconds": round(time.time() - started, 2),
            "error": f"Timed out after {timeout_seconds}s",
            "tests": {},
            "failed_tests": {},
            "stderr": "",
            "package_results": {},
        }
    except FileNotFoundError:
        return {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "returncode": -1,
            "elapsed_seconds": 0,
            "error": "go binary not found — is Go installed?",
            "tests": {},
            "failed_tests": {},
            "stderr": "",
            "package_results": {},
        }


def _parse_test_output(
    stdout: str,
    stderr: str,
    returncode: int,
    elapsed: float,
) -> Dict[str, Any]:
    """Parse NDJSON go test output into structured results."""
    events: List[dict] = []
    for line in stdout.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    # Individual tests
    tests: Dict[str, Dict[str, Any]] = {}
    # Package-level results
    package_results: Dict[str, Dict[str, Any]] = {}

    for event in events:
        pkg = event.get("Package", "")
        test_name = event.get("Test", "")
        action = event.get("Action", "")
        output_line = event.get("Output", "")

        if test_name:
            key = f"{pkg}/{test_name}"
            if key not in tests:
                tests[key] = {
                    "package": pkg,
                    "test": test_name,
                    "output": [],
                    "status": "running",
                    "elapsed": 0,
                }
            if output_line:
                tests[key]["output"].append(output_line)
            if action in ("pass", "fail", "skip"):
                tests[key]["status"] = action
                tests[key]["elapsed"] = event.get("Elapsed", 0)
        elif pkg and action in ("pass", "fail", "skip"):
            # Package-level result
            package_results[pkg] = {
                "status": action,
                "elapsed": event.get("Elapsed", 0),
            }

    passed = sum(1 for t in tests.values() if t["status"] == "pass")
    failed = sum(1 for t in tests.values() if t["status"] == "fail")
    skipped = sum(1 for t in tests.values() if t["status"] == "skip")

    return {
        "total": len(tests),
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "returncode": returncode,
        "elapsed_seconds": elapsed,
        "tests": tests,
        "failed_tests": {k: v for k, v in tests.items() if v["status"] == "fail"},
        "stderr": stderr[:4000] if stderr else "",
        "package_results": package_results,
    }


def diff_results(
    baseline: Dict[str, Any],
    current: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare two test run results and produce a regression diff."""
    baseline_tests = set(baseline.get("tests", {}).keys())
    current_tests = set(current.get("tests", {}).keys())

    baseline_failed = set(baseline.get("failed_tests", {}).keys())
    current_failed = set(current.get("failed_tests", {}).keys())

    baseline_passed = {k for k, v in baseline.get("tests", {}).items() if v["status"] == "pass"}
    current_passed = {k for k, v in current.get("tests", {}).items() if v["status"] == "pass"}
    baseline_failed_packages = {
        k for k, v in baseline.get("package_results", {}).items() if v.get("status") == "fail"
    }
    current_failed_packages = {
        k for k, v in current.get("package_results", {}).items() if v.get("status") == "fail"
    }

    new_tests = current_tests - baseline_tests
    removed_tests = baseline_tests - current_tests
    new_failures = current_failed - baseline_failed
    fixed = baseline_failed & current_passed
    still_failing = baseline_failed & current_failed
    regressions = current_failed - baseline_failed  # tests that now fail but didn't before
    unverified_removed_failures = baseline_failed - current_tests
    package_regressions = current_failed_packages - baseline_failed_packages
    package_fixed = baseline_failed_packages - current_failed_packages
    invalid_regression = bool(current.get("returncode", 0) != 0 or unverified_removed_failures)

    return {
        "baseline_total": baseline.get("total", 0),
        "current_total": current.get("total", 0),
        "baseline_passed": len(baseline_passed),
        "current_passed": len(current_passed),
        "baseline_failed": len(baseline_failed),
        "current_failed": len(current_failed),
        "delta_passed": len(current_passed) - len(baseline_passed),
        "delta_failed": len(current_failed) - len(baseline_failed),
        "new_tests": sorted(new_tests),
        "removed_tests": sorted(removed_tests),
        "fixed": sorted(fixed),
        "new_failures": sorted(new_failures),
        "still_failing": sorted(still_failing),
        "regressions": sorted(regressions),
        "unverified_removed_failures": sorted(unverified_removed_failures),
        "baseline_failed_packages": sorted(baseline_failed_packages),
        "current_failed_packages": sorted(current_failed_packages),
        "package_fixed": sorted(package_fixed),
        "package_regressions": sorted(package_regressions),
        "invalid_regression": invalid_regression,
    }


# ─────────────────────────────────────────────────────────────
# Git Helpers
# ─────────────────────────────────────────────────────────────

def _git(target_root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run a git command in the target repo."""
    cmd = ["git", "-C", str(target_root)] + list(args)
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def git_current_branch(target_root: Path) -> str:
    """Get the current branch name."""
    result = _git(target_root, "rev-parse", "--abbrev-ref", "HEAD", check=False)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def git_has_changes(target_root: Path) -> bool:
    """Check if there are uncommitted changes."""
    result = _git(target_root, "status", "--porcelain", check=False)
    return bool(result.stdout.strip())


def git_create_branch(
    target_root: Path,
    branch_prefix: str = "testing/auto",
) -> str:
    """Create and checkout a new branch for testing changes."""
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    branch_name = f"{branch_prefix}-{timestamp}"

    # Stash any uncommitted changes on the current branch
    original_branch = git_current_branch(target_root)
    if git_has_changes(target_root):
        _git(target_root, "stash", "push", "-m", f"auto-stash before {branch_name}")

    _git(target_root, "checkout", "-b", branch_name)
    return branch_name


def git_commit(
    target_root: Path,
    message: str,
    paths: Optional[List[str]] = None,
) -> bool:
    """Stage and commit changes. Returns True if a commit was made."""
    if paths:
        for p in paths:
            _git(target_root, "add", p, check=False)
    else:
        _git(target_root, "add", ".", check=False)

    if not git_has_changes(target_root):
        # Check staged changes
        result = _git(target_root, "diff", "--cached", "--quiet", check=False)
        if result.returncode == 0:
            return False  # Nothing to commit

    result = _git(target_root, "commit", "-m", message, check=False)
    return result.returncode == 0


def git_restore_branch(target_root: Path, original_branch: str) -> None:
    """Switch back to the original branch (for cleanup)."""
    _git(target_root, "checkout", original_branch, check=False)


# ─────────────────────────────────────────────────────────────
# Codebase Scanner
# ─────────────────────────────────────────────────────────────

def scan_go_packages(target_root: Path) -> Dict[str, Dict[str, List[str]]]:
    """Walk the target repo and group .go files by package directory."""
    packages: Dict[str, Dict[str, List[str]]] = {}
    skip_dirs = {".git", "vendor", "node_modules", "frontend", "build", "dist"}

    for root, dirs, files in os.walk(target_root):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for f in files:
            if not f.endswith(".go"):
                continue
            abs_path = os.path.join(root, f)
            rel_path = os.path.relpath(abs_path, target_root)
            pkg_dir = os.path.dirname(rel_path) or "."

            if pkg_dir not in packages:
                packages[pkg_dir] = {"source": [], "test": []}

            if f.endswith("_test.go"):
                packages[pkg_dir]["test"].append(rel_path)
            else:
                packages[pkg_dir]["source"].append(rel_path)

    return packages


def read_go_file(target_root: Path, rel_path: str, max_chars: int = 16000) -> str:
    """Read a Go file from the target repo, truncating if needed."""
    file_path = (target_root / rel_path).resolve()
    try:
        target_resolved = target_root.resolve()
        if not str(file_path).startswith(str(target_resolved)):
            return f"READ_ERROR: path escapes target root: {rel_path}"
        if not file_path.exists() or not file_path.is_file():
            return f"READ_ERROR: file not found: {rel_path}"
        data = file_path.read_text(encoding="utf-8", errors="replace")
        if len(data) > max_chars:
            data = data[:max_chars] + "\n\n...[truncated]..."
        return data
    except Exception as e:
        return f"READ_ERROR: {e}"


def write_go_file(target_root: Path, rel_path: str, content: str) -> Path:
    """Write a Go file to the target repo."""
    file_path = (target_root / rel_path).resolve()
    target_resolved = target_root.resolve()
    if not str(file_path).startswith(str(target_resolved)):
        raise ValueError(f"Path escapes target root: {rel_path}")
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return file_path


def build_package_listing(packages: Dict[str, Dict[str, List[str]]]) -> str:
    """Format package scan results for LLM consumption."""
    lines = []
    for pkg in sorted(packages.keys()):
        files = packages[pkg]
        src_count = len(files["source"])
        test_count = len(files["test"])
        test_marker = f" [{test_count} test files]" if test_count else " [NO TESTS]"
        lines.append(f"  {pkg}/ — {src_count} source files{test_marker}")
        for s in files["source"][:3]:
            lines.append(f"    src: {s}")
        for t in files["test"][:2]:
            lines.append(f"    test: {t}")
        if src_count > 3:
            lines.append(f"    ... +{src_count - 3} more source files")
    return "\n".join(lines)


def read_sample_files(
    target_root: Path,
    packages: Dict[str, Dict[str, List[str]]],
    max_packages: int = 8,
    max_chars_per_file: int = 4000,
) -> tuple[str, str]:
    """Read sample source and test files for analyst consumption."""
    source_samples = []
    test_samples = []

    for pkg in sorted(packages.keys())[:max_packages]:
        files = packages[pkg]
        # Read first source file
        if files["source"]:
            rel = files["source"][0]
            content = read_go_file(target_root, rel, max_chars_per_file)
            source_samples.append(f"### {rel}\n\n{content}\n")
        # Read first test file
        if files["test"]:
            rel = files["test"][0]
            content = read_go_file(target_root, rel, max_chars_per_file)
            test_samples.append(f"### {rel}\n\n{content}\n")

    return "\n".join(source_samples), "\n".join(test_samples)
