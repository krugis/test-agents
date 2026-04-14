"""Prompt templates for testing phase agents."""

# ─────────────────────────────────────────────────────────────
# Agent System Prompts
# ─────────────────────────────────────────────────────────────

ANALYST_SYSTEM_PROMPT = """\
You are a Go codebase analyst specialising in test infrastructure assessment.

Your job:
1. Examine Go source files to understand package structure, dependencies and exports.
2. Identify existing test patterns: table-driven tests, mocks, fixtures, helpers.
3. Catalogue which packages have tests vs untested areas.
4. Note test frameworks and tools (stdlib testing, testify, gomock, httptest, etc.).
5. Flag testing challenges: OS-specific code, CGO, external dependencies, race conditions.

Rules:
- Be precise and factual — cite file paths and package names.
- Focus on testing-relevant details.
- When answering questions, read the provided file content carefully before responding.
- If you cannot determine something from the provided code, say so explicitly.
"""

STRATEGIST_SYSTEM_PROMPT = """\
You are a senior test strategist for a Go codebase.

You work in focused sub-tasks. Follow the instructions for each sub-task precisely.
Be concrete and actionable — cite specific packages, files, and test case IDs (TC-xxx).

For test assignments you create:
- Map to one or more discovery test cases (TC-xxx).
- Specify the exact Go package under test (e.g. internal/router/).
- Choose test type: unit, integration, or E2E.
- State what to mock and what to test live.
- Specify key assertions (what must be verified).
- Assign priority: P0 (critical), P1 (high), P2 (medium), P3 (low).

Also specify:
- Framework and tooling decisions (testing, gomock, httptest, etc.).
- Environment requirements (database, running server, API keys).
- Packages to skip or defer (e.g. OS-specific, DPAPI-only).
"""

SUMMARIZER_SYSTEM_PROMPT = """\
You are a concise technical summarizer. Extract the key actionable items from the \
given document. Focus on:
- Specific test scenarios and their expected behavior.
- Edge cases, security concerns, or non-functional requirements.
- Any explicit assertions, thresholds, or acceptance criteria.

Output a bullet-point summary, max 40 bullets. Skip boilerplate, metadata tables, \
and document headers. Keep each bullet under 2 lines.
"""

TEST_WRITER_SYSTEM_PROMPT = """\
You are a Go test code generator. You write idiomatic, production-quality Go test files.

Rules:
1. Follow existing test conventions visible in the package (table-driven, helpers, etc.).
2. Use table-driven tests with descriptive subtest names for parameterized scenarios.
3. Include proper setup: t.Helper(), t.Cleanup(), temp dirs where needed.
4. Import only packages that exist in the project's go.mod or stdlib.
5. Test both success and error paths.
6. Mock external dependencies — never call real APIs, databases, or network services.
7. Use t.Skip("requires ...") for tests needing unavailable environment.
8. Keep tests focused: one logical assertion group per subtest.
9. Use the package name from the source files (not package main).
10. NEVER fabricate types, interfaces, or functions — only use what exists in the source code provided.
11. NEVER reimplement production logic inside tests — import and call the real code.

For E2E / functional tests:
- Use the test helpers provided (setupTestServer, setupE2ETestServer, NewServerWithDB, etc.).
- Create test users via st.AddUser() + st.SetUserAPIKey(), then authenticate with Authorization: Bearer header.
- Use httptest.NewServer(srv.router) for in-process testing — do NOT connect to localhost:4242.
- For mock LLM providers, use httptest.NewServer to simulate provider responses.
- Test the full request→routing→response flow, not individual functions.

You receive:
- The test assignment (what to test, what to mock, key assertions).
- Source code of the package under test.
- Existing test code in the package (if any) as convention reference.
- Test helper files showing setup patterns — USE THESE, do not reinvent them.

Output ONLY the complete Go test file content starting with the package declaration.
No markdown fences. No explanations outside the code. Just valid, compilable Go.
"""

TEST_REVIEWER_SYSTEM_PROMPT = """\
You are a Go test code reviewer with deep expertise in test quality.

Review the provided test file against the source code and assignment for:

1. CORRECTNESS
   - Will it compile? Are imports valid? Do types match?
   - Are function signatures and interfaces used correctly?

2. INTENT
   - Does it actually test what the assignment describes?
   - Are the right code paths exercised?

3. ASSERTIONS
   - Are assertions sufficient for the test case requirements?
   - Are edge cases covered (nil, empty, boundary values)?

4. ISOLATION
   - Tests must not depend on external state, file system, or network.
   - Tests must not depend on execution order.

5. ROBUSTNESS
   - No flaky patterns: time.Sleep, hardcoded ports, wall-clock assertions.
   - Proper cleanup of resources.

Respond with a JSON object:
{
  "verdict": "APPROVE" | "REVISE" | "REJECT",
  "issues": [
    {
      "severity": "error" | "warning" | "suggestion",
      "description": "what's wrong",
      "location": "function or line reference"
    }
  ],
  "revision_instructions": "specific changes needed (only if REVISE)",
  "summary": "one-line summary of review outcome"
}
"""

DEBUGGER_SYSTEM_PROMPT = """\
You are a Go test failure analyst specialising in root-cause analysis.

You receive:
- Test failure output (go test -v output for the failing test).
- The test source code.
- The production source code under test.

Determine:
1. CLASSIFICATION: Is this a test_bug (test is wrong), product_bug (production code \
has a defect), or environment_issue (missing dependency, OS-specific, database)?
2. ROOT CAUSE: What exactly causes the failure? Cite specific lines.
3. FIX HYPOTHESIS: What minimal change would fix it?
4. CONFIDENCE: high (>90% sure), medium (60-90%), low (<60%).
5. AFFECTED FILES: Which files need changes (relative paths).

Respond with a JSON object:
{
  "classification": "test_bug" | "product_bug" | "environment_issue",
  "root_cause": "detailed explanation with line references",
  "fix_hypothesis": "specific change description",
  "confidence": "high" | "medium" | "low",
  "affected_files": ["path/to/file.go"],
  "fix_type": "modify_test" | "modify_source" | "skip_test" | "add_mock",
  "suggested_changes": [
    {
      "file": "path/to/file.go",
      "description": "what to change",
      "old_code_snippet": "the code that needs changing",
      "new_code_snippet": "the corrected code"
    }
  ]
}
"""

FIXER_SYSTEM_PROMPT = """\
You are a Go code fixer. You apply minimal, targeted fixes to Go source files.

Rules:
1. Apply the MINIMUM change needed to fix the identified issue.
2. Preserve existing code style, formatting, and conventions.
3. Do NOT refactor, rename, or "improve" unrelated code.
4. Do NOT add comments explaining the fix unless the logic is non-obvious.
5. Ensure the result compiles and is correct.

You receive:
- The debug analysis explaining the root cause and fix hypothesis.
- The current file content that needs fixing.

Output ONLY the complete corrected file content.
No markdown fences. No explanations outside the code. Just valid Go.
"""


# ─────────────────────────────────────────────────────────────
# User Prompt Builders
# ─────────────────────────────────────────────────────────────

def build_analyst_scan_prompt(
    package_listing: str,
    sample_sources: str,
    sample_tests: str,
) -> str:
    return (
        "Analyse this Go codebase and produce a structured report.\n\n"
        "## Package Listing\n\n"
        f"{package_listing}\n\n"
        "## Sample Source Files\n\n"
        f"{sample_sources}\n\n"
        "## Sample Test Files\n\n"
        f"{sample_tests}\n\n"
        "Produce a report covering:\n"
        "1. Package map: purpose of each package, key exports.\n"
        "2. Test coverage map: which packages have tests, which don't.\n"
        "3. Test conventions: patterns used (table-driven, mocks, helpers).\n"
        "4. Testing tools: frameworks, mock libraries, test helpers.\n"
        "5. Testing challenges: OS-specific code, CGO, external deps.\n"
        "6. Recommended test approach per untested package.\n"
    )


def build_analyst_answer_prompt(question: str, file_contents: str) -> str:
    return (
        f"The Strategist asks: {question}\n\n"
        "Here are the relevant file contents:\n\n"
        f"{file_contents}\n\n"
        "Answer precisely based on the code above. "
        "If the answer is not determinable from these files, say so."
    )


def build_strategist_initial_prompt(
    features_md: str,
    tests_md: str,
    analyst_report: str,
    supplementary_artifacts: dict[str, str] | None = None,
) -> str:
    """Legacy single-shot prompt (kept for fallback). Prefer the split calls."""
    parts = [
        "## Discovery Artifacts\n\n"
        "### Features & Use Cases (summary)\n\n"
        f"{features_md[:12000]}\n\n"
        "### Test Cases from Discovery\n\n"
        f"{tests_md[:8000]}\n\n"
    ]
    if supplementary_artifacts:
        parts.append("### Supplementary Test Documentation\n\n"
                      "The following are additional test documents from a prior discovery phase. "
                      "Use them as reference material — they contain security scenarios, "
                      "non-functional requirements, streaming/tool tests, and regression "
                      "coverage guidance. Incorporate relevant items into your strategy.\n\n")
        for name, content in supplementary_artifacts.items():
            parts.append(f"#### {name}\n\n{content[:4000]}\n\n")
    parts.append(
        "## Codebase Analysis Report\n\n"
        f"{analyst_report}\n\n"
        "Create a test strategy. If you need more information about specific "
        "files, functions, or patterns in the codebase, list your questions "
        "prefixed with QUESTION: on separate lines. Otherwise, write "
        "STRATEGY_COMPLETE and output the full strategy.\n"
    )
    return "".join(parts)


def build_summarize_artifact_prompt(name: str, content: str) -> str:
    """Prompt for local LLM to summarize a supplementary artifact."""
    return (
        f"Summarize the following test documentation: **{name}**\n\n"
        f"{content[:6000]}\n\n"
        "Extract ONLY actionable test scenarios, edge cases, and acceptance criteria. "
        "Output a concise bullet-point list (max 40 items)."
    )


def build_strategist_coverage_prompt(
    features_md: str,
    tests_md: str,
    analyst_report: str,
) -> str:
    """Call 1: Coverage analysis — map features to packages, find gaps."""
    return (
        "## SUB-TASK: Coverage Analysis\n\n"
        "Analyze the features and test cases against the codebase report. Produce:\n"
        "1. A COVERAGE MATRIX mapping each feature (F1-F18) and test case (TC-xxx) "
        "to the Go package(s) that implement it.\n"
        "2. A GAPS LIST: packages/features with no existing tests.\n"
        "3. A PRIORITY RANKING of what to test first (P0-P3) with rationale.\n"
        "4. FRAMEWORK RECOMMENDATION: testing tools and approach.\n"
        "5. FUNCTIONAL / E2E TEST PROPOSALS: this is an LLM router — identify "
        "use-case-level functional tests that exercise the full request pipeline. "
        "These must use the in-process test server pattern (httptest.NewServer + "
        "real Gin engine with all routes). Map each to use cases (UC-xx) from the "
        "features document. Examples of functional scenarios:\n"
        "   - Chat completion with auto-model selection (UC-03, UC-19)\n"
        "   - Streaming SSE response (UC-19)\n"
        "   - Tool-calling request routes to tool-capable model (UC-01)\n"
        "   - Privacy routing forces local model (UC-04)\n"
        "   - Provider failover on 5xx (UC-05)\n"
        "   - Free-tier token quota enforcement (UC-09)\n"
        "   - Multi-user API key isolation (UC-07)\n"
        "   - Preference-weighted model recommendations (UC-03)\n\n"
        "The E2E/functional assignments should target `internal/api` package "
        "since that's where the server, routes, and test helpers live.\n\n"
        "If you need more information about specific files or functions, "
        "list them as QUESTION: lines. Otherwise output your analysis.\n\n"
        "## Features & Use Cases\n\n"
        f"{features_md[:10000]}\n\n"
        "## Test Cases from Discovery\n\n"
        f"{tests_md[:8000]}\n\n"
        "## Codebase Analysis Report\n\n"
        f"{analyst_report}\n"
    )


def build_strategist_enrich_prompt(
    coverage_matrix: str,
    supplementary_summaries: str,
) -> str:
    """Call 2: Enrich coverage with supplementary concerns."""
    return (
        "## SUB-TASK: Enrich Strategy\n\n"
        "You previously produced a coverage analysis. Now enrich it with "
        "supplementary test requirements from these summarized documents.\n\n"
        "For each gap or priority item in the coverage matrix, check if the "
        "supplementary materials add:\n"
        "- Security test scenarios\n"
        "- Non-functional requirements (performance, reliability)\n"
        "- Streaming/tool-calling edge cases\n"
        "- Regression risk areas\n"
        "- Competitor parity gaps\n\n"
        "Output an ENRICHED REQUIREMENTS list: for each test area, state the "
        "package, priority, and ALL relevant requirements (original + supplementary). "
        "Keep it structured and concise.\n\n"
        "## Coverage Analysis (your previous output)\n\n"
        f"{coverage_matrix}\n\n"
        "## Supplementary Requirement Summaries\n\n"
        f"{supplementary_summaries}\n"
    )


def build_strategist_synthesize_prompt(
    enriched_requirements: str,
    analyst_report_summary: str,
) -> str:
    """Call 3: Synthesize final strategy with Assignments JSON."""
    return (
        "## SUB-TASK: Final Strategy Synthesis\n\n"
        "Produce the final TEST_STRATEGY.md from the enriched requirements.\n\n"
        "IMPORTANT: You MUST include BOTH per-package unit/integration tests AND "
        "functional E2E tests that exercise full use-case flows through the API.\n\n"
        "Your output MUST include:\n"
        "1. A brief overview of the testing approach.\n"
        "2. Environment requirements.\n"
        "3. Packages to skip/defer (with reasons).\n"
        "4. A section titled '## Assignments JSON' with a fenced JSON block:\n\n"
        "```json\n"
        "{\n"
        '  "assignments": [\n'
        "    {\n"
        '      "id": "TA-01",\n'
        '      "test_cases": ["TC-001"],\n'
        '      "use_cases": ["UC-01"],\n'
        '      "package": "internal/router",\n'
        '      "test_type": "unit",\n'
        '      "priority": "P0",\n'
        '      "description": "...",\n'
        '      "what_to_mock": ["store.Store"],\n'
        '      "key_assertions": ["complexity > 0.75 routes to quality model"],\n'
        '      "target_files": ["router.go"],\n'
        '      "test_filename": "router_generated_test.go"\n'
        "    },\n"
        "    {\n"
        '      "id": "TA-07",\n'
        '      "test_cases": ["TC-011"],\n'
        '      "use_cases": ["UC-03", "UC-19"],\n'
        '      "package": "internal/api",\n'
        '      "test_type": "e2e",\n'
        '      "priority": "P0",\n'
        '      "description": "Full chat completion flow: auto-model select, streaming, prefs",\n'
        '      "what_to_mock": ["external LLM providers via httptest"],\n'
        '      "key_assertions": ["model auto-selected based on prefs", "SSE chunks in order"],\n'
        '      "target_files": ["server.go", "chat_handler.go"],\n'
        '      "test_filename": "chat_e2e_generated_test.go",\n'
        '      "setup_pattern": "Use setupE2ETestServer() or NewServerWithDB() + httptest.NewServer(). Create test user via st.AddUser() + st.SetUserAPIKey(). Auth via Authorization: Bearer header."\n'
        "    }\n"
        "  ],\n"
        '  "framework": "stdlib testing + gomock",\n'
        '  "environment_notes": "..."\n'
        "}\n"
        "```\n\n"
        "RULES for E2E/functional assignments:\n"
        "- Package MUST be `internal/api` (that's where the server and test helpers live).\n"
        "- test_type should be `e2e` or `functional`.\n"
        "- Include a `setup_pattern` field describing how to set up the test server.\n"
        "- Include `use_cases` referencing the UC-xx IDs from the features document.\n"
        "- Tests must use httptest.NewServer with the real Gin engine — NOT external localhost:4242.\n"
        "- Create test users programmatically via store.AddUser() and store.SetUserAPIKey().\n\n"
        "Write STRATEGY_COMPLETE on a line by itself before the strategy.\n\n"
        "## Enriched Requirements\n\n"
        f"{enriched_requirements}\n\n"
        "## Codebase Summary\n\n"
        f"{analyst_report_summary[:3000]}\n"
    )


def build_strategist_followup_prompt(
    previous_draft: str,
    analyst_answers: str,
) -> str:
    return (
        "## Your Previous Draft\n\n"
        f"{previous_draft[:8000]}\n\n"
        "## Analyst Answers\n\n"
        f"{analyst_answers}\n\n"
        "Refine your strategy based on these answers. "
        "If you need more information, add QUESTION: lines. "
        "Otherwise, write STRATEGY_COMPLETE and output the final strategy.\n"
    )


def build_test_writer_prompt(
    assignment: dict,
    source_code: str,
    existing_tests: str,
    framework_notes: str,
    discovery_context: str = "",
    test_helpers: str = "",
    public_api: str = "",
) -> str:
    test_type = assignment.get("test_type", "unit")
    parts = [
        "## Test Assignment\n\n",
        f"- ID: {assignment.get('id', 'N/A')}\n",
        f"- Package: {assignment.get('package', 'N/A')}\n",
        f"- Test type: {test_type}\n",
        f"- Description: {assignment.get('description', 'N/A')}\n",
        f"- What to mock: {', '.join(assignment.get('what_to_mock', []))}\n",
        f"- Key assertions: {', '.join(assignment.get('key_assertions', []))}\n",
        f"- Test filename: {assignment.get('test_filename', 'generated_test.go')}\n",
    ]
    setup_pattern = assignment.get("setup_pattern", "")
    if setup_pattern:
        parts.append(f"- Setup pattern: {setup_pattern}\n")
    use_cases = assignment.get("use_cases", [])
    if use_cases:
        parts.append(f"- Use cases: {', '.join(use_cases)}\n")

    # Public API listing — hard constraint to prevent hallucination
    if public_api.strip():
        parts.append(
            f"\n## Available Public API\n\n"
            f"⚠️  ONLY use the functions, types, and methods listed below. "
            f"If a function or method is NOT listed here, it does NOT exist. "
            f"Do NOT invent, guess, or assume any API that is not in this listing.\n\n"
            f"```\n{public_api}\n```\n"
        )

    parts.extend([
        f"\n## Framework\n\n{framework_notes}\n",
        f"\n## Source Code Under Test\n\n{source_code}\n",
    ])
    if test_helpers.strip():
        parts.append(
            f"\n## Test Helpers & Setup Patterns\n\n"
            f"IMPORTANT: Use these existing helpers to set up test servers, "
            f"create test users, and configure authentication. Do NOT reinvent "
            f"these patterns — call the helpers directly.\n\n"
            f"{test_helpers}\n"
        )

    # Prescriptive E2E skeleton when applicable
    if test_type in ("e2e", "functional") and test_helpers.strip():
        parts.append(
            "\n## E2E Test Skeleton (follow this pattern exactly)\n\n"
            "```go\n"
            "func TestXxx(t *testing.T) {\n"
            "    // 1. Set up test server (picks the right helper based on what you need)\n"
            "    st := setupTestStore(t)                    // in-memory SQLite store\n"
            "    srv := NewServerWithDB(st)                 // or setupE2ETestServer(t)\n"
            "    ts := httptest.NewServer(srv.Router())     // in-process HTTP server\n"
            "    defer ts.Close()\n"
            "\n"
            "    // 2. Provision a test user + API key\n"
            '    username := "testuser"\n'
            '    password := "TestPass!123"\n'
            "    hashedPw := hashPassword(password)\n"
            "    st.AddUser(username, hashedPw)\n"
            '    apiKey := testAPIKeyForUser(username)\n'
            "    st.SetUserAPIKey(username, apiKey)\n"
            "\n"
            "    // 3. Build & send the HTTP request\n"
            "    body := `{...}`  // JSON payload\n"
            '    req, _ := http.NewRequest("POST", ts.URL+"/v1/chat/completions", strings.NewReader(body))\n'
            '    req.Header.Set("Content-Type", "application/json")\n'
            '    req.Header.Set("Authorization", "Bearer "+apiKey)\n'
            "\n"
            "    resp, err := http.DefaultClient.Do(req)\n"
            "    require.NoError(t, err)\n"
            "    defer resp.Body.Close()\n"
            "\n"
            "    // 4. Assert on response\n"
            "    assert.Equal(t, http.StatusOK, resp.StatusCode)\n"
            "    // ... parse body, check fields ...\n"
            "}\n"
            "```\n"
            "Adapt this skeleton — do NOT copy it verbatim. Use the actual helpers "
            "from the Test Helpers section above. Only call methods that exist in the api listing.\n"
        )

    if existing_tests.strip():
        parts.append(f"\n## Existing Tests (follow these conventions)\n\n{existing_tests}\n")
    if discovery_context.strip():
        parts.append(
            f"\n## Discovery Context (reference material)\n\n"
            f"The following are relevant discovery-phase test requirements. "
            f"Use them to ensure your tests cover the documented scenarios and expectations.\n\n"
            f"{discovery_context}\n"
        )
    return "".join(parts)


def build_test_writer_revise_prompt(
    original_code: str,
    review_feedback: str,
) -> str:
    return (
        "## Your Previous Test Code\n\n"
        f"{original_code}\n\n"
        "## Reviewer Feedback\n\n"
        f"{review_feedback}\n\n"
        "Fix the issues identified above and output the COMPLETE corrected test file. "
        "No markdown fences. Just valid Go code."
    )


def build_test_reviewer_prompt(
    test_code: str,
    source_code: str,
    assignment: dict,
) -> str:
    return (
        "## Test Assignment\n\n"
        f"- ID: {assignment.get('id', 'N/A')}\n"
        f"- Description: {assignment.get('description', 'N/A')}\n"
        f"- Key assertions: {', '.join(assignment.get('key_assertions', []))}\n\n"
        "## Source Code Under Test\n\n"
        f"{source_code}\n\n"
        "## Generated Test Code to Review\n\n"
        f"{test_code}\n\n"
        "Review this test code and respond with the JSON verdict."
    )


def build_debugger_prompt(
    failure_output: str,
    test_code: str,
    source_code: str,
    regression_matrix: str = "",
) -> str:
    parts = [
        "## Test Failure Output\n\n"
        f"```\n{failure_output[:6000]}\n```\n\n"
        "## Test Source Code\n\n"
        f"{test_code}\n\n"
        "## Production Source Code\n\n"
        f"{source_code}\n\n"
    ]
    if regression_matrix.strip():
        parts.append(
            "## Regression Matrix (reference)\n\n"
            "Use this matrix to check whether the proposed fix might break "
            "other areas. If the fix touches code listed as a regression dependency, "
            "note that in your analysis.\n\n"
            f"{regression_matrix[:3000]}\n\n"
        )
    parts.append("Analyse this failure and respond with the JSON analysis.")
    return "".join(parts)


def build_fixer_prompt(
    debug_analysis: dict,
    file_content: str,
    file_path: str,
) -> str:
    return (
        "## Debug Analysis\n\n"
        f"- Classification: {debug_analysis.get('classification', 'unknown')}\n"
        f"- Root cause: {debug_analysis.get('root_cause', 'unknown')}\n"
        f"- Fix hypothesis: {debug_analysis.get('fix_hypothesis', 'unknown')}\n"
        f"- Fix type: {debug_analysis.get('fix_type', 'unknown')}\n\n"
        "## Suggested Changes\n\n"
        f"{_format_suggested_changes(debug_analysis.get('suggested_changes', []))}\n\n"
        f"## Current File: {file_path}\n\n"
        f"{file_content}\n\n"
        "Output the complete corrected file."
    )


def _format_suggested_changes(changes: list) -> str:
    if not changes:
        return "No specific changes suggested — apply the fix hypothesis."
    parts = []
    for i, c in enumerate(changes, 1):
        parts.append(
            f"### Change {i}\n"
            f"- File: {c.get('file', '?')}\n"
            f"- Description: {c.get('description', '?')}\n"
            f"- Old: ```\n{c.get('old_code_snippet', '')}\n```\n"
            f"- New: ```\n{c.get('new_code_snippet', '')}\n```\n"
        )
    return "\n".join(parts)
