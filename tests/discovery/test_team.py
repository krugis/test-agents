"""Unit tests for discovery.team — pure function tests (no LLM / network calls)."""

import asyncio
import html
import json
import os
import tempfile
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest

# Patch env vars BEFORE importing the module so TARGET_ROOT / OUTPUT_ROOT resolve to temp dirs.
_tmp_target = tempfile.mkdtemp(prefix="dt_target_")
_tmp_output = tempfile.mkdtemp(prefix="dt_output_")

os.environ["DISCOVERY_TARGET_ROOT"] = _tmp_target
os.environ["DISCOVERY_OUTPUT_ROOT"] = _tmp_output
os.environ["DISCOVERY_RESEARCH_MODEL_SOURCE"] = "cloud"
os.environ["DISCOVERY_TEST_MODEL_SOURCE"] = "local"
os.environ["TAVILY_API_KEY"] = "test-tavily-key"

from discovery import team as dt  # noqa: E402


# ---------------------------------------------------------------------------
# Fix 1: URL counting
# ---------------------------------------------------------------------------
class TestValidateContentContract:
    def test_url_count_no_double_counting(self):
        """https:// URLs must NOT be double-counted (old bug: counted http:// + https://)."""
        content = (
            "## Features\n## Use Cases\n## Live Search\n## Codebase\n## Priority Risks\nroute42.app\n"
            "https://a.com https://b.com https://c.com https://d.com\n" + "x" * 2800
        )
        valid, failures = dt._validate_content_contract(
            dt.FEATURES_DOC_PATH, content
        )
        url_failures = [f for f in failures if "URLs" in f]
        assert url_failures == [], f"Unexpected URL failure: {url_failures}"
        assert valid

    def test_url_count_http_only(self):
        content = (
            "## Features\n## Use Cases\n## Live Search\n## Codebase\n## Priority Risks\nroute42.app\n"
            "http://a.com http://b.com http://c.com http://d.com\n" + "x" * 2800
        )
        valid, _ = dt._validate_content_contract(
            dt.FEATURES_DOC_PATH, content
        )
        assert valid

    def test_url_count_mixed(self):
        content = (
            "## Features\n## Use Cases\n## Live Search\n## Codebase\n## Priority Risks\nroute42.app\n"
            "http://a.com https://b.com http://c.com https://d.com\n" + "x" * 2800
        )
        valid, failures = dt._validate_content_contract(
            dt.FEATURES_DOC_PATH, content
        )
        url_failures = [f for f in failures if "URLs" in f]
        assert url_failures == [], f"Unexpected URL failure: {url_failures}"

    def test_insufficient_urls(self):
        content = (
            "## Features\n## Use Cases\n## Live Search\n## Codebase\n## Priority Risks\nroute42.app\n"
            "https://a.com\n" + "x" * 2800
        )
        valid, failures = dt._validate_content_contract(
            dt.FEATURES_DOC_PATH, content
        )
        assert not valid
        assert any("insufficient URLs" in f for f in failures)

    def test_no_contract(self):
        valid, failures = dt._validate_content_contract("unknown/file.md", "anything")
        assert valid
        assert failures == []


# ---------------------------------------------------------------------------
# Fix 2: deep_market_search extends results instead of replacing
# ---------------------------------------------------------------------------
class TestDeepMarketSearch:
    def test_results_accumulate_across_queries(self):
        """Fallback query results should be appended, not replace primary results."""
        primary_results = {"results": [{"title": "primary", "url": "http://a.com", "content": "a"}]}
        fallback_results = {"results": [{"title": "fallback", "url": "http://b.com", "content": "b"}]}
        responses = [primary_results, fallback_results]

        class FakeResponse:
            def __init__(self, payload):
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(self.payload).encode("utf-8")

        def fake_urlopen(_request, timeout=0):
            assert timeout == dt.TAVILY_TIMEOUT
            return FakeResponse(responses.pop(0))

        old_min = dt.SEARCH_MIN_RESULTS
        dt.SEARCH_MIN_RESULTS = 2  # force fallback
        try:
            with patch.object(dt, "urlopen", side_effect=fake_urlopen):
                result = asyncio.run(
                    dt.deep_market_search("test", max_results=4)
                )
            assert "LIVE_RESEARCH_DATA" in result
            assert "result_count=2" in result
        finally:
            dt.SEARCH_MIN_RESULTS = old_min


# ---------------------------------------------------------------------------
# Fix 3: del max_turns removed — launch_phase_1 no longer accepts max_turns
# ---------------------------------------------------------------------------
class TestLaunchPhase1Signature:
    def test_no_max_turns_parameter(self):
        """launch_phase_1 should not accept a max_turns parameter."""
        import inspect

        sig = inspect.signature(dt.launch_phase_1)
        assert "max_turns" not in sig.parameters, "max_turns should be removed from launch_phase_1"

    def test_parse_args_no_max_turns(self):
        """parse_args should not include --max-turns."""
        import inspect

        source = inspect.getsource(dt.parse_args)
        assert "--max-turns" not in source, "--max-turns should be removed from parse_args"


# ---------------------------------------------------------------------------
# Fix 4: HTML entity decoding in _strip_html
# ---------------------------------------------------------------------------
class TestStripHtml:
    def test_basic_tag_removal(self):
        assert dt._strip_html("<p>Hello</p>") == "Hello"

    def test_script_removal(self):
        assert "alert" not in dt._strip_html('<script>alert("xss")</script>Content')

    def test_style_removal(self):
        assert "color" not in dt._strip_html("<style>body{color:red}</style>Content")

    def test_html_entity_decoding(self):
        result = dt._strip_html("Price &lt; $100 &amp; quality &gt; good &#8212; R&amp;D")
        assert "<" in result
        assert "&" in result
        assert ">" in result
        assert "—" in result  # &#8212; = em dash
        # Should NOT contain raw entity codes
        assert "&lt;" not in result
        assert "&amp;" not in result
        assert "&gt;" not in result

    def test_whitespace_normalization(self):
        result = dt._strip_html("<p>  lots   of   spaces  </p>")
        assert result == "lots of spaces"


# ---------------------------------------------------------------------------
# Fix 6: reflect_on_tool_use=True in build_agents
# ---------------------------------------------------------------------------
class TestBuildAgentsConfig:
    def test_reflect_on_tool_use_set(self):
        """Both agents should have reflect_on_tool_use=True."""
        import inspect

        source = inspect.getsource(dt.build_agents)
        # Count occurrences of reflect_on_tool_use=True
        count = source.count("reflect_on_tool_use=True")
        assert count == 2, f"Expected 2 agents with reflect_on_tool_use=True, found {count}"


# ---------------------------------------------------------------------------
# Fix 7: LocalServerSafeContext preserves tool-call messages
# ---------------------------------------------------------------------------
class TestLocalServerSafeContext:
    def _run(self, coro):
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    def test_strips_consecutive_text_assistants(self):
        from autogen_core.models import AssistantMessage, UserMessage

        ctx = dt.LocalServerSafeContext()
        msgs = [
            UserMessage(content="hi", source="user"),
            AssistantMessage(content="reply1", source="agent"),
            AssistantMessage(content="reply2", source="agent"),
            AssistantMessage(content="reply3", source="agent"),
        ]
        for m in msgs:
            self._run(ctx.add_message(m))

        result = self._run(ctx.get_messages())
        # Should keep only 1 trailing text assistant
        text_assistants = [
            m for m in result
            if isinstance(m, AssistantMessage) and isinstance(m.content, str)
        ]
        # The trailing 3 should be collapsed to 1
        assert len(text_assistants) == 1
        assert text_assistants[0].content == "reply1"

    def test_preserves_tool_call_assistant(self):
        from autogen_core._types import FunctionCall
        from autogen_core.models import (
            AssistantMessage,
            FunctionExecutionResult,
            FunctionExecutionResultMessage,
            UserMessage,
        )

        ctx = dt.LocalServerSafeContext()
        tool_call_msg = AssistantMessage(
            content=[FunctionCall(id="call_1", name="scan", arguments="{}")],
            source="agent",
        )
        tool_result_msg = FunctionExecutionResultMessage(
            content=[FunctionExecutionResult(call_id="call_1", content="result", name="scan")],
        )
        reflection_msg = AssistantMessage(content="Based on the scan...", source="agent")

        for m in [UserMessage(content="go", source="user"), tool_call_msg, tool_result_msg, reflection_msg]:
            self._run(ctx.add_message(m))

        result = self._run(ctx.get_messages())
        # All 4 messages should be preserved — the tool_call AssistantMessage is NOT text-only
        assert len(result) == 4

    def test_single_message_untouched(self):
        from autogen_core.models import AssistantMessage

        ctx = dt.LocalServerSafeContext()
        self._run(ctx.add_message(AssistantMessage(content="only one", source="agent")))
        result = self._run(ctx.get_messages())
        assert len(result) == 1


# ---------------------------------------------------------------------------
# Fix 8: skip_search_probe in run_startup_checks
# ---------------------------------------------------------------------------
class TestStartupChecksProbe:
    def test_skip_search_probe_parameter_exists(self):
        import inspect

        sig = inspect.signature(dt.run_startup_checks)
        assert "skip_search_probe" in sig.parameters

    def test_launch_phase_1_has_skip_search_probe(self):
        import inspect

        sig = inspect.signature(dt.launch_phase_1)
        assert "skip_search_probe" in sig.parameters

    def test_cli_has_skip_search_probe(self):
        import inspect

        source = inspect.getsource(dt.parse_args)
        assert "--skip-search-probe" in source


# ---------------------------------------------------------------------------
# Fix 9: RunContext encapsulates global state
# ---------------------------------------------------------------------------
class TestRunContext:
    def test_run_ctx_exists(self):
        assert hasattr(dt, "run_ctx")
        assert isinstance(dt.run_ctx, dt.RunContext)

    def test_run_ctx_has_fields(self):
        ctx = dt.RunContext()
        assert hasattr(ctx, "write_log")
        assert hasattr(ctx, "phase_log")
        assert hasattr(ctx, "active_write_targets")
        assert isinstance(ctx.write_log, list)
        assert isinstance(ctx.phase_log, list)
        assert isinstance(ctx.active_write_targets, list)

    def test_reset_clears_all(self):
        ctx = dt.RunContext()
        ctx.write_log.append({"status": "ok"})
        ctx.phase_log.append({"phase": "test"})
        ctx.active_write_targets.append("file.md")
        ctx.reset()
        assert ctx.write_log == []
        assert ctx.phase_log == []
        assert ctx.active_write_targets == []

    def test_no_old_globals(self):
        """Module should not have the old global names."""
        assert not hasattr(dt, "RUN_WRITE_LOG")
        assert not hasattr(dt, "RUN_PHASE_LOG")
        assert not hasattr(dt, "ACTIVE_WRITE_TARGETS")


# ---------------------------------------------------------------------------
# Fix 10: ToolChoiceOverrideClient forces tool_choice='required'
# ---------------------------------------------------------------------------
class TestToolChoiceOverrideClient:
    def _run(self, coro):
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    def test_overrides_auto_to_required(self):
        """When tool_choice is 'auto' (default), it should be overridden to 'required'."""
        captured = {}

        class FakeClient:
            async def create(self, *args, **kwargs):
                captured.update(kwargs)
                return "result"

        wrapper = dt.ToolChoiceOverrideClient(FakeClient())
        self._run(wrapper.create([], tools=[], tool_choice="auto"))
        assert captured["tool_choice"] == "required"

    def test_preserves_none_tool_choice(self):
        """When tool_choice is 'none' (reflection), it should NOT be overridden."""
        captured = {}

        class FakeClient:
            async def create(self, *args, **kwargs):
                captured.update(kwargs)
                return "result"

        wrapper = dt.ToolChoiceOverrideClient(FakeClient())
        self._run(wrapper.create([], tools=[], tool_choice="none"))
        assert captured["tool_choice"] == "none"

    def test_default_auto_is_overridden(self):
        """When tool_choice is not passed at all, default 'auto' should trigger override."""
        captured = {}

        class FakeClient:
            async def create(self, *args, **kwargs):
                captured.update(kwargs)
                return "result"

        wrapper = dt.ToolChoiceOverrideClient(FakeClient())
        self._run(wrapper.create([]))
        assert captured["tool_choice"] == "required"

    def test_build_agents_uses_wrapper(self):
        """build_agents should wrap both model clients with ToolChoiceOverrideClient."""
        import inspect

        source = inspect.getsource(dt.build_agents)
        assert source.count("ToolChoiceOverrideClient(") == 2


# ---------------------------------------------------------------------------
# Fix 11: Research is split into sub-phases (scan, web, write)
# ---------------------------------------------------------------------------
class TestResearchSubPhases:
    def test_launch_phase_1_has_sub_phases(self):
        """launch_phase_1 should have 3 research sub-phases."""
        import inspect

        source = inspect.getsource(dt.launch_phase_1)
        assert "research-scan" in source, "Missing codebase scan sub-phase"
        assert "research-web" in source, "Missing web research sub-phase"
        assert "research-write" in source, "Missing write sub-phase"

    def test_sub_phases_are_sequential(self):
        """Sub-phases should appear in order: scan → web → write."""
        import inspect

        source = inspect.getsource(dt.launch_phase_1)
        scan_pos = source.index("research-scan")
        web_pos = source.index("research-web")
        write_pos = source.index("research-write")
        assert scan_pos < web_pos < write_pos, "Sub-phases must be in order: scan → web → write"


# ---------------------------------------------------------------------------
# Fix 12: Text-only response detection in run_phase
# ---------------------------------------------------------------------------
class TestTextOnlyDetection:
    def test_run_phase_imports_tool_call_event(self):
        """run_phase should check for ToolCallRequestEvent."""
        import inspect

        source = inspect.getsource(dt.run_phase)
        assert "ToolCallRequestEvent" in source
        assert "made_tool_calls" in source

    def test_run_phase_detects_text_only(self):
        """run_phase should log text-only failures."""
        import inspect

        source = inspect.getsource(dt.run_phase)
        assert "text-only" in source or "text only" in source


# ---------------------------------------------------------------------------
# Fix 13: Pipeline approach for research — _generate_research_direct
# ---------------------------------------------------------------------------
class TestResearchDirectPipeline:
    def test_function_exists(self):
        assert hasattr(dt, "_generate_research_direct")
        assert callable(dt._generate_research_direct)

    def test_function_signature(self):
        import inspect

        sig = inspect.signature(dt._generate_research_direct)
        params = list(sig.parameters.keys())
        assert "model_client" in params
        assert "phase_name" in params

    def test_launch_phase_1_uses_fallback(self):
        """launch_phase_1 should call _generate_research_direct as fallback."""
        import inspect

        source = inspect.getsource(dt.launch_phase_1)
        assert "_generate_research_direct" in source
        assert "research-direct-fallback" in source


class TestModelSourceOverrides:
    def test_launch_phase_1_has_model_source_params(self):
        import inspect

        sig = inspect.signature(dt.launch_phase_1)
        assert "research_model_source" in sig.parameters
        assert "test_model_source" in sig.parameters
        assert sig.parameters["research_model_source"].default == "cloud"
        assert sig.parameters["test_model_source"].default == "local"

    def test_parse_args_has_model_source_flags(self):
        import inspect

        source = inspect.getsource(dt.parse_args)
        assert "--research-model-source" in source
        assert "--test-model-source" in source


class TestResearchUrlInjection:
    def test_extract_urls_deduplicates_and_cleans(self):
        text = "see https://a.com/path, https://a.com/path and https://b.com/test)."
        urls = dt._extract_urls(text)
        assert urls == ["https://a.com/path", "https://b.com/test"]

    def test_ensure_research_doc_urls_appends_when_missing(self):
        content = "## Codebase-Observed Features\nNo urls yet"
        source_data = "results: https://one.example https://two.example https://three.example https://four.example"
        updated = dt._ensure_research_doc_urls(content, source_data, min_urls=4)
        assert "## Live Search References" in updated
        assert len(dt.re.findall(r"https?://", updated)) >= 4
