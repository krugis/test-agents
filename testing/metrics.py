"""Token tracking, conversation logging, and gate metrics for the testing phase."""

import json
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


# ─────────────────────────────────────────────────────────────
# Token Tracking
# ─────────────────────────────────────────────────────────────

@dataclass
class TokenStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


def extract_usage(result: Any) -> tuple[int, int, int]:
    """Extract prompt/completion/total tokens from an autogen result."""
    usage = getattr(result, "usage", None)
    if usage is None:
        usage = getattr(result, "models_usage", None)
    if usage is None:
        return 0, 0, 0

    if isinstance(usage, dict):
        p = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        c = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        t = int(usage.get("total_tokens") or (p + c))
        return p, c, t

    p = int(getattr(usage, "prompt_tokens", 0) or getattr(usage, "input_tokens", 0) or 0)
    c = int(getattr(usage, "completion_tokens", 0) or getattr(usage, "output_tokens", 0) or 0)
    t = int(getattr(usage, "total_tokens", 0) or (p + c))
    return p, c, t


def update_tokens(stats: TokenStats, result: Any) -> None:
    p, c, t = extract_usage(result)
    stats.calls += 1
    stats.prompt_tokens += p
    stats.completion_tokens += c
    stats.total_tokens += t


# ─────────────────────────────────────────────────────────────
# Conversation Log
# ─────────────────────────────────────────────────────────────

@dataclass
class ConversationMessage:
    timestamp: str
    phase: str
    sender: str
    recipient: str  # empty for broadcast/decision
    content: str
    token_snapshot: Optional[Dict[str, int]] = None


class ConversationLog:
    """Records all inter-agent messages for debug visibility and log files."""

    def __init__(self, debug_print: bool = True):
        self.messages: List[ConversationMessage] = []
        self.debug_print = debug_print

    def record(
        self,
        sender: str,
        recipient: str,
        content: str,
        phase: str,
        cloud_tokens: Optional[TokenStats] = None,
        local_tokens: Optional[TokenStats] = None,
    ) -> None:
        snap = None
        if cloud_tokens or local_tokens:
            snap = {
                "cloud": cloud_tokens.total_tokens if cloud_tokens else 0,
                "local": local_tokens.total_tokens if local_tokens else 0,
            }

        msg = ConversationMessage(
            timestamp=datetime.now(UTC).strftime("%H:%M:%S"),
            phase=phase,
            sender=sender,
            recipient=recipient,
            content=content,
            token_snapshot=snap,
        )
        self.messages.append(msg)

        if self.debug_print:
            arrow = f"{sender}→{recipient}" if recipient else sender
            # Truncate for terminal display but preserve full in log
            display = content[:300].replace("\n", " ")
            print(f"[{msg.timestamp}] [testing:{arrow}] {display}")

    def get_phase_messages(self, phase: str) -> List[ConversationMessage]:
        return [m for m in self.messages if m.phase == phase]

    def dump_all(self) -> str:
        lines = []
        for m in self.messages:
            arrow = f"{m.sender}→{m.recipient}" if m.recipient else m.sender
            tokens = f" tokens={m.token_snapshot}" if m.token_snapshot else ""
            lines.append(f"[{m.timestamp}][{m.phase}][{arrow}]{tokens}\n{m.content}\n")
        return "\n".join(lines)

    def to_json(self) -> List[dict]:
        return [
            {
                "timestamp": m.timestamp,
                "phase": m.phase,
                "sender": m.sender,
                "recipient": m.recipient,
                "content": m.content,
                "token_snapshot": m.token_snapshot,
            }
            for m in self.messages
        ]


# ─────────────────────────────────────────────────────────────
# Gate Metrics
# ─────────────────────────────────────────────────────────────

@dataclass
class GateRecord:
    gate_id: str
    phase: str
    timestamp: str
    decision: str
    elapsed_seconds: float
    cloud_tokens_at_gate: int
    local_tokens_at_gate: int
    details: Dict[str, Any] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────
# Metrics Tracker
# ─────────────────────────────────────────────────────────────

class MetricsTracker:
    """Central metrics collector for the entire testing run."""

    def __init__(self, debug_print: bool = True):
        self.cloud_tokens = TokenStats()
        self.local_tokens = TokenStats()
        self.conversation_log = ConversationLog(debug_print=debug_print)
        self.gates: List[GateRecord] = []
        self.phase_timings: Dict[str, Dict[str, float]] = {}
        self.started_at = time.time()

    def start_phase(self, phase: str) -> None:
        self.phase_timings[phase] = {"start": time.time()}

    def end_phase(self, phase: str) -> None:
        if phase in self.phase_timings:
            self.phase_timings[phase]["end"] = time.time()
            self.phase_timings[phase]["elapsed"] = (
                self.phase_timings[phase]["end"] - self.phase_timings[phase]["start"]
            )

    def record_gate(
        self,
        gate_id: str,
        phase: str,
        decision: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> GateRecord:
        record = GateRecord(
            gate_id=gate_id,
            phase=phase,
            timestamp=datetime.now(UTC).isoformat(),
            decision=decision,
            elapsed_seconds=round(time.time() - self.started_at, 2),
            cloud_tokens_at_gate=self.cloud_tokens.total_tokens,
            local_tokens_at_gate=self.local_tokens.total_tokens,
            details=details or {},
        )
        self.gates.append(record)
        return record

    def budget_status(self, cloud_budget: int, local_budget: int) -> Dict[str, Any]:
        return {
            "cloud_used": self.cloud_tokens.total_tokens,
            "cloud_budget": cloud_budget,
            "cloud_remaining": max(0, cloud_budget - self.cloud_tokens.total_tokens),
            "cloud_pct": round(self.cloud_tokens.total_tokens / max(1, cloud_budget) * 100, 1),
            "local_used": self.local_tokens.total_tokens,
            "local_budget": local_budget,
            "local_remaining": max(0, local_budget - self.local_tokens.total_tokens),
            "local_pct": round(self.local_tokens.total_tokens / max(1, local_budget) * 100, 1),
        }

    def to_report(self, cloud_budget: int, local_budget: int) -> Dict[str, Any]:
        return {
            "total_elapsed_seconds": round(time.time() - self.started_at, 2),
            "token_usage": {
                "cloud": {
                    "calls": self.cloud_tokens.calls,
                    "prompt_tokens": self.cloud_tokens.prompt_tokens,
                    "completion_tokens": self.cloud_tokens.completion_tokens,
                    "total_tokens": self.cloud_tokens.total_tokens,
                },
                "local": {
                    "calls": self.local_tokens.calls,
                    "prompt_tokens": self.local_tokens.prompt_tokens,
                    "completion_tokens": self.local_tokens.completion_tokens,
                    "total_tokens": self.local_tokens.total_tokens,
                },
            },
            "budget": self.budget_status(cloud_budget, local_budget),
            "phase_timings": {
                k: {"elapsed_seconds": round(v.get("elapsed", 0), 2)}
                for k, v in self.phase_timings.items()
            },
            "gates": [
                {
                    "gate_id": g.gate_id,
                    "phase": g.phase,
                    "timestamp": g.timestamp,
                    "decision": g.decision,
                    "elapsed_seconds": g.elapsed_seconds,
                    "cloud_tokens": g.cloud_tokens_at_gate,
                    "local_tokens": g.local_tokens_at_gate,
                    "details": g.details,
                }
                for g in self.gates
            ],
        }

    def save_conversation_log(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.conversation_log.dump_all(), encoding="utf-8")

    def save_metrics_json(self, path: Path, cloud_budget: int, local_budget: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        report = self.to_report(cloud_budget, local_budget)
        report["conversation_summary"] = {
            "total_messages": len(self.conversation_log.messages),
            "by_phase": {},
        }
        for m in self.conversation_log.messages:
            phase = m.phase
            report["conversation_summary"]["by_phase"][phase] = (
                report["conversation_summary"]["by_phase"].get(phase, 0) + 1
            )
        path.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")
