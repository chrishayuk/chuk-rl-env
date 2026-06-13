"""MCPToolEnv — a sibling of chuk-gym-core's ReasoningEnv for grounded tool-use (D11).

NOT a fork and NOT a bespoke protocol: it reuses chuk-gym-core's `Problem`,
`VerificationResult`/`ErrorType`, `DifficultyLevel`/`ToolPolicy` and the Gym 5-tuple
unchanged. It only adds what tool-use needs and what `ReasoningEnv` made awkward:

  - action ∈ {ToolCall, Answer} as a FIRST-CLASS thing — no string-encoding a tool
    call and no abusing `success=True` for an intermediate non-move.
  - the grounded rubric (§3.3 keystone) lives in the BASE: reward =
    max(0, outcome − tool_budget), `verified=True`, emitted as a real
    VerificationResult. A fleet env supplies only its comparator, not the plumbing.
  - tool calls route through `chuk_fleet_harness.FleetHarness` (pinned, D2/D5) and are
    counted for the budget term.

Ground-truth policy is the subclass's choice via `_resolve_reference`: for geocoder
we use GT = the pinned tool answer (option 1 — the env trains "drive the tool and
report faithfully"); reference resolution may itself call the (pinned) fleet and is
NOT charged to the policy's tool budget.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from chuk_gym_core.schemas.config import DifficultyLevel
from chuk_gym_core.schemas.problem import Problem
from chuk_gym_core.schemas.verification import ErrorType, VerificationResult

from chuk_fleet_harness import FleetHarness


@dataclass
class ToolCall:
    tool: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class Answer:
    payload: Any


Action = ToolCall | Answer


class MCPToolEnv(ABC):
    def __init__(
        self,
        *,
        fleet: FleetHarness | None = None,
        servers: tuple[str, ...] = (),
        tool_penalty: float = 0.05,
        env_version: str = "dev",
    ) -> None:
        self.servers = tuple(servers)
        self.tool_penalty = tool_penalty
        self.env_version = env_version
        self.fleet = fleet or FleetHarness(servers=self.servers, env_version=env_version)

        self.problem: Problem | None = None
        self.reference: Any = None
        self._rng = random.Random()
        self._tool_calls = 0
        self._last_tool: Any = None
        self._done = False

    # --- subclass hooks ---

    @property
    @abstractmethod
    def domain(self) -> str: ...

    @property
    def env_id(self) -> str:
        return f"{self.domain}.v1"

    @abstractmethod
    def _make_task(self, seed: int, difficulty: DifficultyLevel) -> Problem:
        """Build the seeded Problem (prompt + task distribution). Uses self._rng."""

    @abstractmethod
    async def _resolve_reference(self, problem: Problem) -> Any:
        """Establish ground truth. May call self.fleet (pinned); not charged to budget."""

    @abstractmethod
    def _score(self, answer: Any, reference: Any) -> tuple[float, ErrorType]:
        """Comparator → (outcome in [0,1], error_type). The base composes the rubric."""

    @abstractmethod
    def _parse_answer(self, payload: Any) -> Any:
        """Coerce the policy's answer into the comparator's form. Raise on malformed."""

    def parse_text(self, text: str) -> Action:
        """Default text→action parser (override per env). 'answer …' → Answer; '<tool> …' → ToolCall."""
        parts = text.strip().split(maxsplit=1)
        verb = parts[0].lower() if parts else ""
        rest = parts[1] if len(parts) > 1 else ""
        if verb == "answer":
            return Answer(rest)
        return ToolCall(tool=verb, args={"query": rest})

    # --- Gym 5-tuple interface ---

    async def reset(
        self, *, seed: int, difficulty: DifficultyLevel = DifficultyLevel.MEDIUM
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        self._rng = random.Random(seed)
        self.problem = self._make_task(seed, difficulty)
        self.fleet.pin_open(seed)
        self.reference = await self._resolve_reference(self.problem)
        self.fleet.call_count = 0  # reference resolution is free; policy budget starts at 0
        self._tool_calls = 0
        self._last_tool = None
        self._done = False
        return self._observation(), {"env_id": self.env_id, "seed": seed}

    async def step(
        self, action: Action | str
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if self._done:
            raise RuntimeError("episode done; call reset()")
        if isinstance(action, str):
            action = self.parse_text(action)

        if isinstance(action, ToolCall):
            self._last_tool = await self.fleet.call(action.tool, action.args)  # pinned (D2)
            self._tool_calls = self.fleet.call_count
            return self._observation(), 0.0, False, False, {"tool": action.tool}

        # Answer → score, compose rubric, terminate.
        try:
            answer = self._parse_answer(action.payload)
        except (ValueError, IndexError, TypeError, KeyError):
            return self._finish(outcome=0.0, err=ErrorType.INVALID_FORMAT, answer=action.payload)
        outcome, err = self._score(answer, self.reference)
        return self._finish(outcome=outcome, err=err, answer=answer)

    def _finish(
        self, *, outcome: float, err: ErrorType, answer: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        budget = self.tool_penalty * self._tool_calls
        reward = max(0.0, outcome - budget)
        self._done = True
        vr = VerificationResult(
            correct=(err == ErrorType.NONE),
            score=outcome,
            error_type=err,
            expected=self.reference,
            actual=answer,
            tolerance_used=getattr(self, "tol_km", None),
            tool_calls_made=self._tool_calls,
        )
        info = {
            "outcome": outcome,
            "shaping": {"tool_budget": -budget},
            "verified": True,
            "verification": vr,
            "snapshot_version": self.snapshot_version,
        }
        return self._observation(), reward, True, False, info

    # --- helpers ---

    def _observation(self) -> dict[str, Any]:
        return {
            "prompt": self.problem.prompt if self.problem else "",
            "valid_actions": [f"{t} <args>" for t in self.servers] + ["answer <…>"],
            "last_tool": self._last_tool,  # raw tool response; the policy parses it
        }

    @property
    def tool_calls(self) -> int:
        return self._tool_calls

    @property
    def snapshot_version(self) -> str:
        return self.fleet.snapshot_version
