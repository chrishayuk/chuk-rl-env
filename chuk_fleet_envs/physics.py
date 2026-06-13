"""PhysicsEnv — independent-GT tool-use env (spec §3.3, D12).

The contrast with geocoder is the whole point. Geocoder used *tool-fidelity* GT (reward
= match the pinned tool answer), so a faithful report of a wrong tool scored 1.0.
Physics uses *independent* GT: the reference is the closed-form analytic answer computed
in pure Python (`_resolve_reference` does NOT call any tool), so the verifier catches a
faithful report of a wrong computation — and the relative-tolerance reward is graded, not
near-binary. This is the real "grounded in world-truth" reward and the sustained-gradient
env (D12); difficulty scales the parameter range for curriculum.

Pendulum period: T = 2π·√(L/g)  (verified against chuk-mcp-physics/oscillations.py).
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from chuk_gym_core.schemas.config import DifficultyLevel, ToolPolicy
from chuk_gym_core.schemas.problem import Problem
from chuk_gym_core.schemas.verification import ErrorType

from chuk_fleet_harness import FleetHarness

from .base import MCPToolEnv

_DIFFICULTY_LENGTH = {
    DifficultyLevel.VERY_EASY: (0.5, 1.5),
    DifficultyLevel.EASY: (0.5, 2.0),
    DifficultyLevel.MEDIUM: (0.2, 5.0),
    DifficultyLevel.HARD: (0.05, 20.0),
}


def pendulum_period(length: float, gravity: float) -> float:
    """The analytic ground truth — independent of any fleet tool."""
    return 2.0 * math.pi * math.sqrt(length / gravity)


def parse_L_g(prompt: str) -> tuple[float, float]:
    m = re.search(r"L=([\d.]+)\s*m.*?g=([\d.]+)", prompt)
    return float(m.group(1)), float(m.group(2))


class FakePhysicsBridge:
    """Stand-in for chuk-mcp-physics. Two tools so the env can demonstrate D12:
    `pendulum_period` computes the CORRECT period; `pendulum_period_inverted` returns a
    plausible-but-wrong value (√(g/L) instead of √(L/g)) — a classic student error. Both
    return well-formed results; only the independent analytic GT distinguishes them."""

    def __init__(self) -> None:
        self.live_calls = 0

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        self.live_calls += 1
        L = float(arguments["length"])
        g = float(arguments.get("gravity", 9.81))
        if name == "pendulum_period":
            T = 2.0 * math.pi * math.sqrt(L / g)
        elif name == "pendulum_period_inverted":
            T = 2.0 * math.pi * math.sqrt(g / L)  # wrong, but faithfully reportable
        else:
            return json.dumps({"error": f"unknown tool {name!r}"})
        return json.dumps({"period_s": T, "length": L, "gravity": g})


class PhysicsEnv(MCPToolEnv):
    def __init__(
        self,
        *,
        rel_tol: float = 0.05,
        fleet: FleetHarness | None = None,
        env_version: str = "physics.pendulum.v1",
    ):
        self.rel_tol = rel_tol
        super().__init__(
            fleet=fleet
            or FleetHarness(servers=("physics",), bridge=FakePhysicsBridge(), env_version=env_version),
            servers=("physics",),
            tool_penalty=0.05,
            env_version=env_version,
        )
        self._L: float | None = None
        self._g: float = 9.81

    @property
    def domain(self) -> str:
        return "fleet.physics.pendulum"

    def tools_help(self) -> str:
        return (
            'Available tool:\n'
            '  pendulum_period — compute a pendulum period. Args: {"length": <metres>, "gravity": <m/s^2>}\n'
            '  It returns {"period_s": <seconds>}. Then give your final answer as: ANSWER <period in seconds>\n'
            'Example: TOOL pendulum_period {"length": 1.0, "gravity": 9.81}'
        )

    def _make_task(self, seed: int, difficulty: DifficultyLevel) -> Problem:
        lo, hi = _DIFFICULTY_LENGTH.get(difficulty, (0.2, 5.0))
        self._L = round(self._rng.uniform(lo, hi), 3)
        self._g = 9.81
        return Problem(
            id=f"pend_{seed}",
            seed=seed,
            domain=self.domain,
            difficulty=difficulty,
            prompt=f"A simple pendulum has length L={self._L} m under gravity "
            f"g={self._g} m/s². What is its period T in seconds?",
            tool_policy=ToolPolicy.ALLOWED,
            allowed_tools=["pendulum_period"],
        )

    async def _resolve_reference(self, problem: Problem) -> float:
        # INDEPENDENT analytic GT — no tool call. The tool can be wrong; this catches it.
        return pendulum_period(self._L, self._g)

    def _parse_answer(self, payload: Any) -> float:
        if isinstance(payload, (int, float)):
            return float(payload)
        return float(str(payload).strip().split()[0])

    def _score(self, answer: float, reference: float) -> tuple[float, ErrorType]:
        rel = abs(answer - reference) / abs(reference)
        outcome = max(0.0, 1.0 - rel / self.rel_tol)  # graded; 1.0 at exact, 0 beyond the band
        return outcome, (ErrorType.NONE if outcome > 0.0 else ErrorType.WRONG_ANSWER)
