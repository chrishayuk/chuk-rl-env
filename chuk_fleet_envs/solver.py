"""SolverEnv — independent-GT assignment problem, and a genuinely graded difficulty axis (D14).

This is the env D14 asks for: harder difficulty *reintroduces policy error*, unlike the
pendulum (a fixed 1-bit task that plateaus at any L). The task is a min-cost assignment
(n tasks → n distinct agents). Ground truth = the optimal cost, computed independently by
brute force (no tool). Reward grades the optimality gap: optimal/candidate ∈ (0,1], with an
invalid permutation (constraint violation) scoring 0.

Why difficulty bites here: a *greedy* approach yields a valid permutation whose optimality
gap GROWS with n — so the reward gap between the optimal tool and the greedy tool (the
learnable signal) widens with difficulty. Curriculum over n therefore has something real to
climb (D14), whereas scaling the pendulum's L changed nothing.

Tool I/O mirrors chuk-mcp-solver's assignment tool (`cost_matrix` in; assignment + total_cost
out); `FakeSolverBridge` offers an optimal tool and a suboptimal greedy tool.
"""

from __future__ import annotations

import json
from itertools import permutations
from typing import Any

from chuk_gym_core.schemas.config import DifficultyLevel, ToolPolicy
from chuk_gym_core.schemas.problem import Problem
from chuk_gym_core.schemas.verification import ErrorType

from chuk_fleet_harness import FleetHarness

from .base import MCPToolEnv

_DIFFICULTY_N = {
    DifficultyLevel.VERY_EASY: 3,
    DifficultyLevel.EASY: 3,
    DifficultyLevel.PRETTY_EASY: 4,
    DifficultyLevel.MEDIUM: 5,
    DifficultyLevel.HARD: 6,
    DifficultyLevel.PRETTY_HARD: 7,
    DifficultyLevel.VERY_HARD: 8,
}


def _assignment_cost(cost: list[list[float]], assign: list[int]) -> float:
    return sum(cost[t][a] for t, a in enumerate(assign))


def optimal_assignment(cost: list[list[float]]) -> tuple[list[int], float]:
    """Independent ground truth: exact min-cost assignment by brute force (n ≤ 8)."""
    n = len(cost)
    best_perm, best_cost = None, float("inf")
    for perm in permutations(range(n)):
        c = sum(cost[t][perm[t]] for t in range(n))
        if c < best_cost:
            best_cost, best_perm = c, list(perm)
    return best_perm, best_cost


def greedy_assignment(cost: list[list[float]]) -> list[int]:
    """A suboptimal but valid heuristic: each task takes the cheapest still-free agent."""
    n = len(cost)
    used: set[int] = set()
    assign = []
    for t in range(n):
        a = min((a for a in range(n) if a not in used), key=lambda a: cost[t][a])
        used.add(a)
        assign.append(a)
    return assign


class FakeSolverBridge:
    """Stand-in for chuk-mcp-solver's assignment tool. `solve_assignment` returns the
    optimal assignment; `assign_greedy` returns a valid-but-suboptimal one (gap grows with
    n). Both well-formed; only the independent optimal-cost GT distinguishes them."""

    def __init__(self) -> None:
        self.live_calls = 0

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        self.live_calls += 1
        cost = arguments["cost_matrix"]
        if name == "solve_assignment":
            assign, total = optimal_assignment(cost)
        elif name == "assign_greedy":
            assign = greedy_assignment(cost)
            total = _assignment_cost(cost, assign)
        else:
            return json.dumps({"error": f"unknown tool {name!r}"})
        return json.dumps({"assignment": assign, "total_cost": total, "status": "feasible"})


class SolverEnv(MCPToolEnv):
    def __init__(
        self,
        *,
        fleet: FleetHarness | None = None,
        env_version: str = "solver.assignment.v1",
    ):
        super().__init__(
            fleet=fleet
            or FleetHarness(servers=("solver",), bridge=FakeSolverBridge(), env_version=env_version),
            servers=("solver",),
            tool_penalty=0.05,
            env_version=env_version,
        )
        self._cost: list[list[float]] | None = None

    @property
    def domain(self) -> str:
        return "fleet.solver.assignment"

    def tools_help(self) -> str:
        return (
            'Available tool:\n'
            '  solve_assignment — optimal min-cost assignment. Args: {"cost_matrix": <NxN list of lists>}\n'
            '  It returns {"assignment": [agent_index_for_each_task]}. Then give your final answer as: '
            'ANSWER <that list of indices>\n'
            'Example: TOOL solve_assignment {"cost_matrix": [[4, 2], [3, 1]]}'
        )

    def _make_task(self, seed: int, difficulty: DifficultyLevel) -> Problem:
        n = _DIFFICULTY_N.get(difficulty, 5)
        self._cost = [[self._rng.randint(1, 99) for _ in range(n)] for _ in range(n)]
        return Problem(
            id=f"assign_{seed}_n{n}",
            seed=seed,
            domain=self.domain,
            difficulty=difficulty,
            prompt=f"Assign each of {n} tasks to a distinct agent to minimise total cost. "
            f"Cost matrix (task×agent): {json.dumps(self._cost)}. "
            f"Return the assignment as a list of {n} agent indices, one per task.",
            tool_policy=ToolPolicy.ALLOWED,
            allowed_tools=["solve_assignment"],
        )

    async def _resolve_reference(self, problem: Problem) -> float:
        # INDEPENDENT analytic GT — exact optimal cost, no tool call.
        _, opt_cost = optimal_assignment(self._cost)
        return opt_cost

    def _observation(self) -> dict[str, Any]:
        obs = super()._observation()
        obs["cost_matrix"] = self._cost            # structured task data for the policy
        return obs

    def _parse_answer(self, payload: Any) -> list[int]:
        if isinstance(payload, str):
            payload = json.loads(payload)
        return [int(x) for x in payload]

    def _score(self, answer: list[int], reference: float) -> tuple[float, ErrorType]:
        n = len(self._cost)
        if sorted(answer) != list(range(n)):        # constraint: a valid permutation
            return 0.0, ErrorType.CONSTRAINT_VIOLATION
        candidate = _assignment_cost(self._cost, answer)
        outcome = reference / candidate            # optimal/candidate ∈ (0,1], 1.0 at optimal
        return outcome, ErrorType.NONE
