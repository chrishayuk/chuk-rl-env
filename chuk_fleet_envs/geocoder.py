"""GeocoderEnv — grounded geocoding tool-use, ported to MCPToolEnv (D11).

Compare to the prior ReasoningEnv version: no neutralised reward knobs, no
string-encoded tool calls, no `success=True` for a non-move. The env supplies three
small things — pick a place (`_make_task`), establish ground truth (`_resolve_reference`),
score the answer (`_score`) — and the base owns the loop, the rubric, the budget, and
the VerificationResult.

Ground truth = the PINNED geocode answer (option 1): the env trains "drive the tool and
report its result faithfully," not "agree with a hand-entered gazetteer." A policy that
calls geocode and reports the coordinates scores ~1.0 (minus tool budget), regardless of
how the live service compares to any external reference. The gazetteer here is only the
TASK DISTRIBUTION (which places to ask about), not the scoring oracle.
"""

from __future__ import annotations

import json
from math import asin, cos, radians, sin, sqrt
from typing import Any

from chuk_gym_core.schemas.config import DifficultyLevel, ToolPolicy
from chuk_gym_core.schemas.problem import Problem
from chuk_gym_core.schemas.verification import ErrorType

from chuk_fleet_harness import FleetHarness

from .base import MCPToolEnv

# Task distribution: which places the env asks about. NOT the scoring oracle (option 1).
GAZETTEER: dict[str, tuple[float, float]] = {
    "Colchester, Essex": (51.8959, 0.8919),
    "Leavenheath, Suffolk": (51.9897, 0.8456),
    "Maldon, Essex": (51.7316, 0.6750),
    "West Mersea, Essex": (51.7799, 0.9135),
}


def _haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    (la1, lo1), (la2, lo2) = a, b
    h = (
        sin(radians(la2 - la1) / 2) ** 2
        + cos(radians(la1)) * cos(radians(la2)) * sin(radians(lo2 - lo1) / 2) ** 2
    )
    return 2 * 6371.0 * asin(sqrt(h))


def _top_latlon(raw: Any) -> tuple[float, float] | None:
    data = json.loads(raw) if isinstance(raw, str) else raw
    results = (data or {}).get("results") or []
    if not results:
        return None
    r = results[0]
    return float(r["lat"]), float(r["lon"])


class FakeGeocoderBridge:
    """Deterministic stand-in for the live chuk-mcp-geocoder, mirroring its shape:
    `geocode(query=...)` → JSON string with `results: [{lat, lon, display_name}]`."""

    def __init__(self, gazetteer: dict[str, tuple[float, float]]):
        self.gazetteer = gazetteer
        self.live_calls = 0

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        self.live_calls += 1
        if name != "geocode":
            return json.dumps({"error": f"unknown tool {name!r}"})
        q = (arguments.get("query") or "").strip().lower()
        for place, (lat, lon) in self.gazetteer.items():
            if q and (q in place.lower() or place.lower().split(",")[0] in q):
                return json.dumps(
                    {"query": arguments.get("query"),
                     "results": [{"lat": lat, "lon": lon, "display_name": place}], "count": 1}
                )
        return json.dumps({"query": arguments.get("query"), "results": [], "count": 0})


class GeocoderEnv(MCPToolEnv):
    def __init__(
        self,
        *,
        gazetteer: dict[str, tuple[float, float]] | None = None,
        tol_km: float = 5.0,
        fleet: FleetHarness | None = None,
        env_version: str = "geocoder.v1",
    ):
        self.gazetteer = dict(gazetteer or GAZETTEER)
        self.tol_km = tol_km
        super().__init__(
            fleet=fleet
            or FleetHarness(
                servers=("geocoder",),
                bridge=FakeGeocoderBridge(self.gazetteer),
                env_version=env_version,
            ),
            servers=("geocoder",),
            tool_penalty=0.05,
            env_version=env_version,
        )
        self._place: str | None = None

    @property
    def domain(self) -> str:
        return "fleet.geocoder"

    def tools_help(self) -> str:
        return (
            'Available tool:\n'
            '  geocode — look up the coordinates of a place. Args: {"query": "<place name>"}\n'
            '  It returns results with lat/lon. Then give your final answer as: ANSWER <lat> <lon>\n'
            'Example: TOOL geocode {"query": "London, UK"}'
        )

    def _make_task(self, seed: int, difficulty: DifficultyLevel) -> Problem:
        self._place = self._rng.choice(sorted(self.gazetteer))
        return Problem(
            id=f"geo_{seed}",
            seed=seed,
            domain=self.domain,
            difficulty=difficulty,
            prompt=f"Return the coordinates (lat, lon) of {self._place}. "
            f"Use the geocode tool, then answer.",
            tool_policy=ToolPolicy.ALLOWED,
            allowed_tools=["geocode"],
        )

    async def _resolve_reference(self, problem: Problem) -> tuple[float, float]:
        # GT = the pinned tool answer (option 1). Free: not charged to the policy budget.
        raw = await self.fleet.call("geocode", {"query": self._place})
        gt = _top_latlon(raw)
        if gt is None:
            raise RuntimeError(f"geocoder returned no result for {self._place!r} (cannot ground)")
        return gt

    def _parse_answer(self, payload: Any) -> tuple[float, float]:
        if isinstance(payload, (tuple, list)):
            return float(payload[0]), float(payload[1])
        nums = str(payload).replace(",", " ").split()
        return float(nums[0]), float(nums[1])

    def _score(self, answer: tuple[float, float], reference: tuple[float, float]) -> tuple[float, ErrorType]:
        d = _haversine_km(answer, reference)
        outcome = max(0.0, 1.0 - d / self.tol_km)
        return outcome, (ErrorType.NONE if outcome > 0.0 else ErrorType.WRONG_ANSWER)
