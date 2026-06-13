"""Stub policy + rollout record for the minimal GRPO loop (spec §3.5, D10).

`StubPolicy` stands in for a real Gemma-3-4B-class LLM so the GRPO *mechanics*
(group-relative advantage + policy-gradient update) can be proven end to end with no
model and no torch. It is a single learnable Bernoulli decision:

    use_tool=1  -> drive the geocode tool, then report its coordinates  (reward ~0.95)
    use_tool=0  -> guess coordinates without the tool                    (reward ~0)

The update rule is exact for a Bernoulli logit (∂/∂θ log π(a) = a − σ(θ)), so the loop
demonstrably learns to drive the tool — and then, under tool-fidelity GT (D12), the
reward goes near-constant and the group-relative advantages collapse. That flattening
is the point: it shows on screen why geocoder is a loop smoke test, not a training
workhorse.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Decision:
    use_tool: bool
    action: int  # 1 if use_tool else 0 — the Bernoulli sample, for the gradient
    p: float     # σ(θ) at sample time


@dataclass
class Rollout:
    seed: int
    action: int                 # the policy's Bernoulli decision (for the gradient)
    action_seq: list[str]       # exact env actions (for pinned replay / instrumentation)
    reward: float
    snapshot_version: str = ""
    difficulty: Any = None       # reset difficulty — required so the instrumented tap replays
                                 # the EXACT episode (byte-identical, D2/D10), not a default one


class StubPolicy:
    def __init__(self, theta: float = 0.0, seed: int = 0) -> None:
        self.theta = theta
        self._rng = random.Random(seed)

    @property
    def p_use_tool(self) -> float:
        return 1.0 / (1.0 + math.exp(-self.theta))

    def decide(self) -> Decision:
        p = self.p_use_tool
        use = self._rng.random() < p
        return Decision(use_tool=use, action=int(use), p=p)

    def guess(self) -> tuple[float, float]:
        # an uninformed guess somewhere in a wide UK-ish box — far from any GT point
        return (self._rng.uniform(50.0, 55.0), self._rng.uniform(-3.0, 2.0))

    def update(self, actions: list[int], advantages: list[float], *, lr: float) -> float:
        """GRPO/REINFORCE step on the Bernoulli logit. grad = mean_i[A_i·(a_i − σ(θ))]."""
        p = self.p_use_tool
        grad = sum(adv * (act - p) for act, adv in zip(actions, advantages)) / max(1, len(actions))
        self.theta += lr * grad
        return grad
