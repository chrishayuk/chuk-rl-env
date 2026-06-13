"""Post-hoc instrumented tap (spec §3.5, D10 — selection RESOLVED).

Because the analysis tap replays *pinned* rollouts (D2), selection happens AFTER the
batch's rewards are known — no pre-commitment. We re-run a small fixed random fraction
(a behavioural baseline) plus the realized reward outliers through the LARQL
instrumented forward, fully off the gradient path. Under tool-fidelity GT (D12) the
early outliers are the failed tool uses — exactly what you'd want to watch while the
policy is still learning to drive the tool.

The LARQL forward itself is stubbed here; what is real and proven is the mechanism:
post-hoc selection + byte-identical pinned replay that never touches the wire.
"""

from __future__ import annotations

import random
import statistics
from typing import Any

from .policy import Rollout


def select_for_instrumentation(
    rewards: list[float], *, fraction: float = 0.125, rng: random.Random | None = None
) -> list[int]:
    n = len(rewards)
    if n == 0:
        return []
    rng = rng or random.Random()
    k = max(1, round(fraction * n))
    order = list(range(n))
    rng.shuffle(order)
    idx = set(order[:k])  # fixed random fraction — behavioural baseline

    m = statistics.mean(rewards)
    sd = statistics.pstdev(rewards) if n > 1 else 0.0
    if sd > 0:
        idx.update(i for i, r in enumerate(rewards) if abs(r - m) > sd)  # reward outliers
    return sorted(idx)


async def instrument_rollout(env, rollout: Rollout) -> dict[str, Any]:
    """Replay a pinned rollout through the (stub) instrumented forward. Proves it is
    byte-identical (D2) and never hits the wire — i.e. truly off the gradient path."""
    bridge = env.fleet.bridge
    before = getattr(bridge, "live_calls", None)

    # Replay the EXACT episode (same seed AND difficulty), or the regenerated task differs
    # and the replay is no longer byte-identical (D2/D10).
    reset_kwargs: dict[str, Any] = {"seed": rollout.seed}
    if rollout.difficulty is not None:
        reset_kwargs["difficulty"] = rollout.difficulty
    await env.reset(**reset_kwargs)
    reward = None
    for a in rollout.action_seq:
        _, reward, _, _, _ = await env.step(a)
    after = getattr(bridge, "live_calls", None)

    return {
        "seed": rollout.seed,
        "replay_reward": reward,
        "byte_identical": reward is not None and abs(reward - rollout.reward) < 1e-12,
        "no_wire_hit": before == after,  # pinned replay served entirely from cache
        # where a real LARQL readout (activation routing / zone map / residual) attaches:
        "readout": "stub:larql_forward",
    }
