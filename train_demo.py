"""Minimal GRPO loop on GeocoderEnv + stub policy (spec §3.5, D10) — the P0 finish line.

    PYTHONPATH=. <gym-venv>/bin/python train_demo.py

Proves the full loop runs end to end — generate → score → group-relative advantage →
update → post-hoc instrumented replay — and that the policy *learns to drive the tool*
(p(use_tool) climbs, mean reward rises). Then, under tool-fidelity GT (D12), the reward
goes near-constant and the advantages collapse: the loop flattens. That flattening is
the on-screen evidence that geocoder is a loop smoke test, not a training workhorse —
the cue to bring an independent-GT env (solver/physics) online for a sustained signal.

The instrumented tap runs from the very first iteration (not deferred): every batch,
a behavioural-baseline fraction + reward outliers are replayed through the (stub) LARQL
forward — byte-identical and off the wire.
"""

from __future__ import annotations

import asyncio
import random
import statistics

from chuk_fleet_envs import GeocoderEnv
from chuk_rl import (
    StubPolicy,
    collect_rollout,
    group_relative_advantages,
    instrument_rollout,
    select_for_instrumentation,
)

GROUP = 8
ITERS = 14
LR = 1.0


async def main() -> None:
    env = GeocoderEnv(tol_km=5.0)
    policy = StubPolicy(theta=0.0, seed=0)        # p(use_tool) starts at 0.5
    sel_rng = random.Random(123)

    print(f"{'iter':>4} {'p(use_tool)':>11} {'mean_R':>7} {'adv_std':>8} {'instr':>6} {'tap_ok':>7}")
    for it in range(ITERS):
        seeds = [1000 + it * GROUP + i for i in range(GROUP)]
        rollouts = [await collect_rollout(policy, env, s) for s in seeds]
        rewards = [r.reward for r in rollouts]

        adv = group_relative_advantages(rewards)
        policy.update([r.action for r in rollouts], adv, lr=LR)   # gradient path (fast/opaque)

        # post-hoc instrumented tap (D10) — off the gradient path, on pinned rollouts
        sel = select_for_instrumentation(rewards, fraction=0.125, rng=sel_rng)
        taps = [await instrument_rollout(env, rollouts[i]) for i in sel]
        tap_ok = all(t["byte_identical"] and t["no_wire_hit"] for t in taps)

        print(f"{it:>4} {policy.p_use_tool:>11.3f} {statistics.mean(rewards):>7.3f} "
              f"{statistics.pstdev(rewards):>8.4f} {len(taps):>6} {str(tap_ok):>7}")

    print(
        f"\nLearned p(use_tool)={policy.p_use_tool:.3f} (started 0.500). "
        "Reward climbs as the policy learns to drive the tool, then adv_std → 0: "
        "advantages collapse under tool-fidelity GT (D12). geocoder = smoke test; "
        "bring solver/physics online for a sustained gradient."
    )


if __name__ == "__main__":
    asyncio.run(main())
