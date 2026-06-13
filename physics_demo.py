"""PhysicsEnv: independent analytic GT (D12), and the GRPO loop with a real signal.

    PYTHONPATH=. <gym-venv>/bin/python physics_demo.py

Part A — the property geocoder could not have: with GT = the independent analytic answer,
a faithful report of a WRONG tool scores ~0 (the verifier catches it), and a close-but-
imprecise answer gets graded partial credit. Under geocoder's tool-fidelity GT the same
faithful-but-wrong report would have scored 1.0.

Part B — the GRPO loop learns to pick the correct physics approach. Because the reward is
graded (relative tolerance) rather than near-binary, the advantage signal is smoother; and
because difficulty scales the parameters, curriculum keeps the gradient alive past the point
where a fixed-difficulty task collapses.
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics

from chuk_fleet_envs import PhysicsEnv, parse_L_g
from chuk_fleet_envs.base import Answer, ToolCall
from chuk_rl import (
    StubPolicy,
    group_relative_advantages,
    instrument_rollout,
    select_for_instrumentation,
)
from chuk_rl.policy import Rollout


async def _score_one(answer: float, seed: int = 42) -> tuple[float, float]:
    env = PhysicsEnv(rel_tol=0.05)
    await env.reset(seed=seed)
    gt = env.reference
    _, reward, _, _, info = await env.step(Answer(answer))
    return reward, gt


async def part_a() -> None:
    env = PhysicsEnv(rel_tol=0.05)
    await env.reset(seed=42)
    gt = env.reference
    inverted = 2.0 * 3.141592653589793 * (env._g / env._L) ** 0.5  # faithful report of wrong tool

    print("Part A — independent analytic GT (D12):")
    for label, ans in [
        ("correct (= analytic)", gt),
        ("imprecise (+3%)", gt * 1.03),
        ("faithful-but-WRONG tool (inverted)", inverted),
    ]:
        reward, _ = await _score_one(ans)
        print(f"  {label:<38} answer={ans:8.3f}  GT={gt:6.3f}  reward={reward:.3f}")
    print("  → tool-fidelity GT (geocoder) would have scored the inverted answer 1.0; "
          "independent GT scores it 0.0.\n")


async def collect_physics_rollout(policy: StubPolicy, env: PhysicsEnv, seed: int) -> Rollout:
    obs, _ = await env.reset(seed=seed)
    L, g = parse_L_g(obs["prompt"])
    d = policy.decide()
    tool = "pendulum_period" if d.use_tool else "pendulum_period_inverted"  # correct vs wrong approach
    call = ToolCall(tool, {"length": L, "gravity": g})
    obs, _, _, _, _ = await env.step(call)
    period = json.loads(obs["last_tool"])["period_s"]
    ans = Answer(period)                                   # faithfully report whichever tool was used
    _, reward, term, _, info = await env.step(ans)
    assert term
    return Rollout(seed=seed, action=d.action, action_seq=[call, ans],
                   reward=reward, snapshot_version=env.snapshot_version)


async def part_b() -> None:
    env = PhysicsEnv(rel_tol=0.05)
    policy = StubPolicy(theta=0.0, seed=0)                 # decision = "use correct approach?"
    sel_rng = random.Random(7)
    group = 8
    print("Part B — GRPO loop (decision = correct approach vs inverted; graded reward):")
    print(f"{'iter':>4} {'p(correct)':>11} {'mean_R':>7} {'adv_std':>8} {'instr':>6} {'tap_ok':>7}")
    for it in range(10):
        seeds = [2000 + it * group + i for i in range(group)]
        rollouts = [await collect_physics_rollout(policy, env, s) for s in seeds]
        rewards = [r.reward for r in rollouts]
        adv = group_relative_advantages(rewards)
        policy.update([r.action for r in rollouts], adv, lr=1.0)
        sel = select_for_instrumentation(rewards, fraction=0.125, rng=sel_rng)
        taps = [await instrument_rollout(env, rollouts[i]) for i in sel]
        tap_ok = all(t["byte_identical"] and t["no_wire_hit"] for t in taps)
        print(f"{it:>4} {policy.p_use_tool:>11.3f} {statistics.mean(rewards):>7.3f} "
              f"{statistics.pstdev(rewards):>8.4f} {len(taps):>6} {str(tap_ok):>7}")
    print(f"\nLearned p(correct)={policy.p_use_tool:.3f}. Reward MEANS accuracy here (independent GT), "
          "not tool-fidelity; curriculum (difficulty) is the lever that sustains the gradient.")


async def main() -> None:
    await part_a()
    await part_b()


if __name__ == "__main__":
    asyncio.run(main())
