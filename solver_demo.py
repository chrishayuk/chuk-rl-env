"""SolverEnv: the D14 property pendulum couldn't show — difficulty reintroduces error.

    PYTHONPATH=. <gym-venv>/bin/python solver_demo.py

Part A — graded difficulty axis (D14). For the min-cost assignment, the optimal tool always
scores 1.0, but a *greedy* approach's optimality gap GROWS with n. So the reward gap between
approaches (the learnable signal) widens with difficulty — exactly what curriculum needs to
climb, and exactly what the pendulum (a fixed 1-bit task) could not provide.

Part B — the GRPO loop at a HARD difficulty, where greedy is clearly worse, so the advantage
signal stays alive instead of collapsing the moment the policy is competent.
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics

from chuk_gym_core.schemas.config import DifficultyLevel

from chuk_fleet_envs import SolverEnv
from chuk_fleet_envs.base import Answer, ToolCall
from chuk_rl import StubPolicy, group_relative_advantages, instrument_rollout, select_for_instrumentation
from chuk_rl.policy import Rollout


async def _approach_reward(env: SolverEnv, seed: int, difficulty: DifficultyLevel, tool: str) -> float:
    obs, _ = await env.reset(seed=seed, difficulty=difficulty)
    cost = obs["cost_matrix"]
    obs, _, _, _, _ = await env.step(ToolCall(tool, {"cost_matrix": cost}))
    assign = json.loads(obs["last_tool"])["assignment"]
    _, reward, _, _, _ = await env.step(Answer(assign))
    return reward


async def part_a() -> None:
    env = SolverEnv()
    print("Part A — optimality gap vs difficulty (D14: harder n reintroduces error):")
    print(f"{'difficulty':>12} {'n':>3} {'optimal_R':>10} {'greedy_R':>9} {'gap(signal)':>12}")
    for diff in (DifficultyLevel.EASY, DifficultyLevel.MEDIUM, DifficultyLevel.HARD, DifficultyLevel.VERY_HARD):
        seeds = range(3000, 3030)
        opt = statistics.mean([await _approach_reward(env, s, diff, "solve_assignment") for s in seeds])
        grd = statistics.mean([await _approach_reward(env, s, diff, "assign_greedy") for s in seeds])
        n = len(env._cost)
        print(f"{diff.value:>12} {n:>3} {opt:>10.3f} {grd:>9.3f} {opt - grd:>12.3f}")
    print("  → the greedy reward falls (and the learnable gap grows) as n rises — unlike the "
          "pendulum, whose reward stayed 1.0 at every difficulty.\n")


async def collect_solver_rollout(policy: StubPolicy, env: SolverEnv, seed: int, difficulty) -> Rollout:
    obs, _ = await env.reset(seed=seed, difficulty=difficulty)
    cost = obs["cost_matrix"]
    d = policy.decide()
    tool = "solve_assignment" if d.use_tool else "assign_greedy"   # optimal vs greedy approach
    call = ToolCall(tool, {"cost_matrix": cost})
    obs, _, _, _, _ = await env.step(call)
    assign = json.loads(obs["last_tool"])["assignment"]
    ans = Answer(assign)
    _, reward, term, _, _ = await env.step(ans)
    assert term
    return Rollout(seed=seed, action=d.action, action_seq=[call, ans],
                   reward=reward, snapshot_version=env.snapshot_version, difficulty=difficulty)


async def part_b() -> None:
    env = SolverEnv()
    policy = StubPolicy(theta=0.0, seed=0)
    sel_rng = random.Random(11)
    group, diff = 8, DifficultyLevel.VERY_HARD
    print(f"Part B — GRPO at {diff.value} (n=8), optimal vs greedy approach:")
    print(f"{'iter':>4} {'p(optimal)':>11} {'mean_R':>7} {'adv_std':>8} {'instr':>6} {'tap_ok':>7}")
    for it in range(10):
        seeds = [4000 + it * group + i for i in range(group)]
        rollouts = [await collect_solver_rollout(policy, env, s, diff) for s in seeds]
        rewards = [r.reward for r in rollouts]
        adv = group_relative_advantages(rewards)
        policy.update([r.action for r in rollouts], adv, lr=1.0)
        sel = select_for_instrumentation(rewards, fraction=0.125, rng=sel_rng)
        taps = [await instrument_rollout(env, rollouts[i]) for i in sel]
        ok = all(t["byte_identical"] and t["no_wire_hit"] for t in taps)
        print(f"{it:>4} {policy.p_use_tool:>11.3f} {statistics.mean(rewards):>7.3f} "
              f"{statistics.pstdev(rewards):>8.4f} {len(taps):>6} {str(ok):>7}")
    print(f"\nLearned p(optimal)={policy.p_use_tool:.3f}. At high n the greedy gap is large, so the "
          "advantage signal persists while the policy learns — the sustained gradient pendulum lacked.")


async def main() -> None:
    await part_a()
    await part_b()


if __name__ == "__main__":
    asyncio.run(main())
