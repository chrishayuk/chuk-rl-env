"""Curriculum-driven GRPO (spec §3.4/§3.5, D14).

Generic over the env: the env-specific rollout collector is passed in as `collect_fn`, so
this drives difficulty from solve-rate (chuk-gym-core `CurriculumScheduler`) without knowing
anything about the task. Per iteration: run a GRPO group at the scheduler's current
difficulty, update the policy, record the group result, and (if requested) fire the post-hoc
instrumented tap.

D14 honesty: curriculum only does something when the env has a difficulty axis that
reintroduces policy error (SolverEnv — greedy's gap grows with n). On a fixed 1-bit task
(the pendulum) it would just relabel a plateau.
"""

from __future__ import annotations

import random
from typing import Any, Awaitable, Callable

from .grpo import group_relative_advantages
from .instrument import instrument_rollout, select_for_instrumentation
from .policy import Rollout, StubPolicy

CollectFn = Callable[[StubPolicy, Any, int, Any], Awaitable[Rollout]]


async def train_with_curriculum(
    policy: StubPolicy,
    env: Any,
    scheduler: Any,
    collect_fn: CollectFn,
    *,
    iters: int,
    group: int = 8,
    lr: float = 1.0,
    solved_threshold: float = 0.9,
    base_seed: int = 5000,
    sel_rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for it in range(iters):
        difficulty = scheduler.get_current_difficulty()
        seeds = [base_seed + it * group + i for i in range(group)]
        rollouts = [await collect_fn(policy, env, s, difficulty) for s in seeds]
        rewards = [r.reward for r in rollouts]

        adv = group_relative_advantages(rewards)
        policy.update([r.action for r in rollouts], adv, lr=lr)

        mean_r = sum(rewards) / len(rewards)
        # one curriculum observation per GROUP — keeps the ratchet to ≤1 level/iter
        scheduler.record_episode(solved=(mean_r >= solved_threshold))

        tap_ok = True
        if sel_rng is not None:
            sel = select_for_instrumentation(rewards, rng=sel_rng)
            taps = [await instrument_rollout(env, rollouts[i]) for i in sel]
            tap_ok = all(t["byte_identical"] and t["no_wire_hit"] for t in taps)

        rows.append(
            {
                "iter": it,
                "difficulty": difficulty,
                "p": policy.p_use_tool,
                "mean_R": mean_r,
                "solve_rate": scheduler.metrics.solve_rate,
                "next": scheduler.get_current_difficulty(),
                "tap_ok": tap_ok,
            }
        )
    return rows
