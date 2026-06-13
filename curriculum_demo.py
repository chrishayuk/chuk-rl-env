"""Curriculum over SolverEnv (spec §3.4, D14): difficulty ratchets up with competence.

    PYTHONPATH=. <gym-venv>/bin/python curriculum_demo.py

Drives `SolverEnv`'s difficulty from solve-rate via chuk-gym-core's `CurriculumScheduler` +
`PerformanceBasedProgression` (advance >0.8 / retreat <0.3). Because SolverEnv has a real
difficulty axis (greedy's optimality gap grows with n, D14), the loop climbs from EASY toward
VERY_HARD as the policy masters the optimal-vs-greedy decision — instead of plateauing at a
fixed difficulty like the pendulum would. The instrumented tap stays byte-identical across
difficulty changes (the fix that made this correct).
"""

from __future__ import annotations

import asyncio
import random

from chuk_gym_core.curriculum.scheduler import CurriculumScheduler, PerformanceBasedProgression
from chuk_gym_core.schemas.config import DifficultyLevel

from chuk_fleet_envs import SolverEnv
from chuk_fleet_envs.solver import _DIFFICULTY_N
from chuk_rl import StubPolicy, train_with_curriculum
from solver_demo import collect_solver_rollout


async def main() -> None:
    env = SolverEnv()
    policy = StubPolicy(theta=0.0, seed=0)
    scheduler = CurriculumScheduler(
        strategy=PerformanceBasedProgression(
            advance_threshold=0.8, retreat_threshold=0.3, min_episodes=4, window_size=16
        ),
        start_difficulty=DifficultyLevel.EASY,
    )

    rows = await train_with_curriculum(
        policy, env, scheduler, collect_solver_rollout,
        iters=40, group=8, lr=0.8, solved_threshold=0.9, sel_rng=random.Random(3),
    )

    print(f"{'iter':>4} {'difficulty':>12} {'n':>3} {'p(opt)':>7} {'mean_R':>7} "
          f"{'solve_rate':>10} {'-> next':>12} {'tap':>5}")
    for r in rows:
        n = _DIFFICULTY_N.get(r["difficulty"], 5)
        print(f"{r['iter']:>4} {r['difficulty'].value:>12} {n:>3} {r['p']:>7.3f} "
              f"{r['mean_R']:>7.3f} {r['solve_rate']:>10.3f} {r['next'].value:>12} {str(r['tap_ok']):>5}")

    start = rows[0]["difficulty"].value
    end = rows[-1]["next"].value
    print(f"\nCurriculum ratcheted {start} (n={_DIFFICULTY_N[rows[0]['difficulty']]}) -> "
          f"{end} (n={_DIFFICULTY_N[rows[-1]['next']]}) as solve-rate crossed 0.8. "
          "A real difficulty axis (D14) is what makes this more than relabelling a plateau.")


if __name__ == "__main__":
    asyncio.run(main())
