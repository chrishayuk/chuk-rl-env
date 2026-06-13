"""A REAL local Gemma-3-4b-it in the loop (half A, the actual finding).

    PYTHONPATH=.:<gym>/src <chuk-larql-venv>/bin/python gemma_policy_demo.py

Runs geocoder/physics/solver through the real model (`mlx_gemma_policy`, MLX on Apple
Silicon — no API, no cost) and reports what a Bernoulli stub could never tell us: does
Gemma-3-4b-it, shown these prompts, actually emit parseable TOOL/ANSWER lines and use the
tool? Parseability- and tool-use-rate are the headline; reward is secondary and (per the
warning) confounded by format. A few raw completions are printed so the failure modes are
visible, not just summarised.

This is the same model the LARQL instrumented forward loads (probe_mlx.py), so half B reuses
it. Slow-ish (a real forward per turn); kept to a few episodes per env.
"""

from __future__ import annotations

import asyncio

from chuk_gym_core.schemas.config import DifficultyLevel

from chuk_fleet_envs import GeocoderEnv, PhysicsEnv, SolverEnv
from chuk_rl import EpisodeMetrics, aggregate, llm_rollout, mlx_gemma_policy

ENVS = {
    "geocoder": (GeocoderEnv, DifficultyLevel.MEDIUM),
    "physics": (PhysicsEnv, DifficultyLevel.MEDIUM),
    "solver": (SolverEnv, DifficultyLevel.MEDIUM),
}
EPISODES = 5
MAX_TURNS = 3


async def main() -> None:
    print("Loading google/gemma-3-4b-it via MLX …")
    # 256 tokens so a 5x5 cost matrix (solver) fits — at 64 it truncated mid-JSON.
    policy = mlx_gemma_policy(max_tokens=256)
    samples: list[tuple[str, str]] = []

    # wrap generate to capture a couple of raw completions per env (the qualitative finding)
    base_generate = policy.generate
    current_env = {"name": ""}

    async def capturing_generate(prompt: str) -> str:
        out = await base_generate(prompt)
        if sum(1 for n, _ in samples if n == current_env["name"]) < 2:
            samples.append((current_env["name"], out.strip()))
        return out

    policy.generate = capturing_generate

    rows = {}
    for name, (Env, diff) in ENVS.items():
        current_env["name"] = name
        env = Env()
        metrics: list[EpisodeMetrics] = []
        for seed in range(7000, 7000 + EPISODES):
            _, m = await llm_rollout(policy, env, seed=seed, difficulty=diff, max_turns=MAX_TURNS)
            metrics.append(m)
        rows[name] = aggregate(metrics)
        a = rows[name]
        print(f"  {name:>9}: parseability={a['parseability_rate']:.2f}  tool_use={a['tool_use_rate']:.2f}  "
              f"answer={a['answer_rate']:.2f}  mean_reward={a['mean_reward']:.3f}  avg_turns={a['avg_turns']:.1f}")

    print("\n--- sample raw completions (what the model actually emitted) ---")
    for name, out in samples:
        one = out.replace("\n", " ⏎ ")[:140]
        print(f"  [{name}] {one!r}")

    print("\nFinding: the numbers above are Gemma-3-4b-it's real parseability/tool-use on these "
          "envs — the stub→model boundary. Low parseability = the action grammar/prompt needs work "
          "(an env-design fix, cheap here); it's NOT a model-quality verdict.")


if __name__ == "__main__":
    asyncio.run(main())
