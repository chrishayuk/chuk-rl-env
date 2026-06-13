"""A real text policy in the loop, with parseability/tool-use as first-class metrics (A).

    PYTHONPATH=.:<gym>/src <gym-venv>/bin/python llm_policy_demo.py

Runs geocoder/physics/solver through `LLMPolicy` (format prompt → generate → parse →
multi-turn agentic loop). The generator here is a MOCK that emits the action grammar
correctly most of the time and garbage with probability `p_bad`, so the metrics machinery is
exercised end to end without API calls. The point of half A is exactly what this measures:
**a real model's parseability and tool-use rate**, which a Bernoulli stub cannot reveal.

The table shows reward getting *confounded* by parseability — at p_bad>0 some episodes never
emit a parseable answer within budget, so mean_reward falls for a format reason, not a task
reason. That's why parseability/answer-rate are reported alongside reward, not under it.

To run against a REAL model instead of the mock:
    from chuk_rl import chuk_llm_policy
    policy = chuk_llm_policy(provider="openai", model="gpt-4o-mini")   # or any chuk-llm provider
(then it makes real API calls — keys/cost apply.)
"""

from __future__ import annotations

import asyncio
import json
import random

from chuk_gym_core.schemas.config import DifficultyLevel

from chuk_fleet_envs import GeocoderEnv, PhysicsEnv, SolverEnv
from chuk_fleet_envs.geocoder import _top_latlon
from chuk_rl import LLMPolicy, aggregate, llm_rollout


def make_mock(env, *, tool_call, answer_from, p_bad: float, rng: random.Random):
    """A stand-in 'model': emits a correct TOOL then ANSWER (reading env state, a test
    double's privilege), or garbage with probability p_bad."""

    async def generate(prompt: str) -> str:
        if rng.random() < p_bad:
            return rng.choice(["Let me think about this.", "The answer is around there.", "Hmm."])
        if env._last_tool is None:                         # no tool result yet → call the tool
            name, args = tool_call(env)
            return f"TOOL {name} {json.dumps(args)}"
        return f"ANSWER {answer_from(env._last_tool)}"      # have a result → answer from it

    return generate


ENVS = {
    "geocoder": dict(
        make=lambda: GeocoderEnv(),
        tool_call=lambda e: ("geocode", {"query": e._place}),
        answer_from=lambda raw: "{} {}".format(*_top_latlon(raw)),
        difficulty=DifficultyLevel.MEDIUM,
    ),
    "physics": dict(
        make=lambda: PhysicsEnv(),
        tool_call=lambda e: ("pendulum_period", {"length": e._L, "gravity": e._g}),
        answer_from=lambda raw: str(json.loads(raw)["period_s"]),
        difficulty=DifficultyLevel.MEDIUM,
    ),
    "solver": dict(
        make=lambda: SolverEnv(),
        tool_call=lambda e: ("solve_assignment", {"cost_matrix": e._cost}),
        answer_from=lambda raw: json.dumps(json.loads(raw)["assignment"]),
        difficulty=DifficultyLevel.MEDIUM,
    ),
}


async def run(name: str, cfg: dict, p_bad: float, episodes: int = 24) -> dict:
    env = cfg["make"]()
    rng = random.Random(hash((name, p_bad)) & 0xFFFF)
    policy = LLMPolicy(make_mock(env, tool_call=cfg["tool_call"], answer_from=cfg["answer_from"],
                                 p_bad=p_bad, rng=rng))
    metrics = []
    for seed in range(6000, 6000 + episodes):
        _, m = await llm_rollout(policy, env, seed=seed, difficulty=cfg["difficulty"], max_turns=4)
        metrics.append(m)
    return aggregate(metrics)


async def main() -> None:
    print("A — real text policy in the loop (mock generator). Metrics are the finding, "
          "not reward:\n")
    print(f"{'env':>10} {'p_bad':>6} {'parseability':>13} {'tool_use':>9} {'answer':>7} "
          f"{'mean_reward':>12} {'avg_turns':>10}")
    for name, cfg in ENVS.items():
        for p_bad in (0.0, 0.3):
            a = await run(name, cfg, p_bad)
            print(f"{name:>10} {p_bad:>6.1f} {a['parseability_rate']:>13.3f} "
                  f"{a['tool_use_rate']:>9.3f} {a['answer_rate']:>7.3f} "
                  f"{a['mean_reward']:>12.3f} {a['avg_turns']:>10.2f}")
    print("\nAt p_bad=0 the loop drives the real action grammar cleanly (parseability 1.0, "
          "tool_use 1.0, reward ~0.95). At p_bad=0.3 parseability/answer-rate fall and reward "
          "falls WITH them — a format failure, not a task failure. Swap the mock for "
          "chuk_llm_policy(...) to get a real model's actual rates.")


if __name__ == "__main__":
    asyncio.run(main())
