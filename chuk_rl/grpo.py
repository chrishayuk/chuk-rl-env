"""GRPO building blocks: rollout collection + group-relative advantages (spec §3.5).

The gradient path is fast/opaque (D10): collect a group of rollouts, score via the env
rubric, normalise rewards within the group, take one policy step. No per-layer hooks
here — instrumentation is a separate post-hoc tap (see instrument.py).
"""

from __future__ import annotations

import re
import statistics

from chuk_fleet_envs.geocoder import _top_latlon

from .policy import Rollout, StubPolicy


def place_from_prompt(prompt: str) -> str:
    m = re.search(r"coordinates \(lat, lon\) of (.+?)\.\s", prompt)
    return m.group(1) if m else prompt


async def collect_rollout(policy: StubPolicy, env, seed: int) -> Rollout:
    obs, _ = await env.reset(seed=seed)
    place = place_from_prompt(obs["prompt"])
    d = policy.decide()
    actions: list[str] = []

    if d.use_tool:
        a = f"geocode {place}"
        actions.append(a)
        obs, _, _, _, _ = await env.step(a)            # pinned tool call (D2)
        latlon = _top_latlon(obs["last_tool"])
        a2 = f"answer {latlon[0]} {latlon[1]}"          # faithfully report the tool result
    else:
        lat, lon = policy.guess()
        a2 = f"answer {lat} {lon}"                       # guess without the tool
    actions.append(a2)
    obs, reward, term, _, info = await env.step(a2)
    assert term
    return Rollout(seed=seed, action=d.action, action_seq=actions,
                   reward=reward, snapshot_version=env.snapshot_version)


def group_relative_advantages(rewards: list[float], *, eps: float = 1e-6) -> list[float]:
    """GRPO: centre on the group mean, scale by the group std. When a competent policy
    makes every reward equal, std→0 and advantages→0 — there is nothing to learn (D12)."""
    m = statistics.mean(rewards)
    sd = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
    return [(r - m) / (sd + eps) for r in rewards]
