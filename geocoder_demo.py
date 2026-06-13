"""End-to-end: GeocoderEnv on the real chuk-gym-core + chuk-fleet-harness pinning.

    python geocoder_demo.py

A scripted "policy" that sees only the observation: read the place from the prompt,
call the geocode tool (pinned), then answer with the tool's coordinates. Proves:
  - the env runs against the REAL ReasoningEnv (string actions, _validate_action)
  - the grounded haversine reward lands in [0,1] net of tool budget
  - replaying the same seed reads the pin — no second wire hit (D2)
  - the trace carries a snapshot_version the reward is attributable to
"""

from __future__ import annotations

import asyncio
import re

from chuk_gym_core.schemas.config import DifficultyLevel

from chuk_fleet_envs import GeocoderEnv
from chuk_fleet_envs.geocoder import _top_latlon


def _place_from_prompt(prompt: str) -> str:
    m = re.search(r"coordinates \(lat, lon\) of (.+?)\.\s", prompt)
    return m.group(1) if m else prompt


async def run_episode(env: GeocoderEnv, seed: int) -> tuple[float, str]:
    obs, info = await env.reset(seed=seed, difficulty=DifficultyLevel.MEDIUM)
    place = _place_from_prompt(obs["prompt"])               # policy reads the prompt only

    obs, r1, term, trunc, i1 = await env.step(f"geocode {place}")
    assert not term, "geocode is an intermediate step"
    latlon = _top_latlon(obs["last_tool"])                  # policy parses the tool output
    assert latlon is not None, "geocode should resolve via the (fake) bridge"

    obs, r2, term, trunc, i2 = await env.step(f"answer {latlon[0]} {latlon[1]}")
    assert term, "answer should terminate the episode"
    return r2, env.snapshot_version


async def main() -> None:
    env = GeocoderEnv(tol_km=5.0)
    bridge = env.fleet.bridge  # FakeGeocoderBridge, counts wire hits

    reward, snap = await run_episode(env, seed=42)
    print(f"[1] episode seed=42 : reward={reward:.3f}  snapshot={snap}  live_calls={bridge.live_calls}")
    assert 0.0 <= reward <= 1.0
    assert reward > 0.9, "echoing the tool's coords should score near 1.0 (minus tool budget)"

    replay, snap2 = await run_episode(env, seed=42)
    print(f"[2] replay  seed=42 : reward={replay:.3f}  snapshot={snap2}  live_calls={bridge.live_calls} (unchanged)")
    assert replay == reward, "replay must reproduce the reward exactly (D2)"
    assert snap2 == snap, "snapshot_version must be stable across replay"
    assert bridge.live_calls == 1, "replay must read the pin, not the bridge"

    r_other, _ = await run_episode(env, seed=7)
    print(f"[3] episode seed=7  : reward={r_other:.3f}  (different seed -> different place, new pin)")
    assert bridge.live_calls == 2, "a new seed's geocode is a fresh live call, then pinned"

    print("\nGeocoderEnv runs on the real chuk-gym-core; grounded reward + pinned replay verified.")


if __name__ == "__main__":
    asyncio.run(main())
