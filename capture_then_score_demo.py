"""Wire the real geocoder the D2-correct way: capture offline, pin, score against the pin.

    python capture_then_score_demo.py

Phase 1 (CAPTURE): a deliberate offline pass calls the LIVE chuk-mcp-geocoder
(Nominatim/OSM) once per gazetteer place, rate-limited to 1 req/s by the core, and
pins each response to a file (FilePinStore).

Phase 2 (SCORE): a GeocoderEnv whose fleet uses the captured FilePinStore and a
NoLiveBridge that RAISES if touched. The scored rollout therefore *proves* it reads
only the pin — any live attempt is a hard error. The reward is the real agreement
between the live geocoder's answer and the env's reference coordinates.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

from chuk_gym_core.schemas.config import DifficultyLevel

from chuk_fleet_envs import GAZETTEER, GeocoderEnv
from chuk_fleet_envs.geocoder import _haversine_km, _top_latlon
from chuk_fleet_envs.real_bridge import NoLiveBridge, RealGeocoderBridge
from chuk_fleet_harness import FilePinStore, FleetHarness

PIN_PATH = "/tmp/chuk_geocoder_pin.json"
ENV_VERSION = "geocoder.v1"


def _place_from_prompt(prompt: str) -> str:
    m = re.search(r"coordinates \(lat, lon\) of (.+?)\.\s", prompt)
    return m.group(1) if m else prompt


async def capture() -> None:
    """Offline capture pass — the ONLY place a live call is allowed."""
    Path(PIN_PATH).unlink(missing_ok=True)
    bridge = RealGeocoderBridge()
    fleet = FleetHarness(
        servers=("geocoder",),
        bridge=bridge,
        pin_store=FilePinStore(PIN_PATH),
        env_version=ENV_VERSION,
    )
    print("Phase 1 — CAPTURE (live Nominatim, 1 req/s, pinned):")
    for place, gt in GAZETTEER.items():
        fleet.pin_open(seed=0)
        import json

        resp = json.loads(await fleet.call("geocode", {"query": place}))
        r = (resp.get("results") or [{}])[0]
        if "lat" in r:
            d = _haversine_km((r["lat"], r["lon"]), gt)
            print(f"  {place:<24} live=({r['lat']:.4f},{r['lon']:.4f})  ref={gt}  Δ={d:.2f}km")
        else:
            print(f"  {place:<24} NO RESULT")
    print(f"  live_calls={bridge.live_calls} (pinned to {PIN_PATH})\n")


async def score() -> None:
    """Scored rollout — reads ONLY the pin; NoLiveBridge raises on any miss."""
    scored_fleet = FleetHarness(
        servers=("geocoder",),
        bridge=NoLiveBridge(),                 # any live attempt -> RuntimeError
        pin_store=FilePinStore(PIN_PATH),      # reloads the captured pin from file
        env_version=ENV_VERSION,
    )
    env = GeocoderEnv(fleet=scored_fleet, tol_km=5.0, env_version=ENV_VERSION)

    print("Phase 2 — SCORE (pin only; live attempts are fatal):")
    for seed in (42, 7, 1):
        obs, _ = await env.reset(seed=seed, difficulty=DifficultyLevel.MEDIUM)
        place = _place_from_prompt(obs["prompt"])
        obs, _, term, _, _ = await env.step(f"geocode {place}")   # served from pin
        latlon = _top_latlon(obs["last_tool"])
        obs, reward, term, _, info = await env.step(f"answer {latlon[0]} {latlon[1]}")
        assert term
        print(f"  seed={seed:<3} {place:<24} reward={reward:.3f}  outcome={info['outcome']:.3f}  "
              f"(GT = pinned tool answer)")
    print(f"  NoLiveBridge.live_calls={NoLiveBridge.live_calls}  (0 = scored rollout never went live ✓)")


async def main() -> None:
    await capture()
    await score()
    print("\nReal geocoder wired: live captured once, pinned; scored rollouts reproduce from the pin (D2).")


if __name__ == "__main__":
    asyncio.run(main())
