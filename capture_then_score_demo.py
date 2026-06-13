"""Capture live fleet data over the real MCP transport, pin it, score against the pin (D2/D13).

    PYTHONPATH=.:<gym>/src <geocoder-venv>/bin/python capture_then_score_demo.py

Auto-starts the real chuk-mcp-geocoder server (Streamable HTTP at /mcp), then:
  Phase 1 (CAPTURE): the ONE generic client — `HttpMcpBridge` over streamable-HTTP (D13) —
    geocodes each gazetteer place once (live Nominatim via the served tool) and pins it.
  Phase 2 (SCORE): a GeocoderEnv whose fleet uses the captured pin + a NoLiveBridge that
    RAISES on any live attempt — proving the scored rollout reads only the pin (D2).

Must run under an interpreter with both `mcp` (for HttpMcpBridge) and `chuk_gym_core`
(for the env) importable — i.e. the geocoder venv with chuk-gym-core/src on PYTHONPATH.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from chuk_gym_core.schemas.config import DifficultyLevel

from chuk_fleet_envs import GAZETTEER, GeocoderEnv
from chuk_fleet_envs.geocoder import _haversine_km, _top_latlon
from chuk_fleet_envs.real_bridge import NoLiveBridge
from chuk_fleet_harness import FilePinStore, FleetHarness, HttpMcpBridge, fleet_url

PORT = 8771
PIN_PATH = "/tmp/chuk_geocoder_pin.json"
ENV_VERSION = "geocoder.v1"


def start_geocoder_server(port: int) -> subprocess.Popen:
    exe = shutil.which("chuk-mcp-geocoder") or str(Path(sys.prefix) / "bin" / "chuk-mcp-geocoder")
    proc = subprocess.Popen(
        [exe, "--host", "localhost", "--port", str(port), "http"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    end = time.monotonic() + 25
    while time.monotonic() < end:
        try:
            with socket.create_connection(("localhost", port), timeout=1):
                return proc
        except OSError:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("geocoder server did not start")


async def capture() -> None:
    Path(PIN_PATH).unlink(missing_ok=True)
    bridge = HttpMcpBridge(fleet_url("localhost", PORT))     # the ONE generic client (D13)
    fleet = FleetHarness(
        servers=("geocoder",), bridge=bridge,
        pin_store=FilePinStore(PIN_PATH), env_version=ENV_VERSION,
    )
    print("Phase 1 — CAPTURE (live geocoder over streamable-HTTP /mcp, pinned):")
    for place, gt in GAZETTEER.items():
        fleet.pin_open(seed=0)
        # EXACTLY the args the env uses ({"query": place}) so the pin keys match at score time
        resp = json.loads(await fleet.call("geocode", {"query": place}))
        r = (resp.get("results") or [{}])[0]
        if "lat" in r:
            d = _haversine_km((r["lat"], r["lon"]), gt)
            print(f"  {place:<24} live=({r['lat']:.4f},{r['lon']:.4f})  ref={gt}  Δ={d:.2f}km")
        else:
            print(f"  {place:<24} NO RESULT")
    print(f"  live_calls={bridge.live_calls} (pinned to {PIN_PATH})\n")


async def score() -> None:
    scored_fleet = FleetHarness(
        servers=("geocoder",), bridge=NoLiveBridge(),        # any live attempt -> RuntimeError
        pin_store=FilePinStore(PIN_PATH), env_version=ENV_VERSION,
    )
    env = GeocoderEnv(fleet=scored_fleet, tol_km=5.0, env_version=ENV_VERSION)
    print("Phase 2 — SCORE (pin only; live attempts are fatal):")
    for seed in (42, 7, 1):
        obs, _ = await env.reset(seed=seed, difficulty=DifficultyLevel.MEDIUM)
        place = obs["prompt"].split(" of ", 1)[1].split(".")[0]
        obs, _, _, _, _ = await env.step(f"geocode {place}")  # served from pin
        latlon = _top_latlon(obs["last_tool"])
        obs, reward, term, _, info = await env.step(f"answer {latlon[0]} {latlon[1]}")
        assert term
        print(f"  seed={seed:<3} {place:<24} reward={reward:.3f}  outcome={info['outcome']:.3f}  (GT = pinned tool answer)")
    print(f"  NoLiveBridge.live_calls={NoLiveBridge.live_calls}  (0 = scored rollout never went live ✓)")


async def main() -> None:
    proc = start_geocoder_server(PORT)
    try:
        await capture()
        await score()
    finally:
        proc.terminate()
    print("\nReal fleet wired via ONE streamable-HTTP MCP client (D13); captured once, pinned; "
          "scored rollouts reproduce from the pin (D2).")


if __name__ == "__main__":
    asyncio.run(main())
