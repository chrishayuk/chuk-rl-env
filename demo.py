"""Runnable proof of the chuk-fleet-harness D2/D5/D8 contract.

    python demo.py

Demonstrates, with assertions:
  1. First run of a seed misses the pin and hits the (fake) bridge.
  2. Replay of the same seed hits the pin — the wire is never touched again,
     and responses are byte-identical (reproducibility, D2).
  3. Bumping env_version invalidates the pin (the D8 fix: verifier/ground-truth
     version is in the key, so editing a gazetteer or tolerance correctly misses).
  4. `live` mode bypasses the pin and stamps the episode non-reproducible.
"""

from __future__ import annotations

import asyncio

from chuk_fleet_harness import FakeFleetBridge, FleetHarness, InMemoryPinStore, canonical_json


async def episode(harness: FleetHarness, seed: int) -> list[object]:
    """A tiny two-call rollout: geocode, then a reverse lookup."""
    snap = harness.pin_open(seed)
    r1 = await harness.call("geocode", {"q": "Colchester, Essex"})
    r2 = await harness.call("reverse_geocode", {"lat": 51.8959, "lon": 0.8919})
    return [snap.id, harness.snapshot_version, r1, r2]


async def main() -> None:
    bridge = FakeFleetBridge()
    store = InMemoryPinStore()

    # 1 + 2: first run pins; replay reads the pin without a wire hit.
    h = FleetHarness(servers=("geocoder",), bridge=bridge, pin_store=store, env_version="v1")
    first = await episode(h, seed=42)
    assert bridge.live_calls == 2, "first run should hit the bridge twice"
    print(f"[1] first run  : live_calls={bridge.live_calls}  snapshot={first[1]}")

    replay = await episode(h, seed=42)
    assert bridge.live_calls == 2, "replay must NOT hit the bridge (D2)"
    assert canonical_json(first[2:]) == canonical_json(replay[2:]), "replay must be byte-identical"
    assert first[1] == replay[1], "snapshot_version must be stable across replay"
    print(f"[2] replay     : live_calls={bridge.live_calls} (unchanged) — byte-identical ✓")

    # 3: bump env_version -> same requests, new key -> cache misses again (D8).
    h2 = FleetHarness(servers=("geocoder",), bridge=bridge, pin_store=store, env_version="v2")
    await episode(h2, seed=42)
    assert bridge.live_calls == 4, "env_version bump must invalidate the pin (D8)"
    print(f"[3] env_version: bumped v1->v2 -> live_calls={bridge.live_calls} (re-fetched) ✓")

    # 4: live mode bypasses the pin and is flagged non-reproducible.
    live_bridge = FakeFleetBridge()
    hl = FleetHarness(servers=("geocoder",), bridge=live_bridge, env_version="v1", mode="live")
    hl.pin_open(seed=42)
    await hl.call("geocode", {"q": "Colchester, Essex"})
    await hl.call("geocode", {"q": "Colchester, Essex"})  # identical request, still hits wire
    assert live_bridge.live_calls == 2, "live mode must not pin"
    assert hl.reproducible is False, "live mode must stamp non-reproducible"
    print(f"[4] live mode  : live_calls={live_bridge.live_calls} (no pin)  reproducible={hl.reproducible} ✓")

    print("\nAll D2/D5/D8 properties hold. chuk-fleet-harness skeleton is live.")


if __name__ == "__main__":
    asyncio.run(main())
