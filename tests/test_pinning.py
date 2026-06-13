"""Pinning contract tests (D2/D5/D8). Runs under pytest, or standalone:

    python tests/test_pinning.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Allow `python tests/test_pinning.py` from anywhere by putting the repo root
# (this file's parent's parent) on the path. Harmless under pytest.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chuk_fleet_harness import FakeFleetBridge, FleetHarness, InMemoryPinStore, request_key


def test_request_key_is_order_invariant_but_version_sensitive() -> None:
    a = request_key(name="geocode", arguments={"q": "X", "k": 1}, env_version="v1")
    b = request_key(name="geocode", arguments={"k": 1, "q": "X"}, env_version="v1")
    c = request_key(name="geocode", arguments={"q": "X", "k": 1}, env_version="v2")
    assert a == b, "arg dict ordering must not change the key"
    assert a != c, "env_version must be part of the key (D8)"


def test_replay_does_not_hit_the_wire() -> None:
    async def run() -> None:
        bridge = FakeFleetBridge()
        h = FleetHarness(servers=("geocoder",), bridge=bridge, env_version="v1")
        h.pin_open(seed=7)
        first = await h.call("geocode", {"q": "Maldon, Essex"})
        assert bridge.live_calls == 1
        h.pin_open(seed=7)
        again = await h.call("geocode", {"q": "Maldon, Essex"})
        assert bridge.live_calls == 1, "replay must read the pin, not the bridge"
        assert first == again

    asyncio.run(run())


def test_env_version_bump_invalidates_pin() -> None:
    async def run() -> None:
        bridge = FakeFleetBridge()
        store = InMemoryPinStore()
        h1 = FleetHarness(servers=("geocoder",), bridge=bridge, pin_store=store, env_version="v1")
        h1.pin_open(seed=1)
        await h1.call("geocode", {"q": "X"})
        h2 = FleetHarness(servers=("geocoder",), bridge=bridge, pin_store=store, env_version="v2")
        h2.pin_open(seed=1)
        await h2.call("geocode", {"q": "X"})
        assert bridge.live_calls == 2

    asyncio.run(run())


def test_live_mode_is_not_reproducible() -> None:
    async def run() -> None:
        h = FleetHarness(servers=("geocoder",), bridge=FakeFleetBridge(), mode="live")
        h.pin_open(seed=1)
        await h.call("geocode", {"q": "X"})
        assert h.reproducible is False

    asyncio.run(run())


def test_call_before_pin_open_raises() -> None:
    async def run() -> None:
        h = FleetHarness(servers=("geocoder",))
        raised = False
        try:
            await h.call("geocode", {"q": "X"})
        except RuntimeError:
            raised = True
        assert raised, "call() before pin_open() must raise"

    asyncio.run(run())


if __name__ == "__main__":
    test_request_key_is_order_invariant_but_version_sensitive()
    test_replay_does_not_hit_the_wire()
    test_env_version_bump_invalidates_pin()
    test_live_mode_is_not_reproducible()
    test_call_before_pin_open_raises()
    print("ok — 5 passed")
