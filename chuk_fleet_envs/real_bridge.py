"""Test-double bridge for the fleet (D13).

`RealGeocoderBridge` (a bespoke in-process client to the geocoder core) was DELETED in the
D13 refactor: the fleet servers all speak Streamable HTTP at `/mcp`, so one generic
`chuk_fleet_harness.HttpMcpBridge` (an `mcp.ClientSession` over streamable-HTTP) replaces
every per-server bridge — a server is now just a URL, not a class. To capture live fleet
data, point an `HttpMcpBridge(fleet_url(host, port))` at a running server (see
`capture_then_score_demo.py`).

`NoLiveBridge` stays: it's a generic, env-agnostic guard for proving a scored rollout never
goes live (any call raises), independent of which fleet server an env uses.
"""

from __future__ import annotations

from typing import Any


class NoLiveBridge:
    """A bridge that refuses to go live. Inject into a scored rollout to PROVE the pin is
    complete: any pin miss raises instead of silently hitting the wire (D2)."""

    live_calls = 0

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        raise RuntimeError(
            f"scored rollout attempted a live call ({name} {arguments!r}) — "
            "pin miss; this violates D2 (capture offline, then train against the pin)."
        )
