"""Live bridge to the real chuk-mcp-geocoder core (Nominatim / OpenStreetMap).

USE ONLY IN A DELIBERATE CAPTURE PASS, never inside a scored rollout (D2). The
geocoder core already enforces OSM's usage policy — 1 request/second and a
descriptive `User-Agent` (`chuk-mcp-geocoder/0.1.0`) — so we don't add our own
throttle; we just call it and pin the results. Scored training then reads the pin.

`chuk_mcp_geocoder` is imported lazily so the rest of `chuk_fleet_envs` has no hard
dependency on the server package.
"""

from __future__ import annotations

import json
from typing import Any


class RealGeocoderBridge:
    def __init__(self) -> None:
        from chuk_mcp_geocoder.core.geocoder import Geocoder  # lazy, optional dep

        self._geo = Geocoder()
        self.live_calls = 0

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        self.live_calls += 1
        if name != "geocode":
            return json.dumps({"error": f"unknown tool {name!r}"})
        query = arguments.get("query") or ""
        items = await self._geo.geocode(query, limit=1)  # rate-limited + UA in the core
        return json.dumps(
            {
                "query": query,
                "results": [
                    {"lat": it.lat, "lon": it.lon, "display_name": it.display_name}
                    for it in items
                ],
                "count": len(items),
            }
        )


class NoLiveBridge:
    """A bridge that refuses to go live. Inject into a scored rollout to PROVE the
    pin is complete: any pin miss raises instead of silently hitting the wire."""

    live_calls = 0

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        raise RuntimeError(
            f"scored rollout attempted a live call ({name} {arguments!r}) — "
            "pin miss; this violates D2 (capture offline, then train against the pin)."
        )
