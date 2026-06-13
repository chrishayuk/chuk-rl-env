"""Transport to the HTTP-MCP fleet bridge (D5, revised).

On the chuk spine ``chuk-fleet-harness`` is a *direct HTTP-MCP client* to the
fleet bridge (the WebMCP proxy presenting N fleet servers as one endpoint) — no
stdio hop (that only reappears in the verifiers-interop adapter, §4). This module
defines the client contract and a deterministic fake for tests/demo. The real
``HttpMcpBridge`` is sketched so its shape is documented, not implemented (no live
bridge available in the skeleton).
"""

from __future__ import annotations

from typing import Any, Protocol


class FleetBridge(Protocol):
    async def call(self, name: str, arguments: dict[str, Any]) -> Any: ...


class FakeFleetBridge:
    """Deterministic stand-in for the live bridge.

    Counts ``live_calls`` so a replay can be *proven* not to hit the wire — that
    is the whole reproducibility claim (D2) made observable.
    """

    def __init__(self, responses: dict[str, Any] | None = None) -> None:
        self._responses = responses or {}
        self.live_calls = 0

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:
        self.live_calls += 1
        if name in self._responses:
            return self._responses[name]
        salient = arguments.get("q") or arguments.get("query") or arguments.get("place")
        return {"tool": name, "args": arguments, "result": f"fake::{name}::{salient}"}


class HttpMcpBridge:
    """Real transport (shape only). Wraps an MCP client over the bridge's HTTP
    (streamable-HTTP / SSE) transport. Implement against the actual fleet bridge.
    """

    def __init__(self, base_url: str, *, auth: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.auth = auth

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:  # pragma: no cover
        raise NotImplementedError(
            "Wire up an MCP-over-HTTP client to the fleet bridge here "
            "(per-episode credentials; one endpoint, N servers)."
        )
