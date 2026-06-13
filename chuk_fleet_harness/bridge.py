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


def _result_text(result: Any) -> str:
    """Pull the JSON/text payload out of an mcp CallToolResult so envs parse it exactly
    as they parse the fakes. chuk fleet tools return a JSON string -> TextContent.text."""
    import json

    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if text is not None:
            return text
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        return json.dumps(structured)
    return json.dumps({"error": "empty tool result"})


# Fleet servers serve Streamable HTTP at /mcp (verified: chuk_mcp_server startup.py).
def fleet_url(host: str = "localhost", port: int = 8010) -> str:
    return f"http://{host}:{port}/mcp"


class HttpMcpBridge:
    """The ONE generic fleet client (D13): an `mcp.ClientSession` over the Streamable-HTTP
    transport to a server's `/mcp` endpoint. Nine fleet servers become config (a URL), not
    nine bridge classes. The pin (FleetHarness) wraps this, so it is only hit on capture /
    first-touch — hence a simple per-call connect (no persistent session) is fine; a
    persistent session is a perf option if the capture volume ever warrants it.

    `mcp` is imported lazily so chuk_fleet_harness stays importable without the SDK.
    """

    def __init__(self, url: str, *, headers: dict[str, str] | None = None, timeout: float = 30.0) -> None:
        self.url = url
        self.headers = headers
        self.timeout = timeout
        self.live_calls = 0

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        self.live_calls += 1
        async with streamablehttp_client(self.url, headers=self.headers, timeout=self.timeout) as (
            read,
            write,
            _get_session_id,
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(name, arguments or {})
        return _result_text(result)
