"""``FleetHarness`` — the first chuk-rl-env component (spec §3.2).

A direct HTTP-MCP client to the fleet bridge with the content-address-and-pin
wedged into the tool-call path. This is the entire D2/D5 contract:

    call_tool(name, args):
        key = sha256(name, canonical(args), env_version)
        if key in pinned_cache: return pinned_cache[key]   # reproducible replay
        resp = fleet.call(name, args)                       # live HTTP-MCP
        pinned_cache[key] = resp                            # content-addressed pin
        return resp

A scored rollout reads the pin, never the live service, so replaying an
``(episode, seed, action_seq)`` reproduces byte-identically. ``live`` mode
bypasses the pin for eval/exploration and stamps the episode non-reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from .bridge import FakeFleetBridge, FleetBridge
from .canonical import request_key
from .pin_store import InMemoryPinStore, PinStore

Mode = Literal["pinned", "live"]


@dataclass(frozen=True)
class SnapshotVersion:
    """Identifies the per-episode pinned cache. ``id`` is stable from inputs;
    ``manifest`` is the content hash over what actually got pinned (D2)."""

    seed: int
    env_version: str
    scope: str

    @property
    def id(self) -> str:
        return self.scope


class FleetHarness:
    def __init__(
        self,
        *,
        servers: tuple[str, ...],
        bridge: FleetBridge | None = None,
        pin_store: PinStore | None = None,
        env_version: str = "dev",
        mode: Mode = "pinned",
    ) -> None:
        self.servers = tuple(servers)
        self.bridge = bridge or FakeFleetBridge()
        self.store: PinStore = pin_store or InMemoryPinStore()
        self.env_version = env_version
        self.mode: Mode = mode
        # per-episode state
        self.call_count = 0
        self.reproducible = True
        self._scope: str | None = None

    def pin_open(self, seed: int) -> SnapshotVersion:
        """Open a per-episode pin scope; returns the episode's SnapshotVersion."""
        scope = request_key(
            name="__episode__",
            arguments={"seed": seed, "servers": list(self.servers)},
            env_version=self.env_version,
        )[:16]
        self._scope = scope
        self.call_count = 0
        self.reproducible = self.mode != "live"
        return SnapshotVersion(seed=seed, env_version=self.env_version, scope=scope)

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:
        """The pinned tool-call path. ``name`` is the fleet tool; routing to the
        right server is the bridge's job (one endpoint, N servers)."""
        if self._scope is None:
            raise RuntimeError("call() before pin_open(); open an episode first.")
        self.call_count += 1

        if self.mode == "live":
            self.reproducible = False
            return await self.bridge.call(name, arguments)

        key = request_key(name=name, arguments=arguments, env_version=self.env_version)
        hit = self.store.get(key)
        if hit is not None:
            return hit  # reproducible replay — no wire hit (D2)
        resp = await self.bridge.call(name, arguments)
        self.store.put(key, resp, scope=self._scope)
        return resp

    @property
    def snapshot_version(self) -> str:
        """Content hash over the episode's pinned set (manifest)."""
        return self.store.manifest_hash(self._scope) if self._scope else ""
