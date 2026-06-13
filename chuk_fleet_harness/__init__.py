"""chuk-fleet-harness — direct HTTP-MCP client to the fleet bridge + the
content-address-and-pin that makes a scored rollout reproducible (spec §3.2, D2/D5/D8).

Skeleton status: pinning logic is real; the fleet bridge is faked
(``FakeFleetBridge``) and the store is in-memory (``InMemoryPinStore``). Swap in
``HttpMcpBridge`` + a chuk-artifacts-backed store for the real thing.
"""

from .bridge import FakeFleetBridge, FleetBridge, HttpMcpBridge, fleet_url
from .canonical import canonical_json, request_key
from .harness import FleetHarness, SnapshotVersion
from .pin_store import FilePinStore, InMemoryPinStore, PinStore

__all__ = [
    "FleetHarness",
    "SnapshotVersion",
    "FleetBridge",
    "FakeFleetBridge",
    "HttpMcpBridge",
    "fleet_url",
    "PinStore",
    "InMemoryPinStore",
    "FilePinStore",
    "canonical_json",
    "request_key",
]
