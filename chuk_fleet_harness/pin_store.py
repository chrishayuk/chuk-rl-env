"""Pinned-cache storage (D2/D5).

``InMemoryPinStore`` is a stub standing in for ``chuk-artifacts`` +
``chuk-tool-processor``'s SHA256 idempotency. The interface is what the real
backend must honour; the in-memory impl is what makes the skeleton runnable and
is exactly what the pinning *logic* (the part we actually want to prove) needs.
"""

from __future__ import annotations

import hashlib
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class PinStore(Protocol):
    """Content-addressed store. Real impl: chuk-artifacts (session/shared scopes)."""

    def get(self, key: str) -> Any | None: ...
    def put(self, key: str, value: Any, *, scope: str | None = None) -> None: ...
    def manifest_hash(self, scope: str) -> str: ...


class InMemoryPinStore:
    """Process-local content-addressed store with per-episode scope tracking."""

    def __init__(self) -> None:
        self._data: dict[str, Any] = {}
        self._scopes: dict[str, set[str]] = {}

    def get(self, key: str) -> Any | None:
        return self._data.get(key)

    def put(self, key: str, value: Any, *, scope: str | None = None) -> None:
        # Content-addressed: a key always maps to the same value, so re-pinning
        # is idempotent. Scope membership records which keys belong to an episode
        # so its snapshot_version (manifest hash) is well-defined.
        self._data[key] = value
        if scope is not None:
            self._scopes.setdefault(scope, set()).add(key)

    def manifest_hash(self, scope: str) -> str:
        """snapshot_version = hash over the set of keys pinned for this episode."""
        keys = "|".join(sorted(self._scopes.get(scope, set())))
        return hashlib.sha256(keys.encode("utf-8")).hexdigest()[:16]


class FilePinStore:
    """JSON-file-backed content-addressed store (closer stand-in for chuk-artifacts).

    Persists across processes, so a deliberate *capture pass* can pin live responses
    once and later scored rollouts replay from the file without touching the wire
    (D2). Same interface as InMemoryPinStore.
    """

    def __init__(self, path: str) -> None:
        from pathlib import Path

        self.path = Path(path)
        self._data: dict[str, Any] = {}
        self._scopes: dict[str, set[str]] = {}
        if self.path.exists():
            blob = __import__("json").loads(self.path.read_text())
            self._data = blob.get("data", {})
            self._scopes = {k: set(v) for k, v in blob.get("scopes", {}).items()}

    def _flush(self) -> None:
        import json

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {"data": self._data, "scopes": {k: sorted(v) for k, v in self._scopes.items()}}
            )
        )

    def get(self, key: str) -> Any | None:
        return self._data.get(key)

    def put(self, key: str, value: Any, *, scope: str | None = None) -> None:
        self._data[key] = value
        if scope is not None:
            self._scopes.setdefault(scope, set()).add(key)
        self._flush()

    def manifest_hash(self, scope: str) -> str:
        keys = "|".join(sorted(self._scopes.get(scope, set())))
        return hashlib.sha256(keys.encode("utf-8")).hexdigest()[:16]
