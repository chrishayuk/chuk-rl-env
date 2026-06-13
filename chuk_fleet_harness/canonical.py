"""Content-addressing for the pinned tool-response cache (D2/D5/D8).

The reward-determinism contract is: a reward is a pure function of
``(task, seed, pinned snapshot, env_version)``. The pin key below is the
mechanism — every tool response is addressed by the canonicalised request
*plus* ``env_version``, so editing ground truth (a gazetteer, a tolerance) or
the env module bumps ``env_version`` and the cache correctly misses instead of
silently serving a reward computed under the old verifier (the standing D8 fix).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json(value: Any) -> str:
    """Stable serialisation: sorted keys, tight separators, unicode preserved.

    Dict ordering is normalised so ``{"a":1,"b":2}`` and ``{"b":2,"a":1}`` hash
    identically. Note the sharp edge we are *not* papering over: numbers are
    serialised by Python's ``json`` (repr-based), so ``51.8959`` is stable but
    ``"51.8959"`` (str) and ``51.8959`` (float) are deliberately *different*
    requests with different keys. Normalise upstream if that matters for an env.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def request_key(*, name: str, arguments: dict[str, Any], env_version: str) -> str:
    """SHA256 over the canonicalised (tool name, arguments, env_version)."""
    payload = canonical_json(
        {"name": name, "arguments": arguments, "env_version": env_version}
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
