# chuk-rl-env

Grounded RL environments on the chuk stack (spec v0.8). Two packages so far:

- **`chuk_fleet_harness`** — a direct HTTP-MCP client to the fleet bridge with the
  **content-address-and-pin** in the tool-call path; the mechanism behind reproducible,
  data-grounded rewards (D2/D5/D8).
- **`chuk_fleet_envs`** — **`MCPToolEnv`** (a sibling base to chuk-gym-core's
  `ReasoningEnv` for tool-use, D11) + **`GeocoderEnv`** (first grounded env, ported onto it).

```
# the pinning contract (chuk_fleet_harness)
call_tool(name, args):
    key = sha256(name, canonical(args), env_version)
    if key in pinned_cache: return pinned_cache[key]   # reproducible replay (D2)
    resp = fleet.call(name, args)                       # live HTTP-MCP to the bridge
    pinned_cache[key] = resp                            # content-addressed pin
    return resp
```

A scored rollout reads the pin, never the live service, so replay is byte-identical.
`env_version` is in the key, so editing ground truth misses the cache instead of serving
a stale reward (D8). `live` mode bypasses the pin and is flagged non-reproducible.

`MCPToolEnv` models `action ∈ {ToolCall, Answer}` natively and owns the grounded rubric
(`reward = max(0, outcome − tool_budget)`, emitted as a real `VerificationResult`). A fleet
env supplies four hooks: `_make_task`, `_resolve_reference`, `_score`, `_parse_answer`.
For `GeocoderEnv`, **ground truth = the pinned tool answer** (option 1): the env trains
"drive the tool and report faithfully," so the gazetteer is the task distribution, not the
scoring oracle.

## Run it

```bash
# harness pinning contract (stdlib only):
python3 demo.py
python3 -m pytest -q tests/

# GeocoderEnv on MCPToolEnv (needs chuk_gym_core + pydantic):
GYM=../chuk-gym/chuk-gym-core
PYTHONPATH=. "$GYM/.venv/bin/python" geocoder_demo.py

# Live geocoder, D2-correct (capture offline once -> pin -> score against pin;
# fires a few rate-limited Nominatim calls in the capture phase):
GEO=../mcp-servers/chuk-mcp-geocoder
PYTHONPATH=.:"$GYM/src" "$GEO/.venv/bin/python" capture_then_score_demo.py
```

`capture_then_score_demo.py` captures live Nominatim responses once (1 req/s + real
User-Agent, enforced by the geocoder core), pins them, then scores with a `NoLiveBridge`
that raises on any live attempt — proving the scored rollout reads only the pin (D2).

## Status

| Piece | State |
|---|---|
| Pinning logic (`harness.py`, `canonical.py`) | **real, tested** |
| `MCPToolEnv` + `GeocoderEnv` | **real, runs** on chuk-gym-core 0.1.1 |
| `RealGeocoderBridge` → live chuk-mcp-geocoder | **real** (capture pass only) |
| `FilePinStore` / `InMemoryPinStore` | real stubs for `chuk-artifacts` |
| `FakeGeocoderBridge` / `NoLiveBridge` | test/demo bridges |
| `HttpMcpBridge` (generic MCP-over-HTTP) | shape only |
| `PhysicsEnv` — independent analytic GT (pendulum) | **real, runs** (D12) |
| `chuk_rl` minimal GRPO loop + post-hoc instrumented tap | **real, runs** (stub policy) |

```bash
# P0 loop — GRPO learns to drive the tool, then flattens (tool-fidelity GT, D12):
PYTHONPATH=.:"$GYM/src" "$GYM/.venv/bin/python" train_demo.py
# P1 — independent analytic GT: catches a faithful report of a wrong tool; graded reward:
PYTHONPATH=.:"$GYM/src" "$GYM/.venv/bin/python" physics_demo.py
```

## Status: P0 complete, P1 begun

harness ✓ · `MCPToolEnv` ✓ · `GeocoderEnv` (ported, live-captured, tool-fidelity GT) ✓ ·
GRPO loop + instrumented tap ✓ · `PhysicsEnv` (first **independent-GT** env, graded reward) ✓.

Two reward regimes now exist and behave as D12 predicts: geocoder (tool-fidelity) flattens
once competent; physics (independent analytic GT) catches faithful-but-wrong answers and
gives graded partial credit.

## Next

- More independent-GT envs (solver: exact constraint check; dem/tides: pinned reference) as
  four-hook `MCPToolEnv` subclasses.
- Wire `CurriculumScheduler` (gym-core) into the loop — the lever that sustains the gradient
  past fixed-difficulty plateau.
- Promote the fake bridges to real fleet clients (geocoder done; physics via the same pattern).
- This dir is **not a git repo** — `git init` for a real fallback on future deletions.
