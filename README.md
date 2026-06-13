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

# Live geocoder over the REAL MCP transport (D13): auto-starts chuk-mcp-geocoder
# (streamable-HTTP /mcp), captures via the generic HttpMcpBridge, pins, scores against
# the pin. Needs both `mcp` and chuk_gym_core importable -> use the geocoder venv:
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
| `HttpMcpBridge` — ONE generic streamable-HTTP MCP client (D13) | **real, verified e2e** against the live geocoder server |
| `FilePinStore` / `InMemoryPinStore` | real stubs for `chuk-artifacts` |
| `Fake*Bridge` / `NoLiveBridge` | test doubles (offline demos) |
| `PhysicsEnv` — independent analytic GT (pendulum) | **real, runs** (D12) |
| `SolverEnv` — independent GT (assignment), graded difficulty | **real, runs** (D14) |
| `chuk_rl` minimal GRPO loop + post-hoc instrumented tap | **real, runs** (stub policy) |

```bash
# P0 loop — GRPO learns to drive the tool, then flattens (tool-fidelity GT, D12):
PYTHONPATH=.:"$GYM/src" "$GYM/.venv/bin/python" train_demo.py
# P1 — independent analytic GT: catches a faithful report of a wrong tool; graded reward:
PYTHONPATH=.:"$GYM/src" "$GYM/.venv/bin/python" physics_demo.py
# P1 — graded difficulty (D14): greedy's optimality gap grows with n, so curriculum has
# something to climb (unlike the pendulum's fixed 1-bit task):
PYTHONPATH=.:"$GYM/src" "$GYM/.venv/bin/python" solver_demo.py
# P1 — curriculum: difficulty ratchets EASY->VERY_HARD with competence (not a plateau):
PYTHONPATH=.:"$GYM/src" "$GYM/.venv/bin/python" curriculum_demo.py
```

## Status: P0 complete, P1 begun

harness ✓ · `MCPToolEnv` ✓ · `GeocoderEnv` (ported, live-captured, tool-fidelity GT) ✓ ·
GRPO loop + instrumented tap ✓ · `PhysicsEnv` (first **independent-GT** env, graded reward) ✓.

Two reward regimes now exist and behave as D12 predicts: geocoder (tool-fidelity) flattens
once competent; physics (independent analytic GT) catches faithful-but-wrong answers and
gives graded partial credit.

## Next (ratified §7 order)

1. ~~`git init`~~ ✓ — repo now under version control.
2. ~~Graded task distribution (D14)~~ ✓ — `SolverEnv` (assignment, optimality-gap reward;
   greedy's gap grows with n).
3. ~~Wire `CurriculumScheduler` over `SolverEnv`~~ ✓ — `chuk_rl.train_with_curriculum`
   (generic via a collect_fn); demo ratchets EASY→VERY_HARD as solve-rate crosses 0.8.
   Note: gym-core's `PerformanceBasedProgression` advances on *cumulative* solve-rate (sluggish);
   a windowed variant would be more responsive.
4. ~~D13 MCP-client refactor~~ ✓ — verified the fleet serves **Streamable HTTP at `/mcp`**;
   `HttpMcpBridge` (one `mcp.ClientSession`, streamable-HTTP) replaces the bespoke bridges,
   round-tripped end-to-end against the live geocoder server with the pin intact.

All four ratified §7 items done. Open next:
- More envs: dem/tides (pinned-reference), her/maritime (record-set F1) as four-hook subclasses.
- Multi-server routing in the harness (server→URL map) for envs that call >1 fleet server.
- Optional: windowed-advancement curriculum (gym-core advances on cumulative solve-rate today).
- `chuk-artifacts`-backed pin store (replace the in-memory/file stubs).
