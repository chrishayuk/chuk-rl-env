# chuk-rl-env

Grounded, reproducible RL environments on the **chuk stack** — built for interpretability
research and consumer-hardware RL, owned end to end and instrumentable at every step.

The differentiated bet (see [docs/DESIGN.md](docs/DESIGN.md)): the chuk **fleet** of MCP
servers (geocoder, solver, physics, dem, tides, her, maritime-archives, stac, ocean-drift)
becomes a set of environments whose rewards are **verifiable against real data**, not a
judge model. The trainer is a minimal, transparent GRPO loop — not a prime-rl reimplementation
— so the LARQL instrumentation can watch the residual stream mid-rollout. We adopt the
*design* of the open RL-env ecosystem (verifiers/prime-rl: dataset + harness + rubric, async
off-policy, pinned reproducible envs) but own the *spine*.

## Architecture

```
chuk-gym-core env  ──►  rollout loop  ──►  reward (rubric)  ──►  curriculum  ──►  trainer step
  (dataset+harness     (chuk_rl,           (grounded            (chuk-gym-core    (chuk_rl:
   +rubric)             instrumented)       comparators)         scheduler)        GRPO)
                            │
                            ├─ tool calls ─► chuk_fleet_harness ─► fleet bridge (Streamable-HTTP /mcp, pinned)
                            └─ code exec  ─► chuk-sandbox (native backend; not yet built)
```

Two reward **regimes** (see [docs/DECISIONS.md](docs/DECISIONS.md) D12):
- **tool-fidelity GT** — reward = match the pinned tool answer (trains "drive the tool and
  report faithfully"; `GeocoderEnv`). A faithful report of a *wrong* tool still scores ~1.0.
- **independent GT** — reward vs a verifier independent of the tool (analytic answer, exact
  optimum). A wrong tool is *caught*. `PhysicsEnv` (analytic), `SolverEnv` (optimal cost).

## Layout

```
chuk_fleet_harness/   the pin: content-address-and-pin over a generic MCP client (D2/D5/D8/D13)
  harness.py          FleetHarness — pin_open / call(name,args); reproducible replay
  canonical.py        sha256(name, canonical(args), env_version) keying
  bridge.py           HttpMcpBridge (ONE generic mcp.ClientSession, streamable-HTTP) + fakes
  pin_store.py        InMemoryPinStore / FilePinStore (stubs for chuk-artifacts)
chuk_fleet_envs/      the envs (MCPToolEnv = sibling of chuk-gym-core ReasoningEnv, D11)
  base.py             MCPToolEnv: action ∈ {ToolCall, Answer}; owns the grounded rubric
  geocoder.py         GeocoderEnv  — tool-fidelity GT
  physics.py          PhysicsEnv   — independent analytic GT (pendulum)
  solver.py           SolverEnv    — independent GT (assignment), graded difficulty
chuk_rl/              the trainer (scoped: own the learning loop, not the serving path, D10)
  policy.py           StubPolicy (stand-in for an LLM) + Rollout
  grpo.py             rollout collection + group-relative advantages
  curriculum.py       train_with_curriculum (generic over env via a collect_fn)
  instrument.py       post-hoc instrumented tap over pinned rollouts (byte-identical, D2/D10)
demo.py, *_demo.py    runnable end-to-end demos (see Quickstart)
docs/                 DESIGN.md (architecture), DECISIONS.md (D1–D14 log),
                      spec-v1.0.md (frozen design-conversation record — history, not canonical)
```

A new fleet env is **four hooks** on `MCPToolEnv`: `_make_task`, `_resolve_reference`
(its ground truth), `_score` (its comparator), `_parse_answer`. The base owns the loop,
the tool budget, the rubric, the `VerificationResult`, and the instrumented tap.

## The pin (reproducibility)

```python
call_tool(name, args):
    key = sha256(name, canonical(args), env_version)
    if key in pinned_cache: return pinned_cache[key]   # reproducible replay (D2)
    resp = fleet.call(name, args)                       # live MCP to the fleet (capture only)
    pinned_cache[key] = resp                            # content-addressed pin
    return resp
```

A scored rollout reads the pin, never the live service — replay is byte-identical, even
across providers. `env_version` is in the key, so editing ground truth (a gazetteer, a
tolerance) misses the cache instead of serving a stale reward. Live data (e.g. Nominatim) is
captured **once, offline, rate-limited**, then trained against the pin. `live` mode bypasses
the pin and is flagged non-reproducible.

## Quickstart

Two interpreters: the chuk-gym-core venv runs everything except the live-capture demo; the
geocoder venv (which has the `mcp` SDK) runs the live one.

```bash
GYM=../chuk-gym/chuk-gym-core
GEO=../mcp-servers/chuk-mcp-geocoder

# pin contract — stdlib only:
python3 demo.py && python3 -m pytest -q tests/

# envs + GRPO loop (need chuk_gym_core + pydantic):
PYTHONPATH=.:"$GYM/src" "$GYM/.venv/bin/python" geocoder_demo.py    # tool-fidelity GT
PYTHONPATH=.:"$GYM/src" "$GYM/.venv/bin/python" physics_demo.py     # independent analytic GT (D12)
PYTHONPATH=.:"$GYM/src" "$GYM/.venv/bin/python" solver_demo.py      # graded difficulty (D14)
PYTHONPATH=.:"$GYM/src" "$GYM/.venv/bin/python" train_demo.py       # GRPO: learns, then flattens
PYTHONPATH=.:"$GYM/src" "$GYM/.venv/bin/python" curriculum_demo.py  # difficulty ratchets with skill
PYTHONPATH=.:"$GYM/src" "$GYM/.venv/bin/python" llm_policy_demo.py  # real text policy (mock); parseability/tool-use metrics

# live fleet over the REAL MCP transport (auto-starts chuk-mcp-geocoder; one-time live Nominatim):
PYTHONPATH=.:"$GYM/src" "$GEO/.venv/bin/python" capture_then_score_demo.py
```

## Status

P0 + the P1 spine are built, run, and verified end to end:

| Component | State |
|---|---|
| `chuk_fleet_harness` pin (canonical key, env_version, file/memory store) | real, tested |
| `HttpMcpBridge` — one generic streamable-HTTP `mcp.ClientSession` (D13) | real, verified e2e vs live server |
| `MCPToolEnv` (D11) + `GeocoderEnv` / `PhysicsEnv` / `SolverEnv` | real, on chuk-gym-core 0.1.1 |
| `chuk_rl` GRPO loop + curriculum + post-hoc instrumented tap | real (stub policy) |
| `chuk-sandbox` (code-exec backend), dem/tides/her/maritime envs | not yet built |

Empirically demonstrated: tool-fidelity GT flattens once competent (`train_demo`); independent
GT catches a faithful-but-wrong tool and grades near-misses (`physics_demo`); a real difficulty
axis keeps the gradient alive and curriculum ratchets EASY→VERY_HARD (`solver_demo`,
`curriculum_demo`); the instrumented tap stays byte-identical across difficulty changes.

## Working discipline

Every external interface (verifiers, chuk-gym-core, the `mcp` SDK, the fleet servers) was
pinned to the **installed wheel / running server**, not documentation — doc inference was
wrong several times in different directions; reading the source/transport settled each.
See [docs/DECISIONS.md](docs/DECISIONS.md) D9.

## Next — the milestone, then breadth

Everything above is proven against a `StubPolicy` (a learnable Bernoulli), which has **no
residual stream**. The stated objective — watching a real model learn tool-use — is unmet
until a transformer is in the loop. So the next move is **vertical, not horizontal**:

1. **A real model in the loop.** This forks:
   - **A — text policy (machinery built, mock-proven).** `chuk_rl.LLMPolicy` (`chuk-llm`-backed)
     drives the envs through an action grammar with **parseability-rate and tool-use-rate as
     first-class metrics** (`llm_policy_demo.py`). The open step is a real-model run —
     `chuk_llm_policy(provider=…, model=…)` — to get an actual model's parseability/tool-use
     rates (does a real LLM emit parseable tool calls here at all?). Needs API keys/cost.
   - **B — instrument real activations (blocked).** Watching the residual stream needs a
     **local-weights** stack (torch/transformers/Gemma-3-4B/hardware — none present) *and* the
     **LARQL instrumented forward** (not in this workspace). Gate: locate the LARQL forward hook.
     This is the result the stack exists to produce; nothing built so far substitutes for it.
2. **Re-check replay determinism at the *model forward* boundary** before trusting any
   instrumented readout. The pin's byte-identical guarantee covered *tool responses* (D2); with
   a real model, exact replay now also depends on a deterministic forward — sampling seed,
   kernel nondeterminism, batching. This is the cross-backend determinism concern resurfacing at
   the model edge, and it's the most likely thing to quietly break "the tap reproduces the rollout."

Only after that, breadth/infra:
- More envs (four hooks each): dem/tides (pinned-reference), her/maritime (record-set F1).
- Multi-server routing in the harness (server→URL map) for envs calling >1 fleet server.
- `chuk-artifacts`-backed pin store (replace the in-memory/file stubs).
- A windowed-advancement curriculum (gym-core advances on cumulative solve-rate — sluggish).
- `chuk-sandbox` if/when a code-exec env is added.
