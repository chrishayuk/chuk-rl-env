# chuk-rl-env — design

How the system is shaped and why. The numbered decisions referenced here (D1–D14) are in
[DECISIONS.md](DECISIONS.md).

## Objective

An RL **environment + rollout** layer for **interpretability research and consumer-hardware
RL**, owned end to end and instrumentable at every step. The differentiator is not the trainer
(prime-rl/verl already solved scaled RL infra) but the **fleet as grounded environments**: the
chuk MCP servers expose capabilities whose rewards can be checked against real data, by
construction, with no judge model. Because the goal is to *watch* learning (the LARQL
layer-by-layer forward, activation routing, residual readouts), the loop must be transparent to
instrumentation — which a scale-out trainer is not. Hence: adopt the *design* of the open
ecosystem, own the *spine* (D6).

## The loop

```
env.reset(seed, difficulty) → (policy ↔ tool)* → env scores → advantage → update
                                   │
                                   └─ tool calls → chuk_fleet_harness (pinned) → fleet /mcp
```

Every arrow is chuk and inspectable. Determinism comes from `(env_id, seed, action-sequence,
env_version, pinned snapshot)`.

## Environment model

A fleet env is an `MCPToolEnv` (D11) — a sibling of chuk-gym-core's `ReasoningEnv` that models
tool use as a first-class action rather than fighting a string-answer base. It reuses
chuk-gym-core's `Problem` / `VerificationResult` / Gym-5-tuple / `CurriculumScheduler` unchanged.
The base owns the loop, the tool budget, the grounded rubric (`reward = max(0, outcome −
tool_budget)`, emitted as a real `VerificationResult`), and the instrumented tap. An env supplies
**four hooks**:

| Hook | Responsibility |
|---|---|
| `_make_task(seed, difficulty)` | the seeded `Problem` + task distribution |
| `_resolve_reference(problem)` | the **ground truth** for scoring (the env's choice — see regimes) |
| `_score(answer, reference)` | the comparator → `(outcome∈[0,1], ErrorType)` |
| `_parse_answer(payload)` | coerce the policy's answer into the comparator's form |

**Ground-truth regimes (D12)** are the central design axis:
- *tool-fidelity* — GT is the pinned tool answer (`GeocoderEnv`). Trains faithful tool use; weak
  as a training signal (collapses once competent).
- *independent* — GT is computed independently of the tool: an analytic answer (`PhysicsEnv`:
  `T=2π√(L/g)`) or an exact optimum (`SolverEnv`: brute-force assignment cost). A wrong tool is
  caught; near-misses graded.

A graded **difficulty axis** matters only if harder instances reintroduce *policy* error (D14):
`SolverEnv`'s greedy gap grows with `n`, so curriculum has something to climb; the pendulum's
exact 1-bit decision does not.

## Pinning & reproducibility

`chuk_fleet_harness` wraps a fleet client with a content-addressed pin (D2/D5/D8):
`key = sha256(name, canonical(args), env_version)`. A scored rollout reads the pin, never the
wire, so replay — and the instrumented tap — is byte-identical, even across providers/difficulty.
Live data is captured **once, offline, rate-limited** (the fleet servers enforce provider policy,
e.g. Nominatim's 1 req/s + User-Agent), pinned, then trained against. `env_version` in the key
means changing ground truth invalidates the cache rather than serving a stale reward.

**Caveat for the model-forward boundary.** The pin makes *tool responses* byte-identical on
replay — it does **not** make the model's forward deterministic. Today's `StubPolicy` has no
forward, so the instrumented tap is trivially exact. With a real model in the loop, exact replay
(and therefore any trustworthy instrumented readout) additionally requires a deterministic forward:
fixed sampling seed, batch-invariant kernels, controlled batching. Verify forward determinism the
moment a model is wired, before trusting the tap — this is the cross-backend determinism concern
(cf. D2) resurfacing at the model edge.

## Fleet transport (D13)

All fleet servers serve **Streamable HTTP at `/mcp`**. So the harness holds **one** generic
client — `HttpMcpBridge`, an `mcp.ClientSession` over streamable-HTTP — and a server is just a
URL, not a bespoke class. MCP lives only at the fleet network edge; the env↔harness seam and the
reward path stay in-process (D3).

## Trainer (D10)

`chuk_rl` is a minimal GRPO loop — own the *learning* loop (group-relative advantages + update),
not the *serving* path (vLLM weight-sync/throughput is the money pit; route to prime-rl via the
adapter if that scale is ever needed). The instrumented LARQL forward is a **separate post-hoc
tap** over selected pinned rollouts (a behavioural-baseline fraction + reward outliers, chosen
after rewards land), never in the gradient loop — free to be slow because replay is exact.

The shipped policy is a `StubPolicy` (a learnable Bernoulli decision) standing in for an LLM, so
the GRPO mechanics are proven end to end without a model. Swapping in Gemma-3-4B-class is the
remaining trainer work.

## Relationship to verifiers / prime-rl

Adopted as **design reference + one optional interop adapter**, not the runtime (D6/D7). A thin
`chuk-env → verifiers Environment` adapter (one file) keeps any env Hub-publishable and
prime-rl-trainable. Fleet-over-verifiers would need a stdio shim (`MCPToolConfig` is stdio-only);
the chuk spine uses streamable-HTTP directly and needs no shim.

## Phasing

- **P0 — done.** harness · `MCPToolEnv` · `GeocoderEnv` (live-captured) · GRPO loop + instrumented tap.
- **P1 — in progress.** independent-GT envs (`PhysicsEnv`, `SolverEnv`) · curriculum · the generic
  MCP client (D13). **The milestone that turns scaffold → instrument: a real model (Gemma-3-4B-class)
  in the loop on the existing envs, instrumenting real activations on the learning transient** —
  prioritised over breadth (everything so far is proven against a stub with no residual stream).
  Remaining breadth: dem/tides/her/maritime envs; the verifiers adapter; multi-server routing.
- **P2.** maritime/coastal-heritage agent pipelines; `chuk-sandbox` if a code-exec env is added.
- **P3.** lift the placement/routing into a shared core with LARQL tight-tier dispatch.

## Working discipline

Pin every external interface to the installed wheel / running server, not docs (D9). This is the
rule that repeatedly caught real errors across the build; it is non-negotiable for new envs and
new fleet integrations.
