<!--
Archived in-repo copy of the frozen design spec (design-conversation record, v0.1 → v1.0).
This file is FROZEN — do not edit. Canonical, maintained docs:
  - docs/DECISIONS.md  (the D1–D14 log)
  - docs/DESIGN.md     (architecture / how it works)
Kept here because the dead-ends and how-the-reasoning-arrived are part of the value.
-->

# chuk RL Environment — Design Spec v1.0 (design phase closed)

> **Status at close.** The design phase is complete and the P0 + P1-spine is built, verified,
> and under version control. **Canonical record now lives in the repo:** `docs/DECISIONS.md`
> (the D1–D14 log) and `docs/DESIGN.md`, version-controlled beside the code. This file is frozen
> as the *design-conversation* record — how the reasoning arrived here — and should not be edited
> further; update the repo docs instead (one source of truth, per D8).
>
> **The one gap that converts scaffold → instrument:** everything is proven against a
> `StubPolicy` (a learnable Bernoulli), which has no residual stream. The stated objective —
> watching a real model learn tool-use — is unmet until **Gemma-3-4B-class is in the loop**. The
> high-value next step is vertical (real model on the existing geocoder/physics/solver envs, run
> the learning transient, instrument real activations), not more envs. When the model lands,
> re-check replay determinism at the *model forward* boundary (sampling seed / kernel / batching),
> since the byte-identical pin guarantee covered tool responses, not the forward.

---

## (historical) v0.11 — independent-GT proven; curriculum claim corrected

Status: draft for ratification. Author seat: Chris.

**Verification basis (D9).** All signatures here are read from installed wheels, never doc
prose: `verifiers 0.1.14`/`0.1.15.dev186` (interop only, §4) and **`chuk-gym-core 0.1.1`** —
whose real `ReasoningEnv` is the basis for §5 (correcting v0.6, which inferred a non-existent
`reward(trajectory)`/`Trajectory` API).

**Build status.**
- `chuk-fleet-harness` — **built, green.** D2/D5/D8 pinning proven end to end (first run pins;
  replay byte-identical; `env_version` bump re-fetches; `live` mode unpinned + `reproducible=False`).
- `MCPToolEnv` (the D11 tool-use base) — **built.** `action ∈ {ToolCall, Answer}` first-class,
  grounded rubric + real `VerificationResult` owned by the base, tool-budget tracking, reuses
  chuk-gym-core schemas + the Gym 5-tuple. A fleet env supplies four hooks: `_make_task`,
  `_resolve_reference`, `_score`, `_parse_answer`.
- `GeocoderEnv` — **ported to `MCPToolEnv`, runs.** D11 VALIDATED: the port is unambiguously
  cleaner (no zeroed knobs, no `success=True` abuse, rubric in one place). The `ReasoningEnv`
  version is retired (git history is the fallback the ratification promised).
- **Live geocoder proven, D2-correct.** `RealGeocoderBridge` captures live Nominatim once
  (1 req/s, real User-Agent, via the geocoder core) → `FilePinStore`; scoring runs through a
  `NoLiveBridge` that raises on any live attempt — `live_calls=0` in the scored pass.
- `chuk-rl` minimal GRPO loop + post-hoc instrumented tap — **built, runs** (stub policy):
  p(correct) 0.5→0.955, instrumented tap byte-identical every iteration.
- `PhysicsEnv` (pendulum, **independent analytic GT**, D12) — **built, runs.** Empirically shows
  the D12 contrast: a faithful report of a WRONG tool scores 0.0 (verifier catches it) and a 3%-off
  answer gets graded 0.400 — whereas geocoder's tool-fidelity GT would have scored the wrong tool
  1.0. Both envs are four-hook `MCPToolEnv` subclasses (D11 payoff confirmed).
- **P0 complete, P1 begun.** Two reward regimes now behave as D12 predicts.
- **Refactor pending (D13):** per-server bridges collapse into ONE `mcp` SDK client; `chuk-artifacts`
  pin store still stubbed.
- **NOT under version control yet** — see D11 note below.

**Decision taken in v0.8 (D11): tool-use envs get their own base (`MCPToolEnv`).** The geocoder
build proved tool-use *works* on `ReasoningEnv` but *fights it* — every fleet env would have to
zero four reward knobs, string-encode tool calls, and return `(True, 0.0, msg)` for intermediate
steps (abusing the success flag). Since the entire fleet is tool-use, that footgun would repeat
9+ times. See D11.

---

## 0. Direction, and why

**Decision: build on the chuk stack end to end.** verifiers/prime-rl are demoted from "the
spine" to "design reference + one interop adapter." `chuk-sandbox` becomes the native
code-exec backend rather than a product. The fleet harness simplifies.

**Why — the objective, stated honestly.** The adopt-verifiers case (v0.3–v0.5) optimised for
the fastest efficient path to a *trained frontier model*. That is not the objective here. The
objective is interpretability research, the fleet as grounded environments, and
consumer-hardware RL, in a stack owned end to end and fully instrumentable. For that,
**integration and control matter more than ecosystem leverage**, and chuk wins both:

- A chuk-native rollout loop hooks directly into the LARQL instrumentation — the manual
  layer-by-layer forward, activation routing, zone maps, the Markov-residual work — in ways
  prime-rl will not, because prime-rl is built to scale out frontier training, not to let you
  watch the residual stream mid-rollout. The research *is* the instrumentation; the trainer
  must be transparent to it.
- Two frictions from the last several revisions die on the chuk path:
  - **D7 dies.** The "no sandbox-provider seam in verifiers" problem is moot — chuk envs call
    `chuk-sandbox` natively, no impersonation, no gateway protocol to chase.
  - **The stdio hop dies.** `chuk-fleet-harness` was being shaped as a stdio MCP server only so
    verifiers' `MCPToolConfig.command` could launch it. Off verifiers, it is a direct
    HTTP-MCP client to the fleet bridge plus the content-address-and-pin — simpler than the
    skeleton it was about to become.

**The honest cost — the trainer.** prime-rl/verl have paid down the genuinely miserable parts
of RL infra: async off-policy correction, advantage estimation, reward normalisation, vLLM
weight sync, throughput. A chuk trainer that reinvents that at scale is a money pit with no
differentiation. So the trainer is **scoped to what the research needs, not to what prime-rl
does** (§3.5).

**The hedge.** One thin `chuk-env → verifiers Environment` adapter (≈ one file, §4) keeps the
door open to the Hub / prime-rl for any single env, so "owned stack" never means "locked out
of reach." Own the spine; keep the door open.

**What we keep from verifiers — the design, not the code.** env = dataset + harness + rubric;
async off-policy; pinned reproducible envs. Those were right in v0.2/v0.3 before verifiers was
on the radar; they are right whoever runs them.

---

## 1. Architecture — the chuk RL loop

```
chuk-gym-core env  ──►  rollout loop  ──►  reward (rubric)  ──►  replay/curriculum  ──►  trainer step
   (dataset +            (chuk-rl,           (grounded             (chuk-gym-core           (chuk-rl:
    harness +             instrumented)       comparators)          CurriculumScheduler)     GRPO/REINFORCE)
    rubric)                  │
                            ├─ tool calls ──► chuk-fleet-harness ──► HTTP fleet bridge (pinned)
                            └─ code exec  ──► chuk-sandbox (native backend, built as needed)
```

Everything is chuk and instrumentable at every arrow. The LARQL forward hooks sit inside the
rollout loop, so activation routing / zone-map / residual readouts are available per step
without leaving the stack.

---

## 2. Ratified design positions

**D1 — Flat-episodic default; branching is opt-in** (chuk loop supports it where the sandbox
backend can snapshot).

**D2 — Fleet bridged with a pinned, content-addressed cache.** Replay reads the snapshot,
never the live service. `live` mode flagged non-reproducible. Implemented in
`chuk-fleet-harness` (D5).

**D3 — Fleet tools pure within a scored rollout; state/KG reads are separate requests.**

**D5 (REVISED) — `chuk-fleet-harness` is a direct HTTP-MCP client to the fleet bridge plus the
content-address-and-pin.** No stdio hop on the chuk spine. (The stdio shim only reappears in
the verifiers-interop adapter, §4.)

**D6 (REVISED) — chuk stack is the spine; verifiers/prime-rl are design reference + one
interop adapter.** Not adopted as the runtime.

**D7 (RESOLVED) — `chuk-sandbox` is the native code-exec backend for chuk envs.** No verifiers
seam to fit; no gateway to impersonate. Not pursued as a standalone product (it would compete
with E2B/Daytona/Modal/Prime with no owned moat), but fully justified as the instrumentable
execution backend for the owned stack. Build as needed (§3.6).

**D8 — No duplicate reward cache.** The only persistence that must be ours is the tool-response
pin; the rubric recomputes reward from it deterministically.

**D9 — Signatures pinned to the installed wheel** (applies to the §4 adapter only now).

**D10 (RATIFIED) — own the learning loop, not the serving path; instrumentation is a separate
tap.** The boundary, not "minimal GRPO yes/no", is the decision:
- **Own:** rollout orchestration + advantages + loss + update — cheap, fully instrumentable.
- **Don't own:** optimised serving / vLLM weight-sync / throughput — the money pit. If one run
  ever needs that scale, route that env through prime-rl via the §4 adapter, don't grow `chuk-rl`.
- **Instrumented vs fast sampling (the real tension), resolved:** the gradient path uses **fast,
  opaque** batched sampling (no per-layer hooks); the **instrumented LARQL forward** is a
  *separate analysis tap* that re-runs **chosen pinned rollouts offline/async**. Because pinning
  (D2) makes replay byte-identical, instrumentation loses nothing by being off the hot path. The
  slow forward is never in the gradient loop. See §3.5.

**D11 (NEW) — two env bases over one schema layer: `ReasoningEnv` (reasoning/puzzle) and
`MCPToolEnv` (tool-use).** `MCPToolEnv` is a sibling, not a fork: it reuses chuk-gym-core's
`Problem`/`Trace`/`VerificationResult`, the Gym 5-tuple, `CurriculumScheduler`, `EpisodeTracer`
unchanged, and adds only what tool-use needs — `action ∈ {tool-call, answer}` modelled natively,
`tool_calls` tracked, and the grounded rubric (§3.3) owned by the base (`outcome − tool_budget`,
`verified` by construction) instead of re-zeroed per env. This is NOT the v0.1 "two families"
bespoke protocol; it is two interaction models on one data layer. Reasoning/puzzle envs and the
already-built reasoning-gym integration keep using `ReasoningEnv`. **Validation rule:** port the
working `GeocoderEnv` to `MCPToolEnv` first; if the port isn't clearly cleaner, D11 is wrong and
reverts cheaply (geocoder still runs on `ReasoningEnv`). Signatures pinned to the base when
built (D9) — **VALIDATED (v0.9):** the geocoder port is unambiguously cleaner, so the base earns its keep;
the remaining eight fleet envs are now "supply four hooks", not "fight the class".

**D12 (NEW) — ground-truth source is a per-env decision; name it explicitly.** Two kinds:
- **Tool-fidelity GT** (geocoder, v0.9): reward = closeness to *the pinned tool answer*. Trains
  "drive the tool and report faithfully"; a faithful report of a wrong tool result still scores
  ~1.0. Still verifiable/non-judged (no judge model), but it grounds in tool-fidelity, not
  world-truth — so geocoder is the *weakest* exemplar of the grounded-reward thesis, not the
  template. Consequence: reward is near-constant for a competent policy, so group-relative
  advantages collapse and the only learning signal is failed tool use — geocoder is a **starter
  env (loop smoke test), not a training workhorse**.
- **Independent GT** (solver/physics/dem/tides): reward = closeness to a verifier that is
  independent of the tool (constraint check, analytic answer, known reference). The tool can be
  wrong and the verifier catches it. This is the real groundedness and the sustained signal.
If geocoder is ever wanted as a *world-accuracy* env, GT must be an authoritative reference
(e.g. OS/ONS coords), not the tool output and not a hand gazetteer (a hand gazetteer is why
faithful tool use scored only 0.57–0.78 — a noisy reference, not a wrong design).

**D13 (NEW) — one generic MCP client, not a bridge per server.** The fleet is nine conformant
MCP servers; do not hand-code an adapter for each. `chuk-fleet-harness` holds a single client on
the **official `mcp` SDK** (verified `mcp 1.27.2`: `ClientSession.list_tools()/call_tool()` over
`streamable_http` or `sse` client transport — the fleet is HTTP, so streamable-HTTP, not stdio).
A "fleet env" then reduces to **config**: an endpoint URL + which tools to expose. Nine bespoke
bridge classes → one client + a table; `HttpMcpBridge` becomes the real and only bridge.
- **The pin still wraps the client.** MCP standardises the wire, not reproducibility — D2/D5/D8
  are untouched: generic-MCP-client → pin-wrapper → env. We replace transport-per-server, not the
  pin.
- **Use the reference client, don't re-implement JSON-RPC.** "Use MCP" here means adopt the `mcp`
  SDK's `ClientSession`, not hand-roll the protocol. Signatures pin to the installed `mcp` wheel
  (D9).
- **MCP at the fleet boundary only — NOT the env↔harness seam or the reward path.** `env.call(...)`
  stays an in-process function call; wrapping internal calls in MCP would add a wire boundary
  inside the rollout and leak latency/non-reproducibility (same instinct as D3: protocol at the
  real network edge, plain calls inside).
- **Transport caveat for §4:** the verifiers interop adapter still needs a stdio shim, because
  verifiers' `MCPToolConfig` is stdio-only. That shim is adapter-local; the chuk spine uses
  streamable-HTTP directly.

**D14 (NEW) — curriculum sustains a gradient only when harder difficulty reintroduces *policy*
error; parameter-scaling a fixed-bit task does not.** The pendulum demo plateaus (`adv_std→0`)
because the only learnable thing is one bit (correct tool vs inverted): `pendulum_period(L,g)` is
exact for any `L`, the policy echoes it, so a correct rollout scores 1.0 at any difficulty.
Widening the `L` range just plateaus at a higher range; tightening `rel_tol` doesn't help either,
because echoing an exact tool has zero residual error to grade. So:
- `CurriculumScheduler` is necessary but **not sufficient** — the lever is a graded *task
  distribution* where hard instances require decisions the current policy gets wrong (varied tool
  selection, multi-step chains), not one problem with a bigger number.
- **Plateau-at-competence is correct, not a defect** — it means the task is learned. For the
  interpretability objective the payoff is the learning *transient* (where `adv_std>0` and the tap
  fires) plus the before/after residual-stream contrast, not a perpetual gradient.

**D11 note (correction).** The D11 ratification said the retired `ReasoningEnv` geocoder "is the
fallback the ratification promised … git history." The repo is **not under git**, so that fallback
never existed — a decision rested on an absent safety net. `git init` is therefore a prerequisite,
not housekeeping; it retroactively makes the ratification honest and is near-free.

---

## 3. Components

### 3.1 `chuk-fleet-envs` (Python, chuk-native)

Each env = a seeded dataset + a harness (tools over `chuk-fleet-harness`) + a rubric. Built on
`chuk-gym-core`'s async env interface. geocoder, solver, physics, dem, tides, her,
maritime-archives, stac, ocean-drift.

### 3.2 `chuk-fleet-harness` — BUILT ✓

A direct **HTTP-MCP client to the fleet bridge** with the content-address-and-pin wedged into
the tool-call path:

```
call_tool(name, arguments):
    key = sha256(name, canonical(arguments), env_version)
    if key in pinned_cache: return pinned_cache[key]          # reproducible replay (D2)
    resp = fleet.call(name, arguments)                        # live HTTP-MCP to the bridge
    pinned_cache[key] = resp                                  # content-addressed pin
    return resp
```

Storage: `chuk-tool-processor` SHA256 idempotency + `chuk-artifacts` (currently an in-memory
stub). No stdio server, no verifiers proxy.

**Ratified structural decisions (from the build):**
- `env_version` is inside the pin **key**, not just the reward record (structural D8) — bumping
  it re-fetches identical requests, so editing a gazetteer or tolerance can never silently serve
  a stale pin. Proven in `demo.py`.
- `snapshot_version` = content hash over the episode's **actually-pinned set** (order-independent,
  well-defined), not derived from `(seed, env_version)` up front. This is the honest D2 semantics.

**The bridge is one generic MCP client (D13):** `mcp.ClientSession` over a streamable-HTTP
transport doing `list_tools`/`call_tool`, wrapped by the pin. Each fleet server is config (URL +
tools), not a class. `FakeGeocoderBridge` becomes a test double (an in-memory stub client), not
the production path. Remaining to productionise: this client + the `chuk-artifacts`-backed pin
store.

### 3.3 Reward rubrics (the keystone — owned by `MCPToolEnv`, D11)

Grounded comparators; outcome dominates. The rubric contract lives in the tool-use base, so a
fleet env supplies only its comparator (haversine, constraint-check, numeric tolerance, set F1)
and the base composes `reward = max(0, outcome − tool_budget)` with `verified=True`.

| Env | Outcome reward | Ground truth |
|---|---|---|
| geocoder | `1 - haversine_km/TOL` clamped [0,1] | env-owned reference coords |
| solver | constraint-satisfaction (exact) | problem definition |
| physics | `1 - |answer-analytic|/tol` | analytic / Rapier sim |
| dem / tides | numeric tolerance vs pinned reference | pinned reference value |
| her / maritime-archives | record-id set F1 | record store |

`verified` by construction → minimal reward-hacking surface.

### 3.4 Replay + curriculum

Reuse `chuk-gym-core`'s `CurriculumScheduler` + `PerformanceBasedProgression` (advance > 0.8,
retreat < 0.3) and replay-buffer with priority sampling. Already built.

### 3.5 `chuk-rl` trainer (scoped — D10)

A minimal GRPO/REINFORCE loop: fast-sample a group of rollouts, score via the env reward,
compute group-relative advantages, take a local gradient step on Gemma-3-4B-class. Reuses
`chuk-tool-processor` for tool exec and `chuk-gym-core` replay/curriculum.

Two **separate** generation modes (D10):
- **Gradient path — fast/opaque.** Batched sampling, no per-layer hooks. This is the only path
  in the training step; it is where any future external fast sampler would slot.
- **Analysis tap — instrumented LARQL forward.** Re-runs *selected pinned rollouts* (replayed
  byte-identical via D2) through the layer-by-layer forward to capture activation routing /
  zone-map / residual readouts, offline or async. Never in the gradient loop.

**Boundary (money-pit guard):** no distributed async correction, no multi-node weight sync, no
throughput-optimised inference server — route to prime-rl via §4 if that scale is ever needed.

### 3.6 `chuk-sandbox` (native code-exec backend; build as needed)

Only invoked by code-exec envs (reasoning + tool-use envs never enter it). Rust where it earns
it — wasmtime host; light-jail (`seccompiler`/`cgroups-rs`/`landlock`/`nix`/`caps`); Apple
Container / Firecracker drivers. On the chuk spine it is called directly by an env's code-exec
tool — no adapter, no gateway. Determinism gate (canonical code-exec rollout, identical reward
across providers) retained as a chuk-sandbox CI check. Not on the P0 path (geocoder is
tool-use).

### 3.7 `chuk-tool-processor` (underneath)

Tool execution harness: `IsolatedStrategy`, circuit breaker, SHA256 idempotency (the pin
mechanism), OTel/Prometheus.

---

## 4. verifiers interop + design reference (the hedge, one file)

A single `chuk-env → verifiers Environment` adapter keeps any one env Hub-publishable and
prime-rl-trainable:

- Expose `load_environment(**kwargs) -> vf.Environment` (verified: the default
  `scripts/init.py` scaffold shape on 0.1.14). Map the chuk dataset → env dataset, chuk rubric
  funcs → `vf.Rubric(funcs=..., weights=...)` (verified), wrap the chuk harness as a
  `vf.MultiTurnEnv`/`vf.ToolEnv` (verified).
- **Fleet over verifiers requires the stdio hop** (only here): `MCPToolConfig` is stdio-only
  (`command/args/env/cwd`) in both 0.1.14 and 0.1.15.dev186 — no `url` field, by design (the
  v1 program/sandbox model launches commands). So the adapter would point
  `MCPToolConfig.command` at a stdio wrapper around `chuk-fleet-harness`. On the chuk spine this
  is unnecessary.
- OpenEnv path is real and first-class (`--openenv` scaffold →
  `load_environment(num_train_examples, num_eval_examples, seed) -> vf.OpenEnvEnv`); an option
  if cross-ecosystem reuse is ever wanted.

**Why not adopt their trainer wholesale even via the adapter, by default:** `SandboxConfig` in
0.1.15.dev186 gained only hosted-cloud knobs (`team_id`, `region`, `registry_credentials_id`,
`guaranteed`, `create_rate_per_second`, `delete_concurrency`; `prefer:"program"`/`vm:bool` the
only execution switches) and still no provider field — the API is trending *more* hosted, not
toward a pluggable backend. The seam keeps closing, which is further confirmation that the
owned spine is the right base and verifiers is reach-on-demand, not the runtime.

---

## 5. Worked example — chuk-native geocoder (pinned to chuk-gym-core 0.1.1)

> **Built and running** against the real wheel. The implemented action grammar is
> verb-prefixed strings — `geocode <place>` (intermediate: returns `(True, 0.0, msg)`, no
> reward, not complete) then `answer <lat> <lon>` (terminal: grounded haversine reward). The
> sketch below is the shape; the authoritative version is in the repo. Per D11 this is the
> artifact to **port to `MCPToolEnv`** — where `tool-call | answer` becomes native rather than
> a string-parse, and the reward knobs no longer need zeroing.


`ReasoningEnv` is gym-style and **string-action**: you implement `domain`,
`_generate_problem`, `_generate_trace`, `_validate_action`, `_is_complete`, `_get_observation`;
the base provides `reset()`/`step(action: str) -> (obs, reward, terminated, truncated, info)`.
Reward comes from `_validate_action`, and `EpisodeState.tool_calls: list[dict]` is tracked by
the base. (Verified against the 0.1.1 wheel; v0.6's `reward(trajectory)`/`Trajectory` did not
exist.)

```python
# chuk_fleet_envs/geocoder.py
from chuk_gym_core import ReasoningEnv, Problem, Trace, DifficultyLevel
from chuk_fleet_harness import FleetHarness          # BUILT: HTTP-MCP client + pin (D2/D5)
from math import radians, sin, cos, asin, sqrt
import random

GAZETTEER = {"Colchester, Essex": (51.8959, 0.8919),
             "Leavenheath, Suffolk": (51.9897, 0.8456)}   # ground truth, held out from the policy

def _km(a, b):
    (la1, lo1), (la2, lo2) = a, b
    h = sin(radians(la2-la1)/2)**2 + cos(radians(la1))*cos(radians(la2))*sin(radians(lo2-lo1)/2)**2
    return 2*6371.0*asin(sqrt(h))

class GeocoderEnv(ReasoningEnv):
    def __init__(self, tol_km: float = 5.0, **kw):
        # we own the reward via _validate_action: neutralise the base shaping
        super().__init__(correct_reward=0.0, completion_bonus=0.0, invalid_penalty=0.0,
                         step_penalty=0.0, **kw)
        self.tol = tol_km
        self.fleet = FleetHarness(servers=("geocoder",))   # the policy calls tools through this

    @property
    def domain(self) -> str:
        return "fleet.geocoder"                            # env_id defaults to "fleet.geocoder.v1"

    async def _generate_problem(self, seed: int, difficulty: DifficultyLevel) -> Problem:
        place = random.Random(seed).choice(list(GAZETTEER))   # seeded pick
        lat, lon = GAZETTEER[place]
        return Problem(id=f"geo_{seed}", seed=seed, domain=self.domain, difficulty=difficulty,
                       prompt=f"Return the coordinates as 'lat,lon' for {place}.",
                       gold_answer=f"{lat},{lon}")

    async def _generate_trace(self, problem: Problem) -> Trace | None:
        return None                                        # no canonical step trace for this task

    async def _validate_action(self, action: str) -> tuple[bool, float, str]:
        try:
            lat, lon = (float(x) for x in action.split(","))
        except ValueError:
            return False, 0.0, "expected 'lat,lon'"
        gold = tuple(float(x) for x in self.state.problem.gold_answer.split(","))
        d = _km((lat, lon), gold)
        reward = max(0.0, 1.0 - d / self.tol) - 0.05 * len(self.state.tool_calls)  # outcome - tool budget
        return True, reward, f"{d:.1f} km from reference"

    def _is_complete(self) -> bool:
        return self.state.steps_taken > 0

    def _get_observation(self) -> dict:
        return {"prompt": self.state.problem.prompt}
```

The fleet is **not** an env action here — `ReasoningEnv` is single-action/string. The policy
calls the geocoder tool through `self.fleet` *during its own generation* (pinned, counted in
`state.tool_calls`), then emits a final `"lat,lon"` action that the env scores. If an env ever
needs in-env tool-call *actions* (each call an env step), that needs a tool-use env base — not
`ReasoningEnv` — flagged in §7.

```python
# chuk_rl/train.py  (gradient path only — fast/opaque, D10)
async def grpo_step(policy, env, group=8):
    batch   = [await rollout(policy, env, seed=s) for s in sample_seeds(group)]  # no instrumentation
    rewards = [b.reward for b in batch]
    adv     = group_relative_advantages(rewards)
    return policy.update(batch, adv)

# analysis tap (SEPARATE from the gradient loop): replay a pinned rollout, instrumented
async def instrument(policy, env, seed):
    return await rollout(policy, env, seed=seed, forward=larql_instrumented_forward)  # byte-identical (D2)
```

No verifiers, no prime-rl in the loop. The §4 adapter is the only place either appears.

## 6. Phasing

- **P0 — COMPLETE.** harness ✓ · `MCPToolEnv` ✓ · `GeocoderEnv` (ported, live-captured) ✓ ·
  GRPO loop + post-hoc instrumented tap ✓ · `PhysicsEnv` (independent-GT) ✓.
- **P1.** solver/physics/dem/tides envs + rubrics; curriculum across difficulty; the one
  `chuk-env → verifiers` adapter, validated by publishing geocoder to the Hub.
- **P2.** her/maritime-archives/stac/ocean-drift; VOC-wreck / coastal-heritage agent pipelines;
  `chuk-sandbox` if a code-exec env is added.
- **P3.** shared placement core with the LARQL tight-tier dispatch (the original convergence).

---

## 7. Open items

- **D10 — selection policy RESOLVED:** because the instrumented tap replays *pinned* rollouts,
  selection is **post-hoc** — after the batch's rewards are known, re-run (a) a small fixed
  random fraction (≈1/8) for a behavioural baseline plus (b) the realized reward outliers,
  through the LARQL forward, fully off the gradient path. Under tool-fidelity GT the early
  outliers are the failures, which is what you'd want to watch anyway.
- **Tool-use env base — DONE (D11 validated):** `MCPToolEnv` built, geocoder ported, cleaner.
  Build solver/physics/dem/tides as four-hook envs on it.
- **Reward signal:** geocoder (tool-fidelity GT) is a starter env with a collapsing gradient
  once competent (D12). Stand up at least one independent-GT env (solver or physics) early so the
  loop is exercised against a *sustained* signal, not just a smoke test.
- **Priority order (research objective):**
  1. `git init` — the cheap correctness fix; the D11 fallback was never real without it.
  2. A graded *task distribution* (D14), not parameter-scaling: solver (exact constraint check) is
     the cleanest next independent-GT env; a multi-task physics/tool-selection set beats one
     pendulum. This is what gives curriculum something to climb.
  3. Then wire `CurriculumScheduler` over that distribution — where it will actually sustain a
     gradient (D14).
  4. Generic MCP client refactor (D13): one `mcp.ClientSession` + per-server config, delete the
     bespoke bridges, keep the pin wrapper — a net code deletion.
- **Instrument the transient.** The interpretability payoff is the learning phase + before/after,
  which already works; capture residual-stream readouts there rather than chasing the plateau.
- **Live-data capture for fleet servers.** Do NOT call live external services (e.g. Nominatim
  behind `chuk-mcp-geocoder`) inside a scored rollout: capture each server's responses for the
  task set **once**, offline, respecting provider policy (OSM: 1 req/s, real user-agent, or
  self-host Nominatim at volume), pin the snapshot, train against the pin. `live` mode is for
  capture/refresh only. (This is just D2 applied to a rate-limited, non-deterministic service.)
- Confirm the LARQL instrumented-forward interface `rollout(..., forward=...)` calls into.
- `chuk-env → verifiers` adapter: build at P1 or defer until a publish/scale need is concrete?
  (MCP-URL question CLOSED: `MCPToolConfig` is stdio-only in 0.1.14 and 0.1.15.dev186 — the
  adapter path needs a stdio shim around the harness; the chuk spine does not.)
- KG reads at the tight tier (D3) — pure-tool boundary vs. inline state access — the P3 question.
