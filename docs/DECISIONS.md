# Design decisions (D1–D18)

The decision log for chuk-rl-env. Each entry: the decision, its status, and the why. These
were worked out iteratively (spec v0.1→v0.11); this is the ratified state. Where a decision
was reversed, the superseded form is noted so the gap in numbering is explained.

Status legend: **Ratified** (agreed) · **Validated** (agreed + proven in code) ·
**Resolved** (an open question, now closed) · **Superseded** (replaced by a later decision).

---

### D1 — Flat-episodic by default; branching is opt-in. *(Ratified)*
The default rollout is a flat episode. Snapshot/branching is a capability, used only where a
backend supports it. Keeps the common path simple; tree-search is not paid for by default.

### D2 — The fleet is bridged with a pinned, content-addressed cache. *(Validated)*
Fleet MCP servers run outside the rollout. Every tool response is content-addressed and pinned
per episode; a scored rollout reads the pin, never the live service, so replay is
byte-identical. `live` mode bypasses the pin and is flagged non-reproducible. This kills
"the reward changed because the world changed" on live-data servers. Proven: `demo.py`,
`capture_then_score_demo.py` (`NoLiveBridge.live_calls=0`).

### D3 — Tools are pure within a scored rollout; state/KG reads are separate requests. *(Ratified)*
Within a scored trajectory a tool call is a pure function of inputs + pinned snapshot. Anything
reading external mutable state (the KG) is a separate, separately-keyed request. Keeps the
forward pass and reward deterministic and cacheable.

### D4 — *(Superseded)*
Earlier (v0.2) D4 was a language split: a Rust plane + Python envs over a wire protocol. It was
dropped when the architecture pivoted to adopting the open ecosystem's *design* and then to a
chuk-owned spine (see D6). No Rust plane is built; the only Rust candidate is `chuk-sandbox` (D7).

### D5 — Pinning lives in `chuk_fleet_harness` (one implementation). *(Validated)*
Built on a content-addressed store (`chuk-artifacts`/`chuk-tool-processor` idempotency; stubbed
today by `FilePinStore`/`InMemoryPinStore`). Revised from an earlier "stdio MCP server" shape:
on the chuk spine the harness is a **direct MCP client** to the fleet (D13) wrapped by the pin —
no stdio hop. (A stdio shim only reappears in the optional verifiers-interop adapter.)

### D6 — The chuk stack is the spine; verifiers/prime-rl are design reference + one interop adapter. *(Ratified)*
The objective is interpretability research on an owned, fully-instrumentable stack — not the
fastest path to a trained frontier model. So adopt the *design* of verifiers/prime-rl
(dataset+harness+rubric, async off-policy, pinned reproducible envs — validated at scale by
INTELLECT-3) but own the runtime. A thin `chuk-env → verifiers Environment` adapter keeps any
one env Hub-publishable/prime-rl-trainable, so "owned spine" never means "locked out of reach."

### D7 — `chuk-sandbox` is the native code-exec backend, not a product. *(Resolved)*
verifiers has no pluggable sandbox-provider seam (its `SandboxConfig` is a hosted-gateway client
with no provider field, and trending more hosted). So a third-party sandbox can only integrate by
owning the harness (an env's code-exec tool shells to it) — which makes "a sandbox product" a
knife-fight with E2B/Daytona/Modal/Prime with no owned moat. Build `chuk-sandbox` only as the
instrumentable code-exec backend for chuk envs, if/when a code-exec env exists. Not on the P0 path.

### D8 — No duplicate reward cache; `env_version` is in the pin key. *(Validated)*
prime-rl/verifiers (or the trainer) own trajectories/rewards; the only uniquely-ours persistence
is the tool-response pin, from which the rubric recomputes the reward. Critically, `env_version`
is part of the content-address **key**, not just the trace — so editing a gazetteer/tolerance/env
misses the cache instead of silently serving a stale reward. Proven: `demo.py` step [3].

### D9 — Signatures are pinned to the installed wheel / running server, never docs. *(Ratified)*
Doc/changelog inference was wrong repeatedly and in different directions (a fictional `Sandbox`
base; a `load_environment(EnvConfig)` "fix" that didn't match the shipped scaffold; mismatched
version labels; a `--mode` flag that the installed CLI didn't have). Reading the wheel / probing
the running transport settled each. Verify, then build.

### D10 — Own the learning loop, not the serving path; instrumentation is a separate post-hoc tap. *(Ratified)*
Own rollout orchestration + advantages + loss + update (cheap, instrumentable). Do **not** own
optimised serving / vLLM weight-sync / throughput (the money pit) — route to prime-rl via the
adapter if that scale is ever needed. The gradient path uses fast/opaque sampling; the
instrumented LARQL forward re-runs **selected pinned rollouts** off the gradient path (a fixed
fraction + reward outliers, chosen *after* rewards land — possible precisely because pinning
makes replay byte-identical). Built: `chuk_rl/instrument.py` (stub-policy replay) and
`chuk_rl/instrument_mlx.py` (the real Gemma residual capture; verified byte-identical, see
[milestone-real-model.md](milestone-real-model.md)).

**Forward note (holds today, extends at the LoRA loop).** The clean post-hoc split assumes the
tap re-runs a pinned decision point through a *frozen* forward — true now (generation model is
fixed; capture verified byte-identical). Once a trainable path lands (MLX LoRA) and the weights
move per step, "replay a pinned rollout's decision point" becomes "replay it *at which weights
checkpoint*": the pin still fixes tool responses + the action sequence, but the forward is now a
function of training step too. So the tap key gains a **weights-version** dimension — exactly the
way `env_version` had to enter the pin key in D8. Design it into the tap key *before* the LoRA
loop exists, not after.

### D11 — Two env bases over one schema layer: `ReasoningEnv` (reasoning) and `MCPToolEnv` (tool-use). *(Validated)*
`MCPToolEnv` is a sibling, not a fork: it reuses chuk-gym-core's `Problem`/`VerificationResult`/
Gym-5-tuple/curriculum unchanged and adds only `action ∈ {ToolCall, Answer}` + the grounded
rubric. Validation rule (met): port the working geocoder to it; the port was unambiguously
cleaner (no zeroed reward knobs, no `success=True` abuse, rubric in one place), so the base earns
its keep — the rest of the fleet is "supply four hooks." *(Correction logged: the ratification
once cited "git history" as the fallback for the retired `ReasoningEnv` geocoder, but the repo
wasn't under git; `git init` was therefore done as a prerequisite, and the original is genuinely
gone — overwritten before any VCS existed.)*

### D12 — Ground-truth source is a per-env decision; name it explicitly. *(Validated)*
- **Tool-fidelity GT** (`GeocoderEnv`): reward = match the pinned tool answer. Trains tool-driving;
  a faithful report of a wrong tool still scores ~1.0; reward is near-constant once competent so
  GRPO advantages collapse — a **loop smoke test, not a training workhorse**.
- **Independent GT** (`PhysicsEnv` analytic, `SolverEnv` optimal cost): reward vs a verifier
  independent of the tool. A wrong tool is caught (proven: `physics_demo` scores the inverted-
  formula tool 0.0 where geocoder's regime would give 1.0); near-misses get graded partial credit.
Both are verifiable/non-judged (no judge model). A hand-entered reference is a *noisy* GT, not a
wrong design — world-accuracy envs need an authoritative reference, not the tool's own output.

### D13 — One generic MCP client, not a bridge per server. *(Validated)*
The fleet's nine servers all speak **Streamable HTTP at `/mcp`** (verified from
`chuk_mcp_server`). So `chuk_fleet_harness.HttpMcpBridge` is a single `mcp.ClientSession` over
streamable-HTTP; a fleet server is **config (a URL)**, not a class. The pin still wraps the client
(MCP standardises the wire, not reproducibility). MCP lives only at the fleet network edge — never
the env↔harness seam or the reward path (those stay in-process, per D3). Verified end-to-end: a
real round-trip against the live geocoder server, pin hit on replay. Net code deletion (bespoke
`RealGeocoderBridge` removed).

### D14 — Curriculum sustains a gradient only when harder difficulty reintroduces *policy* error. *(Validated)*
`CurriculumScheduler` is necessary but not sufficient. Scaling the pendulum's parameters does
nothing: `pendulum_period(L,g)` is exact for any `L`, so the policy's only learnable bit
(correct-vs-wrong tool) plateaus at every difficulty. The lever is a **graded task distribution**
where hard instances require decisions the current policy gets wrong — `SolverEnv` (assignment):
a greedy approach's optimality gap *grows with n* (0.09→0.25), so the learnable signal widens with
difficulty and curriculum ratchets EASY→VERY_HARD (proven: `solver_demo`, `curriculum_demo`).
Plateau-at-competence is not a defect — it means the task is learned; for the research objective
the payoff is the learning *transient* and the before/after residual contrast.

### D15 — An invariance verdict is gated on a within-condition reliability floor. *(Validated)*
When the test is "does a measured direction cluster across conditions," the comparison is only meaningful
relative to how reproducible that direction is *within* a condition. So compute a within-condition reliability
band (here: split-half cosine of two disjoint half-stimulus estimates of the same trajectory) and **require the
cross-condition alignment to clear a floor derived from it**. The load-bearing half is the failure mode: when the
floor *collapses* (low-SNR / bimodal self-reliability drags the 5th percentile to ~0 or below), "no outliers" is a
**degenerate pass** — clearing a sub-zero floor is trivial and does **not** mean alignment. The rule:
**a pass below the floor is INCONCLUSIVE, not INVARIANT** — "the test could not fire" and "the test fired and said
invariant" are different claims and must be kept apart. Proven: `exp5b_steering_decider.py::assess_layer` (the
`FLOOR_MIN` guard), unit-tested (case D: aligned directions, one seed too noisy to *have* a direction → abstains);
first real catch was exp-5c L19, where a v1 print read "P1 holds" on a floor of −0.13.

### D16 — The scaffold builder stamps the decision index; capture reads the stamp. *(Ratified)*
For residual capture at a tool-routing decision, the read position must never be re-derived from text or segment
geometry on replay — a decode→re-encode round trip, a re-applied chat template, or a re-serialised tool result
shifts the boundary by *k* tokens and silently smears the contrast (a measurement artifact dressed as a finding).
The invariant: **whatever builds the scaffold knows where the committed-decision token sits, so it stamps that
index at construction; capture reads the stamped index; an unstamped capture is an error, never an empty contrast.**
`exp5b`'s `decision_ids` already honours this (`inject_pos = len(pid)+len(sid)−1` is the *current* builder's
instance of the stamp, not the rule). The general recorder (TITO — segment-tiling, serialize-tool-results-once,
`assert_identity` over the ids the model actually consumed) is **formalization-in-waiting**: it becomes
load-bearing only when capture extends past the first decision into post-result turns, and should be built then
with the explicit-`decision_index` model rather than a geometry-derived boundary policy.

### D17 — A post-hoc pattern is confirmed only out-of-sample, never on the run that surfaced it. *(Validated)*
A structure noticed *after the fact* in a run's results (a sub-cluster, a correlation, a "texture") is a
**hypothesis**, not a finding — testing it on the same data that surfaced it is reading the same noise twice. The
rule: promote a post-hoc lead only by (a) **pre-registering** it as a falsifiable contrast with its null, and (b)
testing it on **fresh, out-of-sample data** — a fresh split / fresh seeds / fresh conditions the pattern was never
read from. Proven: exp-5c surfaced a slot-bias texture in the L30 dispersion (rng-7 split) and explicitly held it
as hypothesis-not-finding; exp-5d confirmed it on a **fresh city split** (seed 23) via a label-permutation test
(within-bias +0.31, cross-bias −0.24, p=0.003), with a model-free **guard** unit-test ensuring the statistic fires
on label↔direction correspondence, not on direction-clustering alone. The same data that *generates* a hypothesis
cannot *test* it — that is the whole content of "out-of-sample." (Companion to the fresh-seeds-gate-the-headline
rule: D17 is its analogue for *pattern* claims as fresh seeds are for *effect* claims.)

### D18 — Persist the intermediate per-stimulus state by default, so a result can be re-litigated offline. *(Validated)*
An experiment that captures activations/residuals **persists the per-stimulus intermediates** (not just the final
scalar/figure) under `experiments/results/` (gitignored; the numbers of record go in `experiments/README.md`). The
reason is mechanical: a committed result's *metric* can later be shown wrong (construct validity — a cosine blind to a
subspace, a DV confounded with scale), and re-scoring it with the right statistic must not require paying the training
cost again. Proven repeatedly: the exp-5d/5e analyses, and the magnitude/subspace **audit that withdrew exp-5e's
terminal substrate claim** (`decompose_subspace.py`), all ran **offline, zero GPU**, only because exp-5c's debt-fix
persisted the residuals. The standing rule (don't re-learn it from a commit message): **capture cheap insurance —
persist intermediates — so the load-bearing number can be re-derived, not reconstructed.** exp-5f depends on it
(it must persist *base-model* residuals the same way to compare against the RL ones).
