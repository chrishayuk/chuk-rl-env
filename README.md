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
                      milestone-real-model.md (real model in the loop + first residual readout),
                      spec-v1.0.md (frozen design-conversation record — history, not canonical)
experiments/          the research program + results (experiments/README.md); probe done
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
PYTHONPATH=.:"$GYM/src" "$GYM/.venv/bin/python" llm_policy_demo.py  # text policy (mock); parseability/tool-use metrics

# real LOCAL Gemma-3-4b-it via MLX (no API/cost) — the actual parseability/tool-use finding.
# Needs mlx_lm, which lives in the chuk-larql venv (one level above chuk-ai/):
LARQL=../../chuk-larql
PYTHONPATH=.:"$GYM/src" "$LARQL/.venv/bin/python" gemma_policy_demo.py
# instrumented forward (B): does the residual stream represent the tool decision?
PYTHONPATH=.:"$GYM/src" "$LARQL/.venv/bin/python" instrument_demo.py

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
| `chuk_rl` real text policy — `mlx_gemma_policy` (local Gemma-3-4b-it) / `chuk_llm_policy` (API) | real, run end-to-end |
| `chuk_rl` instrumented forward (B) — residual capture on a pinned rollout, deterministic | real, first readout done |
| `chuk_rl/lora_loop.py` — GRPO/MLX-LoRA gradient path (exp-5 Slice 1) | real, gradient-check verified |
| `experiments/` substrate hunt (exps 1→5-pre, 4B + 12B port) | done — see findings below |
| named-feature (vindex gate) readout | done (negative — basis mismatch, exp 2) |
| `chuk-sandbox`, dem/tides/her/maritime envs | not yet built |

Empirically demonstrated: tool-fidelity GT flattens once competent (`train_demo`); independent
GT catches a faithful-but-wrong tool and grades near-misses (`physics_demo`); a real difficulty
axis keeps the gradient alive and curriculum ratchets EASY→VERY_HARD (`solver_demo`,
`curriculum_demo`); the instrumented tap stays byte-identical across difficulty changes.

**Findings — the substrate hunt ([docs/findings-routing-transient.md](docs/findings-routing-transient.md)).**
To watch a tool-routing decision *form* under RL, the model needs **computed-but-imperfect** routing.
A disciplined search (five axes, two model sizes, each candidate gated against a specific confound)
found none on `gemma-3-4b-it` or `gemma-3-12b-it`: *computed-downstream* and *uncertain* are
anti-correlated — mastered-and-deep, or uncertain-and-shallow, **no learnable middle** (the "wall").
**The wall is task-class-specific.** All five negative axes were *knowledge-keyed* (mastered-or-absent is
near-definitional there). A **compositional** axis (exp 6 — latitude comparison: combine two held facts,
difficulty = the combination) is **behaviorally confirmed at n≥60 on the same 4B model**: far-gap mastered
(fact-known), close-gap genuinely soft in the real-model logits (room 69%), close-pair correct answer
*represented* (clears the shuffled control; no single-token lexical route for a randomized comparison label
→ computed, not guessed). So *knowledge-keyed* routing has no learnable middle, but *compositional* routing
is **computed-but-imperfect** — the exp-5 substrate, located at 4B, no download. *(Held honest: the
depth/downstream statistic washes out at n≥60 and the decode CV wants city-disjoint folds — both resolved by
the loop's RL delta, not chased on the frozen model.)* **Exp 5 (capstone): the slot-split gate BUSTED the clean transient.** Splitting the held-out eval by which
slot holds the norther city: the frozen baseline is a **`tool_y` slot bias** (P(correct\|x)=0.33 vs
\|y)=0.94) that averages to "0.52 soft" — *not* a soft comparison. So **exp 6's "room" was largely
slot-bias-averaged, not a represented-but-soft comparison** (and "decode clears control" was the
operands-vs-result confound — a probe composes "norther" from represented latitudes even if the model
doesn't). The "transient" is **oscillation between slot-bias attractors** (`tool_y` → comparison →
`tool_x`), not sharpening. **One real nugget survives:** steps 15–35 are slot-*symmetric* at 1.00 (norther
picked on both slots → not a shortcut), so **RL can transiently elicit the genuine comparison — it just
doesn't hold it.** Un-downgraded and solid: the **bound** (knowledge-keyed = no learnable middle), the
far/close fact-known structure (the model *can* compare on wide gaps), and the **method** (confound-specific
gates — which caught this one too, one step late). **Exp 5b ran the steering test and the causal-routing
headline BUSTED** (z≈7.5 on seed-0, 0/3 on fresh seeds — seed-0 was the outlier; committed before its
replication ran, the method-error logged). **Exp 5c then gave the bust a mechanism: the represented result
direction is TRAJECTORY-DEPENDENT** — across 9 fresh trajectories the deep (L30) result axis is reliable
*within* each path (split-half 0.994) but mutually ~orthogonal *across* paths (cross-cos ≈0), so every
trajectory builds its own axis and seed-0's effect rode an idiosyncratic one. The first *dispersion*-flavoured
positive in the program (fresh seeds first, DV pre-registered, a reliability floor that gates the verdict and
caught a degenerate mid-stack pass) — framing withdrawn in advance, on ourselves. **Exp 5c left one post-hoc lead
(the dispersion looked organized by which slot-bias each path passed through); exp 5d CONFIRMED it out-of-sample**
on a fresh city split (within-bias cos +0.31, cross-bias −0.24, label-permutation p=0.003): the deep axis looked
substantially a **slot-bias signature**. **Exp 5e (the terminal run — a third split at 2.5× stimuli) CLOSES the arc:**
(i) the **terminal question** — after removing bias, is there a shared "result" direction? — no single shared
**axis** (cross-trajectory +0.11 ≪ floor 0.99); (ii) **L19 resolves PATH-DEPENDENT** (the SNR gamble lifted its floor
−0.13→+0.975 — the steering layer is path-specific too, completing the mechanism); (iii) **5d's bias-organization is
DOWNGRADED** — it did *not* robustly replicate (split-31 p=0.058, NS). **A reviewer-caught correction, then a floor-discipline fix (audit `experiments/decompose_subspace.py`, repairing the
random-null regression `4f36ac8`), replaced the cosine-only terminal test:** the cosine is blind to a shared *subspace*,
and the diff-means DV is magnitude-confounded (cos≈1.0 with the per-stimulus scale axis, 76–91% of within-trajectory
variance). Re-tested with principal angles between per-trajectory contrast subspaces — magnitude- and common-mode-
removed — and, the load-bearing fix, **floored by within-trajectory split-half reliability, NOT a random-subspace null**
(which is pinned near N by dimensionality and only *reads* as conservative; the same mis-specifiable-null error D15
closed for the cosine, re-entered at the subspace site). **Floored result (split 31, N=10, 50 pairs/traj):**
cross-trajectory contrast-subspace overlap **0.006–0.030 (mean cos²)** sits **~15–90× below** the within-trajectory
reliability floor **0.49–0.57** (conservative — half-data per side), robust across L19+L30, k=3 and k=5 (both
identifiable, 8:1 and 5:1 contrasts-per-half; co-witnesses for the binary call only, no rank/dimension claim), and both
de-confounds. A single *fully* shared axis would register mean cos² ≈ 0.33 (k=3)/0.20 (k=5); observed ≪ both, so **no
shared learned subspace at the reliability level — decisively path-specific.** **What this settles, and what it does
not:** it retires the random-null framing and settles the shared-*subspace* question **negative on this capture** at the
reliability level; it does **not** dissolve the residual — the small above-pure-independence component (cross ≈0.006–0.03
vs ≈0.001 for random k=3 subspaces, i.e. ~6–18×) is exactly the **weak shared signal** 5e flagged, and the most likely
source is a base-model **position×operand** interaction (the per-pair city-swap cancels the operand *only* if the base
model encodes a city symmetrically across slots). Offline geometry cannot separate base-model confound leakage from a
weak learned component; the **base-model contrast control** can. **So the substrate question stays OPEN on one axis
only** — is that residual confound or learned — and the purpose-built verdict is specced in
[`experiments/exp5f_spec.md`](experiments/exp5f_spec.md) (parked, behind E4; its reliability-floor mandate is the fix
just applied). **SHARPENABLE is out of scope:** no offline residual statistic (cosine / PR / CKA / principal angles)
touches whether RL could concentrate computation onto a shared component — a trainability question requiring an
intervention. **Robust terminal state:** compositional routing is a behavioural transient with a **robustly
path-dependent** representational correlate, **no single shared computed-result axis** (cosine) and **no shared learned
subspace above reliability** (floored principal angles) — mostly per-trajectory; the substrate question is
**settled-negative on this capture** at the reliability level, **open** only on whether the weak residual is base-model
confound vs learned (exp5f), not settled globally.

## Working discipline

Every external interface (verifiers, chuk-gym-core, the `mcp` SDK, the fleet servers) was
pinned to the **installed wheel / running server**, not documentation — doc inference was
wrong several times in different directions; reading the source/transport settled each.
See [docs/DECISIONS.md](docs/DECISIONS.md) D9.

## Next — the milestone

The vertical move (real model → instrument), not breadth.

1. **A — a real model in the loop: DONE (local MLX Gemma-3-4b-it).** `chuk_rl.mlx_gemma_policy`
   runs `google/gemma-3-4b-it` via MLX on Apple Silicon — no API, no cost (load ~2.5s, gen ~0.7s)
   — across geocoder/physics/solver (`gemma_policy_demo.py`). It surfaced exactly the cheap
   env-design fixes A exists to catch: **out of the box parseability was 0%** — the model invents
   tool names/arg schemas because the prompt never declared them. Two fixes — a per-env **tool
   manifest** in the prompt, and a **token budget** big enough for the args (a 5×5 matrix overran
   64 tokens) — took all three envs to **parseability/tool-use/answer = 1.0, reward 0.950**: the
   real model drives the real grounded tools. (`chuk_llm_policy(provider=…)` remains for API models.)
2. **B — instrument real activations: WIRED, first readout DONE.** `chuk_rl.instrument_mlx`
   lifts `probe_mlx`'s residual capture into a callable (MLX manual forward — no torch hooks);
   `capture_decision_residuals` is the D10 tap on a pinned rollout's decision point, on the same
   local Gemma A runs. `instrument_demo.py` shows **the residual stream represents the tool
   decision**: two same-tool tasks stay identical (control ≈0), while geocoder-vs-physics-vs-solver
   diverge and the divergence **grows with depth** (~27× the control over the back half). Signal is
   the ratio + depth trend (absolute distance is small — the prompts mostly overlap). Refinement:
   project residuals through vindex gate vectors for **named** features (the zone-map readout), and
   capture at the tool-name token for sharper signal.
3. **Forward determinism: checked, byte-identical.** The capture is a pure forward (no sampling);
   two runs of the same pinned decision point gave max residual diff **0.0 across all 34 layers** —
   the tap reproduces the rollout exactly. (Generation/sampling determinism is separate and doesn't
   affect the tap, which replays recorded actions through a deterministic forward.)

Breadth/infra, after the milestone:
- More envs (four hooks each): dem/tides (pinned-reference), her/maritime (record-set F1).
- Multi-server routing in the harness (server→URL map) for envs calling >1 fleet server.
- `chuk-artifacts`-backed pin store (replace the in-memory/file stubs).
- A windowed-advancement curriculum (gym-core advances on cumulative solve-rate — sluggish).
- `chuk-sandbox` if/when a code-exec env is added.
