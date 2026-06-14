# Milestone: a real model in the loop, and its residual stream instrumented

This is the milestone the stack was built for — the point at which it stops being RL plumbing
and becomes a research instrument. Two halves: **A**, a real model driving the grounded envs;
**B**, that model's residual stream captured on the loop. Both done, on this machine (Apple
Silicon / MLX), no API, no cost, reproducible.

Context: everything before this was proven against a `StubPolicy` (a learnable Bernoulli),
which has no residual stream. So nothing prior substitutes for the result below — it's the
first time the loop runs a real transformer and reads its activations.

---

## A — real local Gemma-3-4b-it in the loop

`chuk_rl.mlx_gemma_policy` runs `google/gemma-3-4b-it` via `mlx_lm` (Apple Silicon). Load
~2.5s, generate ~0.7s. It drives the three envs (geocoder / physics / solver) through the
`TOOL … / ANSWER …` action grammar, with **parseability-rate and tool-use-rate as first-class
metrics** — because the actual finding at the stub→model boundary is about *format*, not task
skill. (`chuk_llm_policy(provider=…, model=…)` is the API alternative; not used here.)

### Finding 1 — out of the box, parseability is 0%

The model *wants* to use tools (every output is a `TOOL …` line — tool-use intent is 100%),
but nothing parses. The raw completions show why:

| env | raw completion | failure |
|---|---|---|
| geocoder | `TOOL geocode "Maldon, Essex"` | args are a bare string, not `{"query": …}` |
| physics | `TOOL formula_pendulum <{"L": 1.748, "g": 9.81}>` | **invented** tool name; `<>`-wrapped; wrong arg keys |
| solver | `TOOL hungarian_method <…>` / `TOOL solve_assignment_problem TOOL {…}` | invented names |

Root cause: **the prompt never told the model what tools exist or their arg schemas**, so it
invents names (`formula_pendulum`, `hungarian_method`) and guesses arg shapes. The one tool
name it got right (geocoder → `geocode`) is the one env whose task prompt happens to say "use
the geocode tool."

### Finding 2 — declare the tools, and size the token budget

Two cheap env-design fixes, both surfaced only because a real model was in the loop:

1. **Per-env tool manifest in the prompt** (`MCPToolEnv` subclasses gained `tools_help()` —
   tool name + arg schema + one example). → geocoder and physics go to 100%.
2. **Token budget big enough for the args.** solver stayed at 0% with a different cause: a 5×5
   cost matrix overran `max_tokens=64`, truncating the JSON mid-array (`… [74, 36, 60, 5, 1` →
   invalid). Raising the budget to 256 → solver to 100%.

### Result

All three envs, real Gemma-3-4b-it (`gemma_policy_demo.py`):

| env | parseability | tool-use | answer | mean reward | avg turns |
|---|---|---|---|---|---|
| geocoder | 1.00 | 1.00 | 1.00 | 0.950 | 2.0 |
| physics  | 1.00 | 1.00 | 1.00 | 0.950 | 2.0 |
| solver   | 1.00 | 1.00 | 1.00 | 0.950 | 2.0 |

Sample completions: `TOOL geocode {"query": "Maldon, Essex"}` → `ANSWER 51.7316 0.675`;
`TOOL pendulum_period {"length": 1.748, "gravity": 9.81}` → `ANSWER 2.652…`;
`TOOL solve_assignment {"cost_matrix": [[…]]}` → `ANSWER [1, 2, 4, 0, 3]`. The real model
drives the real grounded tools.

> Both findings are the kind that are cheap to discover in A and miserable to discover in B —
> which is the entire reason A precedes B.

---

## B — the instrumented forward (first residual-stream readout)

MLX has no torch-style forward hooks, so the residual capture is a **manual layer-by-layer
forward** — lifted from `larql-knowledge/scripts/probe_mlx.py::get_residuals_simple` into
`chuk_rl/instrument_mlx.py`: embed + Gemma's √hidden scale, loop the decoder layers, capture
the last-token residual at each. `capture_decision_residuals` is the **D10 analysis tap** on a
*pinned rollout's decision point* — the same loaded Gemma A runs, off the gradient path.

Spike: 34 layers × 2560 dims captured in 0.22s; per-layer residual norm grows through depth
(L0 ≈ 899 → L17 ≈ 35,686 → L33 ≈ 31,478) — the expected residual-stream profile.

### Readout — the residual stream represents the tool decision

`instrument_demo.py` captures decision-point residuals for four pinned rollouts and compares
them per layer by cosine distance. The control is the point: two **geocoder** tasks (same
tool, different place) vs **geocoder-vs-physics-vs-solver** (different tools).

| layer | geoA·geoB (same tool, control) | geoA·physics | geoA·solver |
|---|---|---|---|
| 0  | 0.000 | 0.000 | 0.000 |
| 16 | 0.000 | 0.000 | 0.001 |
| 24 | 0.000 | 0.003 | 0.004 |
| 32 | 0.000 | 0.010 | 0.012 |

Back-half mean cosine distance: within-tool (control) **0.000**, across-tool **0.007** —
a **~27× ratio**, and the divergence **grows monotonically with depth**. Same-tool prompts
are near-identical in the residual stream; different-tool prompts separate, and they separate
*late* — the tool decision forming in the deeper layers.

### Forward determinism — checked, byte-identical

The tap is only meaningful if the capture forward is reproducible. The capture is a pure
forward (no sampling), and two runs of the same pinned decision point gave **max residual diff
0.0 across all 34 layers** → byte-identical. So the tap reproduces a pinned rollout exactly.
(Generation/sampling determinism is a separate concern and doesn't affect the tap, which
replays *recorded* actions through a deterministic forward.)

---

## Honest read of the result

The readout is a real signal — the 27× control ratio and the monotonic depth trend are not
noise. But the *absolute* cosine distances are small (~0.01), for two understood reasons: the
three prompts share most of their tokens (identical action-grammar instructions; only the task
line + tool manifest differ), and the capture takes only the last-token residual. So the
honest claim is "the residual stream carries tool-decision information that emerges with depth
and is ~27× the same-tool control," not "the tool decision dominates the representation."

## Reproduce

```bash
GYM=../chuk-gym/chuk-gym-core
LARQL=../../chuk-larql                                  # has mlx_lm

# A — real Gemma in the loop, parseability/tool-use:
PYTHONPATH=.:"$GYM/src" "$LARQL/.venv/bin/python" gemma_policy_demo.py
# B — residual stream represents the tool decision:
PYTHONPATH=.:"$GYM/src" "$LARQL/.venv/bin/python" instrument_demo.py
```

## Next (none blocked)

- **Named features, not vectors — the highest-value readout.** Project the captured residuals
  through the vindex gate vectors (`larql-knowledge probe/vindex.py` + `down_meta`) to read
  *which* features fire — the zone-map result, the actual interpretability payoff. Cosine
  distance tells you *that* the representation differs across tools; the gate projection tells
  you *which features* carry it. Do **capture at the tool-name token** (not just the last token)
  alongside it for a sharper decision signal — cheap.
- **A real training loop — the real build.** Everything above instruments a *frozen* model
  making a decision it already knows how to make: it photographs competence, not learning. The
  point D14 identified — *watch the residual stream while the policy is still getting it wrong* —
  is the learning transient, and it needs weights that move: a fine-tunable path (MLX LoRA), not
  just generation. Until then the instrument is taking a snapshot, not doing its job.
  - **Design the weights-version tap key first.** When weights move per step, replaying a pinned
    decision point becomes "replay it *at which weights checkpoint*." The pin still fixes tool
    responses + the action sequence, but the forward becomes a function of training step. So the
    tap key gains a **weights-version** dimension — exactly like `env_version` entering the pin
    key (D8). Cleanest to design into the key *before* the LoRA loop exists (see DECISIONS.md
    D10, forward note).

## Where this lives in the code

- `chuk_rl/llm_policy.py` — `mlx_gemma_policy` / `chuk_llm_policy`, the action-grammar parser,
  the multi-turn rollout, and the metrics (`aggregate`).
- `chuk_rl/instrument_mlx.py` — `residual_capture`, `capture_decision_residuals` (the B tap).
- `chuk_fleet_envs/{geocoder,physics,solver}.py` — `tools_help()` (the tool manifests).
- `gemma_policy_demo.py`, `instrument_demo.py`, `llm_policy_demo.py` (mock) — runnable.
