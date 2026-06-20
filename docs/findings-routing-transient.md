# Is there a routing transient to watch? A substrate hunt on Gemma-3-4B / 12B

**TL;DR.** We set out to watch a tool-routing decision *form* inside a small LLM while it learns
under RL (the "exp-5" learning transient). Doing that needs a model whose routing is **computed-but-
imperfect** — represented deep enough to be a real decision, yet unsure enough that RL has something
to sharpen. We built and validated the full instrument to measure it, then went looking for such a
substrate. We did not find one on `gemma-3-4b-it`, and a port to `gemma-3-12b-it` did not find one
either. Across **five candidate axes and two model sizes**, *computed-downstream* and *uncertain* came
out **anti-correlated**: where the model computes a routing decision it has already mastered it (deep
+ saturated); where it is unsure, the signal is shallow (lexical/morphological), novel (unknown), or a
measurement artifact — **no learnable middle.**

**The wall is knowledge-keyed-specific — and the substrate is on the other side of it.** All five
exhausted axes were **knowledge-keyed** ("does the model hold fact X about entity Y"), where
mastered-or-absent is near-definitional — so "no middle" there is weak evidence about routing in general.
The right next move was therefore a **compositional** axis (difficulty = the *combination* of held facts,
not recall), at 4B, not a larger model on a knowledge axis. We ran it (exp 6: "which city is further
north → route to its tool", latitude comparison) — and *initially* read it as a confirmed substrate
(far-gap mastered; close-gap "room 69%" in the slot-averaged real-model logits; close-pair correct answer
decoding above shuffled control). **The exp-5 slot-split later undercut that reading** (see the capstone
note below): splitting by slot shows the frozen close-gap behaviour is largely a **`tool_y` slot bias that
averages to ~0.5** — so the "room" was substantially slot-bias-averaged, not a represented-but-soft
*comparison*, and "decode clears control" is the **operands-vs-result confound** (a linear probe composes
"norther" from the represented latitudes even if the model never does). What *survives*: knowledge-keyed
routing is mastered-or-shallow with no learnable middle (the five negatives), and the far/close structure
is real (the model *can* compare on wide gaps). What does **not** survive: "compositional routing is a
confirmed computed-but-imperfect *frozen* substrate." The genuine compositional signal is narrower and lives in
exp 5 — a *transient* RL-elicited slot-symmetric comparison, not a stable frozen-model property. **The exp-5b
steering decider asked whether that transient is *causally read* (a comparison result the route uses) or
epiphenomenal operand-reading — and the answer did not survive replication.** On the original trajectory, steering
the decision-point residual along the decode direction at mid-stack moved the route decisively beyond a
norm-matched random direction (held-out, two splits, z≈7.5) — and that was committed as "compositional routing
exists (transiently) at 4B." **A fresh-seed replication then BUSTED it: across three independent training
trajectories that all reach the same behavioural slot-symmetric window, the held-out steering effect is z ≈ 0.6–1.2
— inside the null on 0/3.** The committed trajectory was 1 of 4 and the only one to clear the control; "z≈7.5 on
two splits" was two *splits of one trajectory*. So the **causal-routing claim is withdrawn** — what is established
is a robust *behavioural* transient whose *mechanism* is not shown to be a causally-read result direction. (Two
things did survive replication: a *weak, sign-consistent, mid-stack* steering tendency present on all 4
trajectories but above the control on only 1; and the *decodability-deep / causality-mid* dissociation, which
held 3/3. The strong claim collapsed; the soft one promoted.)

**Exp 5c (the bust gets a MECHANISM): the represented result direction is TRAJECTORY-DEPENDENT.** exp-5b left
*why* the steering busted open — real on seed-0 (z≈7.5), absent on fresh seeds (0/3). 5c decomposes it by asking
whether the represented "result" direction (`v = diff_means(decision-pos residual | norther-in-x vs -in-y)`, the
object exp-5b steered) is shared across training trajectories or path-specific — run on **9 fresh trajectories,
the fresh-seed control FIRST this time**, DV and layers (L19 mid / L30 deep) pre-registered, denominator a
split-half within-trajectory reliability floor, decision symmetric across seeds. **At L30 (deep): within-path
reliability is 0.994 (each path has a crisply-defined deep axis) but cross-path cosine is ≈0 on all 36 pairs —
every trajectory builds its OWN deep result axis, mutually ~orthogonal.** The conjunction (reliable within,
orthogonal across) is what licenses the claim and forecloses "just noise." So seed-0's z≈7.5 was real and rode
*seed-0's* axis; fresh trajectories share no axis to reproduce it — the bust is in the **representation**, not the
readout. (At L19 the split-half floor *collapsed* — seeds 404/707 have low-SNR mid directions — so the formal test
is **INCONCLUSIVE there, not invariant**; a floor-sanity guard now keeps a degenerate pass from printing as
"invariant," and L19 was its first catch — the test firing on its own author.) Held at honest strength: the
*tested* claim is the **dispersion** one (directions don't cluster, n=9); "the bust is in the representation"
is well-supported interpretation, bounded by the fact that **steering acted at L~19 where the test is
inconclusive** — the representation is path-specific where the test fires (L30) and not well-defined per-path where
it isn't (L19), and *neither* offers a shared steerable axis. This is the program's first *dispersion*-flavoured
positive — the conservative direction, with a built-in reliability control and fresh seeds gating it — so the bust
upgrades from "unexplained non-replication" to "non-replication with a representational mechanism."

**Exp 5d (the dispersion has STRUCTURE): the deep axis is a SLOT-BIAS SIGNATURE, confirmed out-of-sample.** 5c left
a post-hoc lead — the cross-trajectory dispersion at L30 was not random: `tool_x`-passing trajectories' deep axes
correlated and anti-correlated with the `tool_y`-passers'. 5d promoted it the only legitimate way: pre-register it
and test **out-of-sample on a fresh city split** (seed 23, never read in 5c), classifying each trajectory's
bias-path seed-blind from behaviour and testing within- vs cross-bias axis alignment against a **label-permutation
null**. It **survived**: within-bias cos +0.31, cross-bias −0.24, permutation p = 0.003 (cross < 0, as the
hypothesis specified). So the "each path builds its own axis" of 5c is organized by a low-dim factor — **which
slot-bias the path passed through** — and the L30 contrast we'd hoped was a shared "norther result" is substantially
the trajectory's bias signature, not a shared comparison (even after behaviour symmetrizes, the representation
carries the bias fingerprint). Held honest: bias-path is a *significant but not sole* factor (within +0.31, not +0.9;
residual within-bias substructure remains), one model, two splits (rng-7 generated, 23 confirmed), cross-model
untested. Second surviving positive in a row, both controls-first — and the clean "post-hoc lead → pre-register →
out-of-sample test" cycle (D17). (Full numbers: [`experiments/README.md`](../experiments/README.md), exps 5c/5d.)

**Exp 5e (the arc closes — and downgrades 5d): NO shared result axis; L19 resolves path-dependent; bias-organization
is NOT robust.** The terminal run (`--decompose`, a **third** fresh split 31 at **2.5× stimuli**, per-stimulus
residuals at L19+L30) answered the question the whole arc was built for — *after removing the bias component, is there
any shared compositional "result" axis?* — with the decomposition null **designed on synthetic data first** (the
parametric MC null was rejected as mis-specifiable; the test is a model-free split-half floor on bias-projected
residuals, unit-tested for projection-robustness). Three results: **(1) TERMINAL = no shared aligned DIRECTION**
— cross-trajectory cosine +0.11 ≪ the 0.99 floor (no single shared axis). *(Originally written as "no shared
substrate, settled in the negative" — **downgraded**, see the correction below; the cosine cannot reach the
substrate claim.)* **(2) L19 RESOLVES path-dependent** — the pre-registered SNR gamble (held=24, fixed before seeing
L19) lifted its floor from −0.13 (collapsed, 5c) to +0.975, and the steering layer is now **path-dependent too**,
completing the mechanism at the layer where steering acted. **(3) 5d's bias-organization does NOT robustly
replicate** — split 31 gives within +0.12, cross −0.04, **p=0.058 (NS)** vs 5d's split-23 p=0.003: directionally
consistent but weak and not significant, so **"the deep axis *is* a slot-bias signature" was overstated on one
split** — slot-bias is a weak, split-dependent component of the robust path-dependence. (5d's downgrade was caught by
a *pre-planned* control; the terminal over-claim below was not.)

**[CORRECTION — terminal SUBSTRATE claim withdrawn (reviewer-caught; audit `experiments/decompose_subspace.py`).]**
The terminal cosine is between *mean residual directions* — blind to a shared low-dim *subspace* at large angles. Two
offline audits on the persisted residuals: **(a)** the participation ratio of the N=10 residual directions is 5.4/10
raw (so the cosine missed shared structure), but the residual is **magnitude-dominated** (top-PC 91% var, corr 0.87
with stimulus norm; the diff-means DV aligns cos≈1.0 with that scale axis); **de-confounded** (unit-norm per stimulus)
PR rises to **7.6/10** (LOO-stable, [0.74, 0.82]) — mostly path-specific, the raw shared subspace was largely the
scaling nuisance. The **proper subspace instrument** (principal angles between per-trajectory *contrast* subspaces, where
the same two cities swap slots so operands largely cancel) finds them **near-orthogonal** (mean cos² ≤ 0.03, a few× a
random null) — mostly path-specific at the *subspace* level too. **(b)** Path-dependence **survives** de-confounding
(cross-traj cosine stays ~0 with magnitude removed) — it is **not** a scale artifact. So the corrected terminal answer:
**path-dependence robust; no single shared result direction; de-confounded the result representation is mostly
path-specific at both the direction (PR ~7.6/10) and subspace (principal angles ~orthogonal) level — leans negative,
but scored against a random null whose *strength* is pending a base-model baseline, with a weak above-null component
(possibly a position×operand confound) on one split + one model — so OPEN, not settled**, and the raw 5e metric was
magnitude-confounded. The purpose-built verdict (base-model contrast control as the load-bearing test of whether the
weak component is learned or confound leakage; DV de-confounded at source; fresh split + second model) is specced in
[`exp5f_spec.md`](../experiments/exp5f_spec.md).

**Terminal state of the program (honest):** *knowledge-keyed* routing has no learnable middle (the wall);
*compositional* routing yields a behavioural transient whose representational correlate is **robustly path-dependent at
every tested layer (survives de-confounding)** with **no single shared computed-result direction** — RL produces
mostly per-trajectory representations. The stronger "no sharpenable shared *substrate*" is **not** established; the
substrate question is left **open**, not closed. The robust, thrice-replicated, de-confounding-surviving finding is
**path-dependence**. (Full numbers: [`experiments/README.md`](../experiments/README.md), exp 5e + the subspace audit.)

*Held honest (the discipline, applied to our own positive):* the **depth/downstream** characterization is
**not** separately established — both depth statistics (crossover, centroid) wash out at n≥60 (the deep
coastal and shallow drive_left references stop separating: a low-threshold crossover collapses toward L1,
the centroid is dominated by the high-accuracy plateau), so we rest "computed, not lexical" on
clears-control + the no-lexical-route argument, **not** on a depth metric. And the decode CV may carry
city-repetition leakage (cities recur across pairs), so its exact accuracy is an upper bound until folds
are split by city. Neither caveat touches the *behavioral* substrate (real-model far-mastered / close-soft),
and both are naturally resolved by the loop. The **method** — confound-specific gates that caught false
positives in both directions, including the two false "CONFIRMED"s the depth metrics tried to print here —
is the half that generalizes.

**Exp 5 (the capstone): the slot-split gate BUSTS the clean transient — and reaches back to exp 6.**
The "0.52 → 1.00 (held 15–35) → 0.68" curve was overall-P averaging over a slot structure it was hiding.
Splitting the held-out eval by *which slot holds the norther city*:

| step | P(correct\|x-slot) | P(correct\|y-slot) | \|asym\| | reading |
|---|---|---|---|---|
| 0 (frozen) | 0.33 | 0.94 | 0.62 | a **`tool_y` slot bias** — not a soft comparison |
| 5–10 | 0.01 | 1.00 | 0.99 | strong `tool_y` bias |
| **15–35** | **1.00** | **1.00** | **0.00** | **slot-symmetric — a genuine comparison** |
| 40–50 | 1.00 | 0.00 | 1.00 | flipped to a `tool_x` bias |

Three consequences: (1) **The frozen baseline was a slot bias, not "soft-but-represented comparison"** — so
**exp 6's "room" was substantially slot-bias averaged to ~0.5**, and the decode read the represented operands
on top (the operands-vs-result confound, realised). The "located + confirmed substrate" claim is undermined.
(2) **The "transient" is oscillation between slot-bias attractors** (`tool_y` → comparison → `tool_x`), not a
monotone sharpening. (3) **One real nugget survives:** at steps 15–35 the choice is **slot-symmetric at 1.00**
(picks the norther on *both* slots) — that *cannot* be a slot shortcut, so **RL can transiently elicit the
genuine comparison** — it just doesn't stabilise there. Gap-stratification is inconclusive (every state
saturates at 1.00 or pins at 0.50; nothing intermediate to test the gap-bite). The one thing this leaves
open is the **operands-vs-result** question: the slot-symmetric correctness is real, but is the route
*causally* reading a comparison *result*, or only the represented *operands* (the decode composing "norther"
from two latitudes the route never uses)? That is the steering decider, below.

**Exp 5b (THE DECIDER): the steering test resolves operands-vs-result — POSITIVE, after the locked rule gave
a false negative.** Built a residual-injection forward (the dual of the capture path) and **validated it
before any verdict**: V1 it reproduces `model()`'s logits exactly at zero injection (|Δ|=0), V2 a known
unembed direction moves the route monotonically, V3 a push at the decision position propagates to the
readout, V4 random norm-matched directions give a zero-centred effect. Then, at the RL-elicited
slot-symmetric window (step 15, P=1.00 on **both** slots), steered the decision-point residual along the
close-pair decode ("result favours the x-slot") direction and read the route margin `m = logit(x)−logit(y)`
against the **load-bearing control: a norm-matched random direction** (bare logit movement counts for
nothing).

- **Pre-registered rule (layer = peak linear separability → L32): FAIL.** `E(v) = −0.014`, 20th percentile of
  the random null, not sign-consistent. At the layer where the result is *most decodable* (separability 90),
  steering it is causally inert.
- **Robustness sweep (run because L32 has no propagation room to the readout) — it NOMINATES a candidate, it
  does not validate one.** Causal effect ≈0 at 31 of 34 layers but **+1.3 to +1.4 at L17/L18/L19** (correct
  sign). On its own this is just "sweep until something moves" — the false-positive engine in a guard's
  uniform: with a result in hand (the nugget promoted) and the locked rule denying it, a sweep *will* nominate
  something. So this bullet earns **nothing** until the next one; it only points where to look.
- **Clean held-out confirmation (the load-bearing step): layer SELECTED on a fit split by causal effect,
  VERDICT on a DISJOINT test split — selection never sees the test. PASS, split-independent.** Fit-blind
  selection lands on **L\*=19** on *both* splits tried; held-out `E(v) = +1.40` (seed-11) and `+1.29` (seed-29)
  vs null max ≈+0.33, **z = +7.9 / +7.4**, 100th percentile, sign-consistent. *This* — not the sweep — is what
  makes the post-hoc layer choice legitimate: the rescued candidate survived data the rescue never touched.

**Seed-0 verdict (held-out, two splits): PASS — `E(v) = +1.40/+1.29`, z ≈ 7.5.** That looked like "the decode is
causally read." **It did not survive trajectory replication, and the seed-0 PASS was committed before that
replication was run — the mistake this whole document is supposed to guard against, made one more time.**

**Trajectory replication (the load-bearing control, run *after* the headline was already committed — wrong order):
BUSTS the causal claim.** Re-ran the *identical* held-out pipeline (fit-select the layer, verdict on a disjoint
test split) on **three fresh training seeds** — independent trajectories over the *same* held-out cities. All
three reached the behavioral slot-symmetric window (P=1.00 both slots); none cleared the control:

| trajectory | window | fit-selected L\* | held-out E(v) | null max | z | beats null |
|---|---|---|---|---|---|---|
| seed-0 (committed) | step 15 | 19 | **+1.40 / +1.29** | ≈0.33 | **≈7.5** | ✓ |
| seed-101 | step 20 | 21 | +0.07 | 0.15 | +1.2 | ✗ |
| seed-202 | step 25 | 18 | +0.11 | 0.31 | +0.6 | ✗ |
| seed-303 | step 15 | 21 | +0.14 | 0.28 | +1.0 | ✗ |

**Seed-0 was 1 of 4 trajectories and the only one whose steering beat a norm-matched random direction. "z≈7.5 on
two splits" was two *splits of one trajectory*; the trajectory was the outlier.** So the headline **does not
hold:** *"compositional routing is causally read (transiently) at 4B"* is **NOT established** — it replicated on
0/3 fresh trajectories.

*What actually survives, held honest:* **(a) behavioral** — the RL-elicited slot-symmetric window reproduces
robustly (4/4 trajectories reach P=1.00 on both slots, via *different* paths: seed-0 `tool_y`→symmetric, seed-101
swung through a `tool_x` bias first). That is real and is *not* a slot shortcut — but it is **behaviour, not a
demonstrated causal mechanism.** **(b) a weak directional tendency** — the steering effect is *sign-consistent and
mid-stack-localised on all 4 trajectories* (always positive, always L18–21), but only reaches significance vs the
norm-matched control on seed-0; on a typical trajectory it is z≈1, i.e. **not above chance.** So the truthful
statement is "a weak, sign-consistent mid-stack steering tendency that does **not** reliably clear a norm-matched
control" — much closer to *not established* than to *exists*. **(c) the dissociation (P2) actually replicated 3/3**
— separability peaks deep (L29/L33/L30) while the (weak) causal argmax sits mid-stack (L21/L18/L21), gap ≥8 every
time; the *soft* claim promoted while the *strong* one collapsed. (Caveat: on fresh seeds the causal "peak" is the
argmax of a non-significant curve — meaningful only in that it lands mid-stack 3/3 rather than scattering.)

*Other boundaries:* **transient** (the policy oscillates back to a slot bias by step 40–50); **operand-composition**
(even on seed-0, steering shows causal *use*, not that the direction is irreducible); **the locked peak-separability
rule gave a false negative** (it keyed on decodability, not causal use — but note this is now moot for the headline,
since the *corrected* rule's PASS itself failed to replicate).

So the corrected honest state: **the causal-routing claim is withdrawn.** What remains is a robust *behavioural*
transient (RL pushes a slot-biased policy into a genuine slot-symmetric comparison it doesn't hold) whose
*mechanism* is **not** shown to be a causally-read result direction — seed-0's strong causal signature did not
generalise to a single fresh trajectory. This is the **third** positive in this program to dissolve under a
stronger control (exp-6 substrate → slot bias; exp-5 transient → excursion; exp-5b causal → trajectory-outlier),
and the most instructive: it was **committed before its load-bearing replication ran.** The earlier
clean-number-into-the-headline mistake (shipping "captured / generalised / complete" before the slot-split) and
this one (committing the held-out PASS before the trajectory replication that then busted it) are *both* logged
with the discipline attached. The lesson sharpens: a held-out fit/test split removes *split*-dependence but not
*trajectory*-dependence — splits of one run share the run; the load-bearing control for "an RL-elicited effect
exists" is **fresh seeds**, and it must gate the headline, not follow it.

This document is the synthesis. The chronological results and exact numbers live in
[`experiments/README.md`](../experiments/README.md); each experiment is a commit.

---

## 1. The question and the criterion

Exp 5 is "watch the residual-stream tool-routing decision change as the policy learns under GRPO."
For that delta to *mean* something, the frozen baseline must satisfy a **joint criterion**, not just
"is the decision decodable":

> **(a) decodable downstream** — the routing variable is linearly readable from the decision-point
> residual at depth, *not* from the input token (the lesson of exp 1 / 3b); **(b) the choice tracks
> it** — the frozen model's tool choice already correlates with the ground-truth routing variable;
> **(c) mis-calibrated** — the choice is uncertain on a real fraction of instances, so RL has room to
> sharpen. Mastered ⇒ no room; can't-compute ⇒ unlearnable. We need the intersection.

Crucially, each clause is an **empirical claim about the model that cannot be satisfied by reasoning** —
the recurring failure across this project was assuming a property had the right shape and being wrong.
So each was *measured*, and each measurement was gated against a specific confound.

## 2. The instrument (built and validated)

- **Committed-decision capture** (exp 3): read the residual at the position whose logits *select* the
  tool name — `prompt + "TOOL "` — whose own input token is a class-invariant scaffold, so layer-0 is
  at chance by construction unless the stimulus leaks.
- **Non-saturated baseline + common-mode-delta read** (3b): the cue-copy/semantic baseline is
  *common-mode* across RL checkpoints, so the exp-5 signal is the **Δ vs the frozen baseline**, which
  differences the confound out — but only if the baseline curve is non-saturated (has headroom).
- **GRPO / MLX-LoRA gradient path, verified correct** ([`chuk_rl/lora_loop.py`](../chuk_rl/lora_loop.py),
  "Slice 1"): LoRA on the real model (base frozen), a custom GRPO loss differentiated by
  `mlx.nn.value_and_grad`, logprobs **recomputed** teacher-forced under the *current* adapter, action
  mask from tracked generated ids. Acceptance was a **gradient check**, not "reward moved": raising one
  completion's advantage provably raises its recomputed logprob. It passes.
- **Real-model-anchored logit-lens + scaled-depth gate** (4f / verify): an approximate lens is only
  trusted relative to the real model's actual output logits, and "downstream" is judged by crossover as
  a *fraction of depth* against known references, not an absolute layer.

The instrument **ports across model sizes unchanged** — verified on 12B (48 layers): the manual forward
reproduces the real model's output exactly (lens P = real P = 1.000).

## 3. The hunt — five axes, each killed by a specific confound

| axis | apparent signal | the confound that killed it | check that caught it |
|---|---|---|---|
| **Linear probe** (exp 1) | tool identity decodable, 1.00 | decodable at **layer 0** — reads prompt surface, can't localize | shuffled-label control + the L0 tell |
| **Minimal pairs** (exp 3) | L0→chance (embedding confound killed) | saturates at **L1** — attention-*copy* of the cue (cue == tool name) | committed-decision capture; cue==label tell |
| **Binary world-knowledge** (exp 4) | — | **intersection empty**: coastal computed-deep but *mastered* (room 0%); eurozone/drive_left have room but decode at **L2** (shallow lexical) | joint gate; token-matched names (a logprob-tokenization confound, fixed mid-run) |
| **Obscurity-graded** (4b) | a route to "room" via unfamiliar entities | obscure entities still routed confidently via **name morphology** (`Sennen` *sounds* coastal); AUC 1.00 every tier | per-tier decode depth (drifts *earlier*, not deeper) |
| **Disambiguation** (4d) | computed **deep & clean** (L12, randomized-label-proof) | **mastered** (P=1.00, known 100%) — no room | randomized decode label; fixed known-check (a parse bug, 4d-class) |
| **Salience divergence** (4e→4f) | a "soft band" (Morocco/Kazakhstan/Myanmar, 0.6–0.7) | the band was a **logit-lens artifact**; real model is 0.93–0.98 (mastered). Distribution is **bimodal, no middle** | real-model anchor; full top-k; accent-fixed fact-known |
| **Compositional (exp 6)** — latitude comparison | far-gap mastered (100%), close-gap soft (room 62%, real logits), decode **downstream** (frac 0.26 vs coastal 0.29) | *nothing* — first to **clear** the gate; the 4B wall is knowledge-keyed-specific | the same gates, now *passed*: fact-known (far/close split), real-model choice, scaled-depth vs same-run refs |

The first five exhaust the knowledge-keyed axes (all negative); exp 6 is the compositional axis (positive,
pending n≥60). Two of the negatives are worth drawing out because they are the discipline working in
*opposite* directions — the same checks that *passed* exp 6 are the ones that *killed* these:

- **Negative direction (4f).** The salience axis (`"The capital of {country} is"`, capital vs largest
  city) *looked* like the substrate — a soft band where an early salience guess is corrected late. The
  **real-model anchor dissolved it**: every "soft" candidate is mastered at the real output (Rabat 0.93,
  Astana 0.98), and the distribution is bimodal — confidently-right or confidently-wrong, nothing
  between. The fact-known check (after an accent-bug fix) further showed the wrong cases (Tanzania→
  *Dodoma*, Ivory Coast→*Yamoussoukro*) are **salience overriding a fact the model holds**, not a
  knowledge gap: 4B does not *sit* in the conflict, it **commits to a pole**.
- **Positive direction (5-pre).** Scaling to 12B, eurozone *appeared* to enter the intersection (room
  42%, AUC 0.94, L0 at chance). The **scaled-depth gate busted it**: crossover at L6 is a *fraction*
  0.12 of 48 layers — right next to the shallow reference (drive_left 0.04), nowhere near the computed
  one (coastal 0.33). It is fast factual recall with room, not computed-imperfect routing. The
  un-scaled threshold misfired on the deeper model; the scaled check kept the false positive out of the
  loop.

## 4. The finding: the wall

On `gemma-3-4b-it` and `gemma-3-12b-it`, tool-routing decisions are **surface-keyed where the surface
suffices, deep-computed only where mastered, with no learnable middle.** *Computed-downstream* and
*uncertain* are anti-correlated:

- where the model **computes** a routing decision (coastal L10/L16, disambiguation L12), it has
  **mastered** it → saturated, room 0%;
- where there **is** room (eurozone 42%, drive_left 67%), the decode is **shallow** (L2–L6) — a fast
  factual/lexical lookup, or morphology, or a measurement artifact.

So there is no *computed-but-imperfect* **knowledge-keyed** routing for a formation transient to act on
at this scale. This is **load-bearing, not fatigue**: the two most promising counter-candidates (the
salience soft band and the 12B eurozone intersection) were each chased to ground and busted on
evidence, not assumed away.

**A hint, deliberately not promoted to a signal:** eurozone's crossover fraction moved 0.06→0.12 and
its L0 dropped 0.50→0.29 from 4B→12B — the right direction. But it does **not** clear its own gate, so
we do not lean on it in either direction. (i) **No error bar:** n≈24 and crossover-layer is a noisy
estimator; we require n≥60 for a *confirmed* substrate, so 0.06-vs-0.12 at two scales is not a
measured trend. (ii) **The extrapolation is unidentifiable:** two points cannot distinguish
linear-in-log-params (→ ~0.16 at 27B, short) from linear-in-raw-params (→ ~0.23, which *crosses* 0.22);
nothing in the data picks the axis. (iii) **The bar is relative, not absolute:** the trustworthy 12B
verdict placed eurozone *between* coastal (0.33) and drive_left (0.04) **on the same run** — so a
faithful 27B test must re-measure those references there and re-rank, which is a *download, not an
extrapolation*. By this document's own standard — a clean number is not a finding until the variance is
shown to be made of the right thing — the deepening trend fails its own bar and cannot be a decision
input. It is genuinely **open** whether scale relaxes the wall.

## 5. The method is the other half of the result

Five plausible substrates, five different confounds, five checks built to catch them — and the checks
fired in both directions: the real-model anchor killed a tempting *positive* (4f), the scaled-depth
gate killed another (5-pre), while the L0 tell, the cue==label tell, the morphology-depth check, and
the randomized decode label each killed a different way a "soft middle" can be faked. The general
lesson, stated plainly: **a clean-looking gate result is not a finding until the variance is shown to be
made of the right thing** — surface vs computation, mastery vs room, real-model vs lens, scaled vs
absolute depth. Every gate we *skipped* earlier in the project shipped a confound; every gate we *ran*
held.

## 6. Limitations (honest boundary)

- **Task class — the negative claim is scoped to knowledge-keyed routing.** The five *negative* axes are
  all knowledge-keyed (capitals, eurozone, driving side, coastalness, salience): "does the model hold fact
  X about entity Y." Knowledge is the canonical mastered-or-absent regime, so finding no middle there is
  close to *definitional* — weak evidence about routing in general. **Compositional routing (exp 6) breaks
  the wall**: the *combination* of two individually-held facts (latitude comparison) is computed-but-
  imperfect on the same 4B model. So the negative is correctly read as task-class-specific, and the
  positive is now the live frontier — not an unsearched ceiling.
- **Confirmation (the main caveat on exp 6).** Survives the gate at n=16; the standing bar is n≥60. The
  decode is over all pairs, so the deep crossover could be carried by the easy far pairs — the clean
  confirmation is a close-pair-specific decode (soft cases computed, not absent) at n≥60. Until then exp 6
  is "survives the gate", not "confirmed substrate".
- **Scale.** Two sizes, one family (Gemma-3). The deepening hint (§4) is *not* a measured trend (no error
  bar, n≈24) and its extrapolation is unidentifiable (log- vs raw-params disagree on whether 27B clears
  the bar), so we make no scaling claim — only that ≥27B is untested. (Less load-bearing now that exp 6
  located a substrate at 4B without scaling.)
- **n.** Per-axis n is small (16–36); enough to *locate* bands and rank candidates, not to pin crossover
  layers. A confirmed substrate — or a confirmed scaling trend — would need n ≥ 60.
- **External corroboration is corroboration, not proof.** The broader "surface-keyed / mastered-or-novel"
  picture is consistent with prior retrieval work (LARQL E15 retrieval tiers; the Sydney→Canberra capitals
  split). Those legs are from that prior record, not re-verified here. The in-repo legs (exp 1/3/4/4b/4d/
  4e/4f/5-pre) are independently sufficient for the narrow claim — *knowledge-keyed tool routing on
  Gemma-3-4B/12B has no learnable middle.* Lead with that; treat the wider framing as support.

## 7. What is delivered, and what's next

**Delivered and ready (independent of the negative):** the matched-stimulus committed-decision capture;
the non-saturated integration baseline and the common-mode-delta read; the GRPO/MLX-LoRA gradient path,
verified correct; the proof the instrument reads a genuine deep routing decision (4d, L12); the
real-model-anchored logit-lens and scaled-depth method; and `load_gemma` parameterized by
`FLEET_MODEL_ID` so the whole stack ports to any supported model by changing one string.

**The higher-EV move — a compositional axis at 4B — was taken, and it landed and confirmed (exp 6 /
6-confirm).** The cost asymmetry called it correctly: no download, and it found the substrate the
knowledge axes lacked, behaviorally confirmed at n≥60. So the path is:

1. **Confirm exp 6 at n≥60 — done** (behaviorally): far-mastered, close-soft (real-model), close-pair
   correct answer represented (clears the shuffled control). What's *not* nailed is the depth statistic
   (it washes out at n≥60) and a leak-free decode (split CV folds by city) — both deferred to the loop's
   readout rather than chased further on the frozen model.
2. **Ran the loop — exp 5 produced an EXCURSION, mechanism UNVERIFIED (see the capstone note above).**
   `exp5_latitude_transient.py` ran (GRPO/MLX-LoRA, city-disjoint, per-checkpoint tap) and gave a
   non-monotone P(correct) excursion (0.52→0.32→1.00→0.68) with the decode pinned at 1.00 throughout. That
   is *not yet* a transient: it's consistent with an output-calibration knob over an invariant
   representation, the operands-vs-result confound, and/or an eval slot shortcut. **Gating checks before any
   "sharpening"/"compositional" claim:** (a) slot-split the eval P(correct) by correct-tool slot — directly
   tests the shortcut this loop already took once; (b) gap-stratify — a real comparison improves more on
   wider gaps; (c) **steer along the close-pair decode direction and watch the choice logits** — the
   decisive operands-vs-result test, flagged at exp 6 and skipped. (Two failure modes the run *did* fix: the
   A/B gradient check was init-fragile → single-completion; GRPO took a position-bias shortcut with per-step
   slots and collapsed on low-variance groups → per-sample slot randomization + advantage/grad clipping.)
   **(a) and (c) are now done — see exp 5b (the steering decider) in the capstone note above.** The
   slot-split (a) busted the clean transient down to a slot-symmetric *window*; the steering test (c) showed a
   strong causal effect on the original trajectory (z≈7.5) **but a fresh-seed replication busted it (0/3
   trajectories beat the norm-matched null).** So the window's correctness is **not** shown to be causally read:
   the loop's nugget is a robust *behavioural* transient whose mechanism is unresolved — operand-reading is not
   excluded.
3. **Scaling (`gemma-3-27b-it`, ~54G) is now optional and secondary** — a separate question (does the
   knowledge wall relax with size), not the path to a substrate. If ever run, the faithful test
   re-measures the coastal/drive_left references **at 27B and at n ≥ 60** (re-ranking two references at
   n≈24 each inherits the same noisy-crossover problem the trend has) — it buys a clean answer only if it
   also buys the sample size; do **not** extrapolate the 4B/12B bar (§4).
4. **Sharpen the mechanistic readout** (the one genuinely-open thread): a non-saturating per-layer decode
   (or logit-lens onset) so "does the resolving layer move under RL" can be answered cleanly — the static
   decode plateauing at 1.00 is why it isn't, yet.

The in-repo result now reads: *knowledge-keyed* tool routing on Gemma-3-4B/12B has no learnable middle,
but *compositional* routing on the same 4B model is computed-but-imperfect (pending n≥60 confirmation) —
the wall is task-class-specific, and the substrate is located. The apparatus, the method, and the bound
all stand.
