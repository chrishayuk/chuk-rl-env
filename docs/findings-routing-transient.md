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
confirmed computed-but-imperfect substrate." The genuine compositional signal is narrower and lives in
exp 5 — a *transient* RL-elicited slot-symmetric comparison, not a stable frozen-model property.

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
saturates at 1.00 or pins at 0.50; nothing intermediate to test the gap-bite). **Still open:** the steering
test (does the decode direction *causally* move the choice logits?) — the operands-vs-result question, now
on the 15–35 window specifically.

So the honest state: **not a clean transient, and the substrate claim is weaker than first banked.** What
holds: a slot-bias-dominated policy that RL can *transiently* push into a genuine slot-symmetric comparison
(15–35) without holding it. The clean-number-into-the-headline mistake here — shipping "captured / generalised
/ complete" before the slot-split — is logged as the method's own failure, caught one step too late.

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
