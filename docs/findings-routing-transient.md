# Is there a routing transient to watch? A substrate hunt on Gemma-3-4B / 12B

**TL;DR.** We set out to watch a tool-routing decision *form* inside a small LLM while it learns
under RL (the "exp-5" learning transient). Doing that needs a model whose routing is **computed-but-
imperfect** — represented deep enough to be a real decision, yet unsure enough that RL has something
to sharpen. We built and validated the full instrument to measure it, then went looking for such a
substrate. We did not find one on `gemma-3-4b-it`, and a port to `gemma-3-12b-it` did not find one
either. Across **five candidate axes and two model sizes**, *computed-downstream* and *uncertain* came
out **anti-correlated**: where the model computes a routing decision it has already mastered it (deep
+ saturated); where it is unsure, the signal is shallow (lexical/morphological), novel (unknown), or a
measurement artifact. There is **no learnable middle** for a formation transient to live in at this
scale. That bound — and the discipline of confound-specific gates that produced it — is the result.
The apparatus is validated and ready; it runs unchanged against a larger model the moment one exhibits
the substrate.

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

Two of these are worth drawing out because they are the discipline working in *opposite* directions:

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

So there is no *computed-but-imperfect* routing for a formation transient to act on at this scale. This
is **load-bearing, not fatigue**: the two most promising counter-candidates (the salience soft band and
the 12B eurozone intersection) were each chased to ground and busted on evidence, not assumed away.

**The one live signal** is a **modest deepening trend**: eurozone's crossover fraction moved 0.06→0.12
and its L0 dropped 0.50→0.29 from 4B→12B — the right direction, still under the 0.22 "computed" bar.
Linear extrapolation puts 27B around 0.16–0.18, i.e. likely still short. Whether the trend crosses or
plateaus at larger scale is **open** (and the cached Gemma-4 models are unsupported by the installed
`mlx_lm`, so the clean next rung — `gemma-3-27b-it` — is a download, not a local run).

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

- **Scale.** Two model sizes, one family (Gemma-3). The trend hints the wall may relax with scale; we
  have not tested ≥27B.
- **n.** Per-axis n is small (24–36); enough to *locate* bands and rank candidates, not to pin exact
  crossover layers. A confirmed substrate would need n ≥ 60.
- **External corroboration is corroboration, not proof.** The broader "surface-keyed / mastered-or-
  novel" picture is consistent with prior retrieval work (LARQL E15 retrieval tiers; the Sydney→Canberra
  capitals split). Those legs are from that prior record, not re-verified in this repo. The in-repo legs
  (exp 1/3/4/4b/4d/4e/4f/5-pre) are independently sufficient for the narrower claim — *binary tool
  routing on Gemma-3-4B/12B has no learnable middle.* Lead with that; treat the wider framing as support.
- **Domain.** Tool routing specifically. Other decision types may differ.

## 7. What is delivered, and what's next

**Delivered and ready (independent of the negative):** the matched-stimulus committed-decision capture;
the non-saturated integration baseline and the common-mode-delta read; the GRPO/MLX-LoRA gradient path,
verified correct; the proof the instrument reads a genuine deep routing decision (4d, L12); the
real-model-anchored logit-lens and scaled-depth method; and `load_gemma` parameterized by
`FLEET_MODEL_ID` so the whole stack ports to any supported model by changing one string.

**To resume the hunt:** point `FLEET_MODEL_ID` at a larger model (`gemma-3-27b-it`, or Gemma-4 once
`mlx_lm` supports it), re-run the exp-4 joint gate **with the scaled-depth rigor**, and check whether a
property crosses into computed-downstream *with room*. If one does, it is the exp-5 task — and
`lora_loop.py` runs the learning-transient capture against it with no apparatus changes. If the wall
holds at 27B+, that sharpens this result from "no substrate at 4B/12B" to "no substrate up to N", which
is a stronger statement about where RLVR-mechanistic-interpretability of routing needs to be done.
