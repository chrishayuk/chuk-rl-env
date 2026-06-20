# exp 5f (spec, PARKED) — substrate verdict, purpose-built

**Status:** parked spec. Fresh-compute, sits **behind E4** in the queue (does not gate E4 = Shannon Gemma-FFN).
Not yet run. Attribution un-braided: this is GRPO compositional-routing, lives with exp-5e in chuk-rl-env.

**Goal.** Move the compositional-result *substrate* question from "leans negative, **open**" (exp-5e + the
`decompose_subspace.py` audit) to **settled, either direction** — and specifically resolve the one piece of positive
signal in the terminal result: whether the **weak above-null shared-subspace component** is a learned shared
substrate or **base-model confound leakage**.

## Why this is purpose-built, not generic rigor

The audit found the RL contrast subspaces **near-orthogonal** (principal-angle mean cos² ≤ 0.03) with a **weak
above-null component**, and argued the operand confound was favorable ("operands would push toward alignment; we
saw near-orthogonality"). That directional argument is mostly right but **stands in for a magnitude measurement**,
and it has a specific failure mode:

The per-pair contrast swaps the **same two cities** between slots, so "city identity cancels" — **but only if the
base model encodes a city symmetrically across the two slot positions.** If slot *position* carries representational
weight (city-in-slot-x ≠ city-in-slot-y in the base model — plausible given this program's position-dependent-encoding
findings), the contrast does **not** cancel the operand; it measures a **position×operand interaction** that is
**shared across all trajectories because it is a base-model property.** That would appear as exactly the **weak
above-null shared component** the audit flagged as "could itself be residual nuisance."

So the operand-cancellation assumption and the weak shared signal are **not independent**: the most likely source of
the residual shared component is precisely the confound the contrast was meant to remove. The base-model control is
therefore not a loose-end cleanup — it is **the test of whether the only positive signal in the terminal result is
real or the confound leaking.** That is what raises it from nice-to-have to load-bearing.

## The three controls (exp-5e couldn't do these, by design)

1. **Base-model contrast control (the load-bearing one).** Run the identical per-pair city-swap contrasts through the
   **base model, no RL**; treat seed/sampling variation as the "trajectories"; compute the same per-trajectory
   contrast subspaces and their principal angles.
   - **Settles NEGATIVE** iff: base-model contrast subspaces are themselves near-orthogonal (operands genuinely
     cancel) **AND** the base-model shared component ≈ the RL model's weak above-null component — i.e. the residual
     shared signal is **fully explained by the base model, nothing learned.**
   - **REOPENS** iff: base-model subspaces show meaningful alignment (operand/position leaks) — then RL
     near-orthogonality is *more* surprising, not less, and the weak shared component must be decomposed **against the
     base-model baseline, not a random null.** (The random-vector null was never the right comparison for a confound
     that has structure — the audit's own lesson, applied to its successor.)

2. **De-confounded DV at source, not post-hoc.** exp-5e removed the magnitude confound by unit-norming **after** the
   fact. Cleaner: regress per-stimulus norm out of the residual **before** forming the contrast (or capture so scale
   isn't entangled), so the DV is **constructed** de-confounded, not corrected. Also check the magnitude removal
   didn't itself induce structure — unit-norming projects onto a sphere, which is **not neutral** for subspace
   geometry at small angles.

3. **Fresh split + ideally a second model.** Everything terminal is split-31, one model. A fresh split tests whether
   near-orthogonality **replicates**; a second model (even a different Gemma size) tests whether it is a property of
   **compositional RL** or of **this network**. Path-dependence has three splits; the substrate result has **one** —
   that asymmetry is the honest gap, and the spec closes it.

## Falsification criteria — stated up front, before any run

- **Confirmed** (shared learnable result substrate): de-confounded contrast subspaces align meaningfully **above the
  base-model baseline** (not the random null) on a **fresh split**.
- **Settled negative**: RL contrast subspaces near-orthogonal **AND** the weak shared component **fully accounted for
  by the base-model control.**
- **Open**: otherwise.

## Construct validity, argued adversarially (the metric's pre-reg, this time)

The metric (principal angles between contrast subspaces) gets its construct-validity argument written **before** the
run: the **position×operand interaction** is named as the specific way near-orthogonality could be misleading, and
the **base-model control is the test for it.** "What would make this number look like the claim while the claim is
false?" → "a base-model position×operand interaction leaking through an imperfect contrast." **The baseline is the
base model, not random vectors** — and the PR statistic, if used, is scored against a **within-trajectory reliability
floor** (D15-style; a random-subspace null is pinned near N by dimensionality and reads as the conservative move
while quietly being the wrong null — the regression `4f36ac8` shipped and this spec exists not to repeat).

## Dependencies

- **D18 (persist intermediates by default):** 5f must capture **base-model** per-stimulus residuals the same way 5c
  captured the RL ones, so the base-model-vs-RL comparison is offline-reproducible without re-running. That practice
  has now paid off three times (5d, 5e, the subspace audit); 5f's whole design assumes it.
