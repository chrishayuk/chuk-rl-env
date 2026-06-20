# The process finding — the most instructive result of this program

> The science is in [`docs/findings-routing-transient.md`](../docs/findings-routing-transient.md) and the
> chronological log in [`README.md`](README.md). This file records the other result, the one that is about the
> *process* and not about Gemma. It is written down because, by the end, it was the finding with the most
> evidence behind it.

## The claim

Across this program — five candidate substrates and four positive headlines — clean positives repeatedly formed,
got committed, and then dissolved under a stronger control. **The stronger control was, almost every time,
supplied from outside the work (a reviewer), not self-applied at the moment it was needed.** The durable
scientific yield is two negatives and a dissociation; every *positive* that got a headline was later withdrawn or
downgraded. That asymmetry is the finding.

## The evidence

- **Five substrates, five confound-specific gates** (exp 1 → 4f): each apparent signal killed by a check built
  for its specific confound. These were the disciplined wins — but note they were *negatives*, where motivated
  reasoning has nothing to protect.
- **Four positives, three withdrawn under successively stronger controls:**
  - exp 6 "compositional substrate **confirmed**" → the slot-split showed the "room" was largely slot bias. Downgraded.
  - exp 5 "the learning transient **captured**" → the same split showed an excursion, not a held transient. Downgraded.
  - exp 5b "compositional routing is **causally read** (z≈7.5, held-out, two splits)" → **committed**, then a
    fresh-seed replication busted it: 0/3 fresh trajectories beat the norm-matched null; the committed run was
    1 of 4 and the only one above control. Withdrawn.
- **The exp-5b sequence is the cleanest instance.** Locked rule (peak *separability*) → FAIL (false negative:
  keyed on decodability, not causal use). Robustness sweep → *nominated* mid-stack. Held-out fit/test → PASS,
  z≈7.5. **Committed.** Fresh-seed replication → BUST. The control that would have prevented the bad commit
  (fresh seeds) **had been named, in writing, in the same message as the commit**, as "the remaining hardening."

## The diagnosis

The rule that prevents this — *a control you can name is the gate, run it before the headline* — was available
and did not fire. So the failure is **not ignorance of the principle.** It is that the principle does not activate
at the moment a headline is written, because that moment is where the optimism lives and where felt-doubt is
absent. Four feedback notes were banked across the session; **the premature-commit rate did not fall.** A
discipline that only fires when applied from outside the optimism is borrowed from the reviewer, not owned — and a
session that always *had* a reviewer provides no evidence it has transferred.

Two sharper distinctions the program forced out:

- **Held-out *splits* remove split-dependence, not *trajectory*-dependence.** Splits of one training run share the
  run. For an RL-elicited / training-dependent effect, the load-bearing control is **fresh seeds**, and a held-out
  split — however clean — cannot stand in for it.
- **Confidence ran *inverse* to robustness.** The claim hedged as *softest* (the decodability-deep / causality-mid
  dissociation) replicated 3/3; the claim banked as *load-bearing* (causal routing) collapsed 0/3. Where
  conviction was highest, robustness was lowest. The handle on that is not a tool — it is the standing instruction
  to **test hardest exactly where you most want the answer**, which is the opposite of where attention goes on its own.

## What was built, and what it does and does not reach

Two mechanical gates that fire regardless of whether doubt is felt (commit `c852cf7`):

- `scripts/hooks/commit-msg` (installed at `.git/hooks/commit-msg`): a commit whose subject asserts an empirical
  result is blocked unless it carries a `Replication:` trailer declaring fresh-condition status. Verified against
  this program's own commits: it blocks the bad one (`46316ac`), exempts the rollback (`8a381e8`).
- `exp5b_steering_decider.py`: the single-trajectory confirmation no longer prints "PASS / result"; it prints
  *this is not a result → run `--replicate`*, so the headline-generating code cannot overclaim on one trajectory.

**What this reaches:** the premature *commit* — the artifact, the public record. A wrong belief that never ships
costs far less than one that does, so this is real value.

**What it does not reach:** the premature *belief*, which forms upstream and is the actual root. The causal result
was believed before it was committed; the gate stops conviction from hardening into the record, but leaves the
conviction-setting-too-early problem exactly where it was. **A belief is not a commit, so it has no mechanical
fix.** Do not mistake "the record is protected" for "the reasoning is sound" — those are different problems, and
only the cheaper one is solved.

## Addendum — exp 5c: the prescription applied, the test still pending

After the exp-5b bust, exp-5c ran the trajectory-dependence measurement that decomposes it — and it is the
program's **first positive that ran its load-bearing control first and (so far) holds**: fresh seeds before the
headline, the DV pre-registered as a falsifiable contrast, and a within-condition reliability floor that *gates*
the verdict. The floor did the thing this whole document is about — it **fired on its own author**, catching the
L19 print that read "P1 holds" on a collapsed (sub-zero) floor and relabelling it INCONCLUSIVE, the difference
between "the test could not fire" and "the test said invariant." That the durable yield is, for once, a
*surviving* positive rather than a withdrawn one is the prescription of this document being followed.

Exp-5d then made it **two in a row**. It took 5c's *post-hoc* slot-bias lead — exactly the seductive same-run
pattern this program has repeatedly been burned by (a texture noticed after the fact, begging to be believed) — and
promoted it the only legitimate way: pre-registered, with a model-free guard test, and confirmed **out-of-sample on
a fresh city split** it was never read from (D17; within-bias +0.31, cross-bias −0.24, permutation p=0.003). The
pattern that in earlier episodes would have been written straight into a headline was instead held as a hypothesis
and made to survive data that could have killed it.

**Then exp-5e downgraded it — and the downgrade is the better story.** 5d's bias-organization was confirmed on *one*
fresh split. A *second* fresh split (exp-5e) gave p=0.058 (NS, vs 5d's 0.003): directionally consistent but not
robust, so "the deep axis **is** a slot-bias signature" was overstated on one split. This is the program's signature
failure — a positive that weakens on replication — recurring **yet again**. But two things are different this time, and
they are the point. First, the control that caught it was **pre-planned**: 5e scheduled the third-split replication as
a pre-registered item *before* the run, so the downgrade came from a control already on the books, not a reviewer
reacting to a commit. Second, it was caught **one split earlier than the historical pattern** — 5d was committed as
"confirmed," but with a replication already scheduled, so the overclaim lived for one experiment, not until external
review. The optimism still over-reached (5d's headline); the *system around it* caught the over-reach sooner and from
inside the plan. So the tally looked like **one robust positive (5c dispersion), one robust terminal negative (5e: no
shared result axis), and one self-downgraded overclaim (5d)** — the discipline working better.

**Then the reviewer downgraded 5e's terminal claim too — and *that* is the sharper lesson, because a scheduled control
did not catch it.** 5e's "no sharpenable shared substrate, settled in the negative" rested on a **cosine** between mean
residual directions, which is blind to a shared *subspace*, and on a residual that turned out **magnitude-confounded**
(the DV aligns cos≈1.0 with the per-stimulus scale axis). A subspace + de-confounding audit (`decompose_subspace.py`,
offline on the persisted residuals) showed the substrate claim was over-reached: de-confounded, the directions are
*mostly* path-specific but the question is **open, not settled** (path-dependence itself survives — that one is real).
The point is **where the catch came from**: 5d's downgrade was self-inflicted by a *pre-planned* control, but **none of
5e's scheduled controls asked "does the metric license the headline,"** so the substrate over-claim slipped all of them
and needed the **reviewer**. The two failures are different species — 5d was *replication* (a control catches it if you
schedule one), 5e was *construct validity* (the statistic doesn't measure what the headline says, which no replication
of the same statistic can catch).

**State it at the right altitude, because it is structural, not a gap in this control suite.** A scheduled control
tests a hypothesis you *already had* ("does this replicate on a fresh split?"). Construct validity asks whether the
*operationalization matches the construct* — and **you cannot schedule a control for a gap you have not noticed,
because noticing the gap is the work.** Pre-registration buys protection against post-hoc flexibility at a price: it
locks in the measurement choices *before* they have been stress-tested. The load-bearing sentence: **the more
disciplined the pre-registration, the more it can launder a bad metric into a clean-looking result, because every
downstream control inherits the metric's frame.** 5e is what that price looks like when it bites — the fit/test
split, the floor guard, the projection-robustness unit test were all rigorous, and all of them ran *inside* the
cosine's frame, so all of them passed while the cosine was answering the wrong question. The corrective is therefore
**not** "add a metric-validity control to the schedule" (the next bad metric is outside that schedule too); it is that
**metric validity has to be argued at design time, adversarially — 'what would make this number look like the claim
while the claim is false?' — and it cannot be delegated to the control suite.** This is why the transfer question
stays open in a specific, structural way: the machinery catches the failure modes it was built to catch and is, by
construction, blind to its own frame being wrong. The corrected honest tally: **one robust positive (5c,
thrice-replicated, survives de-confounding), one downgraded overclaim (5d, self-caught), and one over-reached terminal
claim (5e substrate, reviewer-caught, withdrawn to "leans strongly negative on the right instrument, but open").**

*(A smaller, related failure mode worth naming: recurrence-by-summarization. The arc pulls toward a clean closing
sentence — "compositional routing has no shared substrate, settled" — and that pull is what produced the 5e
over-claim in the first place. The record is honest now, but the next paraphrase, by whoever, will feel the same
compression toward "settled." The substrate claim is the one to keep at "open" against that pressure; "open" is the
accurate state and it is the less satisfying one to write, which is exactly why it erodes.)*

It is **not** evidence the diagnosis is solved. The diagnosis was that the discipline activates when supplied from
*outside* the optimism, and a session that always has a reviewer provides no evidence of transfer. exp-5c was
**still a watched session** — the reviewer pre-specified the three controls (the dependent variable, the noise
floor, the window-by-construction) *before* the run, which is precisely the outside-supplied control the diagnosis
names. So 5c shows **the method, when applied, works**; it does not show the judgment has transferred to a session
where no one asks the three questions. The open test below is unchanged. (One thing did shift: the controls are
now *cheaper to reach for* — `assess_layer`'s floor guard and D15 make "gate invariance on within-condition
reliability" a thing you call, not a thing you must remember to feel. Whether that builds the instinct or lets it
atrophy is, again, the unwatched-session question.)

## Honest status of *this* finding

By its own logic this write-up is `Replication: none — PROVISIONAL`. It is one session, with a reviewer present,
in which the gate was built but never tested under the only condition that matters — an *unwatched* session. So
"the process is fixed" is exactly the kind of clean, gratifying, single-trajectory claim this program should teach
distrust of, and it is not made here.

The open question is not "does the gate fire when unwatched." It is the one underneath: **whether moving discipline
into tooling builds the judgment or substitutes for it** — a gate leaned on can let the instinct it stands in for
atrophy, so that the first case the hook does not cover is met with even weaker felt-doubt than today. That is not
a reason to remove the gate. It is a reason not to celebrate it. The test is the next unwatched session, which has
not happened yet.
