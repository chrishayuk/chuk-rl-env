# Experiments

> **Synthesis:** for the coherent narrative of what this program found — the substrate hunt, the
> wall, and the method — read [`docs/findings-routing-transient.md`](../docs/findings-routing-transient.md).
> This file is the chronological lab log with the exact numbers behind it.

The research program for the instrument. Grouped by what they need — and the honest boundary
is that the first group is **calibration** (does the instrument read cleanly, and where to
point it) while every genuine **finding** is in the second group, which gates on the
fine-tunable (MLX LoRA) loop. The experiment that enables the experiments is the LoRA path.

## Runnable now (frozen model)

1. **Linear probe — tool identity decodability.** *(`probe_tool_identity.py` — done, see below.)*
   Where is tool identity linearly decodable from the decision-point residual?
2. **Depth-localization sharpening.** Capture at the *tool-name token* (not last-token), project
   residuals through the vindex gate vectors (named features, not cosine), sweep all 34 layers
   for where tool identity crosses from not-represented to represented. Pre-register the L21–L29
   retrieval-reopening band from the zone map.
3. **Tool-identity vs tool-argument separation.** geocoder-Maldon vs geocoder-Colchester (same
   tool, diff args) vs geocoder-vs-physics. Are tool *selection* and argument *binding* separable
   (different layers / directions)? The tool-use analogue of entity×relation separability.
4. **Intent vs execution.** Finding 1 showed 100% tool-use *intent*, 0% parseable *execution*
   before the manifest fix. Is the internal commitment to "use tool X" present in the residual
   stream *before* the naming tokens, and the same whether or not the output parses? If
   intended-tool is readable on the malformed completions, represented intent ≠ executed action.

## Need the LoRA loop (the actual findings)

5. **The learning transient — the headline.** Snapshot decision residuals at every checkpoint
   while the policy learns tool selection on `SolverEnv` (gradient doesn't collapse, D14). Does
   the routing representation *move* — new feature direction (formation) or sharpening of an
   existing one (amplification)? Does the resolving layer shift earlier as it gets fluent?
6. **Reshape or reweight?** Base vs post-RL decision residuals on held-out tasks. Does RLVR
   sharpen a routing the base already had, or build new structure? (Connects to the earlier
   "RLHF creates hard gates from soft gates" result — does soft→hard recur in tool-use?)
7. **Curriculum's mechanical signature.** As `PerformanceBasedProgression` ratchets difficulty,
   does the EASY representation transfer to HARD or get rebuilt? Generalizing skill vs local fixes.
8. **Tool-fidelity vs independent-GT, inside the model (D12).** Train the same model under each
   reward regime on matched tasks; compare what forms. Only this setup can run it (both grounded
   regimes + the instrument attached).

> Determinism bookkeeping for group 2: once weights move per step, the tap key gains a
> **weights-version** dimension (DECISIONS.md D10 forward note) — design it before the loop.

---

## Result — Experiment 1: linear probe (frozen)

`probe_tool_identity.py`: per-layer 5-fold-CV linear probe (dual ridge) predicting tool
(geocode / pendulum_period / solve_assignment) from the decision-point residual, 15 balanced
samples/tool, with a **shuffled-label control**.

| | result |
|---|---|
| probe accuracy | **1.00 at every layer (0–33)** |
| shuffled-label control | **~chance (0.36 mean, chance 0.33) at every layer** |
| crossover (≥90%, clear of control) | layer 0 |
| L21–L29 prediction | **untestable with this design** (see below) |

**What it establishes (the de-risk):** decodability is *real, not overfitting*. The shuffled
control at chance while the real probe is perfect means the separation is genuine structure,
not a 2560-dim/45-sample artifact. The 27× cosine signal from `instrument_demo` is linearly
real.

**What it exposes (the catch):** the probe is 100% at **layer 0**, so it cannot localize where
the decision forms — and the L21–L29 prediction can't be tested with this design. The reason is
a stimulus confound: the three tasks are **surface-distinguishable** (different prompt text,
different domains), so even layer 0's last-token residual — after attention over the prompt —
carries surface features the probe reads. Tool identity is decodable everywhere because the
*tasks* differ on the surface, not because the *decision* resolves early. (This is consistent
with the cosine result, where absolute distances were small and the signal was the depth
*trend*, not its presence/absence.)

**Next (to actually localize):**
- **Surface-matched minimal pairs** — prompts that look nearly identical but require different
  tools, so early layers can't separate on surface and only the deep decision does.
- **Capture at the tool-name token** (the committed decision), not the pre-decision last token.
- **Named features** via the vindex gate projection, so a positive result says *which* features
  carry tool identity, not just that a hyperplane exists.

The probe did its job: it confirmed the readout is real **and** told us the current stimuli
can't answer the localization question — which is exactly what a calibration experiment is for.

## Result — Experiment 2: named features via the vindex zone-map (frozen)

`zone_map_tool_decision.py`: project each tool's mean decision-point residual through the vindex
gate vectors (`gates[L] @ r` — the FFN feature pre-activations), keep only the **labeled**
features (5,727 across layers), and find which *named* features fire differentially per tool, by
layer. Robust to the surface confound *in principle*, because it reads the model's own
interpretable basis rather than a fresh hyperplane. Projection verified: on "The capital of
France is", `L24_F4538='capital'` is the top-firing feature.

**Result — a clean basis mismatch (negative, and informative):**

| tool | top differential *named* features | concentration |
|---|---|---|
| geocode | poet, tv_creator, literary_genre, chemical_symbol | L31–33 |
| pendulum_period | chemical_symbol, philosopher_era, plant_type, discovery | L31–33 |
| solve_assignment | ticker, currency, headquarters, manufacturer | L31–33 |

The differential features are **entity-knowledge labels that have nothing to do with the tools**,
they're semantically incoherent, and they bunch in the **output layers** (L31–33, median L32),
*not* the pre-registered L21–29 band.

**Interpretation.** The LARQL zone-map feature basis was extracted for **knowledge retrieval**
(the Wikidata entity-relation probing in `probe_mlx`). It encodes *which entity-relation is being
retrieved* — `capital`, `currency`, `poet` — and has **no tool-type / task-structure features**.
So it literally cannot *name* the tool decision: the labeled features that fire on a task-
instruction prompt (not a knowledge query) are incidental, surface-correlated, and live where the
model shapes output vocabulary. The `capital`-on-France spike works precisely because that *is* a
knowledge query; the tool-decision prompts are not.

So: experiment 1 proved the tool decision **is** represented (linearly decodable, real); experiment
2 proves it is **not in the knowledge-labeled basis**. The "named features = highest-value readout"
plan hits a real wall — naming tool-routing needs a feature basis built *for* tool-use, not the
knowledge zone-map. (Method caveats: crude one-vs-rest differential, last-layer scale; a cleaner
statistic might surface weak signal, but the basis mismatch is the dominant read — the labels are
about knowledge, the question is about control.)

**Redirect (what experiments 1+2 together imply):**
- The right named readout needs a **tool-use feature basis** — an SAE or supervised probe-direction
  set trained on the decision activations across tools — not the Wikidata zone-map. Frozen-runnable.
- Until then, tool-routing is real but **un-named**: cosine / linear-probe directions show *that*
  and *roughly where*, but not *which interpretable feature*.
- The zone-map answers "where is knowledge retrieved," which is a different question than "where is
  a tool chosen" — a useful boundary to have drawn explicitly.

## Result — Experiment 3: minimal-pair localization (frozen)

`localize_tool_decision.py`: this executes plan-item 2 (depth-localization), built to kill the
exp-1 confound. Surface-matched minimal triples — one template, one swapped single-token CUE that
drives tool selection, CITY as a balanced nuisance: `"What is the {weather|time|tide} in {city}?"`
→ tool `{weather|time|tide}`. Capture at the **committed decision** — the residual at the last token
of `prompt + "TOOL "`, the position whose logits select the tool name (its own token is the
class-invariant scaffold space). 3 cues × 15 cities = 45 stimuli; the exp-1 probe (dual ridge,
5-fold CV, shuffled control) swept over all 34 layers, on both the committed and the pre-decision
(exp-1-style last-token) readouts.

| | result |
|---|---|
| gate 0 (matched stimulus) | **PASS** — cues all 1 token, equal length; final scaffold token `' '`, class-invariant across all 45 |
| commit-rate (TOOL forced) | **93%** emit the cued tool (the 1 "miss" still emitted `weather`) |
| **layer 0** probe | **0.38** committed / 0.49 pre-dec (chance 0.33, ctrl ~0.30) — **at chance** |
| crossover (≥90%, clear of ctrl) | **layer 1** (both readouts); saturated 1.00 through L33 |
| L21–L29 prediction | not where it resolves (resolves at L1) |

**What it establishes (the de-risk landed):** the minimal-pair design **killed the embedding
confound that broke exp 1**. Exp 1 read 100% at layer 0; here layer 0 is at chance. The acceptance
test passed — the stimulus reads clean, separation is not surface/embedding leakage (shuffled
control ~chance throughout; committed-mean 0.37).

**What it exposes (the next confound, same shape as before):** tool identity jumps chance→1.00 in
**one layer** (L0→L1) and saturates. This is **not** abstract routing resolving at L1 — it is an
**attention-copy** confound. Because cue == tool name and the cue is a single literal token that is
1:1 with the label, the decision position can read the *copied cue token* the instant attention
propagates it (one hop: chance at L0, saturated at L1). A probe that only predicts the tool label
needs nothing more. So this localizes *"where the cue word reaches the decision position" (≈L1)*,
not *"where the tool-routing decision forms."* The two are inseparable while one token is 1:1 with
the tool. (Consistent with exp 1's lesson: kill one confound, surface the next.)

**Why it matters downstream:** a frozen baseline saturated at 1.00 from L1–L33 has **no dynamic
range** — the headline learning-transient (exp 5, "does the resolving layer shift earlier as it
gets fluent") has nothing to move against. A non-saturated localization curve is therefore not
optional polish; it is the precondition for exp 5 to be readable at all.

**The deeper boundary (why static frozen localization stops here).** Diverse cues per tool (3b)
remove the *single*-token copy, but they do **not** isolate abstract routing: within-tool cues share
a semantic field (weather ← rain/snow/wind/fog cluster in embedding space, apart from elevation ←
altitude/slope/relief), so the cue is tool-predictive at the embedding level *as a field*, not just
as a token. Prompt-only minimal pairs cannot escape this — whatever selects the tool lives in the
prompt's lexical content, hence is decodable early no matter how the slot is varied. So there is **no
abstract-routing localization to extract from a static frozen probe**; the static curve is
copy/semantics-dominated and saturates early.

**What this means for the program (the real handoff to the LoRA loop).** The cue-copy/semantic
baseline is **common-mode** across RL checkpoints — it does not move when the weights move. So the
RL-induced **delta** in the localization curve (exp 5) differences it out: any *change* under training
is routing being reshaped, not the static copy artifact. The clean signal is the **delta vs the
frozen baseline**, not the frozen curve itself. Exp 3 therefore *closes out* frozen localization: it
de-risked the readout (embedding confound killable) and proved the static curve can't localize routing
— so the genuine signal must come from group 2, read as a delta.

**Next:**
- *Exp 3b (optional, supporting):* diverse-cue stimuli — not to isolate routing statically (it can't,
  per above) but to get a **non-saturated per-layer curve** so the exp-5 delta has dynamic range to
  move in. Its job is measurement-apparatus headroom, not a clean static answer.
- *The actual next finding:* the **LoRA loop** (exp 5), now with exp 3's matched-stimulus +
  committed-decision capture as the instrument and "delta vs frozen baseline" as the read.

> Still on the board (the blocker neither localization nor LoRA removes): the **tool-use feature
> basis** (supervised directions / small SAE on tool-decision residuals, per exp 2's redirect).
> Localization shows *where* a curve moves; only the basis names *what* feature is moving there.
> Spec it alongside the LoRA loop so a moving layer immediately has an interpretable basis to read.

## Result — Experiment 3b: integration mapping gives a non-saturated baseline (frozen)

`localize_integration.py`: the one prompt-only design exp 3 *doesn't* close — the SAME cue token
routes to a different tool by world knowledge the model must compute, not read. `"What is the
tide in {city}?"` (cue `tide` fixed); coastal → `tide` appropriate, inland → no tide. The
discriminating variable is *is this city coastal* — computed, not lexical. 12 region-matched
coastal/inland pairs (Brighton/Oxford, Nice/Lyon, …), so the label is coastalness alone (not
"UK vs not", not a token). Probe coastal/inland per layer; the question is whether the curve is
**non-saturated** (the precondition for the exp-5 delta to have headroom).

| | committed | pre-decision |
|---|---|---|
| L0 | 0.38 | 0.38 |
| L1 | 0.50 (chance) | 0.46 |
| L0–L12 | ≈ chance (0.29–0.54) | ≈ chance |
| crossover (≥90%, clear of ctrl) | **L14** | L11 |
| peak | L15 = 1.00 | L32 = 1.00 |
| shuffled-control mean | 0.44 ≈ chance | — |

**Result — non-saturated, deep onset (correction confirmed).** Unlike exp 3 (1.00 from L1), the
tool-determining property is at chance through ~L12 and resolves only at **~L14**, sustained
through L33 and overlapping the L21–29 zone-map band. The model **computes coastalness downstream**,
not from the city-token embedding — so the integration mapping escaped the early-decodability
confound that defeats single-token cues *and* semantic-field diverse cues. This is the validated
baseline stimulus for exp 5: flat-at-chance early gives the RL delta headroom across L1–L13, and
the deep resolution gives it dynamic range at L14+.

**Why this gates the LoRA loop:** the exp-5 read is Δ(decodability) vs the frozen baseline. A
baseline saturated at 1.00 (exp 3, or any diverse-cue design) leaves the delta nowhere to move;
this one does not. So the integration stimulus — not diverse cues — is the baseline the loop must
capture against. Validated on the frozen model *before* any weights move.

**Caveats (don't over-read the exact layer):** n=24 is small — the curve is noisy (L0 control came
out 0.71; ~6 samples/fold), so the *qualitative* shape (chance → ~0.9 at depth, both readouts,
control near chance in-band) is solid but the exact crossover is ±a few layers. The production
baseline should use ≥60 stimuli. The behavioral commit readout is broken (a stray leading `1`
token masks the tool name) — the residual probe is unaffected, but confirming the model
*behaviorally* routes coastal→tide needs a parse fix.

## Result — Experiment 4 / 4b: searching for an exp-5 routing-task substrate (frozen)

`probe_routing_properties.py` (4), `probe_coastal_obscurity.py` + `probe_coastal_obscurity_fine.py` (4b, the
coarse then finer-grained obscurity sweeps — both AUC 1.00 every tier, decode drifts *earlier* not deeper). Once Slice 1 of the LoRA loop
showed the env reward signal lives in the **tool-use decision**, exp 5 needed a routing task whose
decision is genuinely *instance-computed* — and the gate for that is empirical (a property in the
intersection: **decodable-downstream ∩ choice-tracks-it ∩ mis-calibrated/room-to-learn**), measured
jointly, not assumed. (Method note caught mid-experiment: comparing summed logprobs of whole tool
names is confounded by name tokenization — use shared-prefix token-matched names, domain in the
description.)

- **Exp 4** (coastal / drive-left / eurozone): the intersection is **empty**. coastal is downstream
  (L10) but **mastered** → routes perfectly (AUC 1.00), saturated, no room. eurozone/driving-side have
  room but decode at **L2** = shallow factual recall (lookup, not computation).
- **Exp 4b** (obscurity-graded coastal): grading famous→obscure did **not** open a band — obscure
  towns route as hard as famous ones (AUC 1.00, 5% room) via **name morphology** (Sennen *sounds*
  coastal), decoding even earlier. AUC = 1.00 in every tier: the model is never *wrong*, only more/less
  confident.

## Consolidated finding (exps 1→4b): the surface-vs-deep / mastered-vs-novel wall

Across the whole arc, one structure recurs: **the model answers from a cheap surface-keyed path
wherever the surface form suffices, and engages a deeper computed path only where it has mastered the
fact; there is little learnable middle.** Seen four ways — exp 1 (tasks separable on surface from L0);
exp 3 (cue-copy decodable at L1); exp 4/4b here (computed⇔mastered⇔saturated, soft⇔shallow-lookup);
and, per the external larql/video record (E15 retrieval tiers: exact-match → fuzzy-for-known → dead-
for-novel; and the Sydney→Canberra capitals split: salience guess at L24, fact-store correction at
L26). The legs in *this* repo (exp 1/3/4/4b) are independently verified; the E15 and Sydney legs are
taken from that prior record as corroboration.

**Implication for exp 5.** A routing-*formation* transient needs routing that is **computed-but-
imperfect** — and on Gemma-3-4b, "computed" and "imperfect" are anti-correlated for simple
world-knowledge routing (mastered⇒deep+saturated; uncertain⇒shallow/morphological or novel/
unlearnable). So the substrate for "watch routing form" is largely **not present in this model**.
The remaining candidate with prior evidence of the *right* structure (computed **and** genuinely
uncertain) is **entity-disambiguation under aliasing** — the E15 fuzzy tier's top-1 noise (~0.54)
against strong top-5 (~0.9), i.e. confusable known entities (`Rangers`→Texas/Glasgow, `Giants`→NY/SF).
That is a legitimate tool-routing task (route on the resolved referent), not a measurable-but-different
substitute. It is the one pre-registered shot worth taking; if it too saturates or its softness is
just novelty, the honest conclusion is that the transient needs a larger model — and *this structural
wall is itself the result*, not a gap to write around.

## Result — Experiment 4d: the disambiguation shot — computed-deep but MASTERED (the wall, sharpest)

`probe_disambiguation.py`. Confusable team names (`Giants` MLB-SF/NFL-NY, `Rangers`, `Cardinals`,
`Kings`, `Panthers`, `Jets`, each under both sport-contexts); route on the resolved team's **city**,
which is *not* in the prompt — so the choice requires `(sport, name) → city` integration and can't be
lexical. All three pre-registered constraints pinned: determinate referent, known-in-isolation check,
token-matched `team_x`/`team_y` with a **randomized** decode label (resolution decodable only if
*computed*). *(Methods bug caught + fixed: the known-in-isolation check first ran through `build_prompt`,
appending the TOOL/ANSWER action instructions and contaminating the answer → 0%, contradicting
P(correct)=1.00; plain-prompt fix → 100%. Attribution flips from "novelty" to "mastery".)*

| | result |
|---|---|
| choice P(correct) | **1.00** on every stimulus (routed-correct 100%) |
| known-in-isolation | **100%** (the model knows all 12) |
| room (uncertain) | **0%** |
| decode (committed choice, randomized slot) | L0 = 0.08 (chance — *not* lexical/positional), **crossover L12**, peak L13 = 1.00 |

**The sharpest form of the wall.** It is *not* that the model can't compute routing — exp 4d shows it
computes disambiguation routing **deep and cleanly** (L12, and the randomized-slot label with L0 at
chance proves it's genuine downstream integration, not token-surface). It is that **wherever the model
*can* compute a routing decision, it has already *mastered* it** → computed-deep and uncertain are
anti-correlated → there is no routing-*formation* transient to watch. The one candidate with prior
evidence of the right structure turned out mastered too. The **pre-registered stop triggers**:
saturated, and *not* novelty (known 100%), *not* tokenization (token-matched), *not* underspecification
(determinate, P=1.00 correct).

**Conclusion of the substrate hunt (exps 4→4d).** On Gemma-3-4b there is no accessible
computed-but-imperfect routing substrate, so the exp-5 routing-*formation* transient needs a **larger
model**. The wall — *surface-keyed where it suffices, deep-computed only where mastered, no learnable
middle* — is the result.

**What this does NOT block (the apparatus is validated and ready).** Exp 4d is the cleanest evidence the
exp-5 **instrument works**: a genuine deep computed routing decision, decodable at L12, proven
non-lexical. Combined with exp 3 (matched-stimulus committed-decision capture), 3b (non-saturated
integration baseline + the common-mode-delta read), and Slice 1 (`lora_loop.py` — the GRPO/MLX-LoRA
gradient path verified correct), the entire measurement stack is built and de-risked. The only missing
piece is a substrate model whose routing is computed-but-imperfect.

## Result — Experiment 4e: the Sydney axis — a SOFT BAND the binary axes lacked (reopens the question)

`probe_sydney_capitals.py`. Exps 4–4d tested the *mastered/binary* axis and walled out. But they never
tested the **salience-vs-fact divergence** the Sydney/E15 evidence pointed at: an early salience guess
the deep fact-store corrects (video: "capital of Australia" → L24 Sydney → L26 Canberra). Logit-lens
`"The capital of {country} is"` across all 34 layers, tracking P(capital) vs P(largest/salient city),
over countries graded famous→obscure where capital ≠ largest city.

Unlike every prior axis, this one is **not uniformly mastered** — there's a three-way split on the
final (reliable) preference:

| band | countries | final P(capital) |
|---|---|---|
| mastered (Sydney structure completes) | Switzerland (0.03→0.87@L31), New Zealand, Vietnam, … | > 0.85 |
| **SOFT — fact vs salience unresolved** | **Morocco/Rabat 0.68, Kazakhstan/Astana 0.69, Myanmar/Naypyidaw 0.60** | 0.5–0.85 |
| failed (salience wins) | Tanzania, Ivory Coast, Sri Lanka | < 0.1 |

The soft band is **computed-at-depth** (the correction is underway) *and* **uncertain** (it doesn't
complete) — the computed-but-imperfect structure the binary axes never produced. **This revises the
"bigger model" conclusion**: the substrate may exist on the salience-divergence axis, in the
partial-correction band.

**Held skepticism (not yet a substrate — three checks before it counts):** (1) n=3 soft points is tiny,
and the logit-lens is approximate (norm + tied-unembed, no Gemma soft-cap) — only the *final* column and
*strong* early-salience (≈0.03) cases are trustworthy; the "early≈0.98" values are lens noise. (2) The
corrections land at **L31–L32** (output-adjacent) — must be checked as mid-stream computation vs
output-vocabulary effect. (3) Soft-because-fact-vs-salience-tension (substrate, e.g. Morocco) must be
separated from soft-because-half-known (E14 in disguise) via a fact-known check.

**Revised next step.** Not "bigger model" yet. Populate the soft band properly — many capital≠largest
countries (~30–50 exist; n≥60 with the failed/mastered tails for contrast), verify against the *real*
model's output logits (not just the approximate lens) and a per-layer *decodability* probe (is the
correction decodable mid-stream, not just lens-visible at L32), and apply the joint gate (soft-final ∩
deep-correction ∩ fact-known-not-novelty). If it holds, the exp-5 task is **salience-divergence routing**
(route to the capital-tool vs the salient-city-tool), the soft band is the room, and RL sharpening
fact-over-salience is the transient — which connects directly to the prior RLHF soft→hard-gate finding.
The apparatus (exp 3 + 3b + Slice 1) ports to it unchanged.

## Result — Experiment 4f: the soft band was a LENS ARTIFACT — the salience axis walls out too

`probe_salience_routing.py`. The 4e band was defined by the *approximate logit-lens* final value, flagged
as needing a real-model anchor + soft-cap. Adding them (plus full top-k, calibrated-only corr@L, a
mid-stream-stability gate, a fact-known check, n=30 divergent + 6 capital=largest controls) **dissolves it**:

| 4e "soft" candidate | lens final | **real-model P(capital)** |
|---|---|---|
| Morocco/Rabat | 0.68 | **0.93** (lens argmax was the fragment `"a"`, pair-mass 0.09 — lens broken here) |
| Myanmar/Naypyidaw | 0.60 | **0.96** |
| Kazakhstan/Astana | 0.69 | **0.98** |

All three are **mastered** by the real model; the two-mechanism distinction (late-correction vs
persistent-balance) is moot — both were lens noise. The real-model distribution over all 30 divergent
countries is **bimodal with no middle**: confidently-right (real P ≥ 0.87, incl. the former soft trio) or
confidently-wrong (Tanzania 0.09, Ivory Coast 0.11). Controls (capital = largest) all 0.99–1.00.
`SUBSTRATE candidates: NONE`.

*Correction to the confidently-wrong characterization (a 4d-class bug in the fact-known check, found + fixed):*
the check did an ASCII substring match against accented model output (`"yaounde"` ∉ `"yaoundé"`), so it
false-negatived on diacritic capitals (Cameroon real 1.00 yet "not known"). Accent-stripped + re-run, it
flips those to known **and adjudicates the failed cases**: the model answers `Dodoma` / `Yamoussoukro`
in isolation (known=Y) but emits the *salient* city in the completion. So Tanzania/Ivory Coast are **not a
knowledge gap — they are salience overriding a fact the model holds.** The sharper statement of the wall:
4B does not *sit* in the fact-vs-salience conflict, it **commits to a pole** (fact where mastered, salience
where not) — which is precisely why there is no soft middle. (Confidently-wrong still isn't a substrate: no
soft preference to sharpen, P=0.09 is exploration-hard, n=2.) The fixed check is now in the probe — and it
is **load-bearing for the bigger-model port**, where separating computed-imperfect routing from novelty is
the joint gate, not a footnote.

## Bottom line of the substrate hunt (exps 4 → 4f)

The wall holds on **all three axes** — binary-property (4/4b), disambiguation (4d), salience-divergence
(4e/4f) — and each apparent "soft middle" dissolved under the *right* check: lexical/morphological cues
(coastal), mastery of the final choice (disambiguation), and logit-lens miscalibration (salience). On
Gemma-3-4b there is no accessible **computed-but-imperfect** routing substrate: where the model computes a
routing decision it has mastered it; where it is uncertain it is shallow, novel, or a measurement artifact.
The exp-5 routing-**formation** transient therefore needs a **larger model** — and that conclusion is now
load-bearing because the most promising counter-candidate was chased to ground and busted on evidence, not
assumed away.

**Delivered and ready (unchanged by the negative):** exp 3 matched-stimulus committed-decision capture; 3b
non-saturated integration baseline + common-mode-delta read; Slice 1 (`lora_loop.py`) GRPO/MLX-LoRA gradient
path verified; exp 4d proof the instrument reads a genuine deep routing decision (L12); exp 4f's
real-model-anchored logit-lens method. Point `load_gemma` at a larger MLX model, re-run the exp-4 joint gate
to locate computed-imperfect routing there, and the loop runs against it with no apparatus changes.

## Result — Experiment 5-pre: the 12B port — "needs a bigger model" converts from bet to datapoint

`load_gemma` now honors `FLEET_MODEL_ID`, so every probe ports unchanged. Pointed at the cached
`google/gemma-3-12b-it` (48 layers vs 4B's 34). The apparatus generalizes with no edits — the manual forward
is verified correct on 12B (lens P(Canberra) = real model = 1.000). Re-ran the exp-4 joint gate and the
salience probe at 12B:

- **Exp-4 gate @ 12B — eurozone crosses INTO the intersection.** `eurozone`: AUC 0.94, **room 42%**, decode
  **L0=0.29 (chance), crossover L6, peak L18**. At 4B this same property was room-but-*shallow* (crossover
  L2, L0=0.50); at 12B the decode **deepened** (L2→L6, L0 0.50→0.29) while keeping room — the
  computed-but-imperfect structure 4B never produced, and exactly what the "bigger model" conclusion
  predicted. `coastal` stays mastered (AUC 1.00, 0% room); `drive_left` has 67% room but crossover L2
  (still shallow-lexical).
- **Salience @ 12B — more mastered, not the axis.** SUBSTRATE NONE; 12B even gets the capitals 4B failed
  (Tanzania, Ivory Coast → real 1.00). The lens-artifact pattern recurs (late "corrections" L38–42, real
  1.00). The capital axis scales toward mastery with size — not where the substrate lives.

**Status: first positive signal of the hunt, on the trustworthy gate (supervised probe + real-model choice
logits, not the lens) — but NOT yet confirmed.** Held skepticism in the positive direction: the
"IN INTERSECTION" verdict uses the un-scaled 34-layer threshold (xo≥6); on 48 layers L6 is proportionally
shallow (≈L4 of 34) — the *direction* (deeper than 4B) and L0-at-chance are genuine, but "downstream" is
borderline until re-checked with (i) a depth threshold scaled to 48 layers, (ii) the salience-probe's
bimodal-vs-diffuse top-k (is the 42% room real tension or diffuse?), and (iii) a mid-stream-stability gate.
Plus eurozone is n-capped (~20 members) and n=24.

**Revised bottom line.** The "needs a bigger model" extrapolation is now a *datapoint*: at 12B a property
(eurozone) shows the predicted computed-but-imperfect shape that 4B lacked. Next: port the salience-probe
rigor (scaled depth + top-k + mid-stream stability) onto the eurozone gate to confirm or bust it; if it
holds, **eurozone @ 12B is the exp-5 task** and the LoRA loop (`lora_loop.py`) runs against it unchanged; if
the rigor busts it, escalate to 27B/31B (also cached). Either way the wall claim at 4B stands — what's
updated is that scaling shows the predicted crack opening.

**Verified (`verify_eurozone_12b.py`) — the scaled rigor BUSTS it.** Crossover as a fraction of depth,
against the two references on the same run: coastal (computed-downstream) **0.33**, drive_left (shallow-
lexical) **0.04**, **eurozone 0.12** — right next to the shallow reference, nowhere near the computed one.
Euro-membership is *known* (100% on the fact-check) and decodable, but **early-onset (L6) = fast factual
recall, not computed-imperfect routing.** The exp-4 gate's "IN INTERSECTION" was the un-scaled 34-layer
threshold (xo≥6) misfiring on 48 layers — a false positive the scaled check caught before it reached the
loop. So the room⇔shallow anti-correlation (the wall) **holds at 12B too**: where there's room (eurozone
42%, drive_left 67%) the decode is shallow; where it's deep (coastal L16) it's mastered (0% room).

What survives is a **modest deepening trend** vs 4B (eurozone crossover fraction 0.06→0.12, L0 0.50→0.29) —
right direction, still under the 0.22 bar. **Open question, not a finding:** does the trend continue at
27B/31B (cached) and cross into computed-downstream-with-room, or plateau shallow (the wall robust across
scale)? The 12B datapoint says: bigger helped a little, not enough; the substrate is still not located.
*(Method note: the verify script's first run had a summary-line bug printing "CONFIRMED" while the per-row
scaled gate correctly said SHALLOW — the row gate is authoritative; bug fixed.)*

## Result — Experiment 6: the COMPOSITIONAL axis — survived the frozen gate, later DOWNGRADED

*(`confirm_compositional_n60.py`, `probe_compositional_routing.py`.)* The knowledge-keyed axes were all
mastered-or-shallow (the wall). Exp 6 switched to a **compositional** axis — difficulty = the *combination* of two
held facts, not recall: "which of two cities is further **north** → route to its tool" (latitude comparison). On
the **frozen** 4B model it was the first candidate to clear the joint gate:

- **Far-gap pairs mastered** (wide latitude gap → ~100% correct routing); **close-gap pairs soft** — slot-averaged
  real-model logits gave **room ≈ 69%** (later 62% on a tighter read), i.e. apparent headroom for RL to sharpen.
- **Close-pair correct answer decodable above a shuffled-label control**, at a **downstream** layer (crossover
  fraction **0.26**, next to the computed reference coastal 0.29, far from shallow refs).
- Survived at n=16; **behavioural re-confirmation at n≥60** (far-mastered / close-soft / close-pair answer
  represented above shuffled control). Read at the time as "compositional substrate **located + confirmed**."

**Held-honest caveats flagged even then:** the **depth statistics wash out at n≥60** (crossover and centroid stop
separating — a low-threshold crossover collapses toward L1), so "computed-not-lexical" rested on
clears-control + the no-lexical-route argument, *not* a depth metric; and the decode CV may carry
**city-repetition leakage** (cities recur across pairs), making its accuracy an upper bound.

**Status: DOWNGRADED by the exp-5 slot-split (below).** Splitting the close-gap behaviour by slot showed the "room"
was substantially a **`tool_y` slot bias averaging to ~0.5**, not a represented-but-soft *comparison*; and
"decode clears control" is the **operands-vs-result confound** (a linear probe composes "norther" from the two
represented latitudes even if the route never reads the result). So "confirmed computed-but-imperfect **frozen**
substrate" does **not** survive; what holds is that the far/close structure is real (the model *can* compare on
wide gaps). Full arc: [`docs/findings-routing-transient.md`](../docs/findings-routing-transient.md).

## Result — Experiment 5: the LEARNING-TRANSIENT loop — a slot-symmetric *window*, not a captured transient

*(`exp5_latitude_transient.py` — GRPO/MLX-LoRA on the Slice-1 verified path; city-disjoint train/eval; per-
checkpoint tap.)* Trained the routing policy on close latitude pairs (reward = picked the norther city's tool;
slot randomised **per sample** so "always tool_x" earns zero group-advantage), tapping the held-out-city eval
every 5 steps. The overall-P(correct) curve looked like a transient: **0.52 → 0.32 → 1.00 (held ~15–35) → 0.68**,
decode pinned at 1.00 throughout — read at the time as "the learning transient **captured**."

**The slot-split gate busts the clean reading** (eval P split by which slot holds the norther city):

| step | P(correct\|x-slot) | P(correct\|y-slot) | \|asym\| | reading |
|---|---|---|---|---|
| 0 (frozen) | 0.33 | 0.94 | 0.62 | a **`tool_y` slot bias**, not a soft comparison |
| 5–10 | 0.01 | 1.00 | 0.99 | strong `tool_y` bias |
| **15–35** | **1.00** | **1.00** | **0.00** | **slot-symmetric — genuine comparison** |
| 40–50 | 1.00 | 0.00 | 1.00 | flipped to a `tool_x` bias |

Three consequences: **(1)** the frozen baseline was a slot bias (this is what downgraded exp 6 — its "room" was
slot-bias-averaged); **(2)** the "transient" is **oscillation between slot-bias attractors** (`tool_y` → comparison
→ `tool_x`), not monotone sharpening; **(3)** one nugget survives — at **15–35 the choice is slot-symmetric at
1.00** (picks the norther on *both* slots), which *cannot* be a slot shortcut, so RL can **transiently elicit** the
genuine comparison without holding it. Whether that window's correctness is *causally read* or operand-reading is
the question exp 5b then took up — and ultimately did **not** establish (see below; the causal claim was committed
then withdrawn under fresh-seed replication).

## Result — Experiment 5b: the steering DECIDER — operands-vs-result, on the 15–35 window

*(`exp5b_steering_decider.py`; full arc in [`docs/findings-routing-transient.md`](../docs/findings-routing-transient.md).)*
The exp-5 slot-split left one question: at the RL-elicited
slot-symmetric window (step 15, P=1.00 on **both** slots — not a slot shortcut), is the route *causally*
reading a comparison **result**, or only the represented **operands** (a linear probe composing "norther"
from two latitudes the route never uses)? Steering test: add ±a vector to the decision-point residual and
read `m = logit("x") − logit("y")` (== `name_lp(tool_x) − name_lp(tool_y)`, since tool_x/tool_y differ only in
the last token), with the **load-bearing control = a norm-matched random direction**.

**Harness, validated before any verdict (hard gate).** Built a residual-injection forward — the dual of
`residual_capture`, faithful to mlx_lm Gemma3 (`mask="causal"`, final norm, tied head). Gates: **V1** zero
injection reproduces `model()`'s route margin exactly (|Δ|=0); **V2** a known unembed direction moves `m`
monotonically (6.0→456→716→904); **V3** a push at the decision position propagates to the readout (Δ=0.196);
**V4** random norm-matched dirs give a zero-centred effect (mean −0.04, std 0.29). The margin is read in
**float32** — bf16 quantizes it to ~0.1 and hides the effect (the first V2/V3 run false-failed on exactly
this). Decider does not run unless V1–V4 pass.

**The window reproduced** (exp-5 seeds + the pre-loop `gradient_check` perturbation): step 0 `tool_y` bias
(P|x 0.28 / P|y 0.96, |asym| 0.68) → slot-symmetric 1.00/1.00 by step 10–15. Steered the **step-15** adapter
(first slot-symmetric checkpoint in [15,35], pre-registered).

- **Pre-registered rule — layer = peak fit-split separability → L32 — FAIL.** `E(v) = −0.014`, 20th
  percentile of the null, not sign-consistent. Separability there is 90.5 (maximally *decodable*) yet
  steering it is causally **inert**.
- **Robustness sweep (run because L32 has ~no propagation room) — it NOMINATES, it does not validate.**
  `E(v_L)` ≈ 0 at 31 of 34 layers but **+1.31 / +1.27 / +1.40 at L17 / L18 / L19**, correct sign. (A *post-hoc*
  null-test of those three — layers picked off the test-split sweep — clears at 100th pct, but selection-on-test
  is exactly the fishing this can't escape on its own.) On its own this is "sweep until something moves" — the
  false-positive engine in a guard's uniform; with the nugget in hand and the locked rule denying it, a sweep
  *will* nominate something. It earns nothing until the next bullet — it only points where to look.
- **Clean confirmation (the load-bearing step) — layer SELECTED on a fit split by causal effect, VERDICT on a
  DISJOINT test split.** Selection (test never consulted) lands on **L\*=19 on both splits tried**; held-out
  verdict:

  | split | fit-selected L\* | held-out E(v) | null max | z | sign-consistent |
  |---|---|---|---|---|---|
  | seed-11 | 19 | **+1.396** | +0.323 | **+7.88** | ✓ |
  | seed-29 | 19 | **+1.286** | +0.345 | **+7.44** | ✓ |

**Seed-0 verdict (held-out, two splits): PASS** — looked like "causally read, compositional routing exists
(transiently) at 4B," and was committed as such. **It did not survive trajectory replication (below), and was
committed before that replication ran.**

**Replication on fresh training seeds (`--replicate`, predictions pre-registered) — BUSTS the causal claim.**
Re-ran the *identical* held-out pipeline on three fresh seeds (independent trajectories over the same held-out
cities). All three reached the behavioural slot-symmetric window (P=1.00 both slots); none cleared the null:

| trajectory | window | fit L\* | held-out E(v) | null max | z | beats |
|---|---|---|---|---|---|---|
| seed-0 (committed) | 15 | 19 | **+1.40 / +1.29** | ≈0.33 | **≈7.5** | ✓ |
| seed-101 | 20 | 21 | +0.07 | 0.15 | +1.2 | ✗ |
| seed-202 | 25 | 18 | +0.11 | 0.31 | +0.6 | ✗ |
| seed-303 | 15 | 21 | +0.14 | 0.28 | +1.0 | ✗ |

- **P1 (causal-use replication): FAIL, 0/3.** Seed-0 was 1 of 4 trajectories and the only one to beat a
  norm-matched random direction. "z≈7.5 on two splits" was two *splits of one trajectory* — not
  trajectory-independence. The effect is *sign-consistent and mid-stack on all 4* (always +, always L18–21) but
  z≈1 on a typical trajectory: a weak tendency, **not** reliably above control.
- **P2 (decodability-deep / causality-mid dissociation): PASS, 3/3** (sep_peak L29/L33/L30 deep; causal argmax
  L21/L18/L21 mid; gap ≥8). The *soft* claim replicated while the *strong* one collapsed. (Caveat: on fresh
  seeds the causal "peak" is the argmax of a non-significant curve — meaningful only in landing mid-stack 3/3.)

**Verdict: the causal-routing claim is WITHDRAWN.** What is established is a robust *behavioural* slot-symmetric
transient (4/4 trajectories reach it, via different paths) whose *mechanism* is **not** shown to be a
causally-read result direction. This is the third positive in the program to dissolve under a stronger control
(exp-6 substrate → slot bias; exp-5 transient → excursion; exp-5b causal → trajectory-outlier) — and it was
**committed before its load-bearing replication ran**, which is the method-error, not a footnote.

**Boundaries / lesson.** (i) *Transient* — oscillates back to a slot bias by step 40–50. (ii) A held-out fit/test
split removes *split*-dependence but **not** *trajectory*-dependence; the load-bearing control for "an RL-elicited
effect exists" is **fresh seeds**, and it must **gate the headline, not follow it**. (iii) The locked
peak-separability rule's "false negative" is now moot for the headline — the *corrected* rule's PASS itself failed
to replicate. (iv) *Method:* the robustness sweep only nominated mid-stack, and the single-trajectory held-out
fit/test pass was *not* sufficient on its own — the trajectory replication is what settled it, and it ran too
late. (v) *The irony, recorded:* the dissociation (P2) — the claim flagged as "softest, pending replication" —
is the one that replicated (3/3); the causal-use claim, the one banked as load-bearing, is the one that fell.

## Result — Experiment 5c: trajectory-dependence of the result direction — the bust gets a MECHANISM

*(`exp5b_steering_decider.py --trajectory-dep`; K=9 fresh trajectories.)* exp-5b left the bust **unexplained**:
the steering effect was real on seed-0 (z≈7.5) and absent on fresh seeds (0/3), but *why* was open. 5c asks the
question that decomposes it: **is the represented "result" direction the same across training trajectories, or
does each path build its own?** If invariant, the bust is in the *readout*; if path-dependent, it is in the
*representation* and seed-0 rode an idiosyncratic axis.

**Design — every methodological lever this program learned, applied up front.** (a) **Fresh seeds ran FIRST**, not
after a headline (9 independent trajectories over the same rng-7 held-out cities). (b) **DV pre-registered as a
falsifiable contrast:** `v_seed = diff_means(decision-pos residual | norther-in-x vs norther-in-y)`, the same
object exp-5b steered. (c) **Layers pre-registered** (L19 mid / L30 deep) — no per-seed selection. (d) **Window =
the same seed-blind behavioural rule** as `--replicate` (first slot-symmetric checkpoint in [15,35]); it keys on
*behaviour* (P|x, P|y), never on the residual being compared — so the comparison inherits no selection. (e)
**Denominator = split-half reliability** (capture is deterministic → no second capture; the band is cos of two
disjoint half-stimulus estimates of the *same* trajectory — independent, equal-n, the matched null). (f)
**Symmetric across seeds** — seed-0 is not privileged; the test asks "is there a tight cluster and does anyone sit
outside it," not "is seed-0 the outlier." The decision logic was **unit-tested model-free** before any GPU time
(flags only a planted outlier; passes an all-aligned control; abstains — INCONCLUSIVE — when a seed is too noisy
to *have* a direction).

**9/9 trajectories reached the slot-symmetric window** (windows 15–30; reached via different `tool_x`/`tool_y`
excursions — the behavioural transient reproduces yet again). Then, at the matched window:

**L30 (deep) — PATH-DEPENDENT, clean:**

| quantity | value | reading |
|---|---|---|
| within-trajectory split-half reliability | median **0.994**, floor (5th pctl) **0.953** | each path has a *crisply-defined* deep result axis |
| cross-trajectory cosine (all 36 pairs) | **≈0** (range −0.14 … +0.09) | the axes are mutually ~orthogonal |
| median cross-cos per seed vs floor | all 9 **< floor** → all 9 outliers | no shared axis across paths |

In ~2.5k dimensions cos≈0 is orthogonality, which *alone* is consistent with noise — but the **conjunction** with
within-path 0.994 forecloses that branch: the direction is reliably defined *within* each trajectory and unrelated
*across* them. That conjunction is the licence for **"every RL trajectory builds its own deep result axis,"** and
it is the mechanism for the 0/3 bust: seed-0's z≈7.5 was real and rode seed-0's own axis; fresh trajectories have
no reason to share it.

**L19 (mid) — INCONCLUSIVE, not invariant (the integrity-load-bearing correction):** the split-half floor
**collapsed to −0.13** because seeds 404/707 have low-SNR mid directions (‖v‖=257/607) whose own halves barely
agree. A v1 print read "P1 holds" there — but clearing a sub-zero floor is a **degenerate pass**, not invariance;
the cross-cosines are only ~0.1 (vs 0.976 within). A **floor-sanity guard** now relabels this INCONCLUSIVE: *the
test could not fire*, which is a different claim from *the test fired and said invariant*. (Unit-test case D is the
synthetic proxy: aligned directions, one seed too noisy to have a direction, floor collapses, verdict abstains.)

**Verdict: P2 — the represented result direction is TRAJECTORY-DEPENDENT** (clean at L30; L19 inconclusive, *not*
invariant). The exp-5b bust moves from "unexplained non-replication" to "non-replication with a **representational
mechanism**": there is no shared, steerable, reproducible result axis — where the test fires (L30) the axis is
path-specific, where it is inconclusive (L19) it is not even well-defined per path. Neither regime offers what
steering needs.

**Held at honest strength.** (i) The *tested* claim is the **dispersion** one (directions don't cluster across
fresh seeds; *no* to path-invariance at L30, n=9). "The bust is in the representation, seed-0 was idiosyncratic" is
well-supported **interpretation** on top — and bounded: **steering acted at L~19, where this test is
inconclusive**, so the claim is "the representation is path-specific where the test fires and not well-defined
per-path where it is inconclusive — neither offers a shared steerable axis," *not* "the test localises the bust to
the representation at the steering layer." (ii) **Slot-bias texture — HYPOTHESIS, not finding:** the L30 matrix is
not random-orthogonal — the `tool_x`-passing seeds (101/303/404) correlate ~0.4–0.56 and *anti*-correlate with the
`tool_y`-passers (505/606) ~−0.4, hinting the deep axis encodes the trajectory's **slot-bias signature** rather
than a shared result. This is post-hoc pattern-reading on the same run; it is a **pre-registration for the next
experiment** (bias-path-stratified, fresh split), not a result of this one. (iii) **Limits:** one city-split
(rng 7), one model, one run; cross-split/cross-model untested. `diff_means` differences out slot-*common* drift but
may retain slot-correlated non-result components. (iv) **Operational debt, now fixed:** v1 did not persist
residuals, so the analysis could not be re-run without re-training — `--trajectory-dep` now writes
`experiments/results/trajectory_dep.npz` at capture so dispersion can be re-analysed offline.

**Why this one is the cleanest result the program has produced — structural, not rhetorical.** The fresh-seed
control ran *first*; the DV was a pre-registered falsifiable contrast; the reliability floor *gates* the verdict so
a degenerate pass cannot masquerade as invariance — and it caught L19, i.e. **the test fired on its own author.**
It is the program's fourth positive-flavoured result but the first that is a *dispersion* claim (the conservative
direction: harder to fake "unrelated" than "aligned"), with a built-in within-path reliability control, run on
fresh seeds from the start. The framing was withdrawn *in advance, on ourselves* — so it should not need
withdrawing later.

## Result — Experiment 5d: the slot-bias SIGNATURE — the 5c texture survives out-of-sample

*(`exp5b_steering_decider.py --bias-stratified`; K=12 fresh trajectories, FRESH city split seed 23.)* 5c left a
post-hoc lead, flagged hypothesis-not-finding: the L30 cross-trajectory dispersion was *not* random — the
`tool_x`-passing seeds' deep axes correlated and anti-correlated with the `tool_y`-passers'. 5d tests whether the
deep result axis **organizes by the trajectory's slot-bias path**, the right way: **out-of-sample on a fresh city
split** (seed 23 — cities never read in 5c, so it cannot re-read the rng-7 noise that *generated* the hypothesis).

**Design.** DV = the deep **L30** axis (pre-registered — where the texture lived). Selection = bias-path
classified **seed-blind from behaviour** (sign of pre-window `P|x − P|y`), never from the residual. Statistic =
`T = mean(within-bias cos) − mean(cross-bias cos)`; null = **permuting the bias labels**. Pre-registered PASS:
perm-`p < 0.05` **AND** cross-bias cos `< 0` (the hypothesis is specifically *anti-alignment by bias*, both
required). Logic unit-tested model-free first — including a **guard** case (directions that cluster but whose
labels don't track them → p=0.82, does not fire), so the test keys on label↔direction correspondence, not on
direction-clustering alone.

**11/12 reached the window** (seed 1 precondition-unmet), **bias split 5 `tool_x` / 6 `tool_y`** (the fresh split
gave a genuine mix — checked at the halfway mark so a degenerate split would abort, not waste the run):

| quantity | value |
|---|---|
| within-bias mean cosine | **+0.310** |
| cross-bias mean cosine | **−0.244** |
| T = within − cross | **+0.554** |
| permutation null | mean −0.002, p95 +0.210 |
| **p (label permutation)** | **0.0030** |

**Verdict: H_bias PASS — the deep result axis ORGANIZES BY SLOT-BIAS PATH, out-of-sample.** Same-bias
trajectories align (+0.31), opposite-bias anti-align (−0.24), permutation-significant (p=0.003 vs null centered at
0). So 5c's dispersion is not random: the "own axis" each trajectory builds is substantially **which slot-bias it
passed through**. This deepens the steering bust — seed-0's steering rode an axis that was largely its bias
signature, and fresh trajectories with different (even opposite) bias paths share no steerable result direction.
Even after behaviour symmetrizes (P|x = P|y = 1 at the window), the representation still carries the bias-path's
fingerprint.

**Held honest.** (i) `within = +0.31`, not +0.9 — bias-path is a **significant but not sole** organizing factor;
residual within-bias substructure remains (`tool_x` is a tight cluster, `tool_y` looser, two sub-groups
{2,4}/{9,10}). (ii) The DV is `diff_means` of the slot-contrast, so "the deep axis is a bias signature" is exactly
the claim that the L30 contrast we'd hoped was a shared "norther result" is **not** clean — it inherits the
adapter's bias-organized slot-representation. (iii) Internal consistency that *strengthens* it: the one oscillator
(seed-11, bias strength 0.33) has the most ambiguous axis, sitting between the clusters — the label tracks the
representation even at the boundary. (iv) One model (Gemma-3-4B); now **two splits** (rng-7 generated the
hypothesis, split-23 confirmed it); cross-model untested. (v) The classification rule (mean-sign over the
pre-window biased phase) is one defensible choice; the oscillator is the only case where it bites, and it behaved
consistently. Residuals persisted to `experiments/results/bias_stratified.npz` for offline re-analysis.

**The cycle, done right.** A post-hoc pattern is a *hypothesis*; 5d promoted it the only legitimate way — pre-register
it and test **out-of-sample**, never on the run that surfaced it. It survived *this* split. Second surviving positive
in a row (5c dispersion, 5d its bias structure), both controls-first.

**[DOWNGRADED by exp 5e — read this.]** 5d's bias-organization was confirmed on **one** fresh split (23). A *second*
fresh split (31, exp 5e) gives within-bias **+0.12**, cross-bias **−0.04**, perm **p=0.058** — directionally consistent
(within>0>cross again) but **much weaker and NOT significant** by the pre-registered bar. So "the deep axis **is** a
slot-bias signature" was **overstated on one split**: the honest claim is the deep dispersion is *weakly and
inconsistently* bias-organized (significant on 1 of 2 fresh splits), and the **robust** fact is path-dependence, of
which slot-bias is a weak, split-dependent component — not the organizing principle. The program's recurring pattern
(a positive that weakens on replication) caught itself again — but this time by a **pre-planned** control (5e's
replication was scheduled as a pre-registered item), not a reviewer after the fact.

## Result — Experiment 5e: the TERMINAL question + L19 resolution — the arc closes

*(`exp5b_steering_decider.py --decompose`; K=12 → 10 reached, FRESH **third** split 31, **held=24** ≈ 100 stimuli
≈ 2.5× 5d for SNR; per-stimulus residuals at L19+L30, persisted.)* Three pre-registered questions in one capture.

**The decomposition null was designed on synthetic data BEFORE compute** (the piece most likely to be got wrong). A
Monte-Carlo of the no-shared-residual null confirmed the post-projection floor is *not* the 0.02 random-vector value
(it's statistic-dependent: +0.011 overall, +0.101 cross-bias, −0.122 within-x) — **and** that a parametric MC null is
itself **mis-specifiable** here (tiny std manufacturing significance; it cannot even reproduce raw_x +0.49 vs its +0.26).
So the terminal test uses a **model-free split-half floor on bias-projected residuals** (D15), unit-tested with a
**projection-robustness** case (bias + stable *idiosyncratic* residual must return NO_SHARED — it does, cross +0.02 vs
floor +0.82) before any GPU time.

| # | question | result |
|---|---|---|
| **(2)** | **L19 RESOLUTION** (the steering layer; INCONCLUSIVE in 5c) | self-reliability **0.995**, floor **+0.975** (no longer collapsed) → **PATH_DEPENDENT** (all 10 outliers) |
| **(1)** | **TERMINAL** — shared bias-invariant result axis at L30? | residual self-reliability **0.998**, floor **+0.990**; cross-trajectory residual cos **+0.113 ≪ floor** → **NO SHARED AXIS** |
| **(3a)** | L30 trajectory-dependence (3rd-split replication) | floor +0.990 → **PATH_DEPENDENT** (all 10) — replicates 5c |
| **(3b)** | L30 bias-organization (3rd-split replication of 5d) | within +0.12, cross −0.04, **p=0.058 → NOT bias-organized** (downgrades 5d, above) |

**Two robust closing findings.** (i) **L19 resolves PATH-DEPENDENT.** The pre-registered SNR gamble (held=24, fixed
*before* seeing L19's reliability) paid off: at 2.5× stimuli the L19 floor jumps from −0.13 (collapsed, 5c) to +0.975,
and the verdict is path-dependent — **the layer where steering actually acted is path-specific too.** seed-0's z≈7.5
rode a path-specific *mid-stack* direction; the one layer the mechanism couldn't speak about is now resolved, in the
direction that completes it. (ii) **NO shared bias-invariant result axis (TERMINAL).** Residuals are crisply defined
*within* each trajectory (0.998) yet **don't align across** (cross +0.11 ≪ floor +0.99) — unambiguous, not marginal.
After removing even the (weak) bias component, there is **no shared compositional "result" direction**: the deep
contrast is path-specific, full stop. This is independent of the 5d downgrade — cross ≪ floor regardless of how much
the bias axis captured.

**Held honest.** (i) One model, now **three splits** (7/23/31) — path-dependence is the robust, thrice-seen fact; the
**decomposition** itself is one-split (5c/5d didn't persist per-stimulus residuals), so "no shared axis" is a clean
*within-run* terminal answer on split 31, not yet cross-split for the decomposition. (ii) **Lower reach rate** on this
config (10/12; held=24/split-31 makes the window harder), reported not hidden. (iii) The 5d downgrade is the load-bearing
honesty: the bias-organization is the part that *didn't* survive the third split.

**The arc's terminal answer (as corrected below):** *knowledge-keyed* routing has no learnable middle (the wall);
*compositional* routing gives a behavioural transient whose representational correlate is **robustly path-dependent at
every tested layer (L19+L30)** with **no single shared computed-result *direction*** — what RL produces leans toward
per-trajectory representations. *(The stronger "no sharpenable shared **substrate**, settled in the negative" is
**withdrawn** — see the correction immediately below; the substrate question is left open, not settled.)*

**[CORRECTED — the terminal SUBSTRATE claim is downgraded (reviewer-caught). Audit: `decompose_subspace.py`.]**
The terminal cross-statistic was a **cosine between per-trajectory mean residual directions** — it rules out a single
shared *aligned axis* but is **blind to a shared low-dim subspace** occupied at mutually large angles. Two model-free
offline audits on the persisted residuals (no re-training):
- **Subspace (participation ratio of the N=10 residual directions).** Raw PR = **5.4/10** (L30) — *not* full-rank, so
  the cosine missed shared structure. But the within-trajectory residual is **magnitude-dominated** (top-PC = 91% var,
  corr 0.87 with stimulus norm; the diff-means DV aligns cos≈1.0 with that scale axis) — a scaling nuisance. **De-confounded**
  (unit-norm each per-stimulus residual), PR rises to **7.6/10** — mostly path-specific; the raw "shared subspace" was
  largely the nuisance. **Stable: leave-one-trajectory-out PR/N stays in [0.74, 0.82]** — not a one-trajectory artifact.
- **The proper subspace instrument (principal angles between per-trajectory CONTRAST subspaces) — what concern #1
  actually called for.** The per-pair contrast swaps the *same two cities* between slots, so city identity cancels and
  the operand confound is weak (operands would push toward *alignment*); the subspaces come back **near-orthogonal**
  (mean cos² ≤ 0.03 at L30, only a few× a random null ≈0.001). So the trajectories are mostly path-specific at the
  **subspace** level too, not just the mean direction — a stronger negative than the cosine, on the right tool, with at
  most a weak above-null component that could itself be residual nuisance. *(Two provisos, both for exp 5f. **(a)
  Baseline:** the null here is a random-subspace null, which is pinned near the ceiling by dimensionality and is the
  wrong comparison for a structured confound — so "how strong" the negative is is **pending the base-model baseline**,
  not settled by the random null. **(b) Construct validity of the contrast:** operand cancellation assumes the base
  model encodes a city **symmetrically across the two slot positions**; if slot position carries weight, the contrast
  measures a **position×operand interaction** shared across trajectories as a base-model property — which is exactly
  the weak above-null component. So that weak signal may be confound leakage, and exp 5f's base-model control is the
  test for whether it is.)*
- **Path-dependence SURVIVES de-confounding** — cross-trajectory cosine stays ~0 with magnitude removed (L30 0.035→0.053,
  L19 0.13→0.18). So **path-dependence is real, not a scale artifact** (the one claim that stands unqualified).

So the corrected terminal reading: **path-dependence robust; no single shared result direction; de-confounded the
result representation is mostly path-specific at both the direction (PR ~7.6/10, LOO-stable) and the subspace
(principal angles ~orthogonal) level — leans negative, but scored against a random null whose *strength* is pending
the base-model baseline, with a weak above-null component (possibly position×operand confound leakage), one split and
one model — so OPEN, not settled.** The verdict is purpose-built in [`exp5f_spec.md`](exp5f_spec.md): a base-model
contrast control (the load-bearing test of whether the weak component is learned or leakage), a DV de-confounded at
source, and a fresh split + second model. **Process note (the real finding):**
unlike 5d (downgraded by a *pre-planned* control), this substrate over-claim slipped **every** scheduled control —
they all ran *inside the cosine's frame* — and needed the **reviewer**. That is structural: you cannot schedule a
control for a measurement gap you have not noticed, so metric validity must be argued adversarially at design time,
not delegated to the control suite. See [`process-finding.md`](process-finding.md).

The compositional-result-substrate hypothesis **leans** negative (path-specific, no shared axis) but is **not settled**;
path-dependence is the robust, thrice-replicated, de-confounding-surviving finding.
