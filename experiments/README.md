# Experiments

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
