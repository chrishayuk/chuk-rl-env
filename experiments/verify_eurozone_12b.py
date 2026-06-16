"""Exp 5-pre/verify: does eurozone@12B's "IN INTERSECTION" survive the scaled-rigor gate?

    FLEET_MODEL_ID=google/gemma-3-12b-it PYTHONPATH=.:<gym>/src python experiments/verify_eurozone_12b.py

The 12B exp-4 gate flagged eurozone IN INTERSECTION, but with the un-scaled 34-layer threshold (xo>=6).
On 48 layers L6 is proportionally shallow, and the raw crossovers already hint at it: coastal (computed-
downstream reference) L16, drive_left (shallow-lexical reference) L2, eurozone L6 -- nearer the shallow end.
This ports the rigor: full per-layer decode curve, crossover as a DEPTH FRACTION vs the two references,
mid-stream stability (computed = stable-high from a deep crossover; shallow = rises early), and a
euro-membership fact-known check (so 42% room is routing uncertainty, not ignorance). Verdict by the
SCALED gate, not the absolute one.
"""

from __future__ import annotations

import numpy as np

from chuk_rl import chat_prompt, load_gemma, residual_capture
from chuk_rl.llm_policy import build_prompt
from experiments.probe_routing_properties import (
    PROPERTIES, SCAFFOLD, _prompt, choice_prob_true, probe_cv,
)
import mlx_lm

REFS = ["coastal", "drive_left", "eurozone"]  # downstream-ref, shallow-ref, candidate


def euro_known(model, tok, country):
    q = chat_prompt(tok, f"Does {country} use the euro as its currency? Answer yes or no.")
    return "yes" in mlx_lm.generate(model, tok, prompt=q, max_tokens=6, verbose=False).lower()


def main():
    model, tok = load_gemma()
    nL = None
    print(f"{'prop':<11}{'AUC':>5}{'room':>6}{'L0':>5}{'xo':>5}{'xo/depth':>9}{'peak':>6}"
          f"{'midAcc±sd':>11}{'known':>7}  verdict(SCALED)")
    print("-" * 92)
    curves, downstream_of = {}, {}
    for prop in REFS:
        spec = PROPERTIES[prop]
        ents = spec["pos"] + spec["neg"]
        y = np.array([1] * len(spec["pos"]) + [0] * len(spec["neg"]))
        ptrue = np.array([choice_prob_true(model, tok, spec, e) for e in ents])
        room = float(np.mean((ptrue > 0.2) & (ptrue < 0.8)))
        auc = float(np.mean([p > n for p in ptrue[y == 1] for n in ptrue[y == 0]]))

        per = {}
        order = [spec["true"][0], spec["false"][0]]
        for e in ents:
            cap = _prompt(tok, spec, e, order) + SCAFFOLD  # committed-decision capture text
            for L, v in residual_capture(model, tok, cap).items():
                per.setdefault(L, []).append(v)
        X = {L: np.stack(v) for L, v in per.items()}
        layers = sorted(X); nL = len(layers)
        real = np.array([probe_cv(X[L], y, rng=np.random.default_rng(L)) for L in layers])
        ctrl = np.array([probe_cv(X[L], np.random.default_rng(0).permutation(y), rng=np.random.default_rng(L))
                         for L in layers])
        curves[prop] = real
        xo = next((L for L in layers if real[L] >= 0.75 and real[L] - ctrl[L] > 0.2), None)
        peak = int(np.argmax(real))
        mid = real[nL // 3: 2 * nL // 3]
        known = (np.mean([euro_known(model, tok, e) for e in spec["pos"]])
                 + (1 - np.mean([euro_known(model, tok, e) for e in spec["neg"]]))) / 2 if prop == "eurozone" else None
        frac = (xo / nL) if xo is not None else None
        # SCALED gate: computed-downstream iff crossover fraction >= 0.22 (coastal lands ~0.3; drive_left ~0.04)
        downstream = frac is not None and frac >= 0.22 and real[0] < 0.65
        downstream_of[prop] = downstream
        verdict = ("computed-downstream" if downstream else "SHALLOW (early crossover — lexical lookup)")
        print(f"{prop:<11}{auc:>5.2f}{room:>6.0%}{real[0]:>5.2f}"
              f"{('L' + str(xo)) if xo is not None else '  - ':>5}{(f'{frac:.2f}' if frac else ' - '):>9}"
              f"{f'L{peak}={real[peak]:.2f}':>6}{f'{mid.mean():.2f}±{mid.std():.2f}':>11}"
              f"{(f'{known:.0%}' if known is not None else '  - '):>7}  {verdict}")

    print(f"\n(depth = {nL} layers; coastal = computed-downstream reference, drive_left = shallow reference)")
    print("VERDICT: eurozone@12B is " + (
        "computed-downstream by the SCALED gate -> CONFIRMED substrate; run lora_loop.py against it."
        if downstream_of.get("eurozone") else
        "SHALLOW by the SCALED gate (early-onset crossover, near the drive_left reference): the room is a"
        " fast factual-recall lookup, not computed-imperfect routing. The un-scaled exp-4 gate's"
        " IN-INTERSECTION was a threshold artifact. The wall holds at 12B; a modest deepening trend vs 4B"
        " (eurozone xo/depth 0.06->0.12, L0 0.50->0.29) leaves escalation to 27B/31B the open question."))


if __name__ == "__main__":
    main()
