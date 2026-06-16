"""Exp 6: is the wall knowledge-keyed-specific? A COMPOSITIONAL routing axis at 4B.

    PYTHONPATH=.:/Users/christopherhay/chris-source/chuk-gym-core/src python experiments/probe_compositional_routing.py

All of exps 1-5 were knowledge-keyed ("does the model hold fact X about entity Y"), where mastered-or-
absent is near-definitional — so "no learnable middle" there is weak evidence about routing in general.
The substrate most plausibly lives in COMPOSITIONAL routing, where difficulty is the *combination* of
held facts, not recall. This tests it with the cleanest such task: a magnitude comparison with a built-in
difficulty knob (the gap) and unambiguous ground truth.

TASK: "which city is further NORTH -> route to its data service." Latitude (not population: population
flips on city-proper-vs-metro). The two latitudes are facts the model holds individually; the COMPARISON
is the computation, and it gets hard as the gap shrinks.
  - FAR pairs (gap >15 deg, Oslo/Cairo): trivial -> the FACT-KNOWN control. High far-acc => the model can
    compare when easy => it holds the latitudes => any close-pair softness is INTEGRATION difficulty, not
    ignorance (not E14).
  - CLOSE pairs (gap <2 deg, Athens/San Francisco): the comparison is hard -> the candidate room.

JOINT GATE (scaled rigor, per the write-up): choice is real-model-anchored (token-matched tool_x/tool_y,
slot-randomized); decode is a supervised probe with a RANDOMIZED correct-slot label (decodable only if
computed); "downstream" is the crossover FRACTION vs coastal (deep) and drive_left (shallow) references
RE-MEASURED on this same run, not a frozen bar.

SUBSTRATE (the wall is knowledge-keyed-specific) iff: far-pairs mastered (fact-known) AND close-pairs have
room AND the comparison decode is DEEP (fraction near coastal, clear of drive_left). Then compositional
routing is computed-but-imperfect -> it is the exp-5 task. If close-pairs are shallow or random, the wall
generalizes past knowledge.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from chuk_rl import chat_prompt, load_gemma, residual_capture
from chuk_rl.lora_loop import seq_logprob
from chuk_rl.llm_policy import build_prompt
from experiments.probe_routing_properties import PROPERTIES, _prompt as prop_prompt, probe_cv

SCAFFOLD = "TOOL "
# (norther_city, souther_city) — first element is the correct (further-north) answer.
FAR = [("Oslo", "Cairo"), ("Stockholm", "Rome"), ("Helsinki", "Madrid"), ("Edinburgh", "Lisbon"),
       ("Moscow", "Athens"), ("Berlin", "Naples"), ("Dublin", "Barcelona"), ("Amsterdam", "Marseille")]
CLOSE = [("Rome", "Barcelona"), ("New York", "Madrid"), ("Naples", "Beijing"), ("Lisbon", "San Francisco"),
         ("Marseille", "Boston"), ("Tokyo", "Los Angeles"), ("Athens", "San Francisco"), ("Naples", "Madrid")]
QUERY = "Two cities: {a} and {b}. Route this request to the data service for whichever city lies further north."


def manifest(cx, cy):
    return "\n".join(["Available tools (choose one):",
                      f'  tool_x - data service for {cx}. Args: {{"city": <name>}}',
                      f'  tool_y - data service for {cy}. Args: {{"city": <name>}}'])


def pid_for(tok, a, b, cx, cy):
    return tok.encode(chat_prompt(tok, build_prompt(QUERY.format(a=a, b=b), [], manifest(cx, cy))))


def name_lp(model, tok, pid, name):
    nid = tok.encode(name, add_special_tokens=False); sid = tok.encode(SCAFFOLD, add_special_tokens=False)
    full = mx.array([pid + sid + nid]); mask = mx.array([[0.0] * (len(pid) + len(sid)) + [1.0] * len(nid)])
    return float(seq_logprob(model, full, mask))


def choice_correct(model, tok, north, south):
    """P(tool for the norther city), averaged over which slot holds it (real-model logits, nets out position)."""
    ps = []
    for cx, cy, north_is_x in ((north, south, True), (south, north, False)):
        pid = pid_for(tok, north, south, cx, cy)  # query lists a=north,b=south fixed; tool slots vary
        lx, ly = name_lp(model, tok, pid, "tool_x"), name_lp(model, tok, pid, "tool_y")
        lc, lw = (lx, ly) if north_is_x else (ly, lx)
        ps.append(1.0 / (1.0 + math.exp(lw - lc)))
    return sum(ps) / len(ps)


def crossover_fraction(model, tok, capture_texts, y):
    """Supervised probe per layer; return (crossover layer / depth) where acc>=0.75 clear of control."""
    per = {}
    for t in capture_texts:
        for L, v in residual_capture(model, tok, t).items():
            per.setdefault(L, []).append(v)
    X = {L: np.stack(v) for L, v in per.items()}; layers = sorted(X); nL = len(layers)
    real = np.array([probe_cv(X[L], y, rng=np.random.default_rng(L)) for L in layers])
    ctrl = np.array([probe_cv(X[L], np.random.default_rng(0).permutation(y), rng=np.random.default_rng(L))
                     for L in layers])
    xo = next((L for L in layers if real[L] >= 0.75 and real[L] - ctrl[L] > 0.2), None)
    return (xo / nL if xo is not None else None), xo, nL, real


def main():
    model, tok = load_gemma()
    rng = np.random.default_rng(0)

    # --- comparison task: choice (far/close) + decode ---
    pairs = FAR + CLOSE
    is_close = np.array([0] * len(FAR) + [1] * len(CLOSE))
    pcorrect, cap_texts, dec_label = [], [], []
    for (north, south) in pairs:
        pcorrect.append(choice_correct(model, tok, north, south))
        correct_is_x = bool(rng.integers(2))
        cx, cy = (north, south) if correct_is_x else (south, north)
        cap_texts.append(chat_prompt(tok, build_prompt(QUERY.format(a=north, b=south), [], manifest(cx, cy))) + SCAFFOLD)
        dec_label.append(1 if correct_is_x else 0)
    pcorrect = np.array(pcorrect)
    far_acc = float(np.mean(pcorrect[is_close == 0] > 0.5))
    close_acc = float(np.mean(pcorrect[is_close == 1] > 0.5))
    close_room = float(np.mean((pcorrect[is_close == 1] > 0.2) & (pcorrect[is_close == 1] < 0.8)))
    cmp_frac, cmp_xo, nL, _ = crossover_fraction(model, tok, cap_texts, np.array(dec_label))

    # --- references re-measured on THIS run (relative-depth rigor) ---
    refs = {}
    for ref in ("coastal", "drive_left"):
        spec = PROPERTIES[ref]; ents = spec["pos"] + spec["neg"]
        yref = np.array([1] * len(spec["pos"]) + [0] * len(spec["neg"]))
        texts = [prop_prompt(tok, spec, e, [spec["true"][0], spec["false"][0]]) + SCAFFOLD for e in ents]
        f, xo, _, _ = crossover_fraction(model, tok, texts, yref)
        refs[ref] = (f, xo)

    print(f"\n=== Compositional routing: 'which city is further north' (n={len(pairs)}, depth {nL}) ===")
    print(f"CHOICE (real-model logits, P(correct tool)):")
    print(f"  FAR  pairs (fact-known control): acc={far_acc:.0%}  P={[round(p,2) for p in pcorrect[is_close==0]]}")
    print(f"  CLOSE pairs (candidate room):    acc={close_acc:.0%}  room={close_room:.0%}  "
          f"P={[round(p,2) for p in pcorrect[is_close==1]]}")
    print(f"DECODE (comparison resolution, randomized slot): crossover "
          f"{('L'+str(cmp_xo)) if cmp_xo is not None else 'never'} = fraction {cmp_frac if cmp_frac else 0:.2f} of depth")
    print(f"  references (same run): coastal(deep)={refs['coastal'][0]:.2f}  drive_left(shallow)={refs['drive_left'][0]:.2f}")

    deep = cmp_frac is not None and refs['drive_left'][0] is not None and refs['coastal'][0] is not None \
        and cmp_frac >= (refs['drive_left'][0] + refs['coastal'][0]) / 2  # midpoint of the two references
    fact_known = far_acc >= 0.8
    has_room = close_room >= 0.30
    print(f"\nGATE: far-mastered(fact-known)={fact_known}  close-room={has_room}  decode-deep(vs refs)={deep}")
    if fact_known and has_room and deep:
        print("==> SUBSTRATE: compositional routing is computed-but-imperfect at 4B. The wall is "
              "KNOWLEDGE-KEYED-specific. This is the exp-5 task -> run lora_loop.py against it.")
    else:
        why = []
        if not fact_known: why.append(f"far not mastered ({far_acc:.0%}) — model can't compare even when easy (not a fact-known base)")
        if not has_room: why.append(f"no close-pair room ({close_room:.0%}) — comparison mastered or absent, no learnable middle")
        if not deep: why.append("comparison decode shallow (near drive_left) — computed-imperfect band absent even here")
        print("==> NOT a substrate: " + "; ".join(why) + ". The wall extends past knowledge-keyed tasks.")


if __name__ == "__main__":
    main()
