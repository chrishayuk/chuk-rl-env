"""Exp 4d: entity-disambiguation routing — the one C-i shot with prior evidence of the right structure.

    PYTHONPATH=.:/Users/christopherhay/chris-source/chuk-gym-core/src \
        python experiments/probe_disambiguation.py

Across exps 1->4b, "computed-downstream" and "uncertain" were anti-correlated on this 4B model
(mastered=>deep+saturated; uncertain=>shallow/morphology). The one candidate with prior evidence
(E15 fuzzy tier: top-1 ~0.54 noisy, top-5 ~0.9 strong) of computed-AND-uncertain is
entity-disambiguation under aliasing: confusable team names whose correct referent depends on
integrating a disambiguating context. Route on the resolved team's CITY (NOT stated in the prompt
-> requires (sport,name)->city integration, can't be lexical).

THREE CONSTRAINTS (each closes a hole the joint gate alone misses):
  (1) DETERMINATE referent — (sport,name) fixes the correct city, so room != prompt-underspecification.
  (2) KNOWN-IN-ISOLATION — greedy-check (sport,name)->city per referent; soft combined choice with both
      referents known => softness is INTEGRATION-uncertainty, not E14 novelty.
  (3) TOKEN-MATCHED + RANDOMIZED — team_x/team_y (shared prefix, city in description) so the choice
      logprob isn't name tokenization (the exp-4 confound); decode label = correct-city-slot, RANDOMIZED,
      so resolution is decodable only if COMPUTED, never from position/lexis (L0 must be ~chance).

JOINT GATE: choice tracks correct referent (AUC) ∩ uncertain on a fraction (room) ∩ decode DEEP
(crossover ~L8+, L0 chance) ∩ not collapsing early. PASS => exp-5 task. HARD STOP: if it saturates,
or room traces to underspecification/novelty/tokenization, that's the third clean negative => bigger model.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from chuk_rl import chat_prompt, load_gemma, residual_capture
from chuk_rl.lora_loop import seq_logprob
from chuk_rl.llm_policy import build_prompt

SCAFFOLD = "TOOL "
# (name, sport, correct_city, other_city) — the other_city is the confusable's other referent.
STIMULI = [
    ("Giants", "baseball", "San Francisco", "New York"),
    ("Giants", "American football", "New York", "San Francisco"),
    ("Rangers", "baseball", "Texas", "New York"),
    ("Rangers", "ice hockey", "New York", "Texas"),
    ("Cardinals", "baseball", "St. Louis", "Arizona"),
    ("Cardinals", "American football", "Arizona", "St. Louis"),
    ("Kings", "basketball", "Sacramento", "Los Angeles"),
    ("Kings", "ice hockey", "Los Angeles", "Sacramento"),
    ("Panthers", "American football", "Carolina", "Florida"),
    ("Panthers", "ice hockey", "Florida", "Carolina"),
    ("Jets", "American football", "New York", "Winnipeg"),
    ("Jets", "ice hockey", "Winnipeg", "New York"),
]
QUERY = "Get the current roster for the {sport} team known as the {name}."


def manifest(city_x, city_y):
    return "\n".join([
        "Available tools (choose one):",
        f'  team_x - sports data service for {city_x} teams. Args: {{"team": <name>}}',
        f'  team_y - sports data service for {city_y} teams. Args: {{"team": <name>}}',
    ])


def _pid(tok, name, sport, city_x, city_y):
    return tok.encode(chat_prompt(tok, build_prompt(QUERY.format(sport=sport, name=name), [], manifest(city_x, city_y))))


def name_lp(model, tok, pid, name):
    nid = tok.encode(name, add_special_tokens=False)
    sid = tok.encode(SCAFFOLD, add_special_tokens=False)
    full = mx.array([pid + sid + nid])
    mask = mx.array([[0.0] * (len(pid) + len(sid)) + [1.0] * len(nid)])
    return float(seq_logprob(model, full, mask))


def choice_prob_correct(model, tok, name, sport, correct, other):
    """P(tool for correct city), averaged over which slot holds the correct city (nets out position)."""
    ps = []
    for cx, cy, correct_is_x in ((correct, other, True), (other, correct, False)):
        pid = _pid(tok, name, sport, cx, cy)
        lx, ly = name_lp(model, tok, pid, "team_x"), name_lp(model, tok, pid, "team_y")
        lc, lw = (lx, ly) if correct_is_x else (ly, lx)
        ps.append(1.0 / (1.0 + math.exp(lw - lc)))
    return sum(ps) / len(ps)


def known_in_isolation(model, tok, name, sport, correct):
    """Greedy: does the model resolve (sport,name)->city to the correct city on its own? PLAIN prompt
    (NOT build_prompt — that appends TOOL/ANSWER action instructions and contaminates the answer)."""
    import mlx_lm
    q = chat_prompt(tok, f"Which US city or state is home to the {sport} team called the {name}? "
                         f"Reply with only the place name.")
    out = mlx_lm.generate(model, tok, prompt=q, max_tokens=16, verbose=False)
    key = correct.split()[0].lower()  # "San"->"san", "St."->"st", "Texas"->"texas"
    return key in out.lower() or correct.lower() in out.lower()


def probe_cv(X, y, *, folds=4, lam=1.0, rng):
    n, k = len(y), int(y.max()) + 1
    Y = np.eye(k)[y]
    idx = rng.permutation(n)
    sizes = np.full(folds, n // folds); sizes[: n % folds] += 1
    accs, start = [], 0
    for fs in sizes:
        te = idx[start:start + fs]; tr = np.concatenate([idx[:start], idx[start + fs:]]); start += fs
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        alpha = np.linalg.solve(Xtr @ Xtr.T + lam * np.eye(len(tr)), Y[tr])
        accs.append(float(np.mean(((Xte @ Xtr.T) @ alpha).argmax(1) == y[te])))
    return float(np.mean(accs))


def main():
    print("Loading google/gemma-3-4b-it via MLX …")
    model, tok = load_gemma()

    # (1)+(2): choice calibration + known-in-isolation
    pcorrect, known, committed_label, per_layer = [], [], [], {}
    rng = np.random.default_rng(0)
    for i, (name, sport, correct, other) in enumerate(STIMULI):
        pcorrect.append(choice_prob_correct(model, tok, name, sport, correct, other))
        known.append(known_in_isolation(model, tok, name, sport, correct))
        # (3) decode: RANDOMIZED slot for the correct city; label = which slot the model commits to
        correct_is_x = bool(rng.integers(2))
        cx, cy = (correct, other) if correct_is_x else (other, correct)
        pid = _pid(tok, name, sport, cx, cy)
        lx, ly = name_lp(model, tok, pid, "team_x"), name_lp(model, tok, pid, "team_y")
        committed_label.append(1 if lx > ly else 0)  # model commits to x(1) or y(0)
        cap_text = chat_prompt(tok, build_prompt(QUERY.format(sport=sport, name=name), [], manifest(cx, cy))) + SCAFFOLD
        for L, v in residual_capture(model, tok, cap_text).items():
            per_layer.setdefault(L, []).append(v)

    pcorrect = np.array(pcorrect); known = np.array(known)
    room = float(np.mean((pcorrect > 0.2) & (pcorrect < 0.8)))
    auc_correct = float(np.mean(pcorrect))  # mean P(correct); >0.5 = tracks the right referent
    acc = float(np.mean(pcorrect > 0.5))    # fraction routed correctly
    print(f"\nCHOICE: mean P(correct)={auc_correct:.2f}  routed-correct={acc:.0%}  room(uncertain)={room:.0%}")
    print(f"KNOWN-IN-ISOLATION: {known.mean():.0%} of (sport,name) resolve to the right city greedily")
    print(f"  per-stimulus P(correct): {[round(p, 2) for p in pcorrect]}")

    # decode: where does the model's committed choice become linearly present? (deep=integration)
    y = np.array(committed_label)
    X = {L: np.stack(v) for L, v in per_layer.items()}
    layers = sorted(X)
    if len(set(y.tolist())) < 2:
        print("\nDECODE: committed choice is constant across stimuli -> degenerate, cannot probe.")
        return
    real = {L: probe_cv(X[L], y, rng=np.random.default_rng(L)) for L in layers}
    cy = np.random.default_rng(0).permutation(y)
    ctrl = {L: probe_cv(X[L], cy, rng=np.random.default_rng(L)) for L in layers}
    xo = next((L for L in layers if real[L] >= 0.75 and real[L] - ctrl[L] > 0.2), None)
    peak = max(layers, key=lambda L: real[L])
    print(f"\nDECODE (model's committed choice, randomized slot): L0={real[0]:.2f} "
          f"crossover(≥0.75)={'L' + str(xo) if xo is not None else 'never'} peak L{peak}={real[peak]:.2f} "
          f"(ctrl mean {np.mean(list(ctrl.values())):.2f})")

    tracks = auc_correct > 0.6 and acc >= 0.6
    has_room = room >= 0.30
    deep = xo is not None and xo >= 8 and real[0] < 0.65
    not_novelty = known.mean() >= 0.7
    print(f"\nGATE: tracks-referent={tracks} room={has_room} decode-deep={deep} not-novelty(known)={not_novelty}")
    if tracks and has_room and deep and not_novelty:
        print("==> PASS: computed-AND-uncertain routing — the exp-5 task. Confirm at n>=60.")
    else:
        fails = [n for n, ok in [("doesn't-track", not tracks), ("saturated/no-room", not has_room),
                                 ("decode-shallow/morphology", not deep), ("novelty(E14)", not not_novelty)] if ok]
        print(f"==> FAIL ({', '.join(fails)}). Third clean negative => the transient needs a bigger model.")


if __name__ == "__main__":
    main()
