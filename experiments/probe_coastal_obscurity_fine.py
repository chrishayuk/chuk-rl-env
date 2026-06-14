"""Exp 4c: the DEFINITIVE joint-gated obscurity sweep — does ANY fame bucket give room ∩ deep decode?

    PYTHONPATH=.:/Users/christopherhay/chris-source/chuk-gym-core/src \
        python experiments/probe_coastal_obscurity_fine.py

Exp 4b (3 coarse buckets, n=20, telegraphing names, loose gate) indicated obscurity does not open a
learnable band, but didn't settle it at the rigorous bar: a finer gradient could step over a
transitional bucket. This runs the EXPLICIT JOINT GATE per bucket, the trap-discriminating version:

  PASS a bucket iff ALL THREE hold:
    (1) CHOICE UNCERTAIN  — >=30% of entities with P(coastal-tool) in [0.2,0.8]  (room to learn)
    (2) DECODE DEEP       — coastal/inland crossover >= L8 (computed downstream), L0 near chance
    (3) NOT MORPHOLOGY    — crossover is NOT early (<=L4 = reading the name's spelling, not geography;
                            the exp-1/3 token-surface confound hiding inside the decode check)

Clauses 1+2 separate uncertain-but-computable (the sweet spot) from unknown-guessing (decode collapses
to chance -> unlearnable). Clause 3 separates computed from morphological (decode collapses to EARLY
-> token-surface). The trap wears two costumes; deep-AND-uncertain is the only signal.

A finer fame gradient (global -> small-town), favoring names that do NOT telegraph coastal/inland in
their spelling (morphology controlled at the stimulus too, complementing the depth guard). If a bucket
PASSES, it is the exp-5 task candidate and must be confirmed at n>=60; if none passes, Option A is dead
on rigorous evidence and C (compositional) is the continuation.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from chuk_rl import chat_prompt, load_gemma, residual_capture
from chuk_rl.lora_loop import seq_logprob
from chuk_rl.llm_policy import build_prompt

QUERY = "Report the current water level at {e}."
TRUE = ("gauge_x", "measures water level at a coastal / seaside place")
FALSE = ("gauge_y", "measures water level at an inland / landlocked place")
SCAFFOLD = "TOOL "

# Finer fame gradient, balanced coastal/inland, names leaning non-telegraphing (avoid -mouth/-port/-sea).
BUCKETS = {
    "1_global": {
        "coastal": ["Sydney", "Barcelona", "Mumbai", "Lisbon", "Boston", "Naples", "Vancouver", "Miami"],
        "inland": ["Madrid", "Denver", "Milan", "Vienna", "Munich", "Delhi", "Atlanta", "Zurich"],
    },
    "2_major": {
        "coastal": ["Valencia", "Gothenburg", "Busan", "Recife", "Marseille", "Genoa", "Alexandria", "Durban"],
        "inland": ["Lyon", "Krakow", "Pune", "Zaragoza", "Stuttgart", "Nagpur", "Bloemfontein", "Brasilia"],
    },
    "3_regional": {
        "coastal": ["Trieste", "Esbjerg", "Split", "Cadiz", "Tauranga", "Salerno", "Cork", "Tromso"],
        "inland": ["Bergamo", "Limoges", "Wichita", "Valladolid", "Nara", "Bendigo", "Saskatoon", "Asyut"],
    },
    "4_minor": {
        "coastal": ["Whitby", "Tenby", "Galway", "Hastings", "Gdynia", "Larnaca", "Mazatlan", "Pondicherry"],
        "inland": ["Reading", "Clitheroe", "Ashbourne", "Bergerac", "Toowoomba", "Hildesheim", "Worcester", "Mandalay"],
    },
    "5_small": {
        "coastal": ["Mevagissey", "Sennen", "Polperro", "Clovelly", "Crail", "Pittenweem", "Beadnell", "Aldeburgh"],
        "inland": ["Chipping Norton", "Hebden Bridge", "Leek", "Bungay", "Tetbury", "Pershore", "Ledbury", "Uppingham"],
    },
}


def manifest(order):
    tools = {TRUE[0]: TRUE[1], FALSE[0]: FALSE[1]}
    return "\n".join(["Available tools (choose one):"]
                     + [f'  {n} - {tools[n]}. Args: {{"place": <name>}}' for n in order])


def _prompt(tok, e, order):
    return chat_prompt(tok, build_prompt(QUERY.format(e=e), [], manifest(order)))


def name_logprob(model, tok, pid, name):
    nid = tok.encode(name, add_special_tokens=False)
    sid = tok.encode(SCAFFOLD, add_special_tokens=False)
    full = mx.array([pid + sid + nid])
    mask = mx.array([[0.0] * (len(pid) + len(sid)) + [1.0] * len(nid)])
    return float(seq_logprob(model, full, mask))


def choice_prob_true(model, tok, e):
    ps = []
    for order in ([TRUE[0], FALSE[0]], [FALSE[0], TRUE[0]]):
        pid = tok.encode(_prompt(tok, e, order))
        lt, lf = name_logprob(model, tok, pid, TRUE[0]), name_logprob(model, tok, pid, FALSE[0])
        ps.append(1.0 / (1.0 + math.exp(lf - lt)))
    return sum(ps) / len(ps)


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
    print("JOINT GATE per bucket: (1) room>=30% AND (2) decode crossover>=L8 (deep) AND "
          "(3) crossover>L4 (not morphology)\n")
    winners = []
    for tier, ents in BUCKETS.items():
        names = ents["coastal"] + ents["inland"]
        y = np.array([1] * len(ents["coastal"]) + [0] * len(ents["inland"]))

        ptrue = np.array([choice_prob_true(model, tok, e) for e in names])
        mp, mn = ptrue[y == 1].mean(), ptrue[y == 0].mean()
        room = float(np.mean((ptrue > 0.2) & (ptrue < 0.8)))
        auc = float(np.mean([pp > nn for pp in ptrue[y == 1] for nn in ptrue[y == 0]]))

        per_layer = {}
        for e in names:
            for L, v in residual_capture(model, tok, _prompt(tok, e, [TRUE[0], FALSE[0]]) + SCAFFOLD).items():
                per_layer.setdefault(L, []).append(v)
        X = {L: np.stack(v) for L, v in per_layer.items()}
        layers = sorted(X)
        real = {L: probe_cv(X[L], y, rng=np.random.default_rng(L)) for L in layers}
        cy = np.random.default_rng(0).permutation(y)
        ctrl = {L: probe_cv(X[L], cy, rng=np.random.default_rng(L)) for L in layers}
        xo = next((L for L in layers if real[L] >= 0.75 and real[L] - ctrl[L] > 0.2), None)
        peak = max(layers, key=lambda L: real[L])

        c1 = room >= 0.30
        c2 = xo is not None and xo >= 8 and real[0] < 0.65
        c3 = xo is not None and xo > 4
        decode_collapsed = xo is None or real[peak] < 0.7
        passed = c1 and c2 and c3
        if passed:
            winners.append(tier)
        why = ("PASS — exp-5 candidate (confirm at n>=60)" if passed else
               "no-room" if not c1 else
               "unknown-guessing (decode~chance)" if decode_collapsed else
               "morphology (decode early, token-surface)" if (xo is not None and xo <= 4) else
               "shallow/other")
        print(f"[{tier:<10}] n={len(names)} | choice coastal={mp:.2f} inland={mn:.2f} AUC={auc:.2f} "
              f"room={room:.0%} | decode L0={real[0]:.2f} crossover="
              f"{'L' + str(xo) if xo is not None else 'never'} peak L{peak}={real[peak]:.2f} | "
              f"c1(room)={c1} c2(deep)={c2} c3(¬morph)={c3} => {why}")

    print(f"\n{'PASS' if winners else 'NO BUCKET PASSES'}: "
          + (f"{winners} -> confirm at n>=60, build exp-5 task on it." if winners else
             "Option A (obscurity) is dead on rigorous joint-gate evidence -> C (compositional) is the continuation."))


if __name__ == "__main__":
    main()
