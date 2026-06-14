"""Exp 4b: does ENTITY OBSCURITY open a learnable band for coastal routing (the D14 lever)?

    PYTHONPATH=.:/Users/christopherhay/chris-source/chuk-gym-core/src \
        python experiments/probe_coastal_obscurity.py

Exp 4 found coastalness is downstream-computed (L10, 3b) but SATURATED on famous entities (the model
routes it perfectly -> no room to learn). Hypothesis (the resolution that rescues coastal + reconnects
D14): saturation is an artifact of FAMOUS entities. Coastalness is computed regardless of fame, so
grading entities famous->obscure should OPEN A ROOM BAND (model uncertain on obscure towns) while the
property stays downstream-decodable -> transient = routing-computation SHARPENING, obscurity as the
difficulty lever.

THE RISK to detect: obscurity tips past "uncertain-but-computable" into "unknown" (model doesn't know
the town -> coastalness not computable -> unlearnable, not uncertain). The sweet spot is a band.

Per tier (famous/medium/obscure), token-matched names (gauge_x coastal / gauge_y inland, domain in the
description), measure JOINTLY:
  - CHOICE: gap & AUC (does the choice still track coastalness?) + uncertain-band fraction (ROOM).
  - DECODE: is coastalness still linearly decodable at DEPTH for this tier (computed, not collapsed)?

SWEET SPOT = a tier with room UP, AUC still > ~0.7 (signal survives), decode still downstream.
RISK REALISED = room up but AUC -> 0.5 AND decode collapses (unknown, not uncertain).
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

# Region-balanced coastal/inland within each tier; tiers graded by global prominence.
TIERS = {
    "famous": {
        "coastal": ["Sydney", "Barcelona", "Mumbai", "Boston", "Naples", "Rio de Janeiro",
                    "Vancouver", "Cape Town", "Lisbon", "Miami"],
        "inland": ["Madrid", "Denver", "Milan", "Delhi", "Vienna", "Munich",
                   "Atlanta", "Johannesburg", "Brasilia", "Zurich"],
    },
    "medium": {
        "coastal": ["Whitby", "Tenby", "Galway", "Salerno", "Trieste", "Esbjerg",
                    "Split", "Hastings", "Gdynia", "Tauranga"],
        "inland": ["Reading", "Limoges", "Bergamo", "Wichita", "Nagpur", "Valladolid",
                   "Bendigo", "Nara", "Saskatoon", "Asyut"],
    },
    "obscure": {
        "coastal": ["Mevagissey", "Sennen", "Aldeburgh", "Polperro", "Clovelly", "Crail",
                    "Pittenweem", "Borth", "Aberdaron", "Beadnell"],
        "inland": ["Chipping Norton", "Hebden Bridge", "Clitheroe", "Ashbourne", "Leek",
                   "Bungay", "Tetbury", "Pershore", "Ledbury", "Uppingham"],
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

    for tier, ents in TIERS.items():
        names = ents["coastal"] + ents["inland"]
        y = np.array([1] * len(ents["coastal"]) + [0] * len(ents["inland"]))

        ptrue = np.array([choice_prob_true(model, tok, e) for e in names])
        mp, mn = ptrue[y == 1].mean(), ptrue[y == 0].mean()
        room = np.mean((ptrue > 0.2) & (ptrue < 0.8))
        auc = np.mean([pp > nn for pp in ptrue[y == 1] for nn in ptrue[y == 0]])

        per_layer = {}
        for e in names:
            for L, v in residual_capture(model, tok, _prompt(tok, e, [TRUE[0], FALSE[0]]) + SCAFFOLD).items():
                per_layer.setdefault(L, []).append(v)
        X = {L: np.stack(v) for L, v in per_layer.items()}
        layers = sorted(X)
        real = {L: probe_cv(X[L], y, rng=np.random.default_rng(L)) for L in layers}
        ctrl_y = np.random.default_rng(0).permutation(y)
        ctrl = {L: probe_cv(X[L], ctrl_y, rng=np.random.default_rng(L)) for L in layers}
        xo = next((L for L in layers if real[L] >= 0.75 and real[L] - ctrl[L] > 0.2), None)
        peak = max(layers, key=lambda L: real[L])

        print(f"\n[{tier:<7}] n={len(names)}  CHOICE P(coastal-tool): coastal={mp:.2f} inland={mn:.2f} "
              f"(gap={mp - mn:+.2f}, AUC={auc:.2f}) | ROOM(uncertain)={room:.0%}")
        print(f"          DECODE coastal/inland: L0={real[0]:.2f} crossover(≥0.75)="
              f"{'L' + str(xo) if xo is not None else 'never'} peak L{peak}={real[peak]:.2f} "
              f"(ctrl mean {np.mean(list(ctrl.values())):.2f})")
        signal = auc > 0.7
        decodes = xo is not None and real[0] < 0.7
        sweet = room >= 0.30 and signal and decodes
        print(f"          -> room↑={room >= 0.30} signal-survives(AUC>0.7)={signal} "
              f"decode-downstream={decodes}  ==> {'SWEET SPOT' if sweet else ('UNKNOWN-not-uncertain' if room >= 0.30 and not signal else 'saturated/other')}")


if __name__ == "__main__":
    main()
