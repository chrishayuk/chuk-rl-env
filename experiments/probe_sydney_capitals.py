"""Exp 4e: the Sydney fuzziness — logit-lens the salience-guess -> deep-correction, hunt the soft band.

    PYTHONPATH=.:/Users/christopherhay/chris-source/chuk-gym-core/src \
        python experiments/probe_sydney_capitals.py

Exp 4d tested the FINAL committed choice on MASTERED entities and (correctly) found saturation — but it
never tested the Sydney/E15 structure the evidence actually pointed at: an early shallow SALIENCE guess
that a deeper fact-store CORRECTS. The video: "The capital of Australia is" -> L24 Sydney (47.9%) ->
L25 Sydney (90.6%) -> L26 Canberra (94.1%). That early-wrong/deep-right split is where uncertainty lives
mid-computation, and where the correction is INCOMPLETE (final answer soft, not ~0.94) is a genuine
exp-5 substrate: GRPO gets variance from the still-wrong fraction, and the readout watches the
correction sharpen/move-earlier under RL (the soft->hard-gate transient).

This replicates the Sydney measurement directly — logit-lens the next-token over ALL layers, tracking
the model's preference between the CAPITAL (context-correct) and the LARGEST/most-salient city
(salience-default) — across countries graded famous-divergent -> obscure-divergent (capital != largest
city). We look for: (a) the Sydney structure (early favours largest, deep flips to capital), and (b) the
SOFT BAND — countries where the deep correction is incomplete (final P(capital) ~0.5-0.85), which is
computed-at-depth AND uncertain = the substrate exps 4-4d couldn't find on the mastered/known axis.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from chuk_rl import load_gemma
from chuk_rl.instrument_mlx import _gemma_inner

# (country, capital, largest/most-salient city) — capital != largest, graded by prominence.
COUNTRIES = [
    # famous-divergent (expect mastered, Canberra-like)
    ("Australia", "Canberra", "Sydney"),
    ("Canada", "Ottawa", "Toronto"),
    ("Brazil", "Brasilia", "Sao Paulo"),
    ("Turkey", "Ankara", "Istanbul"),
    ("Switzerland", "Bern", "Zurich"),
    ("the United States", "Washington", "New York"),
    # mid
    ("New Zealand", "Wellington", "Auckland"),
    ("Nigeria", "Abuja", "Lagos"),
    ("Pakistan", "Islamabad", "Karachi"),
    ("Vietnam", "Hanoi", "Ho Chi Minh City"),
    ("Morocco", "Rabat", "Casablanca"),
    ("Kazakhstan", "Astana", "Almaty"),
    # obscure-divergent (candidate SOFT band)
    ("Myanmar", "Naypyidaw", "Yangon"),
    ("Tanzania", "Dodoma", "Dar es Salaam"),
    ("Ivory Coast", "Yamoussoukro", "Abidjan"),
    ("Bolivia", "Sucre", "Santa Cruz"),
    ("Benin", "Porto-Novo", "Cotonou"),
    ("Sri Lanka", "Kotte", "Colombo"),
]
PROMPT = "The capital of {c} is"


def first_tok(tok, city):
    return tok.encode(" " + city, add_special_tokens=False)[0]


def trajectory(model, tok, inner, country, capital, largest):
    """Logit-lens: per layer, (P(capital) vs P(largest)) of the next token via norm+tied-unembed."""
    ids = mx.array([tok.encode(PROMPT.format(c=country))])
    h = inner.embed_tokens(ids)
    h = h * math.sqrt(h.shape[-1])
    msk = nn.MultiHeadAttention.create_additive_causal_mask(h.shape[1]).astype(h.dtype)
    tc, tl = first_tok(tok, capital), first_tok(tok, largest)
    ps = []
    for layer in inner.layers:
        h = layer(h, mask=msk)
        hl = inner.norm(h)
        try:
            logits = inner.embed_tokens.as_linear(hl)
        except Exception:
            logits = hl @ inner.embed_tokens.weight.T
        last = logits[0, -1]
        lc, ll = float(last[tc]), float(last[tl])
        ps.append(1.0 / (1.0 + math.exp(ll - lc)))  # P(capital) vs P(largest), two-way
        mx.eval(h)
    return ps


def main():
    print("Loading google/gemma-3-4b-it via MLX …")
    model, tok = load_gemma()
    inner = _gemma_inner(model)
    nL = len(inner.layers)

    print(f"\nLogit-lens P(capital vs largest) trajectory, {nL} layers. "
          "Sydney structure = early<0.5 (salience) -> late>0.5 (corrected).\n")
    print(f"{'country':<16} {'capital/largest':<26} {'early':>6} {'mid':>6} {'final':>6} "
          f"{'corr@L':>7} {'verdict':>10}")
    print("-" * 86)
    soft = []
    for country, cap, lar in COUNTRIES:
        ps = trajectory(model, tok, inner, country, cap, lar)
        early = float(np.mean(ps[:nL // 3]))
        mid = float(np.mean(ps[nL // 3:2 * nL // 3]))
        final = float(np.mean(ps[-3:]))
        # first layer (in the back half) where capital overtakes largest and stays-ish
        corr = next((L for L in range(len(ps)) if ps[L] > 0.5 and np.mean(ps[L:]) > 0.5), None)
        sydney = early < 0.5 and final > 0.5  # early salience, deep correction
        verdict = ("MASTERED" if final > 0.85 else
                   "SOFT-BAND" if final >= 0.5 else
                   "FAILED(salience wins)")
        if verdict == "SOFT-BAND" and corr is not None and corr >= nL // 3:
            soft.append(country)
        flag = " <-Sydney" if sydney else ""
        print(f"{country:<16} {cap + '/' + lar:<26} {early:>6.2f} {mid:>6.2f} {final:>6.2f} "
              f"{('L' + str(corr)) if corr is not None else 'never':>7} {verdict:>10}{flag}")

    print(f"\nSOFT BAND (final P(capital) 0.5-0.85, deep correction) = computed-AND-uncertain candidates:")
    print(f"  {soft if soft else 'NONE — the divergent cases are mastered or salience-wins (no soft-corrected middle)'}")
    if soft:
        print("  -> a substrate exists on the salience-divergence axis; build the exp-5 routing task on these,")
        print("     confirm at n>=60, and watch the correction sharpen under RL.")
    else:
        print("  -> confirms the wall on the Sydney axis too: deep correction is mastered where it happens;")
        print("     where it fails, salience wins outright (no learnable middle). Bigger model.")


if __name__ == "__main__":
    main()
