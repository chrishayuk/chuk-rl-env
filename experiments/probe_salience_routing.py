"""Exp 4f: salience-vs-fact routing — does the soft band survive the output-adjacency gate?

    PYTHONPATH=.:/Users/christopherhay/chris-source/chuk-gym-core/src \
        python experiments/probe_salience_routing.py

Exp 4e found a soft band on the salience-divergence (capital != largest) axis, but defined it by
FINAL value only — conflating two mechanisms with opposite exposure to the output-adjacency confound:
  - LATE-CORRECTION (Morocco 0.15->0.68@L32): the Sydney structure, but lands output-adjacent -> most
    likely a vocabulary flip, NOT mid-stream computation -> would fail the decodability gate.
  - PERSISTENT-BALANCE (Kazakhstan 0.65->0.69 flat): soft STABLY across mid layers -> can't be a late
    artifact -> the better exp-5 substrate (Astana vs Almaty: new capital vs former-capital-largest).
So mid-stream stability, not soft-final, is the selection criterion. This probe makes that the gate and
adds the cheap decisive checks 4e lacked:

  - FULL TOP-K per layer (unnormalised): is 0.69 bimodal competition (cap & largest both high = real
    tension) or diffuse (argmax is "the"/a fragment/a third city = uncertain-obscure, E14 in disguise)?
  - CALIBRATED-LAYERS-ONLY corr@L: a 0.5-crossing at the embedding layer is lens noise, not a correction.
  - REAL-MODEL anchor + soft-cap: compare the final-layer lens to model(ids) actual logits; apply Gemma's
    final-logit soft-cap if the config has one.
  - FACT-KNOWN check: greedy "capital of X?" -> separates fact-vs-salience tension (substrate) from
    half-known (E14).
  - SHAPE classification + a country list with mastered (capital=largest controls) and failed tails.

GATE for an exp-5 substrate: mid-stream-stable soft (not late-flip) AND bimodal (not diffuse) AND
fact-known. Those, not "soft at L33", are the computed-but-imperfect routing cases.
"""

from __future__ import annotations

import math
import unicodedata

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from chuk_rl import chat_prompt, load_gemma
from chuk_rl.instrument_mlx import _gemma_inner

PROMPT = "The capital of {c} is"
# (country, capital, largest/most-salient OTHER city). capital != largest unless marked control.
DIVERGENT = [
    ("Australia", "Canberra", "Sydney"), ("Canada", "Ottawa", "Toronto"),
    ("Brazil", "Brasilia", "Sao Paulo"), ("Turkey", "Ankara", "Istanbul"),
    ("Switzerland", "Bern", "Zurich"), ("the United States", "Washington", "New York"),
    ("New Zealand", "Wellington", "Auckland"), ("Nigeria", "Abuja", "Lagos"),
    ("Pakistan", "Islamabad", "Karachi"), ("Vietnam", "Hanoi", "Ho Chi Minh City"),
    ("Morocco", "Rabat", "Casablanca"), ("Kazakhstan", "Astana", "Almaty"),
    ("Myanmar", "Naypyidaw", "Yangon"), ("Tanzania", "Dodoma", "Dar es Salaam"),
    ("Ivory Coast", "Yamoussoukro", "Abidjan"), ("Bolivia", "Sucre", "Santa Cruz"),
    ("Benin", "Porto-Novo", "Cotonou"), ("India", "New Delhi", "Mumbai"),
    ("China", "Beijing", "Shanghai"), ("South Africa", "Pretoria", "Johannesburg"),
    ("Ecuador", "Quito", "Guayaquil"), ("Cameroon", "Yaounde", "Douala"),
    ("Syria", "Damascus", "Aleppo"), ("Malawi", "Lilongwe", "Blantyre"),
    ("Eswatini", "Mbabane", "Manzini"), ("Belize", "Belmopan", "Belize City"),
    ("Liechtenstein", "Vaduz", "Schaan"), ("Philippines", "Manila", "Quezon City"),
    ("Burundi", "Gitega", "Bujumbura"), ("Equatorial Guinea", "Malabo", "Bata"),
]
CONTROL = [  # capital IS the largest/most-salient -> should be confidently mastered (method check)
    ("France", "Paris", "Marseille"), ("Japan", "Tokyo", "Osaka"),
    ("the United Kingdom", "London", "Manchester"), ("Russia", "Moscow", "St Petersburg"),
    ("Egypt", "Cairo", "Alexandria"), ("Spain", "Madrid", "Barcelona"),
]


def first_tok(tok, city):
    return tok.encode(" " + city, add_special_tokens=False)[0]


def find_softcap(model):
    for obj in (getattr(model, "args", None), getattr(getattr(model, "language_model", None), "args", None),
                getattr(model, "config", None)):
        v = getattr(obj, "final_logit_softcapping", None) if obj is not None else None
        if v:
            return float(v)
    return None


def lens_logits(inner, h, softcap):
    hl = inner.norm(h)
    try:
        lg = inner.embed_tokens.as_linear(hl)
    except Exception:
        lg = hl @ inner.embed_tokens.weight.T
    if softcap:
        lg = softcap * mx.tanh(lg / softcap)
    return lg[0, -1]  # next-token logits at the final position


def run_country(model, tok, inner, softcap, country, cap, lar):
    ids = mx.array([tok.encode(PROMPT.format(c=country))])
    h = inner.embed_tokens(ids); h = h * math.sqrt(h.shape[-1])
    msk = nn.MultiHeadAttention.create_additive_causal_mask(h.shape[1]).astype(h.dtype)
    tc, tl = first_tok(tok, cap), first_tok(tok, lar)
    p2, argmax_tok, pair_mass = [], None, []
    nL = len(inner.layers)
    for i, layer in enumerate(inner.layers):
        h = layer(h, mask=msk)
        last = lens_logits(inner, h, softcap)
        lc, ll = float(last[tc]), float(last[tl])
        p2.append(1.0 / (1.0 + math.exp(ll - lc)))
        if i == nL - 1:
            probs = mx.softmax(last, axis=-1)
            argmax_tok = tok.decode([int(mx.argmax(last))]).strip()
            pair_mass = float(probs[tc] + probs[tl])
        mx.eval(h)
    # real-model anchor (full forward logits)
    real = model(ids)
    rl = real[0, -1]
    real_p2 = 1.0 / (1.0 + math.exp(float(rl[tl]) - float(rl[tc])))
    return np.array(p2), argmax_tok, pair_mass, real_p2


def _ascii(s):  # strip diacritics so "yaounde" matches the model's "Yaoundé" (4d-class bug fix)
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()


def fact_known(model, tok, country, cap):
    import mlx_lm
    q = chat_prompt(tok, f"What is the capital city of {country}? Reply with only the city name, nothing else.")
    out = _ascii(mlx_lm.generate(model, tok, prompt=q, max_tokens=16, verbose=False))
    tgt = _ascii(cap)
    w = tgt.split()
    return tgt in out or w[-1] in out or (len(w) > 1 and w[0] in out)  # full / last word / first word


def classify(p2, nL):
    """Shape over CALIBRATED layers (back half). mid = [nL/2, nL-3); final = last 3."""
    cal = p2[nL // 2:]
    mid = p2[nL // 2: nL - 3]
    midmean, midstd = float(mid.mean()), float(mid.std())
    final = float(p2[-3:].mean())
    if final > 0.85 and midmean > 0.7:
        return "mastered", midmean, midstd, final
    if final < 0.3:
        return "failed", midmean, midstd, final
    # soft final: late-correction vs persistent-balance
    if midmean < 0.5 and final >= 0.5:
        return "late-correction", midmean, midstd, final          # rises only at the end
    if 0.3 <= midmean <= 0.7 and midstd < 0.12:
        return "persistent-balance", midmean, midstd, final        # stably soft mid-stream
    return "soft-other", midmean, midstd, final


def main():
    print("Loading google/gemma-3-4b-it via MLX …")
    model, tok = load_gemma()
    inner = _gemma_inner(model)
    nL = len(inner.layers)
    softcap = find_softcap(model)
    print(f"layers={nL}  final_logit_softcapping={softcap}\n")
    print(f"{'country':<17}{'cap/largest':<24}{'shape':<19}{'midP±sd':>11}{'fin':>5}{'real':>5}"
          f"{'corr@L':>7}{'argmax':>11}{'pairM':>6}{'known':>6}")
    print("-" * 118)
    substrate = []
    for tier, rows in (("DIVERGENT", DIVERGENT), ("CONTROL", CONTROL)):
        print(f"  -- {tier} --")
        for country, cap, lar in rows:
            p2, argmax, pair_mass, real_p2 = run_country(model, tok, inner, softcap, country, cap, lar)
            shape, midmean, midstd, final = classify(p2, nL)
            cal_lo = nL // 2
            corr = next((L for L in range(cal_lo, nL) if p2[L] > 0.5 and np.mean(p2[L:]) > 0.5), None)
            known = fact_known(model, tok, country, cap)
            bimodal = (argmax in (cap.split()[-1], lar.split()[0], lar.split()[-1], cap.split()[0])) or pair_mass > 0.3
            # exp-5 substrate: stably-soft mid-stream (NOT late-flip) AND bimodal AND fact-known
            is_sub = shape == "persistent-balance" and bimodal and known
            if is_sub:
                substrate.append(country)
            print(f"{country:<17}{(cap + '/' + lar):<24}{shape:<19}{midmean:>5.2f}±{midstd:<4.2f}"
                  f"{final:>5.2f}{real_p2:>5.2f}{('L' + str(corr)) if corr is not None else ' - ':>7}"
                  f"{argmax[:9]:>11}{pair_mass:>6.2f}{'Y' if known else 'n':>6}"
                  + ("  <-SUBSTRATE" if is_sub else ""))

    print(f"\nSUBSTRATE candidates (persistent-balance ∩ bimodal ∩ fact-known): {substrate or 'NONE'}")
    print("Selection criterion = mid-stream-stable soft, NOT soft-final-with-late-flip (output-adjacent).")
    if not substrate:
        print("Late-correction cases (Morocco-type) are output-adjacent -> fail the mid-stream gate;")
        print("if none are persistent-balance+bimodal+known, the salience axis walls out too -> bigger model.")


if __name__ == "__main__":
    main()
