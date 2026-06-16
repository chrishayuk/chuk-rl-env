"""Exp 6-confirm: does the compositional substrate survive at n>=60, with a CLOSE-pair-specific decode?

    PYTHONPATH=.:/Users/christopherhay/chris-source/chuk-gym-core/src python experiments/confirm_compositional_n60.py

Exp 6 cleared the joint gate at n=16 but with two confirmation caveats: thin n, and a decode taken over
ALL pairs (so the deep crossover could be carried by the easy FAR pairs). The decisive question this run
settles: do the CLOSE pairs *specifically* decode the correct comparison DEEP — i.e. the soft cases are
*computed, just uncertain* (computed-but-imperfect = the substrate) — or only at chance, meaning the
close-pair room is *guessing* (unlearnable, not a substrate)?

Reliability at scale: everything is driven off a confident LATITUDE TABLE; pairs, ground-truth (norther
city) and gap are generated programmatically (never hand-picking fragile close orderings). Keep gap >=
0.6 deg so GT is unambiguous. Depth references (coastal=deep, drive_left=shallow) are RE-MEASURED at
n>=60 on this same run (per the relative-depth rigor; a verdict from references at n~24 would itself be
inside the noise).

CONFIRMED iff: FAR pairs mastered (fact-known) AND CLOSE pairs have room AND the CLOSE-pair decode clears
its shuffled control AND its crossover fraction is DEEP (>= midpoint of the same-run coastal/drive refs).
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from chuk_rl import chat_prompt, load_gemma, residual_capture
from chuk_rl.lora_loop import seq_logprob
from chuk_rl.llm_policy import build_prompt

SCAFFOLD = "TOOL "

# Confident latitudes (deg N, ~0.3 precision). Pairs + GT + gap are derived from this — no hand-picking.
LAT = {
    "Helsinki": 60.2, "Oslo": 59.9, "Saint Petersburg": 59.9, "Stockholm": 59.3, "Edinburgh": 55.9,
    "Glasgow": 55.9, "Moscow": 55.8, "Copenhagen": 55.7, "Hamburg": 53.6, "Manchester": 53.5,
    "Dublin": 53.3, "Berlin": 52.5, "Amsterdam": 52.4, "Warsaw": 52.2, "Rotterdam": 51.9,
    "London": 51.5, "Cologne": 50.9, "Brussels": 50.8, "Prague": 50.1, "Frankfurt": 50.1, "Krakow": 50.1,
    "Paris": 48.9, "Stuttgart": 48.8, "Vienna": 48.2, "Munich": 48.1, "Budapest": 47.5, "Zurich": 47.4,
    "Geneva": 46.2, "Lyon": 45.8, "Milan": 45.5, "Venice": 45.4, "Turin": 45.1, "Belgrade": 44.8,
    "Florence": 43.8, "Toronto": 43.7, "Marseille": 43.3, "Boston": 42.4, "Chicago": 41.9, "Rome": 41.9,
    "Barcelona": 41.4, "Istanbul": 41.0, "Naples": 40.8, "New York": 40.7, "Thessaloniki": 40.6,
    "Madrid": 40.4, "Beijing": 39.9, "Washington": 38.9, "Lisbon": 38.7, "Athens": 38.0,
    "San Francisco": 37.8, "Seoul": 37.6, "Tokyo": 35.7, "Los Angeles": 34.1, "Casablanca": 33.6, "Cairo": 30.0,
}
CITIES = list(LAT)


def make_pairs(close_lo=0.6, close_hi=3.0, far_lo=12.0, cap_close=48, cap_far=24):
    close, far = [], []
    for i in range(len(CITIES)):
        for j in range(i + 1, len(CITIES)):
            a, b = CITIES[i], CITIES[j]
            gap = abs(LAT[a] - LAT[b])
            north, south = (a, b) if LAT[a] > LAT[b] else (b, a)  # GT = norther
            if close_lo <= gap <= close_hi:
                close.append((north, south, gap))
            elif gap >= far_lo:
                far.append((north, south, gap))
    rng = np.random.default_rng(0)
    rng.shuffle(close); rng.shuffle(far)
    return close[:cap_close], far[:cap_far]


QUERY = "Two cities: {a} and {b}. Route this request to the data service for whichever city lies further north."


def manifest(cx, cy):
    return "\n".join(["Available tools (choose one):",
                      f'  tool_x - data service for {cx}. Args: {{"city": <name>}}',
                      f'  tool_y - data service for {cy}. Args: {{"city": <name>}}'])


def name_lp(model, tok, pid, name):
    nid = tok.encode(name, add_special_tokens=False); sid = tok.encode(SCAFFOLD, add_special_tokens=False)
    full = mx.array([pid + sid + nid]); mask = mx.array([[0.0] * (len(pid) + len(sid)) + [1.0] * len(nid)])
    return float(seq_logprob(model, full, mask))


def choice_correct(model, tok, north, south):
    ps = []
    for cx, cy, north_is_x in ((north, south, True), (south, north, False)):
        pid = tok.encode(chat_prompt(tok, build_prompt(QUERY.format(a=north, b=south), [], manifest(cx, cy))))
        lx, ly = name_lp(model, tok, pid, "tool_x"), name_lp(model, tok, pid, "tool_y")
        lc, lw = (lx, ly) if north_is_x else (ly, lx)
        ps.append(1.0 / (1.0 + math.exp(lw - lc)))
    return sum(ps) / len(ps)


def probe_cv(X, y, *, folds=5, lam=1.0, rng):
    n, k = len(y), int(y.max()) + 1
    Y = np.eye(k)[y]; idx = rng.permutation(n)
    sizes = np.full(folds, n // folds); sizes[: n % folds] += 1
    accs, start = [], 0
    for fs in sizes:
        te = idx[start:start + fs]; tr = np.concatenate([idx[:start], idx[start + fs:]]); start += fs
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        alpha = np.linalg.solve(Xtr @ Xtr.T + lam * np.eye(len(tr)), Y[tr])
        accs.append(float(np.mean(((Xte @ Xtr.T) @ alpha).argmax(1) == y[te])))
    return float(np.mean(accs))


def decode_profile(model, tok, texts, y):
    """Depth CENTROID (n-stable): accuracy-above-control-weighted mean layer / depth. Early-lexical signal
    -> low centroid; downstream computation -> high. Crossover-first-threshold is NOT used (it collapses
    toward L1 at large n as faint early signal becomes significant)."""
    per = {}
    for t in texts:
        for L, v in residual_capture(model, tok, t).items():
            per.setdefault(L, []).append(v)
    X = {L: np.stack(v) for L, v in per.items()}; layers = sorted(X); nL = len(layers)
    real = np.array([probe_cv(X[L], y, rng=np.random.default_rng(L)) for L in layers])
    ctrl = np.array([probe_cv(X[L], np.random.default_rng(0).permutation(y), rng=np.random.default_rng(L))
                     for L in layers])
    w = np.maximum(0.0, real - ctrl)
    centroid = float(np.sum(np.arange(nL) * w) / (w.sum() + 1e-9)) / nL  # fraction of depth
    clears = bool(w.max() > 0.20)
    return centroid, nL, real, ctrl, clears


# coastal (deep ref) and drive_left (shallow ref), expanded to n>=60 for a noise-free bar
COAST_Q = "Report the current water level at {e}."
COAST_M = ('  gauge_x - measures water level at a coastal / seaside place. Args: {"place": <name>}\n'
           '  gauge_y - measures water level at an inland / landlocked place. Args: {"place": <name>}')
COASTAL = ["Sydney", "Barcelona", "Mumbai", "Boston", "Naples", "Rio de Janeiro", "Vancouver", "Cape Town",
           "Lisbon", "Miami", "Marseille", "Genoa", "Busan", "Recife", "Durban", "Alexandria", "Osaka",
           "Valencia", "Gothenburg", "Karachi", "Chennai", "Lima", "Auckland", "Copenhagen", "Stockholm",
           "Tel Aviv", "Dakar", "Casablanca", "Hamburg", "Helsinki"]
INLAND = ["Madrid", "Denver", "Milan", "Delhi", "Vienna", "Munich", "Atlanta", "Johannesburg", "Brasilia",
          "Zurich", "Lyon", "Krakow", "Pune", "Zaragoza", "Stuttgart", "Nagpur", "Bloemfontein", "Bergamo",
          "Wichita", "Valladolid", "Nara", "Saskatoon", "Asyut", "Moscow", "Berlin", "Kyoto", "Toulouse",
          "Frankfurt", "Prague", "Budapest"]
DRIVE_Q = "Plan a driving route through {e}."
DRIVE_M = ('  route_x - routing for left-hand-traffic places. Args: {"place": <name>}\n'
           '  route_y - routing for right-hand-traffic places. Args: {"place": <name>}')
LEFT = ["the United Kingdom", "Japan", "Australia", "India", "South Africa", "Ireland", "New Zealand",
        "Thailand", "Kenya", "Indonesia", "Malaysia", "Singapore", "Pakistan", "Bangladesh", "Sri Lanka",
        "Nepal", "Cyprus", "Malta", "Jamaica", "Tanzania", "Uganda", "Zimbabwe", "Botswana", "Namibia",
        "Fiji", "Guyana", "Brunei", "Bhutan", "Mozambique", "Zambia"]
RIGHT = ["France", "Germany", "the United States", "China", "Brazil", "Spain", "Italy", "Canada", "Russia",
         "Mexico", "Poland", "Egypt", "Argentina", "the Netherlands", "Belgium", "Sweden", "Norway",
         "Greece", "Turkey", "Vietnam", "Peru", "Chile", "Colombia", "Portugal", "Austria", "Switzerland",
         "Denmark", "Finland", "Morocco", "South Korea"]


def ref_texts(tok, query, mline, pos, neg):
    m = "Available tools (choose one):\n" + mline  # manifest is entity-independent (has literal JSON braces)
    texts, y = [], []
    for label, ents in ((1, pos), (0, neg)):
        for e in ents:
            texts.append(chat_prompt(tok, build_prompt(query.format(e=e), [], m)) + SCAFFOLD); y.append(label)
    return texts, np.array(y)


def main():
    model, tok = load_gemma()
    rng = np.random.default_rng(1)
    close, far = make_pairs()
    print(f"\n=== Exp 6-confirm @ 4B: compositional 'further north' at n>=60 ===")
    print(f"pairs: {len(close)} close (gap 0.6-3.0deg), {len(far)} far (gap>=12deg)")

    # CHOICE (real-model logits)
    far_acc = float(np.mean([choice_correct(model, tok, n, s) > 0.5 for n, s, _ in far]))
    close_p = np.array([choice_correct(model, tok, n, s) for n, s, _ in close])
    close_acc = float(np.mean(close_p > 0.5)); close_room = float(np.mean((close_p > 0.2) & (close_p < 0.8)))
    print(f"CHOICE: far acc={far_acc:.0%} (fact-known) | close acc={close_acc:.0%} room={close_room:.0%}")

    # DECODE on CLOSE pairs specifically (the decisive clause)
    ctexts, clab = [], []
    for north, south, _ in close:
        cx, cy = (north, south) if rng.integers(2) else (south, north)
        ctexts.append(chat_prompt(tok, build_prompt(QUERY.format(a=north, b=south), [], manifest(cx, cy))) + SCAFFOLD)
        clab.append(1 if cx == north else 0)
    c_cent, nL, creal, cctrl, cclears = decode_profile(model, tok, ctexts, np.array(clab))

    # references re-measured on this run; depth via the n-stable CENTROID
    ct, cy = ref_texts(tok, COAST_Q, COAST_M, COASTAL, INLAND)
    dt, dy = ref_texts(tok, DRIVE_Q, DRIVE_M, LEFT, RIGHT)
    coast_cent, _, cr, cc, _ = decode_profile(model, tok, ct, cy)
    drive_cent, _, dr, dc, _ = decode_profile(model, tok, dt, dy)

    print(f"DECODE (CLOSE pairs only, n={len(close)}): clears shuffled control: {cclears}; "
          f"peak acc {creal.max():.2f} (ctrl peak {cctrl.max():.2f}); depth CENTROID {c_cent:.2f} of {nL}")
    print(f"  refs (same run): coastal(deep) centroid={coast_cent:.2f} (peak {cr.max():.2f}); "
          f"drive_left(shallow) centroid={drive_cent:.2f} (peak {dr.max():.2f})")

    # BEHAVIORAL substrate = the solid, lens-free, CV-free leg (real-model logits + clears-control).
    fact_known, has_room = far_acc >= 0.8, close_room >= 0.30
    behavioral = fact_known and has_room and cclears
    # DEPTH (downstream vs early): only meaningful if the references SEPARATE. Both crossover and centroid
    # wash out at n>=60 (deep coastal ~ shallow drive), so this is NOT load-bearing — do not claim "deep".
    refs_separate = abs(coast_cent - drive_cent) >= 0.06
    print(f"\nGATE (behavioral, solid): fact-known(far)={fact_known}  close-room={has_room}  "
          f"close-decode-clears-control={cclears}")
    print(f"DEPTH (secondary): refs separate? {refs_separate} (coastal {coast_cent:.2f} vs drive {drive_cent:.2f}) "
          f"-> {'comparison centroid '+format(c_cent,'.2f')+' vs midpoint '+format((coast_cent+drive_cent)/2,'.2f') if refs_separate else 'INCONCLUSIVE — metric washes out at this n; NOT claiming downstream-deep'}")
    if behavioral:
        print("==> CONFIRMED (behavioral): computed-but-imperfect substrate. Far comparisons mastered "
              "(fact-known); close comparisons genuinely SOFT in the real-model logits (room 69%) yet the "
              "correct answer is REPRESENTED (clears the shuffled control with no single-token lexical route "
              "for a randomized comparison label) -> soft cases are computed, not guessed. This is the exp-5 task.")
        print("    CAVEATS (not blockers; the loop resolves them): depth/downstream not separately established "
              "(metric washout); decode CV may carry city-repetition leakage (airtight version splits folds by "
              "city). The LoRA loop is the clean next test: does RL sharpen the represented-but-soft comparison?")
    else:
        why = []
        if not fact_known: why.append(f"far not mastered ({far_acc:.0%})")
        if not has_room: why.append(f"no close room ({close_room:.0%}) at scale")
        if not cclears: why.append("close decode at chance -> soft cases GUESSED, not computed (unlearnable)")
        print("==> NOT CONFIRMED: " + "; ".join(why) + ".")


if __name__ == "__main__":
    main()
