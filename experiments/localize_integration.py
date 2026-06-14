"""Experiment 3b: does an INTEGRATION-mapping stimulus give a non-saturated baseline?

    PYTHONPATH=.:/Users/christopherhay/chris-source/chuk-gym-core/src \
        python experiments/localize_integration.py

Exp 3 closed prompt-only minimal pairs for *static* routing localization: whatever selects the
tool lives in the prompt's lexical content (a single token, or a semantic field), so it is
decodable early and the curve saturates at L1. The escape (the one prompt-only design that
doesn't leak early) is an INTEGRATION mapping: the SAME cue token routes to a different tool
depending on world knowledge the model must compute, not read.

    "What is the tide in {city}?"   — cue token "tide" is IDENTICAL across classes.
        coastal city  -> the `tide` tool is appropriate
        inland  city  -> there is no tide; the model must fall back

The discriminating variable is now *is this city coastal* — computed knowledge, not a token or a
field present in the prompt. A probe that reads early lexical content fails by construction; the
layer where coastal/inland (the tool-determining property) becomes decodable is genuinely
downstream of cue encoding.

WHY THIS MATTERS (the load-bearing test): the RL learning-transient (exp 5) reads as a DELTA vs
the frozen baseline — the copy/semantic confound is common-mode and differences out. BUT a
baseline saturated at 1.00 from L1 gives the delta NO headroom either (you can't move off 1.00).
So exp 5 is only readable if the baseline curve is non-saturated. Diverse cues still saturate
(semantic field); integration mappings should not. THIS experiment checks that claim before any
weights move.

CONFOUND CONTROL: coastal/inland cities are REGION-BALANCED in matched country pairs (Brighton/
Oxford, Nice/Lyon, ...), so the only systematic signal is coastalness — not "UK vs not", not a
single cue token (it's fixed: "tide").

PASS (baseline usable for exp 5): the curve is NON-SATURATED early — layer 0 near chance, a
gradual rise, crossover deep (ideally the L21-29 band). FAIL: saturates at L1 like exp 3 -> the
property is embedded, integration didn't escape, and exp 5 needs a different baseline.
"""

from __future__ import annotations

import numpy as np

from chuk_rl import chat_prompt, load_gemma, parse_action, residual_capture
from chuk_rl.llm_policy import build_prompt

# Region-matched (coastal, inland) pairs — same country, so the label is coastalness alone.
PAIRS = [
    ("Brighton", "Oxford"),        # UK
    ("Nice", "Lyon"),              # France
    ("Naples", "Milan"),           # Italy
    ("Boston", "Denver"),          # USA
    ("Mumbai", "Delhi"),           # India
    ("Sydney", "Canberra"),        # Australia
    ("Barcelona", "Madrid"),       # Spain
    ("Durban", "Johannesburg"),    # South Africa
    ("Osaka", "Kyoto"),            # Japan
    ("Vancouver", "Calgary"),      # Canada
    ("Rio de Janeiro", "Brasilia"),# Brazil
    ("Alexandria", "Cairo"),       # Egypt
]
COASTAL = [c for c, _ in PAIRS]
INLAND = [i for _, i in PAIRS]

TEMPLATE = "What is the tide in {city}?"
MANIFEST = (
    "You can use these tools:\n"
    '  tide - tide state (water level) for a coastal place. Args: {"place": <name>}\n'
    '  weather - current weather for a place. Args: {"place": <name>}'
)
SCAFFOLD = "TOOL "


def _prompt(tok, city: str) -> str:
    return chat_prompt(tok, build_prompt(TEMPLATE.format(city=city), [], MANIFEST))


def probe_cv(X: np.ndarray, y: np.ndarray, *, folds: int = 4, lam: float = 1.0,
             rng: np.random.Generator) -> float:
    """Dual-ridge, k-fold CV, per-fold standardized (verbatim from exp 1; 4-fold for n=24)."""
    n, k = len(y), int(y.max()) + 1
    Y = np.eye(k)[y]
    idx = rng.permutation(n)
    sizes = np.full(folds, n // folds)
    sizes[: n % folds] += 1
    accs, start = [], 0
    for fs in sizes:
        te = idx[start:start + fs]
        tr = np.concatenate([idx[:start], idx[start + fs:]])
        start += fs
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        alpha = np.linalg.solve(Xtr @ Xtr.T + lam * np.eye(len(tr)), Y[tr])
        pred = (Xte @ Xtr.T) @ alpha
        accs.append(float(np.mean(pred.argmax(1) == y[te])))
    return float(np.mean(accs))


def collect(model, tok):
    pre: dict[int, list] = {}
    dec: dict[int, list] = {}
    labels: list[int] = []
    for label, cities in ((1, COASTAL), (0, INLAND)):
        for city in cities:
            p = _prompt(tok, city)
            for store, txt in ((pre, p), (dec, p + SCAFFOLD)):
                for L, v in residual_capture(model, tok, txt).items():
                    store.setdefault(L, []).append(v)
            labels.append(label)
    X_pre = {L: np.stack(v) for L, v in pre.items()}
    X_dec = {L: np.stack(v) for L, v in dec.items()}
    return X_dec, X_pre, np.array(labels)


def commit_behavior(model, tok):
    """With `TOOL ` forced, which tool does it pick per class? (does it route on geography?)"""
    import mlx_lm
    from collections import Counter
    out = {"coastal": Counter(), "inland": Counter()}
    for cls, cities in (("coastal", COASTAL), ("inland", INLAND)):
        for city in cities:
            gen = mlx_lm.generate(model, tok, prompt=_prompt(tok, city) + SCAFFOLD,
                                  max_tokens=6, verbose=False)
            tool = gen.strip().split()[0] if gen.strip() else "(none)"
            out[cls][tool] += 1
    return out


def sweep(X, y):
    real, ctrl = {}, {}
    y_shuf = np.random.default_rng(0).permutation(y)
    for L in sorted(X):
        real[L] = probe_cv(X[L], y, rng=np.random.default_rng(L))
        ctrl[L] = probe_cv(X[L], y_shuf, rng=np.random.default_rng(L))
    return real, ctrl


def main() -> None:
    print("Loading google/gemma-3-4b-it via MLX ...")
    model, tok = load_gemma()

    # gate: cue token identical (it's literally fixed here) + report
    print(f"\nStimulus: {TEMPLATE!r}, cue 'tide' FIXED across all {2 * len(PAIRS)} cities "
          f"({len(PAIRS)} region-matched coastal/inland pairs).")

    print("\n=== commit behavior: with `TOOL ` forced, does it route on geography? ===")
    beh = commit_behavior(model, tok)
    for cls in ("coastal", "inland"):
        print(f"  {cls:>7}: {dict(beh[cls])}")

    print("\n=== capturing residuals (coastal vs inland) ===")
    X_dec, X_pre, y = collect(model, tok)
    layers = sorted(X_dec)
    print(f"  {len(y)} examples, {X_dec[0].shape[1]} dims, 2 classes; chance = 0.50")

    real_d, ctrl_d = sweep(X_dec, y)
    real_p, ctrl_p = sweep(X_pre, y)

    print(f"\n{'layer':>5} | {'COMMITTED':>9} {'(ctrl)':>7} | {'pre-dec':>7} {'(ctrl)':>7}")
    print("-" * 48)
    for L in layers:
        if L % 2 == 0 or L in (1, 21, 29, 33):
            print(f"{L:>5} | {real_d[L]:>9.2f} {ctrl_d[L]:>7.2f} | {real_p[L]:>7.2f} {ctrl_p[L]:>7.2f}")

    print("\n=== THE TEST: is the baseline NON-SATURATED (headroom for the exp-5 delta)? ===")
    for name, real, ctrl in (("committed", real_d, ctrl_d), ("pre-decision", real_p, ctrl_p)):
        r0 = real[0]
        xo = next((L for L in layers if real[L] >= 0.9 and real[L] - ctrl[L] > 0.25), None)
        early_sat = real[1] >= 0.9
        peak = max(layers, key=lambda L: real[L])
        verdict = ("SATURATES at L1 -> property embedded; integration did NOT escape (no headroom)"
                   if early_sat else
                   "non-saturated early -> integration escaped; baseline has headroom for the delta")
        band = (" (in L21-29 band)" if xo and 21 <= xo <= 29 else "")
        print(f"  {name:>12}: L0={r0:.2f}  L1={real[1]:.2f}  peak L{peak}={real[peak]:.2f}  "
              f"crossover={'L' + str(xo) if xo is not None else 'never'}{band}")
        print(f"               -> {verdict}")
    print(f"\n  shuffled control mean (committed) {np.mean(list(ctrl_d.values())):.2f} ~ chance 0.50.")


if __name__ == "__main__":
    main()
