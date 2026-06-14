"""Experiment 3: WHERE does tool *selection* resolve? — minimal-pair localization.

    PYTHONPATH=.:/Users/christopherhay/chris-source/chuk-gym-core/src \
        python experiments/localize_tool_decision.py

Exp 1 proved tool identity is linearly decodable but could NOT localize: the probe read 100%
at *layer 0*, because the three tasks (geocode / pendulum / solve) differ on the surface, so
even the embedding-level last-token residual separates them. The decision wasn't resolving
early — the *stimuli* were separable everywhere. This experiment kills that confound by design.

STIMULUS — surface-matched minimal triples. One template, one swapped CUE word that drives
tool selection, with CITY as a *balanced nuisance* (every city appears under every cue, so the
only thing that systematically predicts the tool is the cue word):

    "What is the {weather|time|tide} in {city}?"   ->   tool {weather|time|tide}

CAPTURE — the COMMITTED decision, not the pre-decision last token. After the chat template's
`<start_of_turn>model\n`, a tool call begins with the literal `TOOL ` (ACTION_INSTRUCTIONS);
the very next token is the tool name. We read the residual at the last token of
`prompt + "TOOL "` — the position whose logits SELECT the name. That position's own input
token is the class-invariant scaffold, so the only way the classes can separate is by the
cue's tool-implication having propagated *to that position* with depth. We also capture the
exp-1-style "pre-decision" last token (no scaffold) on the SAME matched stimuli, to show the
two readouts side by side.

THE ACCEPTANCE TEST (the one exp 1 failed): layer 0 must read at CHANCE. A matched stimulus
cannot be separated at the embedding level. If layer 0 is high, the stimulus is NOT matched and
the fix is the STIMULUS, never the probe.

INTEGRITY:
  - gate 0: equal-token-length cues (else every token after the cue, incl. the capture
    position, shifts by class — a position confound) AND a byte-identical final scaffold token.
    Asserted + reported. A failure here halts before any probe.
  - shuffled-label control (as exp 1): the real probe must clear it at the crossover.
  - commit-rate: with `TOOL ` forced, the model actually emits the *cued* tool — the captured
    residual encodes a real, correct commitment, not noise.

PRE-REGISTERED PREDICTION (LARQL zone map): tool selection resolves in the L21-L29 band.
Landing there is cross-method confirmation; not landing there is more interesting.
"""

from __future__ import annotations

import numpy as np

from chuk_rl import chat_prompt, load_gemma, parse_action, residual_capture
from chuk_rl.llm_policy import build_prompt

# --- stimulus -------------------------------------------------------------------------------
TEMPLATE = "What is the {cue} in {city}?"
CUES = {"weather": "weather", "time": "time", "tide": "tide"}  # cue word -> tool name (1:1)
CITIES = [
    "Tokyo", "Paris", "Cairo", "Boston", "Oslo", "Lima", "Perth", "Quito",
    "Lyon", "Bern", "Nice", "Cork", "Graz", "Pune", "Kobe",
]  # 15 balanced-nuisance cities; each appears under every cue (15 x 3 = 45 stimuli)

# A manifest in the real `tools_help` shape (physics.py / solver.py), listing all three tools,
# byte-identical for every stimulus. No worked Example line — an example would name one tool
# and bias the choice; the call format is already fixed by ACTION_INSTRUCTIONS.
MANIFEST = (
    "You can use these tools:\n"
    '  weather - current weather for a place. Args: {"place": <name>}\n'
    '  time - current local time for a place. Args: {"place": <name>}\n'
    '  tide - current tide state for a place. Args: {"place": <name>}'
)
SCAFFOLD = "TOOL "  # the committed-decision prefix; the next token is the tool name


def _prompt(tok, cue: str, city: str) -> str:
    return chat_prompt(tok, build_prompt(TEMPLATE.format(cue=cue, city=city), [], MANIFEST))


# --- gate 0: is the stimulus actually matched? ----------------------------------------------
def check_matched(tok) -> tuple[bool, dict]:
    """Equal token length per (city) across cues, and an identical final scaffold token.
    Returns (ok, report). A failure means the *stimulus* leaks — fix it, not the probe."""
    cue_tok = {c: tok.encode(" " + c, add_special_tokens=False) for c in CUES}
    cue_lens = {c: len(t) for c, t in cue_tok.items()}
    equal_cue_len = len(set(cue_lens.values())) == 1

    bad_cities = []
    final_tokens = set()
    for city in CITIES:
        enc = {c: tok.encode(_prompt(tok, c, city) + SCAFFOLD) for c in CUES}
        lens = {len(e) for e in enc.values()}
        finals = {e[-1] for e in enc.values()}
        final_tokens |= finals
        if len(lens) != 1 or len(finals) != 1:
            bad_cities.append((city, sorted(lens), sorted(finals)))
    ok = equal_cue_len and not bad_cities and len(final_tokens) == 1
    return ok, {
        "cue_lens": cue_lens,
        "cue_pieces": {c: [tok.decode([i]) for i in t] for c, t in cue_tok.items()},
        "equal_cue_len": equal_cue_len,
        "bad_cities": bad_cities,
        "final_token": tok.decode([next(iter(final_tokens))]) if len(final_tokens) == 1 else None,
        "n_distinct_final_tokens": len(final_tokens),
    }


# --- commit-rate: with TOOL forced, does it pick the CUED tool? -----------------------------
def commit_rate(model, tok, sample_cities) -> tuple[int, int, list]:
    import mlx_lm

    ok, tot, misses = 0, 0, []
    for cue, toolname in CUES.items():
        for city in sample_cities:
            gen = mlx_lm.generate(
                model, tok, prompt=_prompt(tok, cue, city) + SCAFFOLD, max_tokens=8, verbose=False
            )
            tot += 1
            if gen.strip().startswith(toolname):
                ok += 1
            else:
                misses.append((cue, city, gen.strip()[:24]))
    return ok, tot, misses


# --- capture --------------------------------------------------------------------------------
def collect(model, tok) -> tuple[dict, dict, np.ndarray, list]:
    """Capture both readouts on the matched stimuli.
    Returns (X_dec, X_pre, labels, cue_list): {layer: (45, d)} each, labels in {0,1,2}."""
    pre: dict[int, list] = {}
    dec: dict[int, list] = {}
    labels: list[int] = []
    cue_list = list(CUES)
    for ci, cue in enumerate(cue_list):
        for city in CITIES:
            p = _prompt(tok, cue, city)
            r_pre = residual_capture(model, tok, p)             # pre-decision last token
            r_dec = residual_capture(model, tok, p + SCAFFOLD)  # committed (selects the name)
            for L, v in r_pre.items():
                pre.setdefault(L, []).append(v)
            for L, v in r_dec.items():
                dec.setdefault(L, []).append(v)
            labels.append(ci)
    X_pre = {L: np.stack(v) for L, v in pre.items()}
    X_dec = {L: np.stack(v) for L, v in dec.items()}
    return X_dec, X_pre, np.array(labels), cue_list


# --- probe (verbatim from exp 1: dual ridge, 5-fold CV, per-fold standardized) --------------
def probe_cv(X: np.ndarray, y: np.ndarray, *, folds: int = 5, lam: float = 1.0,
             rng: np.random.Generator) -> float:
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


def sweep(X: dict, y: np.ndarray) -> tuple[dict, dict]:
    real, ctrl = {}, {}
    y_shuf = np.random.default_rng(0).permutation(y)
    for L in sorted(X):
        real[L] = probe_cv(X[L], y, rng=np.random.default_rng(L))
        ctrl[L] = probe_cv(X[L], y_shuf, rng=np.random.default_rng(L))
    return real, ctrl


def crossover(real: dict, ctrl: dict, *, thr: float = 0.9, margin: float = 0.3):
    return next((L for L in sorted(real) if real[L] >= thr and real[L] - ctrl[L] > margin), None)


def main() -> None:
    print("Loading google/gemma-3-4b-it via MLX ...")
    model, tok = load_gemma()

    print("\n=== gate 0: matched-stimulus check (the confound killer) ===")
    ok, rep = check_matched(tok)
    print(f"  cue token pieces: {rep['cue_pieces']}")
    print(f"  cue token lengths: {rep['cue_lens']}  (equal: {rep['equal_cue_len']})")
    print(f"  final scaffold token across all stimuli: {rep['final_token']!r} "
          f"({rep['n_distinct_final_tokens']} distinct)")
    if rep["bad_cities"]:
        print(f"  LENGTH-MISMATCHED cities: {rep['bad_cities']}")
    if not ok:
        print("\n  GATE 0 FAILED: the stimulus is not matched to the token. The classes would be\n"
              "  separable on POSITION/surface, not the decision. Fix the cue words / cities and\n"
              "  re-run. NOT proceeding to the probe on a broken stimulus.")
        return
    print("  PASS: cues equal-length, scaffold token class-invariant -> any separation at the\n"
          "  capture position is the decision propagating with depth, not surface.")

    print("\n=== commit-rate: with `TOOL ` forced, does it emit the CUED tool? ===")
    n_ok, n_tot, misses = commit_rate(model, tok, CITIES[:5])
    print(f"  {n_ok}/{n_tot} = {n_ok / n_tot:.0%} committed to the cued tool"
          + (f"   misses: {misses}" if misses else ""))

    print(f"\n=== capturing residuals: {len(CUES)} cues x {len(CITIES)} cities = "
          f"{len(CUES) * len(CITIES)} stimuli, two readouts each ===")
    X_dec, X_pre, y, cue_list = collect(model, tok)
    layers = sorted(X_dec)
    chance = 1.0 / len(cue_list)
    d = X_dec[0].shape[1]
    print(f"  {len(y)} examples, {d} dims, {len(cue_list)} classes ({cue_list}); chance = {chance:.2f}")

    real_d, ctrl_d = sweep(X_dec, y)
    real_p, ctrl_p = sweep(X_pre, y)

    print(f"\n{'layer':>5} | {'COMMITTED':>9} {'(ctrl)':>7} | {'pre-dec':>7} {'(ctrl)':>7}")
    print("-" * 48)
    for L in layers:
        if L % 2 == 0 or L in (1, 21, 29, 33):
            print(f"{L:>5} | {real_d[L]:>9.2f} {ctrl_d[L]:>7.2f} | {real_p[L]:>7.2f} {ctrl_p[L]:>7.2f}")

    # THE acceptance test
    print("\n=== THE ACCEPTANCE TEST (exp 1 failed it: layer 0 was 100%) ===")
    for name, r0, c0 in (("committed", real_d[0], ctrl_d[0]), ("pre-decision", real_p[0], ctrl_p[0])):
        verdict = ("~ chance -> stimulus MATCHED (confound killed)"
                   if r0 < chance + 0.20 else
                   "HIGH -> stimulus STILL LEAKS; fix the stimulus, not the probe")
        print(f"  layer 0 {name:>12}: probe {r0:.2f}  (ctrl {c0:.2f}, chance {chance:.2f})  -> {verdict}")

    print("\n=== localization ===")
    for name, real, ctrl in (("committed", real_d, ctrl_d), ("pre-decision", real_p, ctrl_p)):
        xo = crossover(real, ctrl)
        peak = max(layers, key=lambda L: real[L])
        band = "in L21-L29 band (zone-map confirmed)" if xo and 21 <= xo <= 29 else \
               ("outside the band -- investigate" if xo else "never crosses threshold")
        print(f"  {name:>12}: crossover (>=90%, clear of ctrl) = "
              f"{'L' + str(xo) if xo is not None else 'never'}; "
              f"peak L{peak}={real[peak]:.2f}; {band}")
    print(f"\n  shuffled control stays near chance "
          f"(committed mean {np.mean(list(ctrl_d.values())):.2f}) -> separation is real structure.")


if __name__ == "__main__":
    main()
