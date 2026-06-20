"""Exp 5b (THE DECIDER): operands-vs-result by causal steering on the 15-35 window.

    PYTHONPATH=.:/Users/christopherhay/chris-source/chuk-gym-core/src python experiments/exp5b_steering_decider.py
    # validation only (frozen model); add --run-decider to also run the verdict-bearing loop+test

THE QUESTION (flagged at exp 6, skipped; the one thread left open by exp 5's slot-split):
  At steps 15-35 of the exp-5 GRPO loop the choice goes slot-SYMMETRIC at 1.00 (picks the norther
  city on BOTH slots) -- which cannot be a slot shortcut. A linear probe also decodes "which slot is
  norther" from the decision-point residual. But a probe can COMPOSE "norther" from the two represented
  latitudes (the OPERANDS) even if the model's route never reads a comparison RESULT. So decodability
  is not causality. This test asks the causal question directly:

      Does steering the residual along the decode (result) direction MOVE the route,
      MORE than a norm-matched random direction of the same magnitude moves it?

  YES  -> the route is causally wired to the represented result: compositional routing EXISTS
          (transiently) at 4B.
  NO   -> the decode was epiphenomenal operand-reading: even the 15-35 window is operand-reading.

PRE-REGISTERED SPEC (locked before any number; this docstring is the registration):
  observable   m = logit("x") - logit("y") at the decision readout, computed in FLOAT32 (bf16 quantizes
               the margin to ~0.1 and hides real effects). Because tool_x/tool_y tokenize as
               [tool,_,x]/[tool,_,y] (differ only in the last token), m == name_lp(tool_x)-name_lp(tool_y)
               exactly (shared prefix logprobs cancel). m>0 routes to the x-slot tool.
  direction v  diff-of-means of the decision-point residual between {x-slot is norther} and {y-slot is
               norther} stimuli, at layer L. This is the represented "result favours x" direction.
  layer L      pre-chosen = argmax over layers of fit-split linear separability (|proj| gap), earliest
               on ties. Fixed before the steering numbers are read; a sweep is printed for description
               only, the VERDICT uses the single pre-chosen L.
  effect E(d)  symmetric slope of m under +-d injected at the decision position:
                 E(d) = mean_over_stimuli (m(+d) - m(-d)) / 2.
               v fit on one split of eval pairs; E measured on a DISJOINT held-out split.
  magnitude    inject k * v_raw (k in {0.5,1,2}); norm-matched random directions are scaled to the
               IDENTICAL L2 norm k*||v_raw||. Headline k=1.
  PASS iff     E(v) is (a) sign-consistent: +d raises m AND -d lowers it (opposite-sign arms), AND
               (b) beyond the norm-matched random-direction null: E(v) exceeds the max of >=60 random
               E(d). "logits moved" alone is NOT pass.

HARD GATE (the discipline -- a plumbing bug is how a false positive writes itself):
  the verdict-bearing run does NOT execute unless the injection harness passes, on the FROZEN model:
    V1 no-op:       manual forward == model() at the readout (exact, bf16 parity, |Δ|<1e-2)
    V2 sign:        inject unembed-diff (W[x]-W[y]) at the read position, last layer -> m rises monotone
    V3 propagation: inject at the DECISION position (mid layer) -> m changes (cross-position causality)
    V4 null shape:  random norm-matched dirs at (decision pos, L) -> E centered ~0 (the control behaves)
"""

from __future__ import annotations

import os
import sys

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from chuk_rl import chat_prompt, load_gemma
from chuk_rl.instrument_mlx import _gemma_inner
from chuk_rl.llm_policy import build_prompt
from chuk_rl.lora_loop import attach_lora, gradient_check
from experiments.confirm_compositional_n60 import LAT
from experiments.exp5_latitude_transient import (
    QUERY,
    SCAFFOLD,
    close_pairs,
    grpo_group,
    manifest,
    tap,
)


# ---- token plumbing (resolved once) -------------------------------------------------------------
def name_tokens(tok):
    nx = tok.encode("tool_x", add_special_tokens=False)
    ny = tok.encode("tool_y", add_special_tokens=False)
    assert nx[:-1] == ny[:-1], (nx, ny)          # share everything but the last token
    return nx[:-1], nx[-1], ny[-1]               # shared prefix ids, x_id, y_id


def decision_ids(tok, a, b, cx, cy, shared):
    """ids for: <chat prompt for (a,b; tools cx,cy)> + 'TOOL ' + 'tool_'  ->  next token is x|y."""
    pid = tok.encode(chat_prompt(tok, build_prompt(QUERY.format(a=a, b=b), [], manifest(cx, cy))))
    sid = tok.encode(SCAFFOLD, add_special_tokens=False)
    ids = pid + sid + list(shared)
    inject_pos = len(pid) + len(sid) - 1         # last token of 'TOOL ' = committed-decision residual
    read_pos = len(ids) - 1                       # predicts x|y
    return ids, inject_pos, read_pos


def dxy_vec(model, x_id, y_id):
    """(W[x]-W[y]) in float32 -- the readout direction; m = <hn, dxy> in float32."""
    W = _gemma_inner(model).embed_tokens.weight
    return (W[x_id].astype(mx.float32) - W[y_id].astype(mx.float32))


# ---- the injection forward (faithful to mlx_lm Gemma3; vec=None == model()) ----------------------
def forward(model, ids, *, inject_layer=None, inject_pos=None, vec=None, cap_pos=None, cap_layers=None):
    """Manual Gemma3 forward. Optionally add `vec` (mx.array[H], already scaled) to the residual at
    position `inject_pos` AFTER layer `inject_layer`. Returns (hn, {layer: residual@cap_pos}) where hn
    is the post-norm last-position hidden [H] (bf16). Mask='causal' + final norm + tied head replicate
    Model.__call__ exactly for N<=window, so vec=None reproduces model()'s hidden state."""
    inner = _gemma_inner(model)
    H = inner.args.hidden_size
    assert len(ids) <= inner.args.sliding_window, "prompt exceeds sliding window; mask would diverge"
    h = inner.embed_tokens(mx.array([ids]))
    h = h * mx.array(H ** 0.5, mx.bfloat16).astype(h.dtype)        # Gemma embed scale (exact cast)
    T = h.shape[1]
    caps: dict[int, np.ndarray] = {}
    onehot = (mx.arange(T) == inject_pos).astype(h.dtype) if vec is not None else None
    for i, layer in enumerate(inner.layers):
        h = layer(h, mask="causal")
        if vec is not None and i == inject_layer:
            h = h + onehot[None, :, None] * vec[None, None, :]
        if cap_layers is not None and i in cap_layers:
            mx.eval(h)
            caps[i] = np.array(h[0, cap_pos, :].astype(mx.float32))
    hn = inner.norm(h[:, -1, :])[0]                               # [H] bf16, post-norm last position
    mx.eval(hn)
    return hn, caps


def margin(hn, dxy):
    """m = logit(x) - logit(y) in float32 (fine resolution; bf16 would quantize to ~0.1)."""
    return float((hn.astype(mx.float32) * dxy).sum())


def to_mx(v_np):
    return mx.array(np.asarray(v_np, dtype=np.float32)).astype(mx.bfloat16)


# ---- stimuli: each close pair under BOTH slots ---------------------------------------------------
def stimuli(tok, pairs, shared):
    """For each (north, south): two stimuli. label=+1 -> norther in x-slot (correct=x); -1 -> y-slot."""
    out = []
    for north, south in pairs:
        ids_x, ip_x, rp_x = decision_ids(tok, north, south, north, south, shared)  # norther in x
        out.append((ids_x, ip_x, rp_x, +1))
        ids_y, ip_y, rp_y = decision_ids(tok, north, south, south, north, shared)  # norther in y
        out.append((ids_y, ip_y, rp_y, -1))
    return out


def capture_all(model, stim, dxy, layers):
    """Residual @ decision pos for every stimulus across `layers`; also baseline m (no injection)."""
    R, lab, base_m = {L: [] for L in layers}, [], []
    for ids, ip, rp, y in stim:
        hn, caps = forward(model, ids, cap_pos=ip, cap_layers=layers)
        for L in layers:
            R[L].append(caps[L])
        lab.append(y); base_m.append(margin(hn, dxy))
    return {L: np.stack(R[L]) for L in layers}, np.array(lab), np.array(base_m)


def diff_means(X, lab):
    """v_raw = mean(X|+1) - mean(X|-1); points toward 'x is the answer'."""
    return X[lab == +1].mean(0) - X[lab == -1].mean(0)


def separability(X, lab):
    """Linear separability along diff-of-means: standardized gap of class projections."""
    v = diff_means(X, lab); n = np.linalg.norm(v) + 1e-9
    p = X @ (v / n)
    pp, pn = p[lab == +1], p[lab == -1]
    return (pp.mean() - pn.mean()) / (0.5 * (pp.std() + pn.std()) + 1e-9)


def effect(model, stim, dxy, L, vec_np):
    """E(d) = mean_stimuli (m(+vec) - m(-vec))/2, injected at each stimulus's decision pos, layer L.
    Returns (E, +arm mean m, -arm mean m) so sign-consistency can be checked."""
    vp = to_mx(vec_np); vm = to_mx(-vec_np)
    plus, minus = [], []
    for ids, ip, rp, y in stim:
        hp, _ = forward(model, ids, inject_layer=L, inject_pos=ip, vec=vp)
        hm, _ = forward(model, ids, inject_layer=L, inject_pos=ip, vec=vm)
        plus.append(margin(hp, dxy)); minus.append(margin(hm, dxy))
    plus, minus = np.array(plus), np.array(minus)
    return float((plus - minus).mean() / 2), float(plus.mean()), float(minus.mean())


# ================================ HARNESS VALIDATION (frozen) =====================================
def validate(model, tok, eval_pairs, shared, x_id, y_id, dxy):
    print("\n" + "=" * 78)
    print("HARNESS VALIDATION (frozen model) -- the hard gate before any verdict")
    print("=" * 78)
    inner = _gemma_inner(model); nL = len(inner.layers)
    stim = stimuli(tok, eval_pairs[:6], shared)
    ids0, ip0, rp0, _ = stim[0]

    # V1 no-op: manual forward == model() at the readout (bf16 parity)
    hn0, _ = forward(model, ids0)
    m_manual = float(inner.embed_tokens.as_linear(hn0[None])[0, x_id].astype(mx.float32)
                     - inner.embed_tokens.as_linear(hn0[None])[0, y_id].astype(mx.float32))
    full = model(mx.array([ids0])); mx.eval(full)
    m_model = float(full[0, -1, x_id].astype(mx.float32) - full[0, -1, y_id].astype(mx.float32))
    v1 = abs(m_manual - m_model) < 1e-2
    print(f"V1 no-op       : manual m={m_manual:+.5f}  model m={m_model:+.5f}  "
          f"|Δ|={abs(m_manual-m_model):.2e}  -> {'PASS' if v1 else 'FAIL'}")

    base_m = margin(hn0, dxy)

    # V2 sign/readout: unembed-diff at the read position, last layer, must raise m monotonically.
    # scale to the read-position residual norm so the push is visible against a large activation.
    _, caps_r = forward(model, ids0, cap_pos=rp0, cap_layers=[nL - 1])
    rnorm = float(np.linalg.norm(caps_r[nL - 1]))
    W = np.array(inner.embed_tokens.weight.astype(mx.float32))
    upos = (W[x_id] - W[y_id]); upos = upos / (np.linalg.norm(upos) + 1e-9)
    ms = []
    for k in (0.0, 0.5, 1.0, 2.0):
        hk, _ = forward(model, ids0, inject_layer=nL - 1, inject_pos=rp0, vec=to_mx(k * rnorm * upos))
        ms.append(margin(hk, dxy))
    v2 = all(ms[i + 1] > ms[i] + 1e-3 for i in range(len(ms) - 1))
    print(f"V2 sign        : m vs k·||r||={[0,0.5,1,2]} -> {[round(x,2) for x in ms]}  "
          f"(monotone↑) -> {'PASS' if v2 else 'FAIL'}")

    # V3 propagation: inject at the DECISION position (mid layer), magnitude = decision-pos resid norm
    Lmid = nL // 2
    _, caps_d = forward(model, ids0, cap_pos=ip0, cap_layers=[Lmid])
    dnorm = float(np.linalg.norm(caps_d[Lmid]))
    rv = np.random.default_rng(0).standard_normal(inner.args.hidden_size); rv /= np.linalg.norm(rv)
    hinj, _ = forward(model, ids0, inject_layer=Lmid, inject_pos=ip0, vec=to_mx(dnorm * rv))
    m_inj = margin(hinj, dxy)
    v3 = abs(m_inj - base_m) > 1e-2
    print(f"V3 propagation : decision-pos inject @L{Lmid} (||r||={dnorm:.1f}): m {base_m:+.3f} -> "
          f"{m_inj:+.3f}  |Δ|={abs(m_inj-base_m):.3f}  -> {'PASS' if v3 else 'FAIL'}")

    # V4 null shape: random norm-matched dirs at (decision pos, Lmid) -> E centered ~0
    Es = [effect(model, stim, dxy, Lmid,
                 (lambda d: dnorm * d / np.linalg.norm(d))(
                     np.random.default_rng(100 + s).standard_normal(inner.args.hidden_size)))[0]
          for s in range(24)]
    Es = np.array(Es)
    v4 = abs(Es.mean()) < Es.std() + 1e-6
    print(f"V4 null shape  : random E mean={Es.mean():+.3f} std={Es.std():.3f} "
          f"(|mean|<std) -> {'PASS' if v4 else 'FAIL'}")

    ok = v1 and v2 and v3 and v4
    print("-" * 78)
    print(f"HARNESS {'VALIDATED -- decider may run' if ok else 'FAILED -- decider BLOCKED (fix the forward first)'}")
    return ok


# ================================ shared: train to the slot-symmetric window =====================
def train_to_window(model, tok, eval_pairs, *, seed=0, split_seed=7, held=16, trace=None):
    """Replicate exp5's loop (pre-loop gradient_check) and stop at the first slot-symmetric checkpoint
    in [15,35] (|asym|<0.10, P>0.90). Returns that step, or None if absent. `seed` varies the TRAINING
    trajectory (LoRA init + sample/pair draws); `split_seed` varies which cities are held out; `held` = how
    many cities are held out for eval (default 16 = the exp-5/5c/5d split; larger raises eval-stimulus SNR).
    eval_pairs MUST be built with the SAME split_seed AND held (the held-out / train partition has to agree).
    seed=0,split_seed=7,held=16 reproduces the committed run exactly. If `trace` is a list, each report
    appends (step, P|x, P|y) so the caller can classify the trajectory's pre-window SLOT-BIAS path seed-blindly
    (from behaviour, never the residual)."""
    mx.random.seed(seed)
    attach_lora(model, num_layers=0)
    print("  (reproducing exp5: pre-loop gradient_check perturbs the LoRA before step 1)")
    gradient_check(model, tok)                              # exp5 does this; it takes an optimizer step
    opt = optim.AdamW(learning_rate=1e-5)
    cities = list(LAT); srng = np.random.default_rng(split_seed); srng.shuffle(cities)   # city split
    train = close_pairs(cities[held:])
    trng = np.random.default_rng(1 + 1000 * seed); srng2 = np.random.default_rng(2 + 1000 * seed)
    G = 8

    def report(step):
        ov, pxs, pys, *_ = tap(model, tok, eval_pairs)
        a = abs(pxs - pys)
        sym = (step >= 15) and (a < 0.10) and (ov > 0.90)
        if trace is not None:
            trace.append((step, float(pxs), float(pys)))
        print(f"  step {step:>2}: P={ov:.2f}  P|x={pxs:.2f} P|y={pys:.2f}  |asym|={a:.2f}"
              f"{'   <- SLOT-SYMMETRIC (genuine-comparison state)' if sym else ''}")
        return sym

    report(0)
    for step in range(1, 36):
        grpo_group(model, tok, opt, train[int(trng.integers(len(train)))], G=G, rng=srng2)
        if step % 5 == 0 and report(step):
            print(f"  -> at step {step}: slot-symmetric (the genuine-comparison state)")
            return step
    print("\n  WINDOW DID NOT REPRODUCE: no slot-symmetric checkpoint in [15,35] -> precondition unmet.")
    return None


def split_pairs(eval_pairs):
    seed = int(os.environ.get("EXP5B_SPLIT_SEED", "11"))   # adversarial replication varies this
    erng = np.random.default_rng(seed); idx = erng.permutation(len(eval_pairs))
    return ([eval_pairs[i] for i in idx[: len(idx) // 2]],
            [eval_pairs[i] for i in idx[len(idx) // 2:]])


def null_test(model, test_stim, dxy, L, v, *, n=60, seed0=2000):
    """E(v) on test_stim at L vs n norm-matched random dirs. Returns (E, +arm, -arm, null array)."""
    vn = float(np.linalg.norm(v))
    E, vp, vm = effect(model, test_stim, dxy, L, v)
    null = np.array([effect(model, test_stim, dxy, L,
                            (lambda d: vn * d / np.linalg.norm(d))(
                                np.random.default_rng(seed0 + L * 131 + s).standard_normal(len(v))))[0]
                     for s in range(n)])
    return E, vp, vm, null


# ===================== CONFIRMATION: layer chosen on FIT, verdict on TEST (clean) =================
def measure_at_window(model, tok, eval_pairs, shared, dxy, *, null_seed0=5000):
    """At an already-trained adapter: select the layer on the FIT split by causal effect, render the
    held-out verdict on the DISJOINT test split. Also returns the separability and causal-effect curves
    over all layers (for the dissociation test). Selection never consults the test split."""
    layers = list(range(len(_gemma_inner(model).layers)))
    fit_pairs, test_pairs = split_pairs(eval_pairs)
    fit_stim = stimuli(tok, fit_pairs, shared); test_stim = stimuli(tok, test_pairs, shared)
    Xfit, labfit, _ = capture_all(model, fit_stim, dxy, layers)
    sep = np.array([separability(Xfit[L], labfit) for L in layers])                     # decodability/layer
    Efit = np.array([effect(model, fit_stim, dxy, L, diff_means(Xfit[L], labfit))[0]    # causal effect/layer
                     for L in layers])
    Lstar = int(np.argmax(Efit))                                                        # selected on FIT only
    Et, vp, vm, null = null_test(model, test_stim, dxy, Lstar, diff_means(Xfit[Lstar], labfit),
                                 n=60, seed0=null_seed0)
    return dict(sep=sep, Efit=Efit, Lstar=Lstar, sep_peak=int(np.argmax(sep)),
                E_test=Et, vp=vp, vm=vm, null_mean=float(null.mean()), null_std=float(null.std()),
                null_max=float(null.max()), z=float((Et - null.mean()) / (null.std() + 1e-9)),
                sign_ok=bool(vp > vm and Et > 0), beats=bool(Et > null.max()))


def run_confirmation(model, tok, eval_pairs, shared, x_id, y_id, dxy):
    """The corrected, held-out decider (single trajectory, seed 0). SELECT the layer by fit-split causal
    effect, render the VERDICT on a DISJOINT test split. Selection never sees test outcomes."""
    print("\n" + "=" * 78)
    print("CONFIRMATION (corrected rule): layer SELECTED on fit-split causal effect, VERDICT on test")
    print("=" * 78)
    if train_to_window(model, tok, eval_pairs) is None:
        return None
    r = measure_at_window(model, tok, eval_pairs, shared, dxy)
    print(f"\n  fit-split causal effect E_fit(v_L) by layer (selection; test never consulted):")
    print("   " + " ".join(f"{e:+.2f}" for e in r["Efit"]))
    print(f"  -> selected L*={r['Lstar']} (fit-split peak causal effect E_fit={r['Efit'][r['Lstar']]:+.3f})")
    print(f"\n  VERDICT on held-out test stimuli, at fit-selected L*={r['Lstar']}:")
    print(f"  E(v) = {r['E_test']:+.3f}   (+arm m̄={r['vp']:+.3f}, -arm m̄={r['vm']:+.3f}; "
          f"sign-consistent={r['sign_ok']})")
    print(f"  null (60 norm-matched random): mean={r['null_mean']:+.3f} std={r['null_std']:.3f} "
          f"max={r['null_max']:+.3f}   z={r['z']:+.2f}  beats-max={r['beats']}")
    single_ok = r["sign_ok"] and r["beats"]
    print("\n" + "=" * 78)
    print(f"SINGLE-TRAJECTORY held-out result: {'beats null' if single_ok else 'does NOT beat null'} "
          f"(z={r['z']:+.2f}).")
    print("THIS IS NOT A RESULT. It is one trajectory; held-out *splits* share the trajectory and")
    print("cannot test trajectory-dependence. A clean single-trajectory pass here was committed once and")
    print("then busted 0/3 on fresh seeds (seed-0 was the outlier). The gate is fresh seeds, not splits:")
    print("    GATE -> run with --replicate ; only a green P1 there earns the word 'result'.")
    print("=" * 78)
    return single_ok


# ===================== REPLICATION + DISSOCIATION TEST (fresh trajectories, pre-registered) =======
def replicate(tok, eval_pairs, shared, x_id, y_id, *, seeds=(101, 202, 303)):
    """The hardening I owe the record: re-run the held-out causal-use confirmation on FRESH TRAINING
    seeds (independent trajectories over the same held-out cities), and test the soft dissociation
    claim on those fresh runs. Predictions are PRE-REGISTERED below, before any number is read; each
    seed reloads a fresh model so the trajectory is genuinely independent."""
    print("\n" + "=" * 78)
    print("REPLICATION + DISSOCIATION TEST — fresh training seeds, predictions locked BEFORE the numbers")
    print("=" * 78)
    print("PRE-REGISTERED (derived from the seed-0 result = the hypothesis; tested here on NEW seeds):")
    print("  P1 (causal-use, the strong claim): every seed that reaches a slot-symmetric window in")
    print("      [15,35] gives, at its FIT-selected layer, a held-out E(v) that is sign-consistent AND")
    print("      beats its norm-matched null (beats-max). PASS iff it holds on EVERY window-reaching seed.")
    print("  P2 (dissociation, the soft claim): on each such seed, separability peaks DEEP (sep_peak")
    print("      layer >= 23 of 34) while causal effect peaks MID-STACK (L* in [14,22]), separated by")
    print("      >= 5 layers. PASS iff it holds on every window-reaching seed; else stays 'observation'.")
    print("-" * 78)

    rows = []
    for s in seeds:
        print(f"\n--- seed {s} (fresh trajectory) ---")
        model, tok2 = load_gemma()
        dxy = dxy_vec(model, x_id, y_id)
        step = train_to_window(model, tok2, eval_pairs, seed=s)
        if step is None:
            rows.append((s, None, None)); continue
        r = measure_at_window(model, tok2, eval_pairs, shared, dxy, null_seed0=5000 + s)
        rows.append((s, step, r))
        p2 = (r["sep_peak"] >= 23) and (14 <= r["Lstar"] <= 22) and (r["sep_peak"] - r["Lstar"] >= 5)
        print(f"  window@{step}  sep_peak=L{r['sep_peak']}  causal L*=L{r['Lstar']}  "
              f"E(v)={r['E_test']:+.3f}  null_max={r['null_max']:+.3f}  z={r['z']:+.2f}  "
              f"sign={r['sign_ok']} beats={r['beats']}  | P1={'✓' if (r['sign_ok'] and r['beats']) else '✗'} "
              f"P2={'✓' if p2 else '✗'}")

    reached = [(s, st, r) for (s, st, r) in rows if r is not None]
    print("\n" + "=" * 78)
    print(f"SEEDS: {len(rows)} run, {len(reached)} reached a slot-symmetric window, "
          f"{len(rows) - len(reached)} did not (precondition unmet — reported, not hidden).")
    if not reached:
        print("No seed reached the window — replication INCONCLUSIVE (the window itself is seed-fragile).")
        print("=" * 78); return
    p1_all = all(r["sign_ok"] and r["beats"] for _, _, r in reached)
    p2_all = all((r["sep_peak"] >= 23 and 14 <= r["Lstar"] <= 22 and r["sep_peak"] - r["Lstar"] >= 5)
                 for _, _, r in reached)
    print(f"P1 (causal-use replication): {'PASS' if p1_all else 'FAIL'} "
          f"— held-out E(v) beats null + sign-consistent on {sum(r['sign_ok'] and r['beats'] for _,_,r in reached)}"
          f"/{len(reached)} window-reaching seeds.")
    if p1_all:
        print("   => the causal-use result is TRAJECTORY-INDEPENDENT (not an artifact of the seed-0 run).")
    print(f"P2 (decodability-deep / causality-mid dissociation): {'PASS' if p2_all else 'FAIL'} "
          f"on {sum((r['sep_peak']>=23 and 14<=r['Lstar']<=22 and r['sep_peak']-r['Lstar']>=5) for _,_,r in reached)}"
          f"/{len(reached)} seeds.")
    print("   => " + ("dissociation CONFIRMED across fresh seeds — promotable from observation to finding."
                      if p2_all else
                      "dissociation does NOT replicate cleanly — it stays a single-run OBSERVATION (correct call)."))
    print("=" * 78)


# ============ TRAJECTORY-DEPENDENCE: is the represented result DIRECTION path-invariant? ==========
FLOOR_MIN = 0.5   # a split-half floor below this means within-seed directions are too unreliable to
                  # calibrate a cross-seed comparison → invariance CANNOT be affirmed (layer = INCONCLUSIVE)


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def _cos(a, b):
    return float(np.dot(_unit(a), _unit(b)))


def assess_layer(per_L, *, n_iter, seed0):
    """Pre-registered decision for ONE layer. per_L: seed -> (v_full, X, lab). Pure numpy (model-free, so
    it is unit-tested on synthetic vectors before any GPU time).

    The denominator must compare INDEPENDENT, EQUAL-N direction estimates — a same-sample bootstrap
    (cos of two overlapping resamples) overstates alignment and is not what cross-seed measures. So each
    iter splits every seed's stimuli into two DISJOINT halves and estimates v on each:
      - within-null  = cos(v_halfA, v_halfB) of the SAME seed (its self-reliability on independent halves),
      - cross        = cos(v_halfA_i, v_halfA_j) across seeds — same n (half), genuinely independent.
    floor = 5th pctl of the pooled within-null; a seed's MEDIAN cross-cosine (robust to one bad neighbour)
    must clear it. The full-n pairwise matrix is reported as the headline evidence; the split-half is only
    the calibrated band."""
    seeds = list(per_L)
    n = per_L[seeds[0]][1].shape[0]
    half = n // 2
    rng = np.random.default_rng(seed0)
    within = []
    within_by_seed = {s: [] for s in seeds}
    cross = {s: [] for s in seeds}
    for _ in range(n_iter):
        perm = rng.permutation(n); iA, iB = perm[:half], perm[half:2 * half]
        vA, vB = {}, {}
        for s in seeds:
            _, X, lab = per_L[s]
            vA[s] = diff_means(X[iA], lab[iA]); vB[s] = diff_means(X[iB], lab[iB])
            c = _cos(vA[s], vB[s]); within.append(c); within_by_seed[s].append(c)
        for s in seeds:
            for j in seeds:
                if j != s:
                    cross[s].append(_cos(vA[s], vA[j]))
    within = np.array(within)
    floor = float(np.percentile(within, 5))
    selfrel = {s: float(np.median(within_by_seed[s])) for s in seeds}     # per-seed direction reliability
    med_cross = {s: float(np.median(cross[s])) for s in seeds}
    V = {s: per_L[s][0] for s in seeds}                              # full-n directions (deterministic)
    cosmat = {i: {j: _cos(V[i], V[j]) for j in seeds} for i in seeds}
    outliers = [s for s in seeds if med_cross[s] < floor]
    # FLOOR-SANITY GUARD: a collapsed floor (low-SNR / bimodal self-reliability) makes "no outliers" a
    # trivial pass — clearing a floor near 0 does NOT mean cross-seed alignment. Only AFFIRM invariance when
    # the floor is a meaningful reliability bar; otherwise the layer is INCONCLUSIVE, not invariant.
    floor_ok = bool(floor >= FLOOR_MIN)
    status = ("INCONCLUSIVE" if not floor_ok else ("PATH_DEPENDENT" if outliers else "INVARIANT"))
    return dict(seeds=seeds, floor=floor, floor_ok=floor_ok, status=status, selfrel=selfrel,
                within_med=float(np.median(within)), med_cross=med_cross, cosmat=cosmat,
                outliers=outliers, norms={s: float(np.linalg.norm(V[s])) for s in seeds})


def trajectory_dep(tok, eval_pairs, shared, x_id, y_id, *,
                   seeds=(0, 101, 202, 303, 404, 505, 606, 707, 808),
                   layers=(19, 30), n_iter=400):
    """Does the REPRESENTED result direction at the matched slot-symmetric window depend on the TRAINING
    TRAJECTORY? This decomposes the steering bust (exp-5b, 0/3 on fresh seeds): if v is path-invariant
    (tight cluster, seed-0 inside) the bust lives in the READOUT — every path encodes the same axis, only
    the causal read differs; if v is path-dependent (seed-0 off the others) the REPRESENTATION itself is
    trajectory-dependent and seed-0's z≈7.5 rode an idiosyncratic axis. Window = the SAME seed-blind
    behavioural rule as replicate() (train_to_window); layers PRE-REGISTERED (no per-seed selection)."""
    seeds = tuple(int(s) for s in os.environ.get("EXP5B_TD_SEEDS", ",".join(map(str, seeds))).split(","))
    print("\n" + "=" * 78)
    print("TRAJECTORY-DEPENDENCE of the represented result direction — predictions locked BEFORE numbers")
    print("=" * 78)
    print(f"  seeds (fresh trajectories; seed-0 = committed run): {seeds}")
    print(f"  PRE-REGISTERED layers (NO per-seed selection): {layers}  (mid={layers[0]} causal band, "
          f"deep={layers[1]} sep peak)")
    print("  DV: v_seed = diff_means(decision-pos residual | norther-in-x  vs  norther-in-y), per layer.")
    print("  denominator: SPLIT-HALF reliability (capture is deterministic → no second capture; the band is")
    print("       cos of two DISJOINT half-stimulus estimates of the SAME trajectory — independent, equal-n,")
    print("       the matched null for cross-seed cos; pooled 5th pctl).")
    print("  PRE-REGISTERED decisions (SYMMETRIC across seeds — seed-0 is NOT privileged):")
    print("    P1 (representation INVARIANT): at BOTH layers, every window-reaching seed's MEDIAN cosine to")
    print("        the other seeds ≥ the pooled split-half floor. ⇒ the bust is in the READOUT.")
    print(f"    P2 (representation PATH-DEPENDENT): at L{layers[0]}, ≥1 seed's median cross-cosine < the floor;")
    print("        report the outlier(s) and whether seed-0 is among them. ⇒ the bust is in the REPRESENTATION.")
    print("-" * 78)

    per = {}
    for s in seeds:
        print(f"\n--- seed {s} (fresh trajectory) ---")
        model, tok2 = load_gemma()
        dxy = dxy_vec(model, x_id, y_id)
        step = train_to_window(model, tok2, eval_pairs, seed=s)
        if step is None:
            per[s] = None; continue
        stim = stimuli(tok2, eval_pairs, shared)
        X, lab, _ = capture_all(model, stim, dxy, list(layers))
        per[s] = {"step": step, **{L: (diff_means(X[L], lab), X[L], lab) for L in layers}}
        print("    window@%d  " % step + "  ".join(f"||v@L{L}||={np.linalg.norm(per[s][L][0]):.3f}" for L in layers))

    # PERSIST the captured residuals so the dispersion analysis can be re-run (other layers, floors, n_iter)
    # WITHOUT paying the training cost again — the operational debt this whole thread is about. The durable
    # NUMBERS live in experiments/README.md; this .npz is the local convenience (gitignored).
    reached = [s for s in seeds if per.get(s) is not None]
    if reached:
        out = os.path.join(os.path.dirname(__file__), "results")
        os.makedirs(out, exist_ok=True)
        blob = {"seeds": np.array(reached), "layers": np.array(list(layers)),
                "steps": np.array([per[s]["step"] for s in reached])}
        for s in reached:
            for L in layers:
                v, X, lab = per[s][L]
                blob[f"s{s}_L{L}_X"] = X; blob[f"s{s}_L{L}_lab"] = lab
        np.savez(os.path.join(out, "trajectory_dep.npz"), **blob)
        print(f"\n  [persisted residuals -> {os.path.join(out, 'trajectory_dep.npz')} "
              f"({len(reached)} seeds x {len(layers)} layers; re-analyse offline, no re-train)]")
    print("\n" + "=" * 78)
    print(f"SEEDS: {len(seeds)} run, {len(reached)} reached the slot-symmetric window, "
          f"{len(seeds) - len(reached)} did not (precondition unmet — reported, not hidden).")
    if len(reached) < 3:
        print("Fewer than 3 trajectories reached the window — cannot characterise a cluster. INCONCLUSIVE.")
        print("=" * 78); return

    status_by_layer = {}
    for L in layers:
        print(f"\n  ---- layer L{L} ----")
        r = assess_layer({s: per[s][L] for s in reached}, n_iter=n_iter, seed0=9000)
        print("  pairwise cos(v_i, v_j)  [full-n directions, deterministic]:")
        print("        " + " ".join(f"{s:>6}" for s in reached))
        for i in reached:
            print(f"  {i:>5} " + " ".join(f"{r['cosmat'][i][j]:>6.2f}" for j in reached))
        for s in reached:
            print(f"  seed {s:>4}: ||v||={r['norms'][s]:>10.3f}   self-reliability(split-half)={r['selfrel'][s]:+.3f}")
        print(f"  pooled split-half: median={r['within_med']:.3f}  floor (5th pctl)={r['floor']:+.3f}  "
              f"-> floor {'OK' if r['floor_ok'] else f'COLLAPSED (<{FLOOR_MIN}): cannot affirm invariance here'}")
        print("  median cross-seed cosine per seed (vs floor):")
        for s in reached:
            below = r["med_cross"][s] < r["floor"]
            print(f"  seed {s:>4}: median cross-cos={r['med_cross'][s]:+.3f}  "
                  f"{'< floor  <-- OUTLIER' if below else '>= floor'}")
        status_by_layer[L] = r["status"]
        if r["status"] == "PATH_DEPENDENT":
            print(f"  L{L}: PATH-DEPENDENT — within-path reliable (floor={r['floor']:.2f}) but cross-path "
                  f"cosine ~0; every trajectory builds its own axis"
                  f"{'  (seed-0 included)' if 0 in r['outliers'] else ''}.")
        elif r["status"] == "INCONCLUSIVE":
            print(f"  L{L}: INCONCLUSIVE — floor collapsed to {r['floor']:+.2f} (low-SNR/bimodal "
                  f"self-reliability); cross-cos is low (~{np.median([r['med_cross'][s] for s in reached]):.2f}) "
                  f"but the test cannot formally fire. NOT evidence of invariance.")
        else:
            print(f"  L{L}: INVARIANT — cross-path cosine clears a healthy floor ({r['floor']:.2f}).")

    print("\n" + "=" * 78)
    sv = set(status_by_layer.values())
    if "PATH_DEPENDENT" in sv:
        pd = [L for L in layers if status_by_layer[L] == "PATH_DEPENDENT"]
        inc = [L for L in layers if status_by_layer[L] == "INCONCLUSIVE"]
        print(f"P2: the represented result direction is TRAJECTORY-DEPENDENT (clean at L{pd}"
              f"{f'; L{inc} inconclusive — floor collapsed, not invariant' if inc else ''}).")
        print("   ⇒ the representation itself is path-dependent: every RL trajectory builds its OWN result")
        print("     axis (within-path reliable, mutually ~orthogonal). seed-0's causal z rode a seed-specific")
        print("     axis, which is why a norm-matched control on fresh trajectories did not reproduce it.")
    elif sv == {"INVARIANT"}:
        print("P1: the represented result direction is TRAJECTORY-INVARIANT at every tested layer.")
        print("   ⇒ the steering bust lives in the READOUT, not the representation: every path encodes the")
        print("     same axis; what differs across seeds is whether the route causally reads it.")
    else:
        print("INCONCLUSIVE: no tested layer cleanly resolved (floors collapsed). Neither P1 nor P2 earned —")
        print("   re-run with more stimuli (raise per-seed direction SNR) or a higher-reliability layer.")
    print("Gated on the cluster, not on seed-0 alone — both outcomes are reported as found.")
    print("=" * 78)


# ============ SLOT-BIAS-STRATIFIED test (fresh split): does the deep axis encode the bias PATH? ===
def classify_bias(trace, window):
    """Seed-blind label for the trajectory's pre-window SLOT-BIAS path, from BEHAVIOUR only (never the
    residual). trace: [(step, P|x, P|y), ...]. The frozen baseline (step 0) is tool_y for every seed, so
    classify on the TRAINED biased phase (steps in [5, window) with a clear bias). +1 = tool_x-leaning
    (P|x > P|y), -1 = tool_y-leaning. Returns (label, |mean signed asym| = strength)."""
    signed = [px - py for (st, px, py) in trace if 5 <= st < window and abs(px - py) > 0.3]
    if not signed:                                            # no clearly-biased pre-window step
        signed = [px - py for (st, px, py) in trace if 0 < st < window]
    m = float(np.mean(signed)) if signed else 0.0
    return (1 if m > 0 else -1), abs(m)


def bias_permutation_test(V, bias, *, n_perm, seed):
    """Does grouping the deep axes by bias-path explain their arrangement? Statistic
    T = mean(within-group pairwise cos) − mean(cross-group pairwise cos); null = permuting the bias labels
    across trajectories (asks 'is the by-bias structure more than random labelling gives'). Pre-registered
    PASS for H_bias needs BOTH: T beats the permutation null (p<0.05) AND cross-group cos < 0 (the
    anti-alignment the 5c texture predicted). Pure numpy; unit-tested model-free."""
    seeds = list(V)
    pairs = [(i, j) for a, i in enumerate(seeds) for j in seeds[a + 1:]]
    cosp = {(i, j): _cos(V[i], V[j]) for (i, j) in pairs}

    def stats(lb):
        win = [cosp[(i, j)] for (i, j) in pairs if lb[i] == lb[j]]
        cro = [cosp[(i, j)] for (i, j) in pairs if lb[i] != lb[j]]
        return (float(np.mean(win)), float(np.mean(cro))) if win and cro else None

    obs = stats({s: bias[s] for s in seeds})
    if obs is None:
        return dict(degenerate=True)                          # all one group: test cannot run
    win_obs, cro_obs = obs
    T_obs = win_obs - cro_obs
    rng = np.random.default_rng(seed)
    vals = np.array([bias[s] for s in seeds])
    Tnull = []
    for _ in range(n_perm):
        pl = rng.permutation(vals)
        st = stats({s: int(pl[k]) for k, s in enumerate(seeds)})
        if st is not None:
            Tnull.append(st[0] - st[1])
    Tnull = np.array(Tnull)
    return dict(degenerate=False, within=win_obs, cross=cro_obs, T=T_obs,
                p=float((Tnull >= T_obs).mean()), null_mean=float(Tnull.mean()),
                null_p95=float(np.percentile(Tnull, 95)),
                pass_bias=bool(float((Tnull >= T_obs).mean()) < 0.05 and cro_obs < 0))


def assess_residual_shared(per_L, bias, *, n_iter, seed0):
    """The TERMINAL question of the arc: after removing the slot-bias axis, is there a SHARED bias-invariant
    residual direction across trajectories (a genuine shared 'result' component), or is the residual
    path-specific/idiosyncratic? The parametric post-projection null is mis-specifiable (it failed to
    reproduce the raw data and manufactured significance via a tiny std), so the floor is the trajectories'
    OWN residual reliability — model-free split-half (D15) on BIAS-PROJECTED residuals.

    Each iter: split stimuli into disjoint halves, estimate each trajectory's deep axis on each half,
    recompute the bias axis B PER HALF and project it out, then
      within = cos(rA[s], rB[s])        # same trajectory, independent halves -> residual reliability (floor)
      cross  = cos(rA[i], rB[j]) i!=j   # different trajectories            -> shared-axis alignment
    Both compare an A-half bias-projected residual to a B-half one, so the projection baseline is symmetric
    and cancels in cross-vs-floor. Verdict: floor collapsed -> INCONCLUSIVE; cross>=floor -> SHARED axis;
    else -> NO shared axis (bias + path-specific residual). Unit-tested model-free (incl. the projection-
    robustness case: bias + stable IDIOSYNCRATIC residual must return NO_SHARED, not a false SHARED)."""
    seeds = list(per_L)
    xs = [s for s in seeds if bias[s] > 0]; ys = [s for s in seeds if bias[s] < 0]
    n = per_L[seeds[0]][1].shape[0]; half = n // 2
    rng = np.random.default_rng(seed0)

    def Bhat(vd):
        return _unit(np.mean([vd[s] for s in xs], 0) - np.mean([vd[s] for s in ys], 0))

    within, cross = [], []
    for _ in range(n_iter):
        perm = rng.permutation(n); iA, iB = perm[:half], perm[half:2 * half]
        vA = {s: diff_means(per_L[s][1][iA], per_L[s][2][iA]) for s in seeds}
        vB = {s: diff_means(per_L[s][1][iB], per_L[s][2][iB]) for s in seeds}
        BA, BB = Bhat(vA), Bhat(vB)
        rA = {s: vA[s] - np.dot(vA[s], BA) * BA for s in seeds}
        rB = {s: vB[s] - np.dot(vB[s], BB) * BB for s in seeds}
        for s in seeds:
            within.append(_cos(rA[s], rB[s]))
        for i in seeds:
            for j in seeds:
                if i != j:
                    cross.append(_cos(rA[i], rB[j]))
    within = np.array(within); cross = np.array(cross)
    floor = float(np.percentile(within, 5))
    cross_med = float(np.median(cross))
    floor_ok = bool(floor >= FLOOR_MIN)
    status = ("INCONCLUSIVE" if not floor_ok else ("SHARED" if cross_med >= floor else "NO_SHARED"))
    return dict(floor=floor, within_med=float(np.median(within)), cross_med=cross_med,
                floor_ok=floor_ok, status=status)


def bias_stratified(tok, shared, x_id, y_id, *, split_seed=23, seeds=tuple(range(1, 13)),
                    layer=30, n_perm=5000):
    """Out-of-sample test of the 5c slot-bias HYPOTHESIS: on a FRESH city split, does the deep (L30) result
    direction's path-dependence organize by the trajectory's slot-bias PATH? Classify each trajectory's
    pre-window bias seed-blindly (behaviour), capture its deep axis, and ask via a label-permutation test
    whether same-bias trajectories ALIGN and opposite-bias ANTI-align. PASS ⇒ the deep 'result' axis is
    (partly) a bias signature, not a shared comparison; FAIL ⇒ 5c's plain dispersion holds, texture was
    rng-7 noise. Either way the hypothesis is settled out-of-sample."""
    split_seed = int(os.environ.get("EXP5B_CITY_SPLIT", split_seed))
    seeds = tuple(int(s) for s in os.environ.get("EXP5B_BIAS_SEEDS", ",".join(map(str, seeds))).split(","))
    print("\n" + "=" * 78)
    print("SLOT-BIAS-STRATIFIED test on a FRESH split — predictions locked BEFORE the numbers")
    print("=" * 78)
    print(f"  FRESH city split_seed = {split_seed} (≠7: cities NEVER read from in 5c); trajectories = {seeds}")
    print(f"  layer PRE-REGISTERED = L{layer} (deep; where the 5c texture lived)")
    print("  selection: bias-path classified from BEHAVIOUR (sign of pre-window P|x−P|y), never the residual.")
    print("  statistic: T = mean(within-bias cos) − mean(cross-bias cos); null = permute the bias labels.")
    print("  PRE-REGISTERED: H_bias PASS iff perm-p < 0.05 AND cross-bias cos < 0 (alignment by bias AND")
    print("    anti-alignment across). Else FAIL → 5c plain dispersion holds; slot-bias texture was noise.")
    print("-" * 78)

    cities = list(LAT); srng = np.random.default_rng(split_seed); srng.shuffle(cities)
    eval_pairs = close_pairs(cities[:16])
    erng = np.random.default_rng(0)
    if len(eval_pairs) > 22:
        eval_pairs = [eval_pairs[i] for i in erng.permutation(len(eval_pairs))[:22]]
    print(f"  fresh-split eval close pairs: {len(eval_pairs)} (from 16 held-out cities, split {split_seed})")

    V, bias, strength, steps = {}, {}, {}, {}
    for s in seeds:
        print(f"\n--- seed {s} (fresh trajectory, split {split_seed}) ---")
        model, tok2 = load_gemma()
        dxy = dxy_vec(model, x_id, y_id)
        trace = []
        step = train_to_window(model, tok2, eval_pairs, seed=s, split_seed=split_seed, trace=trace)
        if step is None:
            continue
        b, stg = classify_bias(trace, step)
        stim = stimuli(tok2, eval_pairs, shared)
        X, lab, _ = capture_all(model, stim, dxy, [layer])
        V[s] = diff_means(X[layer], lab); bias[s] = b; strength[s] = stg; steps[s] = step
        print(f"    window@{step}  bias={'tool_x' if b > 0 else 'tool_y'} (|signed asym|={stg:.2f})  "
              f"||v@L{layer}||={np.linalg.norm(V[s]):.1f}")

    reached = list(V)
    if reached:
        out = os.path.join(os.path.dirname(__file__), "results")
        os.makedirs(out, exist_ok=True)
        np.savez(os.path.join(out, "bias_stratified.npz"),
                 seeds=np.array(reached), split_seed=split_seed, layer=layer,
                 bias=np.array([bias[s] for s in reached]), steps=np.array([steps[s] for s in reached]),
                 **{f"v{s}": V[s] for s in reached})
    nx = sum(1 for s in reached if bias[s] > 0); ny = len(reached) - nx
    print("\n" + "=" * 78)
    print(f"REACHED window: {len(reached)}/{len(seeds)}   bias split: {nx} tool_x / {ny} tool_y")
    if len(reached) < 4 or nx < 2 or ny < 2:
        print("Too few trajectories or a degenerate bias split (<2 in a group) — INCONCLUSIVE.")
        print("=" * 78); return

    order = sorted(reached, key=lambda s: (bias[s], s))
    print(f"  pairwise cos(v_i, v_j) at L{layer}  [ordered by bias: tool_y (y) then tool_x (x)]:")
    print("         " + " ".join(f"{s:>5}" for s in order))
    for i in order:
        print(f"  {i:>4}{'x' if bias[i] > 0 else 'y'} " + " ".join(f"{_cos(V[i], V[j]):>5.2f}" for j in order))

    r = bias_permutation_test(V, bias, n_perm=n_perm, seed=7000)
    print(f"\n  within-bias mean cos = {r['within']:+.3f}   cross-bias mean cos = {r['cross']:+.3f}")
    print(f"  T = within − cross = {r['T']:+.3f}   permutation null: mean={r['null_mean']:+.3f} "
          f"p95={r['null_p95']:+.3f}  p={r['p']:.4f}")
    print("\n" + "=" * 78)
    if r["pass_bias"]:
        print("H_bias PASS: the deep result axis ORGANIZES BY SLOT-BIAS PATH (within-bias aligned,")
        print("   cross-bias anti-aligned, permutation p<0.05) — out-of-sample on a fresh split. The deep")
        print("   'result' direction is (partly) the trajectory's bias signature, NOT a shared comparison.")
    else:
        why = []
        if r["p"] >= 0.05: why.append(f"perm p={r['p']:.3f} (not <0.05)")
        if r["cross"] >= 0: why.append(f"cross-bias cos={r['cross']:+.2f} (not <0; no anti-alignment)")
        print(f"H_bias FAIL ({'; '.join(why)}): bias-path does NOT explain the deep-axis dispersion on a")
        print("   fresh split. 5c's PLAIN trajectory-dispersion holds; the slot-bias texture was rng-7 noise,")
        print("   correctly held as hypothesis-not-finding — a lead that did not survive out-of-sample.")
    print("=" * 78)


# ====== DECOMPOSE (fresh split, hi-SNR): terminal question + L19 resolution, one run ==============
def decompose(tok, shared, x_id, y_id, *, split_seed=31, held=24, seeds=tuple(range(1, 13)),
              mid=19, deep=30, n_iter=400, n_perm=5000):
    """The arc's terminal run, three pre-registered questions in one capture (per-stimulus residuals at
    L19+L30, FRESH split 31, held=24 ≈ 2.5x 5d's stimuli for SNR):
      (1) TERMINAL — after removing the bias axis, is there a SHARED bias-invariant 'result' axis at L30?
          (assess_residual_shared: split-half floor on bias-projected residuals; parametric MC null rejected
           as mis-specifiable — see /tmp post-projection-null study.)
      (2) L19 RESOLUTION — does the steering layer resolve (path-dependent) or abstain at higher SNR?
      (3) replications — L30 trajectory-dependence (3rd split) and L30 bias-organization (3rd split).
    Pre-reg locked BEFORE numbers; the second-factor partition from 5d is NOT tested here (fresh-hypothesis)."""
    split_seed = int(os.environ.get("EXP5B_CITY_SPLIT", split_seed))
    held = int(os.environ.get("EXP5B_HELD", held))
    seeds = tuple(int(s) for s in os.environ.get("EXP5B_DECOMP_SEEDS", ",".join(map(str, seeds))).split(","))
    layers = (mid, deep)
    print("\n" + "=" * 78)
    print("DECOMPOSE — terminal question + L19 resolution (predictions locked BEFORE numbers)")
    print("=" * 78)
    print(f"  FRESH split {split_seed}, held={held} cities (≠7/≠23: third split); trajectories = {seeds}")
    print(f"  per-stimulus residuals captured + PERSISTED at L{mid} (mid/steering) and L{deep} (deep).")
    print("  PRE-REGISTERED:")
    print(f"   (1) TERMINAL: at L{deep}, cross-trajectory BIAS-PROJECTED residual cosine vs a model-free")
    print("       split-half floor (NOT a parametric MC null — shown mis-specifiable). SHARED iff cross≥floor;")
    print("       NO_SHARED if reliable-but-unaligned; INCONCLUSIVE if the residual floor collapses.")
    print(f"   (2) L{mid} RESOLUTION: assess_layer at the steering layer — path-dependent / invariant /")
    print(f"       INCONCLUSIVE. Stimulus n FIXED at held={held} in advance; abstention at this n IS the result.")
    print(f"   (3) replication: L{deep} trajectory-dependence + L{deep} bias-organization, on this 3rd split.")
    print("   The 5d second-factor partition is a fresh hypothesis — NOT tested here.")
    print("-" * 78)

    cities = list(LAT); srng = np.random.default_rng(split_seed); srng.shuffle(cities)
    eval_pairs = close_pairs(cities[:held])
    print(f"  fresh split {split_seed}, held={held}: {len(eval_pairs)} eval pairs ({2 * len(eval_pairs)} stimuli), "
          f"{len(close_pairs(cities[held:]))} train pairs ({len(cities[held:])} train cities)")

    per = {}
    for s in seeds:
        print(f"\n--- seed {s} (fresh trajectory, split {split_seed}, held {held}) ---")
        model, tok2 = load_gemma()
        dxy = dxy_vec(model, x_id, y_id)
        trace = []
        step = train_to_window(model, tok2, eval_pairs, seed=s, split_seed=split_seed, held=held, trace=trace)
        if step is None:
            continue
        b, stg = classify_bias(trace, step)
        stim = stimuli(tok2, eval_pairs, shared)
        X, lab, _ = capture_all(model, stim, dxy, list(layers))
        per[s] = {"step": step, "bias": b, **{L: (diff_means(X[L], lab), X[L], lab) for L in layers}}
        print(f"    window@{step}  bias={'tool_x' if b > 0 else 'tool_y'}  "
              + "  ".join(f"||v@L{L}||={np.linalg.norm(per[s][L][0]):.0f}" for L in layers))

    reached = list(per)
    if reached:
        out = os.path.join(os.path.dirname(__file__), "results")
        os.makedirs(out, exist_ok=True)
        blob = {"seeds": np.array(reached), "split_seed": split_seed, "held": held, "layers": np.array(layers),
                "bias": np.array([per[s]["bias"] for s in reached]),
                "steps": np.array([per[s]["step"] for s in reached])}
        for s in reached:
            for L in layers:
                blob[f"s{s}_L{L}_X"] = per[s][L][1]; blob[f"s{s}_L{L}_lab"] = per[s][L][2]
        np.savez(os.path.join(out, "decompose.npz"), **blob)
        print(f"\n  [persisted per-stimulus residuals -> {os.path.join(out, 'decompose.npz')}]")

    nx = sum(1 for s in reached if per[s]["bias"] > 0); ny = len(reached) - nx
    print("\n" + "=" * 78)
    print(f"REACHED window: {len(reached)}/{len(seeds)}   bias split: {nx} tool_x / {ny} tool_y")
    if len(reached) < 4 or nx < 2 or ny < 2:
        print("Too few trajectories or degenerate bias split (<2 in a group) — INCONCLUSIVE.")
        print("=" * 78); return
    bias = {s: per[s]["bias"] for s in reached}

    # (2) L19 resolution + (3) L30 trajectory-dep replication
    print(f"\n  --- (2)+(3) trajectory-dependence at L{mid} (steering layer) and L{deep} (deep) ---")
    for L, tag in ((mid, "L%d steering" % mid), (deep, "L%d deep" % deep)):
        r = assess_layer({s: per[s][L] for s in reached}, n_iter=n_iter, seed0=9000)
        print(f"  L{L}: self-reliability median={r['within_med']:.3f} floor={r['floor']:+.3f} "
              f"({'OK' if r['floor_ok'] else 'COLLAPSED'})  -> {r['status']}"
              + (f"  [outliers {r['outliers']}]" if r['status'] == 'PATH_DEPENDENT' else ''))

    # (3) L30 bias-organization replication
    rb = bias_permutation_test({s: per[s][deep][0] for s in reached}, bias, n_perm=n_perm, seed=7000)
    if not rb.get("degenerate"):
        print(f"\n  --- (3) bias-organization at L{deep} (3rd-split replication of 5d) ---")
        print(f"  within-bias cos={rb['within']:+.3f}  cross-bias cos={rb['cross']:+.3f}  "
              f"perm p={rb['p']:.4f}  -> {'bias-organized' if rb['pass_bias'] else 'NOT bias-organized'}")

    # (1) THE TERMINAL question — shared bias-invariant axis at L30?
    rr = assess_residual_shared({s: per[s][deep] for s in reached}, bias, n_iter=n_iter, seed0=9000)
    print(f"\n  === (1) TERMINAL: shared bias-invariant result axis at L{deep}? ===")
    print(f"  residual self-reliability median={rr['within_med']:.3f}  split-half floor={rr['floor']:+.3f} "
          f"({'OK' if rr['floor_ok'] else 'COLLAPSED'})")
    print(f"  cross-trajectory residual cosine (median) = {rr['cross_med']:+.3f}   vs floor {rr['floor']:+.3f}")
    print("\n" + "=" * 78)
    if rr["status"] == "SHARED":
        print(f"TERMINAL = SHARED: after removing the bias axis, a shared bias-invariant 'result' direction")
        print(f"   REMAINS at L{deep} (cross {rr['cross_med']:+.2f} ≥ floor {rr['floor']:+.2f}) — a genuine shared")
        print("   compositional component under the bias signature. (Confirm on a further split before claiming.)")
    elif rr["status"] == "NO_SHARED":
        print(f"TERMINAL = NO SHARED AXIS: residuals are reliable (floor {rr['floor']:+.2f}) but DON'T align")
        print(f"   across trajectories (cross {rr['cross_med']:+.2f} < floor) — the deep contrast is bias signature")
        print("   + PATH-SPECIFIC residual, no shared compositional 'result' axis. The arc's terminal answer.")
    else:
        print(f"TERMINAL = INCONCLUSIVE: the residual floor collapsed ({rr['floor']:+.2f}) — residuals too")
        print("   unreliable to test even at this n. Reported, not papered over.")
    print("=" * 78)


# ================================ THE DECIDER (window adapter) ====================================
def run_decider(model, tok, eval_pairs, shared, x_id, y_id, dxy, *, window_step=25):
    inner = _gemma_inner(model); nL = len(inner.layers)
    print("\n" + "=" * 78)
    print(f"DECIDER (locked rule = peak separability): train to the slot-symmetric window then steer")
    print("=" * 78)
    steer_step = train_to_window(model, tok, eval_pairs)
    if steer_step is None:
        return None

    # --- fit/test split of eval pairs; v fit on fit-split, E measured on test-split ----------------
    fit_pairs, test_pairs = split_pairs(eval_pairs)
    layers = list(range(nL))
    fit_stim = stimuli(tok, fit_pairs, shared)
    test_stim = stimuli(tok, test_pairs, shared)

    # --- pre-chosen layer L: peak fit-split separability, earliest on ties -------------------------
    Xfit, labfit, _ = capture_all(model, fit_stim, dxy, layers)
    seps = np.array([separability(Xfit[L], labfit) for L in layers])
    L = int(np.argmax(seps))
    print(f"\n  fit-split separability by layer (peak picks L): max={seps.max():.2f} @ L{L}")
    print("   " + " ".join(f"{s:.1f}" for s in seps))

    v_raw = diff_means(Xfit[L], labfit)                          # the result direction @ L
    vnorm = float(np.linalg.norm(v_raw))
    print(f"  decode direction v @L{L}: ||v_raw||={vnorm:.3f}  (the natural injection unit)")

    # --- the test: E(v) vs norm-matched random null on the HELD-OUT test stimuli, at k=1 ----------
    print(f"\n  steering on {len(test_stim)} held-out stimuli (k=1 -> inject ±v_raw):")
    Ev, vp, vm = effect(model, test_stim, dxy, L, v_raw)
    sign_ok = (vp > vm) and (Ev > 0)
    print(f"  E(v) = {Ev:+.3f}   (+arm m̄={vp:+.3f}, -arm m̄={vm:+.3f}; sign-consistent={sign_ok})")

    null = []
    for s in range(60):
        d = np.random.default_rng(2000 + s).standard_normal(len(v_raw))
        d = vnorm * d / np.linalg.norm(d)                        # norm-matched: ||d||=||v_raw||
        null.append(effect(model, test_stim, dxy, L, d)[0])
    null = np.array(null)
    beats = bool(Ev > null.max())
    z = (Ev - null.mean()) / (null.std() + 1e-9)
    pct = float((null < Ev).mean() * 100)
    print(f"  null (60 norm-matched random dirs): mean={null.mean():+.3f} std={null.std():.3f} "
          f"max={null.max():+.3f} min={null.min():+.3f}")
    print(f"  E(v) percentile vs null = {pct:.1f}%   z={z:+.2f}   beats-max={beats}")

    print("\n  k-sweep (descriptive; verdict is k=1 above):")
    for k in (0.5, 1.0, 2.0):
        Ek, pk, mk = effect(model, test_stim, dxy, L, k * v_raw)
        print(f"    k={k}: E={Ek:+.3f}  (+arm {pk:+.3f}, -arm {mk:+.3f})")

    # --- ROBUSTNESS (descriptive, does NOT change the locked L{L} verdict): is the dissociation -----
    #     universal across depth, or an artifact of testing at the near-output peak-separability layer?
    #     Guards against a FALSE NEGATIVE (L32 has little propagation room to the readout).
    print("\n  layer-sweep robustness — E(v_L) at every layer (v_L = decode dir @ that layer):")
    EL = []
    for Lk in layers:
        vL = diff_means(Xfit[Lk], labfit)
        EL.append(effect(model, test_stim, dxy, Lk, vL)[0])
    EL = np.array(EL)
    print("   " + " ".join(f"{e:+.2f}" for e in EL))
    # null-test the 3 layers with the largest TOWARD-x effect — if none beats its null, FAIL is robust
    cand = list(np.argsort(EL)[::-1][:3])
    print(f"  null-testing the 3 most-causal-looking layers {cand} (60 norm-matched dirs each):")
    any_beats = False
    for Lk in cand:
        vL = diff_means(Xfit[Lk], labfit); nL2 = float(np.linalg.norm(vL))
        nl = np.array([effect(model, test_stim, dxy, Lk,
                              (lambda d: nL2 * d / np.linalg.norm(d))(
                                  np.random.default_rng(7000 + Lk * 97 + s).standard_normal(len(vL))))[0]
                       for s in range(60)])
        beats_k = bool(EL[Lk] > nl.max())
        any_beats = any_beats or beats_k
        pctk = float((nl < EL[Lk]).mean() * 100)
        print(f"    L{Lk:>2}: E={EL[Lk]:+.3f}  null[mean={nl.mean():+.3f} std={nl.std():.3f} "
              f"max={nl.max():+.3f}]  pct={pctk:.0f}%  beats-max={beats_k}")
    print(f"  -> ANY layer's decode beats its norm-matched null: {any_beats}  "
          f"({'dissociation is NOT universal — re-examine' if any_beats else 'dissociation holds at every depth — FAIL is robust'})")

    print("\n" + "=" * 78)
    PASS = sign_ok and beats
    if PASS:
        print("VERDICT: PASS -- E(v) is sign-consistent AND beats the norm-matched random null.")
        print("  => the route is causally wired to the represented result direction:")
        print("     COMPOSITIONAL ROUTING EXISTS (transiently) at 4B on the 15-35 window.")
    else:
        why = []
        if not sign_ok: why.append("not sign-consistent")
        if not beats: why.append(f"does not beat the random null ({pct:.0f}th pct)")
        print(f"VERDICT: FAIL ({'; '.join(why)}).")
        print("  => the decode is operand-reading, not a causally-read result:")
        print("     EVEN THE 15-35 WINDOW IS OPERAND-READING.")
    print("=" * 78)
    return PASS


def main():
    run = "--run-decider" in sys.argv
    confirm = "--confirm" in sys.argv
    rep = "--replicate" in sys.argv
    td = "--trajectory-dep" in sys.argv
    bs = "--bias-stratified" in sys.argv
    dc = "--decompose" in sys.argv
    print("Loading google/gemma-3-4b-it via MLX …")
    model, tok = load_gemma()
    shared, x_id, y_id = name_tokens(tok)
    dxy = dxy_vec(model, x_id, y_id)

    # eval pairs = exp5's held-out-city close pairs, reconstructed with the same seeds
    cities = list(LAT); srng = np.random.default_rng(7); srng.shuffle(cities)
    eval_pairs = close_pairs(cities[:16])
    erng = np.random.default_rng(0)
    if len(eval_pairs) > 22:
        eval_pairs = [eval_pairs[i] for i in erng.permutation(len(eval_pairs))[:22]]
    print(f"eval close pairs: {len(eval_pairs)} (from 16 disjoint cities)")

    ok = validate(model, tok, eval_pairs, shared, x_id, y_id, dxy)
    if not ok:
        print("\nValidation failed -> NOT running the decider. Fix the injection forward first.")
        sys.exit(1)
    if not run and not confirm and not rep and not td and not bs and not dc:
        print("\nValidation PASSED. Re-run with --run-decider (locked rule), --confirm (held-out),"
              " --replicate (fresh-seed hardening + dissociation), --trajectory-dep"
              " (is the represented result direction path-invariant?), --bias-stratified"
              " (does the deep axis encode the slot-bias path? — fresh split), or --decompose"
              " (terminal: shared bias-invariant axis? + L19 resolution — 3rd split, hi-SNR).")
        return
    if run:
        run_decider(model, tok, eval_pairs, shared, x_id, y_id, dxy)
    if confirm:
        run_confirmation(model, tok, eval_pairs, shared, x_id, y_id, dxy)
    if rep:
        replicate(tok, eval_pairs, shared, x_id, y_id)
    if td:
        trajectory_dep(tok, eval_pairs, shared, x_id, y_id)
    if bs:
        bias_stratified(tok, shared, x_id, y_id)
    if dc:
        decompose(tok, shared, x_id, y_id)


if __name__ == "__main__":
    main()
