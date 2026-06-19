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
def train_to_window(model, tok, eval_pairs):
    """Replicate exp5's loop EXACTLY (seeds + pre-loop gradient_check) and stop at the first slot-
    symmetric checkpoint in [15,35] (|asym|<0.10, P>0.90). Returns that step, or None if absent."""
    mx.random.seed(0)
    attach_lora(model, num_layers=0)
    print("  (reproducing exp5: pre-loop gradient_check perturbs the LoRA before step 1)")
    gradient_check(model, tok)                              # exp5 does this; it takes an optimizer step
    opt = optim.AdamW(learning_rate=1e-5)
    cities = list(LAT); srng = np.random.default_rng(7); srng.shuffle(cities)
    train = close_pairs(cities[16:])
    trng = np.random.default_rng(1); srng2 = np.random.default_rng(2)
    G = 8

    def report(step):
        ov, pxs, pys, *_ = tap(model, tok, eval_pairs)
        a = abs(pxs - pys)
        sym = (step >= 15) and (a < 0.10) and (ov > 0.90)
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
def run_confirmation(model, tok, eval_pairs, shared, x_id, y_id, dxy):
    """The corrected, held-out decider. The peak-SEPARABILITY rule (run_decider) picks a near-output
    layer that is causally inert; the robustness sweep showed the causal effect lives mid-stack. This
    removes the post-hoc layer choice: SELECT the layer by fit-split causal effect, render the VERDICT
    (E vs norm-matched null) on a DISJOINT test split. Selection never sees test outcomes."""
    nL = len(_gemma_inner(model).layers)
    print("\n" + "=" * 78)
    print("CONFIRMATION (corrected rule): layer SELECTED on fit-split causal effect, VERDICT on test")
    print("=" * 78)
    steer_step = train_to_window(model, tok, eval_pairs)
    if steer_step is None:
        return None
    fit_pairs, test_pairs = split_pairs(eval_pairs)
    layers = list(range(nL))
    fit_stim = stimuli(tok, fit_pairs, shared)
    test_stim = stimuli(tok, test_pairs, shared)
    Xfit, labfit, _ = capture_all(model, fit_stim, dxy, layers)

    # SELECT layer on FIT data only: argmax fit-split causal effect of the fit-derived direction
    Efit = np.array([effect(model, fit_stim, dxy, L, diff_means(Xfit[L], labfit))[0] for L in layers])
    Lstar = int(np.argmax(Efit))
    print(f"\n  fit-split causal effect E_fit(v_L) by layer (selection; test never consulted):")
    print("   " + " ".join(f"{e:+.2f}" for e in Efit))
    print(f"  -> selected L*={Lstar} (fit-split peak causal effect E_fit={Efit[Lstar]:+.3f})")

    vstar = diff_means(Xfit[Lstar], labfit)                 # fit-derived direction
    Et, vp, vm, null = null_test(model, test_stim, dxy, Lstar, vstar, n=60, seed0=5000)
    sign_ok = (vp > vm) and (Et > 0)
    beats = bool(Et > null.max())
    pct = float((null < Et).mean() * 100)
    z = (Et - null.mean()) / (null.std() + 1e-9)
    print(f"\n  VERDICT on held-out test stimuli, at fit-selected L*={Lstar}:")
    print(f"  E(v) = {Et:+.3f}   (+arm m̄={vp:+.3f}, -arm m̄={vm:+.3f}; sign-consistent={sign_ok})")
    print(f"  null (60 norm-matched random): mean={null.mean():+.3f} std={null.std():.3f} "
          f"max={null.max():+.3f}")
    print(f"  E(v) percentile={pct:.0f}%  z={z:+.2f}  beats-max={beats}")

    print("\n" + "=" * 78)
    PASS = sign_ok and beats
    if PASS:
        print("VERDICT: PASS (clean, held-out) -- fit-selected layer's decode direction beats the")
        print("  norm-matched random null on disjoint test stimuli, sign-consistent.")
        print("  => COMPOSITIONAL ROUTING EXISTS (transiently) at 4B: the route is causally wired to")
        print(f"     the represented comparison-result direction at mid-stack (L*={Lstar}).")
    else:
        print(f"VERDICT: FAIL (clean, held-out) -- the mid-stack effect did NOT survive the fit/test")
        print("  split. The post-hoc sweep was a selection artifact; operand-reading stands.")
    print("=" * 78)
    return PASS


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
    erng = np.random.default_rng(11); idx = erng.permutation(len(eval_pairs))
    fit_pairs = [eval_pairs[i] for i in idx[: len(idx) // 2]]
    test_pairs = [eval_pairs[i] for i in idx[len(idx) // 2:]]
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
    if not run and not confirm:
        print("\nValidation PASSED. Re-run with --run-decider (locked rule) or --confirm (held-out).")
        return
    if run:
        run_decider(model, tok, eval_pairs, shared, x_id, y_id, dxy)
    if confirm:
        run_confirmation(model, tok, eval_pairs, shared, x_id, y_id, dxy)


if __name__ == "__main__":
    main()
