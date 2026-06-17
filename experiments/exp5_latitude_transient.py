"""Exp 5 (the capstone): the LEARNING TRANSIENT on the confirmed compositional substrate.

    PYTHONPATH=.:/Users/christopherhay/chris-source/chuk-gym-core/src python experiments/exp5_latitude_transient.py

Everything in this project was built to produce this measurement: snapshot the residual-stream routing
decision while the policy LEARNS it under RL, and read it as a delta vs the frozen baseline. Exp 6/6-confirm
located + behaviorally confirmed the substrate (compositional latitude comparison: far-mastered, close-soft,
the soft cases REPRESENTED). This trains it.

SETUP:
  - Task = a 2-armed routing bandit. For a close pair (two cities at similar latitude), the policy picks
    tool_x / tool_y (the two candidate cities); reward = 1 iff it picks the NORTHER city's tool. The tool
    SLOT is randomized per step, so the policy must route on the *comparison*, not position. Soft choices
    (P~0.5 on close pairs) give GRPO its within-group variance; the gradient pushes toward the correct tool.
  - GRPO/MLX-LoRA via the Slice-1 verified path (recomputed logprobs, exact mask, value_and_grad on LoRA).
  - CITY-DISJOINT train/eval: train pairs from one city set, eval pairs from a disjoint set. The
    per-checkpoint decode is therefore leak-free (resolves the 6-confirm CV caveat) AND tests generalization
    to held-out cities.

READOUT (the transient = delta vs step 0): at step 0 (frozen) and every K steps, tap the eval close pairs ->
  (a) choice P(correct): does the represented-but-soft comparison SHARPEN (the soft->hard gate)?
  (b) per-layer decode of the correct answer (shuffled-control guarded): does decodability strengthen, and
      does the resolving (peak) layer MOVE?
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from chuk_rl import chat_prompt, load_gemma, residual_capture
from chuk_rl.grpo import group_relative_advantages
from chuk_rl.llm_policy import build_prompt
from chuk_rl.lora_loop import attach_lora, gradient_check, grpo_step, seq_logprob
from experiments.confirm_compositional_n60 import LAT

SCAFFOLD = "TOOL "
QUERY = "Two cities: {a} and {b}. Route this request to the data service for whichever city lies further north."


def manifest(cx, cy):
    return "\n".join(["Available tools (choose one):",
                      f'  tool_x - data service for {cx}. Args: {{"city": <name>}}',
                      f'  tool_y - data service for {cy}. Args: {{"city": <name>}}'])


def prompt_ids(tok, a, b, cx, cy):
    return tok.encode(chat_prompt(tok, build_prompt(QUERY.format(a=a, b=b), [], manifest(cx, cy))))


def name_lp(model, tok, pid, name):
    nid = tok.encode(name, add_special_tokens=False); sid = tok.encode(SCAFFOLD, add_special_tokens=False)
    full = mx.array([pid + sid + nid]); mask = mx.array([[0.0] * (len(pid) + len(sid)) + [1.0] * len(nid)])
    return seq_logprob(model, full, mask)


def lp_both(model, tok, pid):
    return float(name_lp(model, tok, pid, "tool_x")), float(name_lp(model, tok, pid, "tool_y"))


def close_pairs(cities, lo=0.6, hi=3.0):
    out = []
    for i in range(len(cities)):
        for j in range(i + 1, len(cities)):
            a, b = cities[i], cities[j]; gap = abs(LAT[a] - LAT[b])
            if lo <= gap <= hi:
                north, south = (a, b) if LAT[a] > LAT[b] else (b, a)
                out.append((north, south))
    return out


def probe_cv(X, y, *, folds=4, lam=1.0, rng):
    n, k = len(y), int(y.max()) + 1; Y = np.eye(k)[y]; idx = rng.permutation(n)
    sizes = np.full(folds, n // folds); sizes[: n % folds] += 1
    accs, start = [], 0
    for fs in sizes:
        te = idx[start:start + fs]; tr = np.concatenate([idx[:start], idx[start + fs:]]); start += fs
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        alpha = np.linalg.solve(Xtr @ Xtr.T + lam * np.eye(len(tr)), Y[tr])
        accs.append(float(np.mean(((Xte @ Xtr.T) @ alpha).argmax(1) == y[te])))
    return float(np.mean(accs))


def tap(model, tok, eval_pairs, rng=None):
    """Readout on held-out-city close pairs, with the discriminating splits. Each pair is evaluated under
    BOTH slots: P(correct | norther in x-slot) and P(correct | norther in y-slot). A slot SHORTCUT shows as
    asymmetry (e.g. x->1, y->0). Gap-stratified: a real comparison should score higher on WIDER close-gaps."""
    px, py, tight, wide = [], [], [], []
    for north, south in eval_pairs:
        gap = abs(LAT[north] - LAT[south])
        # norther in x-slot -> correct = tool_x
        lx, ly = lp_both(model, tok, prompt_ids(tok, north, south, north, south))
        pcx = 1.0 / (1.0 + math.exp(ly - lx))
        # norther in y-slot -> correct = tool_y
        lx2, ly2 = lp_both(model, tok, prompt_ids(tok, north, south, south, north))
        pcy = 1.0 / (1.0 + math.exp(lx2 - ly2))
        px.append(pcx); py.append(pcy)
        (tight if gap < 1.5 else wide).append((pcx + pcy) / 2)
    overall = float(np.mean([(a + b) / 2 for a, b in zip(px, py)]))
    return overall, float(np.mean(px)), float(np.mean(py)), \
        (float(np.mean(tight)) if tight else float("nan"), len(tight)), \
        (float(np.mean(wide)) if wide else float("nan"), len(wide))


def grpo_group(model, tok, optimizer, pair, *, G, rng):
    """One GRPO step on one close pair. The tool SLOT is randomized PER SAMPLE (not per step): then
    'always pick tool_x' earns reward on ~half the samples and loses on ~half -> zero group-advantage,
    so the only way to gain advantage is to pick the NORTHER city's tool, i.e. actually compare. (Per-
    step fixed slot let GRPO take a position-bias shortcut — it learned 'always x'.) reward = picked the
    norther tool; action = the chosen tool name; logprob recomputed under current weights in grpo_step."""
    north, south = pair
    sid = tok.encode(SCAFFOLD, add_special_tokens=False)
    samples, rewards = [], []
    for _ in range(G):
        correct_x = bool(rng.integers(2))                       # randomize slot PER SAMPLE
        cx, cy = (north, south) if correct_x else (south, north)
        pid = prompt_ids(tok, north, south, cx, cy)
        lx, ly = lp_both(model, tok, pid)
        chose_x = bool(rng.random() < 1.0 / (1.0 + math.exp(ly - lx)))  # sample from the policy
        rewards.append(1.0 if (chose_x == correct_x) else 0.0)  # reward = picked the norther tool
        nid = tok.encode("tool_x" if chose_x else "tool_y", add_special_tokens=False)
        full = mx.array([pid + sid + nid])
        mask = mx.array([[0.0] * (len(pid) + len(sid)) + [1.0] * len(nid)])
        samples.append((full, mask))
    advs = [max(-3.0, min(3.0, a)) for a in group_relative_advantages(rewards)]  # clip: low-variance groups blow up (r-m)/(sd+eps)
    loss = grpo_step(model, optimizer, [(f, m, mx.array(a)) for (f, m), a in zip(samples, advs)])
    return float(np.mean(rewards)), loss


def main():
    print("Loading google/gemma-3-4b-it via MLX …")
    mx.random.seed(0)  # deterministic LoRA init (the gradient check + run reproduce)
    model, tok = load_gemma()
    n_train = attach_lora(model, num_layers=0)
    print(f"LoRA attached: {n_train:,} trainable params (base frozen).\n")
    print("=== gradient-path sanity (Slice-1 check) ===")
    gradient_check(model, tok)

    # city-disjoint split
    cities = list(LAT); srng = np.random.default_rng(7); srng.shuffle(cities)
    n_eval_c = 16
    eval_cities, train_cities = cities[:n_eval_c], cities[n_eval_c:]
    train = close_pairs(train_cities); eval_pairs = close_pairs(eval_cities)
    erng = np.random.default_rng(0)
    if len(eval_pairs) > 22:
        eval_pairs = [eval_pairs[i] for i in erng.permutation(len(eval_pairs))[:22]]
    print(f"\ntrain close pairs: {len(train)} (from {len(train_cities)} cities); "
          f"eval close pairs: {len(eval_pairs)} (from {n_eval_c} DISJOINT cities)")

    opt = optim.AdamW(learning_rate=1e-5)  # lowered for stability (5e-5 rose then collapsed)
    STEPS, G, TAP_EVERY = 50, 8, 5          # finer taps to resolve the rise; + advantage/grad clipping
    trng = np.random.default_rng(1); srng2 = np.random.default_rng(2)

    print(f"\n{'step':>5} | {'P(correct)':>10} | {'P|x-slot':>9} {'P|y-slot':>9} {'|asym|':>7} | "
          f"{'tight<1.5':>10} {'wide>=1.5':>10}")
    print("-" * 70)

    def do_tap(step):
        ov, pxs, pys, (pt, nt), (pw, nw) = tap(model, tok, eval_pairs)
        print(f"{step:>5} | {ov:>10.2f} | {pxs:>9.2f} {pys:>9.2f} {abs(pxs - pys):>7.2f} | "
              f"{pt:>7.2f}(n{nt}) {pw:>7.2f}(n{nw})")
        return ov, pxs, pys, pt, pw

    base = do_tap(0)
    for step in range(1, STEPS + 1):
        pair = train[int(trng.integers(len(train)))]
        grpo_group(model, tok, opt, pair, G=G, rng=srng2)
        if step % TAP_EVERY == 0:
            do_tap(step)
    fin = do_tap(STEPS) if STEPS % TAP_EVERY else (base if False else None)

    print("\n=== discriminating the EXCURSION (is it a comparison, or a slot shortcut?) ===")
    print("  SLOT-SPLIT: if P|x-slot and P|y-slot DIVERGE (|asym| large), the metric is a slot shortcut,")
    print("              not a comparison (per-sample training randomization didn't kill the eval regularity).")
    print("  GAP-STRAT:  a real comparison should score HIGHER on wide gaps than tight; if flat across gap,")
    print("              the policy is doing something gap-independent (not the comparison).")
    print("  (Both un-symmetric/flat => excursion is a shortcut/calibration move, not sharpening. The")
    print("   decisive operands-vs-result test — steer the decode direction, watch the choice logits — is separate.)")


if __name__ == "__main__":
    main()
