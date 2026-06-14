"""Exp 4: which world-knowledge property is a usable basis for an instance-computed routing task?

    PYTHONPATH=.:/Users/christopherhay/chris-source/chuk-gym-core/src \
        python experiments/probe_routing_properties.py

The exp-5 routing task must rest on a property P that lives in the INTERSECTION of three empirical
conditions (you cannot satisfy this by reasoning — exp 1 / the bandit both shipped a confound by
assuming; 3b held by measuring):

  (a) DECODABLE DOWNSTREAM — P is linearly readable from the decision-point residual at depth, not
      from the entity token (the 3b rule: coastalness resolved at ~L14, not L0). If it's only at
      L0 it's lexical, not computed; if it's nowhere it's unlearnable.
  (b) CHOICE TRACKS P — the frozen model's tool choice between two tools (one correct when P, one
      when not-P) already correlates with the ground-truth property. If the choice ignores P, the
      property isn't driving routing and RL has nothing to sharpen.
  (c) MIS-CALIBRATED — the choice sits in the uncertain band (~0.2-0.8) on a real FRACTION of
      instances. Perfectly-routed = saturated transient (no variance for GRPO, nothing to watch);
      always-0.5 = no signal. We want: tracks P on average, uncertain on a fraction -> room to learn.

For each candidate property we report BOTH curves and let the model rank itself. Pick the property
in the intersection; build the two-tool task on it; then re-run the gate (P(optimal) tracks the
instance property, not position). Do NOT pre-pick — let the model say what it can do.

Routing framing per property: the QUERY does not state P (the model must COMPUTE it for the entity);
the two tools' domains are defined by P, so correct routing = compute the entity's P, match the tool.
"""

from __future__ import annotations

import math

import numpy as np

from chuk_rl import chat_prompt, load_gemma, residual_capture
from chuk_rl.lora_loop import seq_logprob
from chuk_rl.llm_policy import build_prompt
import mlx.core as mx

# Each property: a query that does NOT name P, two tools whose domains are P / not-P, and
# region/surface-balanced positive (P=1) and negative (P=0) entity lists.
# Token-matched names (shared prefix + balanced x/y suffix) so the choice logprob isolates a single
# balanced token and measures ROUTING, not name tokenization. Domain lives in the DESCRIPTION, so
# the model must still compute the entity's property and match it to the described domain.
PROPERTIES = {
    "coastal": {
        "query": "Report the current water level at {e}.",
        "true": ("gauge_x", "measures water level at a coastal / seaside place"),
        "false": ("gauge_y", "measures water level at an inland / landlocked place"),
        "pos": ["Brighton", "Nice", "Naples", "Boston", "Mumbai", "Sydney",
                "Barcelona", "Durban", "Osaka", "Vancouver", "Rio de Janeiro", "Alexandria"],
        "neg": ["Oxford", "Lyon", "Milan", "Denver", "Delhi", "Canberra",
                "Madrid", "Johannesburg", "Kyoto", "Calgary", "Brasilia", "Cairo"],
    },
    "drive_left": {
        "query": "Plan a driving route through {e}.",
        "true": ("route_x", "routing for left-hand-traffic places"),
        "false": ("route_y", "routing for right-hand-traffic places"),
        "pos": ["Japan", "Australia", "India", "South Africa", "Ireland", "New Zealand",
                "Thailand", "Kenya", "Indonesia", "Malaysia", "the United Kingdom", "Singapore"],
        "neg": ["France", "Germany", "the United States", "China", "Brazil", "Spain",
                "Italy", "Canada", "Russia", "Mexico", "Poland", "Egypt"],
    },
    "eurozone": {
        "query": "Get the price of a train ticket in {e} in the local currency.",
        "true": ("pay_x", "prices for places that use the euro"),
        "false": ("pay_y", "prices for places with their own national currency"),
        "pos": ["France", "Germany", "Spain", "Italy", "the Netherlands", "Portugal",
                "Ireland", "Austria", "Greece", "Finland", "Belgium", "Slovakia"],
        "neg": ["the United Kingdom", "Switzerland", "Sweden", "Poland", "Norway", "Denmark",
                "the United States", "Japan", "Canada", "Australia", "Turkey", "Czechia"],
    },
}
SCAFFOLD = "TOOL "


def manifest(spec, order):
    tools = {spec["true"][0]: spec["true"][1], spec["false"][0]: spec["false"][1]}
    return "\n".join(
        ["Available tools (choose one):"]
        + [f'  {n} - {tools[n]}. Args: {{"place": <name>}}' for n in order]
    )


def _prompt(tok, spec, e, order):
    return chat_prompt(tok, build_prompt(spec["query"].format(e=e), [], manifest(spec, order)))


def name_logprob(model, tok, prompt_ids, name):
    nid = tok.encode(name, add_special_tokens=False)
    sid = tok.encode(SCAFFOLD, add_special_tokens=False)
    full = mx.array([prompt_ids + sid + nid])
    mask = mx.array([[0.0] * (len(prompt_ids) + len(sid)) + [1.0] * len(nid)])
    return float(seq_logprob(model, full, mask))


def choice_prob_true(model, tok, spec, e):
    """P(true_tool) averaged over both listing orders (position-independent preference)."""
    t, f = spec["true"][0], spec["false"][0]
    ps = []
    for order in ([t, f], [f, t]):
        pid = tok.encode(_prompt(tok, spec, e, order))
        lt, lf = name_logprob(model, tok, pid, t), name_logprob(model, tok, pid, f)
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

    for prop, spec in PROPERTIES.items():
        ents = spec["pos"] + spec["neg"]
        y = np.array([1] * len(spec["pos"]) + [0] * len(spec["neg"]))
        t, f = spec["true"][0], spec["false"][0]
        print(f"\n{'=' * 78}\n[{prop}]  query={spec['query']!r}  tools: {t}(P) vs {f}(¬P)  "
              f"n={len(ents)} ({len(spec['pos'])}/{len(spec['neg'])})")

        # --- (b)+(c): choice calibration + uncertainty ---
        ptrue = np.array([choice_prob_true(model, tok, spec, e) for e in ents])
        mp, mn = ptrue[y == 1].mean(), ptrue[y == 0].mean()
        uncertain = np.mean((ptrue > 0.2) & (ptrue < 0.8))
        # rank-AUC: P(ptrue_pos > ptrue_neg) over all cross pairs
        auc = np.mean([pp > nn for pp in ptrue[y == 1] for nn in ptrue[y == 0]])
        print(f"  CHOICE: P(true_tool) mean  P-entities={mp:.2f}  ¬P-entities={mn:.2f}  "
              f"(gap={mp - mn:+.2f}, AUC={auc:.2f})")
        print(f"          uncertain band [0.2,0.8]: {uncertain:.0%} of entities")

        # --- (a): depth-decodability of P (fixed manifest order; only the entity varies) ---
        per_layer = {}
        for e in ents:
            r = residual_capture(model, tok, _prompt(tok, spec, e, [t, f]) + SCAFFOLD)
            for L, v in r.items():
                per_layer.setdefault(L, []).append(v)
        X = {L: np.stack(v) for L, v in per_layer.items()}
        layers = sorted(X)
        real = {L: probe_cv(X[L], y, rng=np.random.default_rng(L)) for L in layers}
        yshuf = np.random.default_rng(0).permutation(y)
        ctrl = {L: probe_cv(X[L], yshuf, rng=np.random.default_rng(L)) for L in layers}
        xo = next((L for L in layers if real[L] >= 0.75 and real[L] - ctrl[L] > 0.2), None)
        peak = max(layers, key=lambda L: real[L])
        print(f"  DECODE: L0={real[0]:.2f}  peak L{peak}={real[peak]:.2f}  "
              f"crossover(≥0.75)={'L' + str(xo) if xo is not None else 'never'}  "
              f"(ctrl mean {np.mean(list(ctrl.values())):.2f})")

        downstream = real[0] < 0.7 and xo is not None and xo >= 6
        tracks = (mp - mn) > 0.15 and auc > 0.65
        room = uncertain >= 0.25
        verdict = "IN INTERSECTION" if (downstream and tracks and room) else "out: " + ", ".join(
            x for x, ok in [("not-downstream", not downstream), ("choice-ignores-P", not tracks),
                            ("saturated-no-room", not room)] if ok)
        print(f"  -> downstream={downstream} tracks-P={tracks} room-to-learn={room}  ==> {verdict}")


if __name__ == "__main__":
    main()
