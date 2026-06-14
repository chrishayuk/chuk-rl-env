"""Experiment 2: which NAMED features carry the tool decision, and where (localization).

    PYTHONPATH=.:<gym>/src <chuk-larql-venv>/bin/python experiments/zone_map_tool_decision.py

Experiment 1 (the linear probe) confirmed tool identity is linearly decodable but couldn't
localize — a fresh probe reads the surface text, which separates the three domains from layer 0.
This reads the model's OWN curated features instead: project each tool's decision-point residual
through the vindex gate vectors (`gates[L] @ r`, the FFN feature pre-activations), keep only the
LABELED features, and find which named features fire *differentially* for one tool vs the others,
at which layer. Robust to the surface confound because we're reading the model's interpretable
feature basis, not training on surface text.

Verified: on "The capital of France is", L24_F4538='capital' is the top-firing feature.

Vindex: gates from gemma3-4b-q4k-v2.vindex (gate_proj rows, f16), labels from
gemma3-4b-v2.vindex/feature_labels.json (L{L}_F{f} -> token). Both index gate_proj rows, so
they align across vindexes of the same model.
"""

from __future__ import annotations

import asyncio
import json

import numpy as np

from chuk_fleet_envs import GeocoderEnv, PhysicsEnv, SolverEnv
from chuk_rl import capture_decision_residuals, load_gemma

GATES_V = "/Users/christopherhay/chris-source/larql/output/gemma3-4b-q4k-v2.vindex"
LABELS_V = "/Users/christopherhay/chris-source/larql/output/gemma3-4b-v2.vindex"


class GateProjector:
    def __init__(self, gates_vindex: str, labels_vindex: str):
        cfg = json.load(open(f"{gates_vindex}/index.json"))
        self.hidden = cfg["hidden_size"]
        self._info = {l["layer"]: l for l in cfg["layers"]}
        self._mm = np.memmap(f"{gates_vindex}/gate_vectors.bin", dtype=np.float16, mode="r")
        self.labels = json.load(open(f"{labels_vindex}/feature_labels.json"))

    def gates(self, L: int) -> np.ndarray:
        i = self._info[L]
        off, n = i["offset"] // 2, i["num_features"]
        return np.asarray(self._mm[off:off + n * self.hidden], dtype=np.float32).reshape(n, self.hidden)

    def label(self, L: int, f: int) -> str | None:
        return self.labels.get(f"L{L}_F{int(f)}")


GEO_PLACES = ["Colchester, Essex", "Maldon, Essex", "Harwich, Essex", "Ipswich, Suffolk",
              "Sudbury, Suffolk", "Clacton-on-Sea, Essex"]
N = 6


async def mean_residuals(model, tok) -> dict[str, dict[int, np.ndarray]]:
    """Mean decision-point residual per tool, per layer."""
    async def avg(envs_seeds):
        acc = None
        for env, seed in envs_seeds:
            r = await capture_decision_residuals(model, tok, env, seed=seed)
            acc = {L: (r[L] if acc is None else acc[L] + r[L]) for L in r} if acc else {L: r[L] for L in r}
        return {L: acc[L] / len(envs_seeds) for L in acc}

    return {
        "geocode": await avg([(GeocoderEnv(gazetteer={p: (0.0, 0.0)}), 0) for p in GEO_PLACES]),
        "pendulum_period": await avg([(PhysicsEnv(), 1000 + s) for s in range(N)]),
        "solve_assignment": await avg([(SolverEnv(), 2000 + s) for s in range(N)]),
    }


async def main() -> None:
    print("Loading vindex gates + labels, and the model …")
    proj = GateProjector(GATES_V, LABELS_V)
    print(f"  {len(proj.labels)} labeled features")
    model, tok = load_gemma()
    means = await mean_residuals(model, tok)
    tools = list(means)
    layers = sorted(means[tools[0]])

    # per layer, per tool: differential named features (one tool's gate score minus mean of others)
    found: list[tuple[float, str, int, str]] = []  # (gap, tool, layer, label)
    for L in layers:
        G = proj.gates(L)
        score = {t: G @ means[t][L] for t in tools}
        for t in tools:
            others = np.mean([score[o] for o in tools if o != t], axis=0)
            diff = score[t] - others
            for f in np.argsort(-diff)[:40]:
                lab = proj.label(L, int(f))
                if lab:
                    found.append((float(diff[f]), t, L, lab))

    print("\nNamed features that fire DIFFERENTIALLY for one tool's decision vs the others:\n")
    for t in tools:
        rows = sorted([x for x in found if x[1] == t], key=lambda x: -x[0])[:6]
        print(f"  [{t}]")
        for gap, _, L, lab in rows:
            print(f"      L{L:<2} gap={gap:>8.0f}  feature='{lab}'")

    # localization: where do the strong tool-distinguishing named features sit?
    strong = [x for x in found if x[0] > np.percentile([f[0] for f in found], 90)]
    by_layer = np.array([L for _, _, L, _ in strong])
    print(f"\nLocalization: the strongest tool-distinguishing NAMED features concentrate around "
          f"layers {int(np.percentile(by_layer, 25))}–{int(np.percentile(by_layer, 75))} "
          f"(median L{int(np.median(by_layer))}). Pre-registered band: L21–L29.")
    print("Reading named features (not a fresh probe) sidesteps the surface confound: these are "
          "the model's own labeled directions, differential by tool.")


if __name__ == "__main__":
    asyncio.run(main())
