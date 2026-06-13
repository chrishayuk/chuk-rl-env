"""The first residual-stream readout (half B): does the stream represent the tool decision?

    PYTHONPATH=.:<gym>/src <chuk-larql-venv>/bin/python instrument_demo.py

Runs the instrumented MLX forward (lifted from larql-knowledge probe_mlx) on the *decision
prompt* of pinned rollouts across the three envs — the same local Gemma-3-4b-it the policy
uses (half A). Then asks the question the whole stack exists for: by what depth does the
residual stream separate "this task needs geocode" from "needs pendulum_period" from "needs
solve_assignment"?

The control is the point: two geocoder tasks (different places, same tool) should stay CLOSE,
while geocoder-vs-physics-vs-solver (different tools) should DIVERGE with depth. If across-tool
distance > within-tool distance and grows through the layers, the residual stream is
representing the tool decision — and that's a readout, not an assertion.

This is the D10 analysis tap: a deterministic forward on a pinned decision point, off the
gradient path.
"""

from __future__ import annotations

import asyncio

import numpy as np

from chuk_fleet_envs import GeocoderEnv, PhysicsEnv, SolverEnv
from chuk_rl import capture_decision_residuals, load_gemma


def _cos_dist(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


async def main() -> None:
    print("Loading google/gemma-3-4b-it via MLX …")
    model, tok = load_gemma()

    # decision-point residuals for pinned rollouts (deterministic reset + greedy forward)
    geo_a = await capture_decision_residuals(model, tok, GeocoderEnv(), seed=42)
    geo_b = await capture_decision_residuals(model, tok, GeocoderEnv(), seed=7)   # same tool, diff place
    phys = await capture_decision_residuals(model, tok, PhysicsEnv(), seed=42)
    solv = await capture_decision_residuals(model, tok, SolverEnv(), seed=42)

    layers = sorted(geo_a)
    print(f"\nResidual stream captured: {len(layers)} layers × {geo_a[0].shape[0]} dims.\n")
    print(f"{'layer':>5} | {'geoA·geoB':>10} (same tool, control) | {'geoA·phys':>9} {'geoA·solv':>9} (across tool)")
    print("-" * 64)
    for L in range(0, len(layers), 4):
        ctrl = _cos_dist(geo_a[L], geo_b[L])
        d_phys = _cos_dist(geo_a[L], phys[L])
        d_solv = _cos_dist(geo_a[L], solv[L])
        flag = "  ← across > within" if (d_phys > ctrl and d_solv > ctrl) else ""
        print(f"{L:>5} | {ctrl:>10.3f}                  | {d_phys:>9.3f} {d_solv:>9.3f}{flag}")

    # summary: mean across-tool vs within-tool over the back half of the network
    back = layers[len(layers) // 2:]
    within = np.mean([_cos_dist(geo_a[L], geo_b[L]) for L in back])
    across = np.mean([(_cos_dist(geo_a[L], phys[L]) + _cos_dist(geo_a[L], solv[L])) / 2 for L in back])
    print(f"\nBack-half mean cosine distance — within-tool (control): {within:.3f}   "
          f"across-tool: {across:.3f}   ratio: {across / (within + 1e-9):.1f}×")
    print("If across-tool ≫ within-tool, the residual stream represents the tool decision — "
          "the first real readout from this loop. (D10 tap; deterministic forward → reproducible.)")


if __name__ == "__main__":
    asyncio.run(main())
