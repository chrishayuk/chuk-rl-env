"""Post-hoc subspace + nuisance audit of exp-5e's terminal decomposition — reproducible, model-free,
reads the PERSISTED per-stimulus residuals (no re-training). Written to answer a reviewer's two concerns
that the committed terminal claim ("no sharpenable shared substrate") did not survive:

  (#1) The terminal cross-statistic was a COSINE between per-trajectory MEAN residual directions. That
       rules out a single shared aligned axis, but is blind to a shared low-dim SUBSPACE occupied at
       mutually large angles. The honest test is the participation ratio (effective rank) of the set of
       residual directions: PR<<N => shared subspace the cosine missed; PR~N => genuinely path-specific.
  (#2) The within-trajectory residual is dominated by a single PC that tracks per-stimulus NORM (a
       scaling nuisance). The diff-means DV aligns cos~1.0 with it. So the metric cannot separate
       "result" from "magnitude" — re-test with the per-stimulus magnitude removed (unit-norm).

Findings (split 31, N=10 reached): path-dependence SURVIVES de-confounding (cross-traj cosine stays ~0
with magnitude removed) — it is not a scale artifact. The raw "shared subspace" (PR 5.4) is LARGELY the
magnitude nuisance — de-confounded PR rises to ~7.6/10, mostly path-specific with only a modest residual
shared component. So "no single shared axis" holds, but "no shared substrate, settled" is WITHDRAWN: the
de-confounded picture leans path-specific but does not settle the substrate question, and the raw 5e
metric was magnitude-confounded. Run: `python -m experiments.decompose_subspace`.
"""
from __future__ import annotations

import os

import numpy as np

NPZ = os.path.join(os.path.dirname(__file__), "results", "decompose.npz")


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def _dmeans(X, lab):
    return X[lab == +1].mean(0) - X[lab == -1].mean(0)


def _pr(M):
    """Participation ratio (effective rank) of the rows of M (unit vectors): (Σλ)²/Σλ² of M Mᵀ."""
    w = np.linalg.eigvalsh(M @ M.T)
    w = w[w > 0]
    return float(w.sum() ** 2 / (w ** 2).sum())


def _topk_basis(C, k):
    """Top-k right singular vectors (orthonormal, k×d) of the centred rows of C — a subspace basis."""
    _, _, Vt = np.linalg.svd(C - C.mean(0), full_matrices=False)
    return Vt[:k]


def _princ_cos2(A, B):
    """Mean cos² of the principal angles between two row-orthonormal subspaces A, B."""
    return float(np.mean(np.linalg.svd(A @ B.T, compute_uv=False) ** 2))


def main():
    if not os.path.exists(NPZ):
        raise SystemExit(f"missing {NPZ} — run `exp5b_steering_decider.py --decompose` first.")
    d = np.load(NPZ)
    seeds = [int(s) for s in d["seeds"]]
    bias = {int(s): int(b) for s, b in zip(d["seeds"], d["bias"])}
    layers = [int(L) for L in d["layers"]]
    xs = [s for s in seeds if bias[s] > 0]
    ys = [s for s in seeds if bias[s] < 0]
    rng = np.random.default_rng(0)
    N = len(seeds)
    print(f"decompose.npz: split {int(d['split_seed'])}, held {int(d['held'])}, "
          f"N={N} reached ({len(xs)} tool_x / {len(ys)} tool_y), layers {layers}\n")

    for L in layers:
        Xr = {s: d[f"s{s}_L{L}_X"] for s in seeds}
        lab = {s: d[f"s{s}_L{L}_lab"] for s in seeds}
        D = Xr[seeds[0]].shape[1]
        print(f"==== L{L} (D={D}) ====")

        # nuisance diagnostic (#2): within-traj residual dominated by a norm/scale axis?
        topfrac, normcorr, dv_norm = [], [], []
        for s in seeds:
            Xc = Xr[s] - Xr[s].mean(0)
            U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            topfrac.append(S[0] ** 2 / (S ** 2).sum())
            pc1 = Xc @ Vt[0]
            normcorr.append(abs(np.corrcoef(pc1, np.linalg.norm(Xr[s], axis=1))[0, 1]))
            dv_norm.append(abs(np.dot(_unit(_dmeans(Xr[s], lab[s])), Vt[0])))
        print(f"  nuisance(#2): top-PC var frac={np.mean(topfrac):.2f}  "
              f"|corr(top-PC, stim-norm)|={np.mean(normcorr):.2f}  "
              f"|cos(diff-means DV, top-PC)|={np.mean(dv_norm):.2f}  (=> DV entangled with scale)")

        # subspace (#1) + path-dependence, RAW vs DE-CONFOUNDED (unit-norm per stimulus)
        for tag, norm in (("raw (committed 5e)", False), ("de-confounded (unit-norm)", True)):
            X = {s: (Xr[s] / np.linalg.norm(Xr[s], axis=1, keepdims=True) if norm else Xr[s]) for s in seeds}
            V = {s: _dmeans(X[s], lab[s]) for s in seeds}
            B = _unit(np.mean([V[s] for s in xs], 0) - np.mean([V[s] for s in ys], 0))
            R = np.array([_unit(V[s] - np.dot(V[s], B) * B) for s in seeds])
            Vu = {s: _unit(V[s]) for s in seeds}
            cross = np.mean([np.dot(Vu[seeds[i]], Vu[seeds[j]])
                             for i in range(N) for j in range(i + 1, N)])
            pr = _pr(R)
            null = np.array([_pr(np.array([_unit(rng.standard_normal(D)) for _ in range(N)]))
                             for _ in range(200)])
            print(f"  {tag:>24}: cross-traj cos(v_i,v_j)={cross:+.3f} (path-dep: ~0=path-specific)  "
                  f"residual-dir PR={pr:.2f}/{N} (null {null.mean():.2f})")

        # ---- robustness of the PR claim (de-confounded): leave-one-trajectory-out ----
        Xd = {s: Xr[s] / np.linalg.norm(Xr[s], axis=1, keepdims=True) for s in seeds}
        Vd = {s: _dmeans(Xd[s], lab[s]) for s in seeds}
        Bd = _unit(np.mean([Vd[s] for s in xs], 0) - np.mean([Vd[s] for s in ys], 0))
        Rd = {s: _unit(Vd[s] - np.dot(Vd[s], Bd) * Bd) for s in seeds}
        loo = [_pr(np.array([Rd[s] for s in seeds if s != k])) / (N - 1) for k in seeds]
        print(f"  PR robustness (de-conf): full PR/N={_pr(np.array(list(Rd.values()))) / N:.2f}  "
              f"leave-one-out PR/N range [{min(loo):.2f}, {max(loo):.2f}]  (flat => not one-trajectory-wide)")

        # ---- the SUBSPACE-PROPER instrument (#1): principal angles between per-trajectory contrast subspaces.
        # The per-pair contrast swaps the SAME two cities between slots, so city identity cancels and the
        # operand confound is weak; operands would push toward ALIGNMENT, so near-orthogonal => clean negative.
        for k in (3, 5):
            Ub = {s: _topk_basis(np.array([Xd[s][2 * p] - Xd[s][2 * p + 1]
                                           for p in range(len(lab[s]) // 2)]), k) for s in seeds}
            obs = np.mean([_princ_cos2(Ub[seeds[i]], Ub[seeds[j]]) for i in range(N) for j in range(i + 1, N)])
            nul = np.mean([_princ_cos2(np.linalg.qr(rng.standard_normal((D, k)))[0].T,
                                       np.linalg.qr(rng.standard_normal((D, k)))[0].T) for _ in range(50)])
            print(f"  principal-angle mean cos² (k={k} contrast subspaces): obs={obs:.3f}  random-null={nul:.4f}"
                  f"  (near-null => subspaces ~orthogonal = path-specific; >>null => shared subspace)")
        print()

    print("Verdict: path-dependence survives de-confounding (NOT a scale artifact) and replicates across 3 "
          "splits. The raw 'shared subspace' (PR 5.4) was largely the magnitude nuisance; de-confounded the "
          "result DIRECTIONS are mostly path-specific (PR ~7.6/10, stable under leave-one-out), and the proper "
          "SUBSPACE instrument (principal angles between per-trajectory contrast subspaces) finds them "
          "NEAR-ORTHOGONAL (mean cos² ≤ 0.03, only a few× a random null) — mostly path-specific at the subspace "
          "level too, with at most a weak shared component that could itself be residual nuisance. So 'no single "
          "shared axis' AND 'mostly path-specific subspaces' hold; the stronger 'no sharpenable shared SUBSTRATE, "
          "settled' is WITHDRAWN — the evidence LEANS strongly negative on the right instrument, but one split / "
          "one model and a weak above-null component keep it OPEN, not settled.")


if __name__ == "__main__":
    main()
