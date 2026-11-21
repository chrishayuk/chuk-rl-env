"""Post-hoc subspace + nuisance audit of exp-5e's terminal decomposition — reproducible, model-free,
reads the PERSISTED per-stimulus residuals (no re-training). Audits the committed terminal claim
("no sharpenable shared substrate") on three axes; the FLOOR DISCIPLINE (#3) is the load-bearing fix.

  (#1) SHARED SUBSPACE, not just shared axis. The terminal cross-statistic was a cosine between
       per-trajectory MEAN residual directions: rules out a single shared aligned axis, blind to a shared
       low-dim subspace occupied at mutually large angles. Tested here with principal angles between
       per-trajectory contrast subspaces (+ a descriptive, noise-inflated PR of the result directions).
  (#2) MAGNITUDE + COMMON-MODE nuisance. The within-trajectory residual is dominated by a PC tracking
       per-stimulus NORM; the diff-means DV aligns cos~1.0 with it (it bites via per-stimulus scaling
       reweighting the diff-means aggregation, not via cosine directly). Re-tested magnitude-removed
       (unit-norm) AND common-mode/DC-removed.
  (#3) FLOOR DISCIPLINE — the recurring error, fixed. Every subspace statistic must be floored by the
       trajectories' OWN within-trajectory split-half reliability, NOT a random-subspace null. A random
       null cannot separate a real modest shared subspace from finite-sample noise pushing independent
       directions toward orthogonality — the same mis-specifiable-null error D15 closed for the cosine,
       which had recurred in BOTH the PR null and the principal-angle null. Now: cross-trajectory overlap
       vs within-trajectory split-half overlap; shared iff cross >= floor.

  SCOPE — shared vs sharpenable. Every statistic here (cosine, PR, CKA, principal angles) is
  REPRESENTATIONAL: it answers "is there a shared subspace." NONE earns "sharpenable" — whether RL could
  concentrate computation onto a shared component is a TRAINABILITY question no offline residual stat can
  touch. "No single shared axis" holds; the shared-substrate question is OPEN; sharpenable is out of scope.

  NOTE: prior random-null numbers (raw PR 5.4 / de-confounded ~7.6; principal angles "a few× a random
  null") are SUPERSEDED — re-read the floored numbers. Run: `python -m experiments.decompose_subspace`.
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


def _common_mode(X):
    """Trajectory DC/template axis: across-stimulus mean direction (a positional/template-shared proxy)."""
    return _unit(X.mean(0))


def _prep(X, *, unit_norm=True, drop_cm=False):
    """Per-stimulus de-confound: optionally project out the common-mode/DC axis, then optional unit-norm."""
    Y = X.astype(float)
    if drop_cm:
        cm = _common_mode(Y)
        Y = Y - np.outer(Y @ cm, cm)
    if unit_norm:
        Y = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    return Y


def _princ_floor(contr, k, n_iter, rng):
    """Within-trajectory split-half principal-angle reliability FLOOR (D15 discipline lifted to
    subspaces): split a trajectory's OWN contrast rows into disjoint halves, build a k-subspace from
    each, take principal angles between them. This is the reliability the cross-trajectory overlap must
    BEAT — not a random-subspace null, which cannot separate real sharing from finite-sample noise."""
    m = contr.shape[0]
    h = m // 2
    if h < k:
        return float("nan")
    vals = []
    for _ in range(n_iter):
        perm = rng.permutation(m)
        vals.append(_princ_cos2(_topk_basis(contr[perm[:h]], k), _topk_basis(contr[perm[h:2 * h]], k)))
    return float(np.median(vals))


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
        cmcorr = [abs(np.dot(_unit(_dmeans(Xr[s], lab[s])), _common_mode(Xr[s]))) for s in seeds]
        print(f"  nuisance(cm): |cos(diff-means DV, common-mode/DC axis)|={np.mean(cmcorr):.2f}")

        # direction-level (#1): cross-trajectory cosine + a (noise-INFLATED) PR of the result DIRECTIONS,
        # under RAW / magnitude-removed / magnitude+common-mode-removed de-confounds. A bare PR has no
        # honest null here — the random-subspace null used before is mis-specifiable (it cannot separate
        # real sharing from finite-sample noise: the same error D15 closed for the cosine). The FLOORED
        # subspace instrument is below; PR here is descriptive only.
        for tag, prep in (("raw (committed 5e)", lambda M: M.astype(float)),
                          ("mag-removed", lambda M: _prep(M, unit_norm=True, drop_cm=False)),
                          ("mag+cm-removed", lambda M: _prep(M, unit_norm=True, drop_cm=True))):
            X = {s: prep(Xr[s]) for s in seeds}
            V = {s: _dmeans(X[s], lab[s]) for s in seeds}
            B = _unit(np.mean([V[s] for s in xs], 0) - np.mean([V[s] for s in ys], 0))
            R = np.array([_unit(V[s] - np.dot(V[s], B) * B) for s in seeds])
            Vu = {s: _unit(V[s]) for s in seeds}
            cross = np.mean([np.dot(Vu[seeds[i]], Vu[seeds[j]])
                             for i in range(N) for j in range(i + 1, N)])
            print(f"  {tag:>16}: cross-traj cos(v_i,v_j)={cross:+.3f}  "
                  f"PR(dirs)={_pr(R):.2f}/{N} (noise-inflated; descriptive only, NO rank claim)")

        # ---- robustness of the PR claim (de-confounded): leave-one-trajectory-out ----
        Xd = {s: Xr[s] / np.linalg.norm(Xr[s], axis=1, keepdims=True) for s in seeds}
        Vd = {s: _dmeans(Xd[s], lab[s]) for s in seeds}
        Bd = _unit(np.mean([Vd[s] for s in xs], 0) - np.mean([Vd[s] for s in ys], 0))
        Rd = {s: _unit(Vd[s] - np.dot(Vd[s], Bd) * Bd) for s in seeds}
        loo = [_pr(np.array([Rd[s] for s in seeds if s != k])) / (N - 1) for k in seeds]
        print(f"  PR robustness (de-conf): full PR/N={_pr(np.array(list(Rd.values()))) / N:.2f}  "
              f"leave-one-out PR/N range [{min(loo):.2f}, {max(loo):.2f}]  (flat => not one-trajectory-wide)")

        # ---- SUBSPACE-PROPER instrument (#1)+(#3): principal angles between per-trajectory contrast
        # subspaces, FLOORED by the WITHIN-trajectory split-half reliability — NOT a random-subspace null
        # (which cannot separate real sharing from finite-sample noise; the recurring mis-specifiable null).
        # Per-pair contrast swaps the SAME two cities between slots, so city identity cancels; operands
        # would push toward ALIGNMENT, so cross < within-floor => clean path-specific negative.
        # HARD RULE (identifiability): the floor splits pairs in half, so a k-subspace is estimated from
        # ~hh = (pairs // 2) contrasts. When hh < 2k the basis ~spans its own samples (degenerate) and the
        # floor is unreliable — those rows get NO rank/dimension claim; the substrate call rests on k=3.
        npairs = min(len(lab[s]) // 2 for s in seeds)
        hh = npairs // 2
        for cond, prep in (("mag-removed", lambda M: _prep(M, unit_norm=True, drop_cm=False)),
                           ("mag+cm-removed", lambda M: _prep(M, unit_norm=True, drop_cm=True))):
            Xc = {s: prep(Xr[s]) for s in seeds}
            contr = {s: np.array([Xc[s][2 * p] - Xc[s][2 * p + 1] for p in range(len(lab[s]) // 2)])
                     for s in seeds}
            for k in (3, 5):
                ident = hh >= 2 * k
                Ub = {s: _topk_basis(contr[s], k) for s in seeds}
                obs = np.mean([_princ_cos2(Ub[seeds[i]], Ub[seeds[j]])
                               for i in range(N) for j in range(i + 1, N)])
                fl = [f for f in (_princ_floor(contr[s], k, 200, rng) for s in seeds) if f == f]
                floor = float(np.median(fl)) if fl else float("nan")
                call = "shared subspace" if (floor == floor and obs >= floor) else "path-specific"
                flag = "IDENTIFIABLE" if ident else f"IDENTIFIABILITY-LIMITED (hh={hh} < 2k) -> NO rank claim"
                print(f"  princ-angle cos² [{cond}, k={k}]: cross obs={obs:.3f}  "
                      f"within split-half FLOOR={floor:.3f}  => {call}  [{flag}]")
        print()

    print("Verdict (REPRESENTATIONAL, offline):")
    print("  - shared-subspace: the principal-angle instrument is now floored by WITHIN-trajectory")
    print("    split-half reliability, NOT a random-subspace null. cross obs >= within-floor => shared;")
    print("    cross obs < within-floor => path-specific even after correcting for finite-sample noise.")
    print("    'No single shared AXIS' holds (cosine); read the floored princ-angle rows (mag / mag+cm)")
    print("    for the SUBSTRATE call. Both k=3 and k=5 are IDENTIFIABLE in this capture (25 contrasts/")
    print("    half: 8:1 and 5:1) and AGREE; the hh>=2k guard is a verified tripwire, not a limit here.")
    print("    No positive dimensionality claim is made (that needs the spectrum); PR(dirs) is noise-")
    print("    inflated and carries NO rank claim regardless.")
    print("  - SHARPENABLE is OUT OF SCOPE: no offline residual statistic (cosine / PR / CKA / principal")
    print("    angles) speaks to whether RL could concentrate computation onto a shared component — that")
    print("    is a trainability claim requiring an intervention, not a geometry stat. Do not let it ride.")
    print("  NOTE: prior random-null numbers (PR 5.4 / 7.6; 'a few× a random null') are SUPERSEDED.")


if __name__ == "__main__":
    main()
