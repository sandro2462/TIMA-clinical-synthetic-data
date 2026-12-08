"""Shared helpers for investigations C, D and H (TIMA computational validation, 6 Dec 2026).
Read-only access to /path/to/researcher_home/TIMA_NEJMAI. Nothing is written into the project tree.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ROOT = Path("/path/to/researcher_home/TIMA_NEJMAI")
VAL = Path("/path/to/researcher_home/TIMA_NEJMAI_COMPUTATIONAL_VALIDATION")
SEEDS = [20261113, 20261114, 20261115, 20261116, 20261117]
ARMS = ["M0", "M0-filt", "M1"]
MODELS = ["LR", "XGB", "RF"]
PHASES = {"6c": "fase6c", "6c-S": "fase6cs"}
MARGIN = -0.03
B = 2000


def pred(phase, arm, mo, seed=None):
    P = ROOT / "04_predizione" / PHASES[phase]
    d = P / "TRTR" / "-" / "reale" if arm == "TRTR" else P / "TSTR" / arm / f"s{seed}_5x"
    return pd.read_csv(d / f"pred_{mo}.csv").sort_values("PAZ_ID").reset_index(drop=True)


def load_phase(phase):
    """Returns y (n,), ids (n,), centre (n,), dict PR[(arm, model, seed)] -> p (n,)."""
    t = pred(phase, "TRTR", "LR")
    y, ids = t.y.to_numpy(), t.PAZ_ID.to_numpy()
    PR = {}
    for a in ARMS:
        for mo in MODELS:
            for s in SEEDS:
                d = pred(phase, a, mo, s)
                assert (d.PAZ_ID.to_numpy() == ids).all() and (d.y.to_numpy() == y).all()
                PR[(a, mo, s)] = d.p.to_numpy()
    for mo in MODELS:
        d = pred(phase, "TRTR", mo)
        assert (d.PAZ_ID.to_numpy() == ids).all()
        PR[("TRTR", mo, None)] = d.p.to_numpy()
    sp = pd.read_csv(ROOT / "02_generazione/fase6c/preparazione/split_pazienti.csv").set_index("PAZ_ID")
    cen = sp.loc[ids, "CENTRO"].astype(str).str.strip().to_numpy()
    return y, ids, cen, PR


def auc(y, p):
    """Mann-Whitney AUC via mid-ranks."""
    r = rankdata(p)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def wauc(y, p, W):
    """AUC for each row of the weight (count) matrix W (B x n), exact Mann-Whitney with mid-rank ties.
    A bootstrap sample with duplicates equals count weights, so this reproduces roc_auc_score(y[b], p[b])."""
    W = np.atleast_2d(W).astype(float)
    o = np.argsort(p, kind="mergesort")
    ps, ys, Ws = p[o], y[o], W[:, o]
    # tie groups
    g = np.r_[0, np.cumsum(ps[1:] != ps[:-1])]
    G = g[-1] + 1
    starts = np.r_[0, np.where(np.diff(g))[0] + 1]
    Wneg = Ws * (ys == 0)
    Wpos = Ws * (ys == 1)
    negG = np.add.reduceat(Wneg, starts, axis=1)          # B x G
    posG = np.add.reduceat(Wpos, starts, axis=1)
    cum_excl = np.cumsum(negG, axis=1) - negG
    num = (posG * (cum_excl + 0.5 * negG)).sum(axis=1)
    den = Wpos.sum(1) * Wneg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def strat_counts(rng, strata, B=B):
    """Count matrix (B x n): resample with replacement within each stratum (array of labels)."""
    n = len(strata)
    W = np.zeros((B, n))
    for s in pd.unique(strata):
        ii = np.where(strata == s)[0]
        draw = rng.choice(ii, (B, len(ii)))
        for b in range(B):
            W[b] += np.bincount(draw[b], minlength=n)
    return W


def original_boot_counts(y, B=B, seed=20261113):
    """Exactly the draw of fase6c_report.py: list of index arrays, converted to counts."""
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    W = np.zeros((B, len(y)))
    for b in range(B):
        idx = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
        W[b] = np.bincount(idx, minlength=len(y))
    return W


def fast_delong(y, p1, p2):
    pos = y == 1
    m, n = int(pos.sum()), int((~pos).sum())
    aucs, v10, v01 = [], [], []
    for p in (p1, p2):
        x, yy = p[pos], p[~pos]
        tz = rankdata(np.concatenate([x, yy]))
        tx, ty = rankdata(x), rankdata(yy)
        aucs.append((tz[:m].sum() / m - (m + 1) / 2) / n)
        v10.append((tz[:m] - tx) / n)
        v01.append(1 - (tz[m:] - ty) / m)
    S = np.cov(np.vstack(v10)) / m + np.cov(np.vstack(v01)) / n
    d = aucs[0] - aucs[1]
    se = np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    return d, se, 2 * norm.sf(abs(d) / se)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calib(y, p):
    """Same algorithm as fase6c_report.calib: intercept with offset (slope fixed at 1), then slope from logistic recalibration."""
    o, a = logit(p), 0.0
    for _ in range(100):
        q = 1 / (1 + np.exp(-(a + o))); s = np.sum(y - q) / np.sum(q * (1 - q)); a += s
        if abs(s) < 1e-10:
            break
    X = np.column_stack([np.ones(len(p)), o]); b = np.zeros(2)
    for _ in range(100):
        q = 1 / (1 + np.exp(-X @ b)); H = X.T @ (X * (q * (1 - q))[:, None])
        s = np.linalg.solve(H + 1e-12 * np.eye(2), X.T @ (y - q)); b += s
        if np.abs(s).max() < 1e-10:
            break
    return a, b[1]


def net_benefit(y, p, thr):
    n = len(y)
    return np.array([np.sum((p >= t) & (y == 1)) / n - np.sum((p >= t) & (y == 0)) / n * t / (1 - t) for t in thr])


def manifest(letter_dir, rows):
    """Append rows (list of dicts) to MANIFEST.csv in results/<letter_dir>/."""
    d = VAL / "results" / letter_dir
    d.mkdir(parents=True, exist_ok=True)
    f = d / "MANIFEST.csv"
    new = pd.DataFrame(rows)
    if f.exists():
        old = pd.read_csv(f)
        old = old[~old.output.isin(new.output)]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(f, index=False)
