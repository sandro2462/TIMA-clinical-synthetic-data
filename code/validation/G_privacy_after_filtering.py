"""Investigation G: privacy after filtering (exploratory, under 00_VALIDATION_ANALYSIS_PLAN.md).

Phase-7 definitions are reused by import (fase7_job.gower, fase7_job.nndr; DCR, ratio of medians, 5th percentile,
NNDR, exact copies DCR < 1e-12, distance-based membership-inference AUC with members = training, non-members = test,
score = -distance to the closest synthetic record). A GPU implementation of the same Gower distance (one-hot matmul for
categorical mismatches, L1 on numerics pre-divided by the training range) is used for speed and is checked against
fase7_job.gower on every unit (max abs difference reported) and against stored phase-7 privacy.csv files.

Read-only on /path/to/researcher_home/TIMA_NEJMAI. Writes only aggregated CSVs to results/G_privacy/, figures to
diagnostic_figures/, logs to logs/.

Usage: python G_privacy_after_filtering.py [--quick]
"""
import os
import sys
import time
import json
from pathlib import Path

os.environ.setdefault("TIMA_THREADS", "4")
sys.path.insert(0, "/path/to/researcher_home/TIMA_NEJMAI/scripts")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import fase7_job as F7                       # gower, nndr (phase-7 definitions)
from tima_prep import COVID_NUM, GCUR_NUM, G_DERIVED, G_TECH
from fase6b_job import viol_matrix, REGOLE6B, DER_BASE
import fase6c_job as F6C                    # viol (rules A, G1-G14 as used by the 6c/6c-S filter)

PROJ = Path("/path/to/researcher_home/TIMA_NEJMAI")
GEN = PROJ / "02_generazione"
OUT = Path("/path/to/researcher_home/TIMA_NEJMAI_COMPUTATIONAL_VALIDATION")
RES = OUT / "results" / "G_privacy"
FIG = OUT / "diagnostic_figures"
LOG = OUT / "logs" / "G_privacy.log"
RES.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
LOG.parent.mkdir(parents=True, exist_ok=True)

SUBSAMPLE_SEED = 20261206                  # equal-size random subsamples: rng = default_rng(SUBSAMPLE_SEED + unit_no)
SEED6B, SEED4 = 20261110, 20261104
SEEDS6C = [20261113, 20261114, 20261115, 20261116, 20261117]
PHENO = ["IE_TRICUSPIDALE", "DIALISI", "TOSSICODIPENDENTE", "PREGRESSAPROTESI_DER", "Candida spp"]
QUICK = "--quick" in sys.argv
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(msg):
    s = f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {msg}"
    print(s, flush=True)
    with open(LOG, "a") as fh:
        fh.write(s + "\n")


# ------------------------------------------------------------------ Gower on GPU (same definition as fase7_job.gower)
def _cat_str(x, c):
    # exactly the string conversion used in fase7_job.gower
    return (pd.Series(x[c].to_numpy(), dtype=object).where(x[c].notna().to_numpy(), "__NA__").astype(str).to_numpy())


def encode(frames, T, cols, num):
    num_c = [c for c in cols if c in num]
    cat_c = [c for c in cols if c not in num]
    scale = {}
    for c in num_c:
        t = T[c].to_numpy(dtype=float)
        rng = t.max() - t.min()
        if rng > 0:
            scale[c] = rng
    vocab = {}
    for c in cat_c:
        vals = set()
        for x in frames:
            vals |= set(_cat_str(x, c))
        vocab[c] = {v: i for i, v in enumerate(sorted(vals))}
    V = sum(len(v) for v in vocab.values())
    enc = []
    for x in frames:
        if scale:
            a = np.column_stack([x[c].to_numpy(dtype=float) / scale[c] for c in scale])
            if np.isnan(a).any():
                raise ValueError("missing values in numeric columns")
        else:
            a = np.zeros((len(x), 0))
        oh = np.zeros((len(x), V))
        off = 0
        for c in cat_c:
            codes = np.array([vocab[c][v] for v in _cat_str(x, c)])
            oh[np.arange(len(x)), off + codes] = 1.0
            off += len(vocab[c])
        enc.append((torch.tensor(a, dtype=torch.float64, device=DEV), torch.tensor(oh, dtype=torch.float64, device=DEV)))
    return enc, len(cols), len(cat_c)


def gower_t(Ae, Be, ncol, ncat, topk=False):
    """Full distance matrix (numpy float64). If topk, also returns the two smallest distances per row."""
    (an, ao), (bn, bo) = Ae, Be
    nb = bo.shape[0]
    chunk = max(256, int(1.5e9 / (8 * 3 * max(nb, 1))))
    D = np.empty((ao.shape[0], nb))
    tk = np.empty((ao.shape[0], 2)) if topk else None
    for i in range(0, ao.shape[0], chunk):
        d = ncat - ao[i:i + chunk] @ bo.T
        if an.shape[1]:
            d = d + torch.cdist(an[i:i + chunk], bn, p=1)
        d = d / ncol
        if topk:
            tk[i:i + chunk] = torch.topk(d, 2, dim=1, largest=False).values.cpu().numpy()
        D[i:i + chunk] = d.cpu().numpy()
    return (D, tk) if topk else D


def check_vs_phase7(A, B, T, cols, num, n=150):
    """max |GPU Gower - fase7_job.gower| on the first n rows of A vs all of B."""
    a = A.iloc[:n].reset_index(drop=True)
    ref = F7.gower(a, B, T, cols, set(num))
    enc, ncol, ncat = encode([a, B], T, cols, set(num))
    return float(np.abs(gower_t(enc[0], enc[1], ncol, ncat) - ref).max())


# ------------------------------------------------------------------ metrics (phase-7 definitions)
def set_metrics(idx, d12, D_PT, D_TeP, ref, ref_nndr, ncol=None):
    d12s = d12[idx]
    dcr = d12s[:, 0]
    nn = np.where(d12s[:, 1] > 0, d12s[:, 0] / np.where(d12s[:, 1] > 0, d12s[:, 1], 1), 0)   # = fase7_job.nndr
    d_mem = D_PT[idx].min(axis=0)
    d_non = D_TeP[:, idx].min(axis=1)
    y = np.r_[np.ones(len(d_mem)), np.zeros(len(d_non))]
    rp1, rp5, rmed = np.percentile(ref, 1), np.percentile(ref, 5), np.median(ref)
    out = dict(n_syn=len(idx), DCR_syn_median=np.median(dcr), DCR_syn_p5=np.percentile(dcr, 5),
               DCR_syn_p1=np.percentile(dcr, 1), DCR_syn_min=dcr.min(),
               DCR_ref_median=rmed, DCR_ref_p5=rp5, DCR_ref_p1=rp1,
               ratio_medians=np.median(dcr) / rmed if rmed > 0 else np.nan,
               NNDR_syn_median=np.median(nn), NNDR_ref_median=np.median(ref_nndr),
               exact_copies=int((dcr < 1e-12).sum()),
               share_below_ref_p1=float((dcr < rp1).mean()), share_below_ref_p5=float((dcr < rp5).mean()),
               MIA_AUC=roc_auc_score(y, -np.r_[d_mem, d_non]),
               MIA_dist_members_median=np.median(d_mem), MIA_dist_nonmembers_median=np.median(d_non))
    if ncol:
        # near-copies: DCR below one column's worth of mismatch => identical on every categorical/binary column
        out["near_copies_lt_1col"] = int((dcr < 1.0 / ncol - 1e-12).sum())
        out["share_near_copies_lt_1col"] = float((dcr < 1.0 / ncol - 1e-12).mean())
        out["ref_near_copies_lt_1col"] = int((ref < 1.0 / ncol - 1e-12).sum())
    out["crit_a_copies"] = out["exact_copies"] > 0
    out["crit_b_p5"] = out["DCR_syn_p5"] < rp5
    out["crit_c_ratio"] = bool(out["ratio_medians"] < 0.8)
    return out


def prob_less(x, y):
    """P(X < Y) + 0.5 P(X = Y) (Mann-Whitney common-language effect size)."""
    from scipy.stats import mannwhitneyu
    if len(x) == 0 or len(y) == 0:
        return np.nan
    u = mannwhitneyu(y, x, alternative="two-sided").statistic      # counts pairs y > x
    return u / (len(x) * len(y))


def subsample(rng, idx, m):
    idx = np.asarray(idx)
    return idx if len(idx) <= m else np.sort(rng.choice(idx, m, replace=False))


QPROBS = [0.01, 0.05, 0.10, 0.25, 0.5, 0.75, 0.90]


def quantile_row(base, setname, dcr):
    r = dict(base, set=setname, n=len(dcr))
    for q in QPROBS:
        r[f"q{int(q*100):02d}"] = float(np.quantile(dcr, q)) if len(dcr) else np.nan
    return r


# ------------------------------------------------------------------ one unit
def analyse_unit(meta, T, Te, pools, sets, schemas, num, pheno_ok, rows, qrows, prows, pheno_pool, unit_no,
                 hist_pool):
    """pools: name -> DataFrame of synthetic rows (all columns). sets: list of (setname, poolname, idx).
    Rejected/accepted comparisons are added by the caller as normal sets."""
    for sch, cols in schemas.items():
        t0 = time.time()
        pnames = list(pools)
        frames = [T, Te] + [pools[p] for p in pnames]
        enc, ncol, ncat = encode(frames, T, cols, set(num))
        eT, eTe = enc[0], enc[1]
        Dref, dref12 = gower_t(eTe, eT, ncol, ncat, topk=True)
        ref = dref12[:, 0]
        ref_nndr = np.where(dref12[:, 1] > 0, dref12[:, 0] / np.where(dref12[:, 1] > 0, dref12[:, 1], 1), 0)
        cache = {}
        for k, p in enumerate(pnames):
            D_PT, d12 = gower_t(enc[2 + k], eT, ncol, ncat, topk=True)
            D_TeP = gower_t(eTe, enc[2 + k], ncol, ncat)
            cache[p] = (D_PT, d12, D_TeP)
        # check against the phase-7 CPU implementation on the first pool
        maxdiff = check_vs_phase7(pools[pnames[0]], T, T, cols, num, n=100)
        base = dict({k: v for k, v in meta.items() if not k.startswith('_')}, schema=sch, n_col=ncol, n_train=len(T), n_test=len(Te), gpu_vs_phase7_maxabs=maxdiff)
        qrows.append(quantile_row(base, "reference_test_to_train", ref))
        hist_pool.setdefault((meta["study"], sch, "reference"), []).append(ref)
        for setname, p, idx in sets:
            D_PT, d12, D_TeP = cache[p]
            m = set_metrics(idx, d12, D_PT, D_TeP, ref, ref_nndr, ncol)
            rows.append(dict(base, set=setname, **m))
            if not setname.endswith("_eq"):
                qrows.append(quantile_row(base, setname, d12[idx, 0]))
                hist_pool.setdefault((meta["study"], sch, setname), []).append(d12[idx, 0])
        # accepted vs rejected effect size (all records; DCR per record does not depend on sample size)
        for p_acc, p_rej, label in meta.get("_accrej", []):
            pa, ia = p_acc
            pr, ir = p_rej
            da, dr = cache[pa][1][ia, 0], cache[pr][1][ir, 0]
            rows.append(dict(base, set=f"{label}_P(acc<rej)", n_syn=len(da) + len(dr), P_acc_closer=prob_less(da, dr),
                             DCR_acc_median=np.median(da), DCR_rej_median=np.median(dr)))
        # rare phenotypes
        if pheno_ok:
            for setname, p, idx in sets:
                if setname not in meta["_pheno_sets"]:
                    continue
                D_PT, d12, D_TeP = cache[p]
                S = pools[p].iloc[idx]
                d_mem_all = D_PT[idx].min(axis=0)
                d_non_all = D_TeP[:, idx].min(axis=1)
                rp5 = np.percentile(ref, 5)
                for ph in PHENO:
                    sm = (pd.to_numeric(S[ph], errors="coerce") == 1).to_numpy()
                    trm = (T[ph] == 1).to_numpy()
                    tem = (Te[ph] == 1).to_numpy()
                    dsyn = d12[idx, 0][sm]
                    r = dict(base, set=setname, phenotype=ph, n_syn_total=len(idx), n_syn_pheno=int(sm.sum()),
                             n_train_pheno=int(trm.sum()), n_test_pheno=int(tem.sum()),
                             DCR_syn_pheno_median=np.median(dsyn) if sm.any() else np.nan,
                             DCR_ref_pheno_median=np.median(ref[tem]) if tem.any() else np.nan,
                             share_syn_pheno_below_ref_p5=float((dsyn < rp5).mean()) if sm.any() else np.nan,
                             exact_copies_pheno=int((dsyn < 1e-12).sum()),
                             near_copies_pheno=int((dsyn < 1.0 / ncol - 1e-12).sum()),
                             MIA_AUC_pheno=(roc_auc_score(np.r_[np.ones(trm.sum()), np.zeros(tem.sum())],
                                                          -np.r_[d_mem_all[trm], d_non_all[tem]])
                                            if trm.sum() > 0 and tem.sum() > 0 else np.nan))
                    prows.append(r)
                    key = (meta["study"], sch, setname, ph)
                    pp = pheno_pool.setdefault(key, dict(syn=[], ref=[], mem=[], non=[], rp5=[]))
                    pp["syn"].append(dsyn); pp["ref"].append(ref[tem]); pp["mem"].append(d_mem_all[trm])
                    pp["non"].append(d_non_all[tem]); pp["rp5"].append(np.full(sm.sum(), rp5))
        del cache
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        log(f"  {meta['study']} {meta['unit']} schema={sch} ncol={ncol} maxdiff={maxdiff:.2e} {time.time()-t0:.1f}s")


def same_rows(a, b):
    a = a.drop(columns="PAZ_ID").reset_index(drop=True)
    b = b.drop(columns="PAZ_ID").reset_index(drop=True)
    if a.shape != b.shape:
        return False
    return bool((a.astype(str).values == b.astype(str).values).all())


# ------------------------------------------------------------------ studies
def run_6b(rows, qrows, prows, pheno_pool, checks, hist_pool):
    splits = [(r, f) for r in range(1, 11) for f in range(1, 6)]
    if QUICK:
        splits = splits[:2]
    unit_no = 0
    for coorte, arm in [("covid", "G0n"), ("giroc", "G-base-TIMA")]:
        for r, f in splits:
            unit_no += 1
            rng = np.random.default_rng(SUBSAMPLE_SEED + unit_no)
            sch_real = "G0" if coorte == "covid" else "G-cur"
            fd = GEN / "dati_fold" / f"{coorte}_r{r}f{f}"
            train_full = pd.read_pickle(fd / f"train_{sch_real}.pkl").reset_index(drop=True)
            test_full = pd.read_pickle(fd / f"test_{sch_real}.pkl").reset_index(drop=True)
            n = len(train_full)
            gdir = GEN / "fase6b" / "CTGAN" / arm / f"r{r}f{f}_s{SEED6B}"
            s10 = pd.read_pickle(gdir / "syn_10x_nonfiltrato.pkl").reset_index(drop=True)
            V = viol_matrix(REGOLE6B[arm], s10, train_full)
            bad = V.any(axis=1).to_numpy()
            acc, rej = np.where(~bad)[0], np.where(bad)[0]
            idxF = acc[:5 * n]
            idxU = np.arange(min(5 * n, len(s10)))
            if coorte == "covid":
                filt = pd.read_pickle(GEN / "fase6b" / "CTGAN" / "G0n-filt" / f"r{r}f{f}_s{SEED6B}" / "syn_5x.pkl")
                unf = pd.read_pickle(gdir / "syn_5x.pkl")
                ok_u = same_rows(s10.iloc[idxU], unf)
            else:
                filt = pd.read_pickle(gdir / "syn_5x.pkl")
                ok_u = True                                           # no saved unfiltered 5x arm for G-base-TIMA
            ok_f = same_rows(s10.iloc[idxF], filt)
            dj = json.load(open(gdir / "done.json"))
            checks.append(dict(study="6b", cohort=coorte, arm=arm, unit=f"r{r}f{f}", n_train=n, n_10x=len(s10),
                               accepted_10x=len(acc), accepted_10x_done_json=dj["accettate_10x"],
                               n_filtered=len(idxF), filtered_rows_identical=ok_f, unfiltered_5x_identical=ok_u))
            pools = {"s10": s10}
            m = min(len(idxU), len(idxF))
            ma = min(len(acc), len(rej))
            sets = [("unfiltered_5x", "s10", idxU), ("filtered", "s10", idxF),
                    ("unfiltered_5x_eq", "s10", subsample(rng, idxU, m)), ("filtered_eq", "s10", subsample(rng, idxF, m)),
                    ("accepted_10x", "s10", acc), ("rejected_10x", "s10", rej),
                    ("accepted_10x_eq", "s10", subsample(rng, acc, ma)), ("rejected_10x_eq", "s10", subsample(rng, rej, ma))]
            if coorte == "covid":
                cols_all = [c for c in train_full.columns if c != "PAZ_ID"]
                schemas = {"a_all": cols_all}
                num = COVID_NUM
                T, Te = train_full, test_full
            else:
                T = train_full.drop(columns=G_TECH)
                Te = test_full.drop(columns=G_TECH)
                cols_all = [c for c in T.columns if c != "PAZ_ID"]
                schemas = {"b_noTECH": [c for c in cols_all if c not in G_DERIVED],
                           "base49": [c for c in cols_all if c not in DER_BASE]}
                num = GCUR_NUM
                # like-for-like anchors from phase 4 (seed 20261104, first 5n of syn_10x as in phase 7)
                for a4 in ["G-cur", "G-TIMA"]:
                    p4 = pd.read_pickle(GEN / "CTGAN" / a4 / f"r{r}f{f}_s{SEED4}" / "syn_10x.pkl").reset_index(drop=True)
                    pools[f"p4_{a4}"] = p4.iloc[:5 * n].drop(columns=[c for c in G_TECH if c in p4.columns])
                    sets.append((f"phase4_{a4}_5x", f"p4_{a4}", np.arange(5 * n)))
            meta = dict(study="6b_" + coorte, cohort=coorte, arm=arm, unit=f"r{r}f{f}", seed=SEED6B,
                        _accrej=[(("s10", acc), ("s10", rej), "10x")],
                        _pheno_sets=["unfiltered_5x", "filtered", "phase4_G-TIMA_5x", "phase4_G-cur_5x"])
            analyse_unit(meta, T, Te, pools, sets, schemas, num, coorte == "giroc", rows, qrows, prows, pheno_pool,
                         unit_no, hist_pool)


def run_6c(phase, rows, qrows, prows, pheno_pool, checks, hist_pool, shift_rows):
    dati = GEN / phase / "dati"
    dev = pd.read_pickle(dati / "sviluppo.pkl").reset_index(drop=True)
    te = pd.read_pickle(dati / "test.pkl").reset_index(drop=True)
    n = len(dev)
    cols_all = [c for c in dev.columns if c != "PAZ_ID"]
    schemas = {"base49": [c for c in cols_all if c not in DER_BASE],
               "b_noDERIVED": [c for c in cols_all if c not in G_DERIVED]}
    num = F6C.NUM
    # distribution-shift baseline: leave-one-out NN distance within development vs test-to-development
    for sch, cols in schemas.items():
        enc, ncol, ncat = encode([dev, te], dev, cols, set(num))
        Ddd = gower_t(enc[0], enc[0], ncol, ncat)
        np.fill_diagonal(Ddd, np.inf)
        loo = Ddd.min(axis=1)
        dte = gower_t(enc[1], enc[0], ncol, ncat).min(axis=1)
        shift_rows.append(dict(study=phase, schema=sch, n_dev=n, n_test=len(te),
                               dev_LOO_NN_median=np.median(loo), test_to_dev_NN_median=np.median(dte),
                               dev_LOO_exact_duplicates=int((loo < 1e-12).sum()),
                               test_exact_matches_in_dev=int((dte < 1e-12).sum()),
                               shift_baseline_AUC=roc_auc_score(np.r_[np.ones(n), np.zeros(len(te))], -np.r_[loo, dte])))
        del Ddd
    seeds = SEEDS6C[:1] if QUICK else SEEDS6C
    for k, seed in enumerate(seeds):
        rng = np.random.default_rng(SUBSAMPLE_SEED + 1000 + 100 * (phase == "fase6cs") + k)
        g = GEN / phase / "CTGAN"
        s10 = pd.read_pickle(g / "M0" / f"s{seed}" / "syn_10x_nonfiltrato.pkl").reset_index(drop=True)
        V = F6C.viol(s10, dev)
        bad = V.any(axis=1).to_numpy()
        acc, rej = np.where(~bad)[0], np.where(bad)[0]
        idxU, idxF = np.arange(5 * n), acc[:5 * n]
        ok_f = same_rows(s10.iloc[idxF], pd.read_pickle(g / "M0-filt" / f"s{seed}" / "syn_5x.pkl"))
        ok_u = same_rows(s10.iloc[idxU], pd.read_pickle(g / "M0" / f"s{seed}" / "syn_5x.pkl"))
        m1 = pd.read_pickle(g / "M1" / f"s{seed}" / "syn_5x.pkl").reset_index(drop=True)
        raw = pd.read_pickle(g / "M1" / f"s{seed}" / "estrazioni_nonfiltrate.pkl").reset_index(drop=True)
        Vr = F6C.viol(raw, dev)
        okr = ~Vr.any(axis=1).to_numpy()
        # M1 rejection-sampling draws: random 10n subsample of all draws (fixed seed)
        ridx = np.sort(rng.choice(len(raw), min(10 * n, len(raw)), replace=False))
        rawS = raw.iloc[ridx].reset_index(drop=True)
        racc, rrej = np.where(okr[ridx])[0], np.where(~okr[ridx])[0]
        dj = json.load(open(g / "M0" / f"s{seed}" / "done.json"))
        dm1 = json.load(open(g / "M1" / f"s{seed}" / "done.json"))
        checks.append(dict(study=phase, cohort="multicentre", arm="M0/M0-filt", unit=f"s{seed}", n_train=n,
                           n_10x=len(s10), accepted_10x=len(acc), accepted_10x_done_json=dj["accettate_10x"],
                           n_filtered=len(idxF), filtered_rows_identical=ok_f, unfiltered_5x_identical=ok_u,
                           M1_draws=len(raw), M1_draws_accepted=int(okr.sum()), M1_accepted_done_json=dm1["accettati"]))
        m = min(len(idxU), len(idxF), len(m1))
        ma = min(len(acc), len(rej))
        mr = min(len(racc), len(rrej))
        pools = {"s10": s10, "m1": m1, "m1raw": rawS}
        sets = [("M0_unfiltered_5x", "s10", idxU), ("M0-filt", "s10", idxF), ("M1_5x", "m1", np.arange(len(m1))),
                ("M0_unfiltered_5x_eq", "s10", subsample(rng, idxU, m)), ("M0-filt_eq", "s10", subsample(rng, idxF, m)),
                ("M1_5x_eq", "m1", subsample(rng, np.arange(len(m1)), m)),
                ("M0_accepted_10x", "s10", acc), ("M0_rejected_10x", "s10", rej),
                ("M0_accepted_10x_eq", "s10", subsample(rng, acc, ma)), ("M0_rejected_10x_eq", "s10", subsample(rng, rej, ma)),
                ("M1_draws_accepted", "m1raw", racc), ("M1_draws_rejected", "m1raw", rrej),
                ("M1_draws_accepted_eq", "m1raw", subsample(rng, racc, mr)),
                ("M1_draws_rejected_eq", "m1raw", subsample(rng, rrej, mr))]
        meta = dict(study=phase, cohort="multicentre", arm="M0/M0-filt/M1", unit=f"s{seed}", seed=seed,
                    _accrej=[(("s10", acc), ("s10", rej), "M0_10x"), (("m1raw", racc), ("m1raw", rrej), "M1_draws")],
                    _pheno_sets=["M0_unfiltered_5x_eq", "M0-filt_eq", "M1_5x_eq"])
        analyse_unit(meta, dev, te, pools, sets, schemas, num, True, rows, qrows, prows, pheno_pool, k, hist_pool)


def validate_phase7(vrows):
    """Recompute stored phase-7 5x results for two units with this pipeline."""
    for coorte, arm, sch_real, num, ver in [("covid", "G0", "G0", COVID_NUM, "a"), ("giroc", "G-TIMA", "G-TIMA", GCUR_NUM, "b")]:
        for r, f in [(1, 1), (5, 3)]:
            fd = GEN / "dati_fold" / f"{coorte}_r{r}f{f}"
            T = pd.read_pickle(fd / f"train_{sch_real}.pkl").reset_index(drop=True)
            Te = pd.read_pickle(fd / f"test_{sch_real}.pkl").reset_index(drop=True)
            s = pd.read_pickle(GEN / "CTGAN" / arm / f"r{r}f{f}_s{SEED4}" / "syn_10x.pkl").reset_index(drop=True)[T.columns]
            n = len(T)
            cols = [c for c in T.columns if c != "PAZ_ID"]
            if ver == "b":
                cols = [c for c in cols if c not in G_DERIVED]
            enc, ncol, ncat = encode([T, Te, s], T, cols, set(num))
            Dref, d = gower_t(enc[1], enc[0], ncol, ncat, topk=True)
            D_PT, d12 = gower_t(enc[2], enc[0], ncol, ncat, topk=True)
            D_TeP = gower_t(enc[1], enc[2], ncol, ncat)
            refn = np.where(d[:, 1] > 0, d[:, 0] / np.where(d[:, 1] > 0, d[:, 1], 1), 0)
            mm = set_metrics(np.arange(5 * n), d12, D_PT, D_TeP, d[:, 0], refn)
            st = pd.read_csv(PROJ / "05_privacy" / "CTGAN" / arm / f"r{r}f{f}_s{SEED4}" / "privacy.csv")
            st = st[(st.dim == "5x") & (st.versione == ver)].iloc[0]
            for a, b in [("DCR_syn_median", "DCR_syn_mediana"), ("DCR_syn_p5", "DCR_syn_p5"),
                         ("DCR_ref_median", "DCR_ref_mediana"), ("ratio_medians", "rapporto_mediane"),
                         ("NNDR_syn_median", "NNDR_syn_mediana"), ("NNDR_ref_median", "NNDR_ref_mediana"),
                         ("exact_copies", "copie_esatte"), ("MIA_AUC", "MIA_AUC")]:
                vrows.append(dict(cohort=coorte, arm=arm, unit=f"r{r}f{f}", version=ver, metric=a,
                                  recomputed=float(mm[a]), stored_phase7=float(st[b]),
                                  abs_diff=abs(float(mm[a]) - float(st[b]))))


def main():
    t0 = time.time()
    log(f"start, device={DEV}, quick={QUICK}")
    if DEV.type == "cuda":
        free, tot = torch.cuda.mem_get_info()
        log(f"GPU free {free/2**30:.1f} / {tot/2**30:.1f} GiB")
    rows, qrows, prows, checks, vrows, shift_rows = [], [], [], [], [], []
    pheno_pool, hist_pool = {}, {}
    validate_phase7(vrows)
    pd.DataFrame(vrows).to_csv(RES / "G_validation_vs_phase7.csv", index=False)
    log(f"validation max abs diff {pd.DataFrame(vrows).abs_diff.max():.2e}")
    run_6b(rows, qrows, prows, pheno_pool, checks, hist_pool)
    for ph in ["fase6c", "fase6cs"]:
        run_6c(ph, rows, qrows, prows, pheno_pool, checks, hist_pool, shift_rows)
    sfx = "_quick" if QUICK else ""
    pd.DataFrame(rows).to_csv(RES / f"G_per_unit_metrics{sfx}.csv", index=False)
    pd.DataFrame(qrows).to_csv(RES / f"G_dcr_quantiles_per_unit{sfx}.csv", index=False)
    pd.DataFrame(prows).to_csv(RES / f"G_rare_phenotypes_per_unit{sfx}.csv", index=False)
    pd.DataFrame(checks).to_csv(RES / f"G_filter_reconstruction_checks{sfx}.csv", index=False)
    pd.DataFrame(shift_rows).to_csv(RES / f"G_6c_shift_baseline{sfx}.csv", index=False)
    # pooled phenotype summaries (pooled over units; aggregated only)
    pr = []
    for (study, sch, setname, ph), pp in pheno_pool.items():
        syn, ref, mem, non = (np.concatenate(pp[k]) for k in ("syn", "ref", "mem", "non"))
        rp5 = np.concatenate(pp["rp5"])
        pr.append(dict(study=study, schema=sch, set=setname, phenotype=ph, units=len(pp["syn"]),
                       n_syn_pheno_pooled=len(syn), n_train_pheno_pooled=len(mem), n_test_pheno_pooled=len(non),
                       DCR_syn_pheno_median=np.median(syn) if len(syn) else np.nan,
                       DCR_ref_pheno_median=np.median(ref) if len(ref) else np.nan,
                       share_syn_pheno_below_ref_p5=float((syn < rp5).mean()) if len(syn) else np.nan,
                       exact_copies_pheno=int((syn < 1e-12).sum()),
                       MIA_AUC_pheno_pooled=(roc_auc_score(np.r_[np.ones(len(mem)), np.zeros(len(non))], -np.r_[mem, non])
                                             if len(mem) and len(non) else np.nan)))
    pd.DataFrame(pr).to_csv(RES / f"G_rare_phenotypes_pooled{sfx}.csv", index=False)
    # pooled histograms for figures (aggregated bin counts)
    bins = np.linspace(0, 0.5, 101)
    hr = []
    for (study, sch, setname), L in hist_pool.items():
        x = np.concatenate(L)
        h, _ = np.histogram(np.clip(x, 0, 0.4999), bins)
        for i in range(len(h)):
            hr.append(dict(study=study, schema=sch, set=setname, bin_lo=bins[i], bin_hi=bins[i + 1], count=int(h[i])))
    pd.DataFrame(hr).to_csv(RES / f"G_dcr_histograms_pooled{sfx}.csv", index=False)
    log(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
