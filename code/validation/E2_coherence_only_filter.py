"""Amendment 1, analysis E2 (exploratory): post-generation filter restricted to coherence rules (G1-G14, no domain rule A)
and domain-only filter (rule A only), for 6c and 6c-S. It reuses the saved unfiltered 10x M0 samples, the original rule
code (fase6c_job.viol) and the original prediction code path (fase6_job prep/grid/make_pre, GridSearchCV, inner 5-fold CV
with random_state = SEED). Primary model only (elastic-net LR).
Usage: python E2_coherence_only_filter.py <fase6c|fase6cs> <seed> <coh|dom>
Patient-level predictions go to work/private/E2/ (not transferable)."""
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
fase, seed, kind = sys.argv[1], int(sys.argv[2]), sys.argv[3]
os.environ["TIMA_6CS"] = "1" if fase == "fase6cs" else "0"
sys.path.insert(0, "/path/to/researcher_home/TIMA_NEJMAI/scripts")
import fase6c_job as J  # noqa: E402  (only definitions; no side effects at import)
import fase6_job as F6  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.model_selection import GridSearchCV, StratifiedKFold  # noqa: E402

assert J.FASE == fase
OUT = Path("/path/to/researcher_home/TIMA_NEJMAI_COMPUTATIONAL_VALIDATION/work/private/E2") / fase / f"{kind}_s{seed}"
OUT.mkdir(parents=True, exist_ok=True)
if (OUT / "done.json").exists():
    sys.exit(0)
t0 = time.time()
dev = pd.read_pickle(J.DATI / "sviluppo.pkl").reset_index(drop=True)
te = pd.read_pickle(J.DATI / "test.pkl").reset_index(drop=True)
s10 = pd.read_pickle(J.gdir("M0-filt", seed) / "syn_10x_nonfiltrato.pkl").reset_index(drop=True)
orig = pd.read_pickle(J.gdir("M0-filt", seed) / "syn_5x.pkl")
V = J.viol(s10, dev)
bad_all = V.any(axis=1).values
# sanity: original filter reproduced exactly
assert len(orig) == min(int((~bad_all).sum()), J.MULT * len(dev))
bad = V.drop(columns="A").any(axis=1).values if kind == "coh" else V["A"].values
n = len(dev)
train = s10[~bad].head(J.MULT * n).reset_index(drop=True)
res = dict(fase=fase, seed=seed, filtro=kind, righe_10x=len(s10), accettate_10x=int((~bad).sum()), righe_train=len(train),
           sotto_5x=bool(len(train) < J.MULT * n), prev_train_pct=100 * float(pd.to_numeric(train.DECESSO_EARLY).mean()),
           prev_10x_pct=100 * float(pd.to_numeric(s10.DECESSO_EARLY).mean()),
           righe_originale_filtro=len(orig), prev_originale_filtro_pct=100 * float(pd.to_numeric(orig.DECESSO_EARLY).mean()))
cont, binr, cat = J.roles(dev)
Xtr, ytr = F6.prep(train, cont, binr, cat), pd.to_numeric(train.DECESSO_EARLY).astype(int).values
Xte, yte = F6.prep(te, cont, binr, cat), te.DECESSO_EARLY.astype(int).values
cv = StratifiedKFold(5, shuffle=True, random_state=J.SEED)
pipe, g = F6.grid("LR", F6.make_pre(cont, binr, cat))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always", ConvergenceWarning)
    gs = GridSearchCV(pipe, g, cv=cv, scoring="roc_auc", n_jobs=1, refit=True).fit(Xtr, ytr)
p = gs.predict_proba(Xte)[:, 1]
res.update(best_params={k[3:]: v for k, v in gs.best_params_.items()}, cv_auc=float(gs.best_score_),
           avvisi_convergenza=sum(issubclass(x.category, ConvergenceWarning) for x in w), **F6.test_metrics(yte, p),
           t_s=round(time.time() - t0, 1))
pd.DataFrame({"PAZ_ID": te.PAZ_ID.values, "y": yte, "p": p}).to_csv(OUT / "pred_LR.csv", index=False)
json.dump(res, open(OUT / "done.json", "w"), indent=1, default=float)
print(json.dumps({k: res[k] for k in ("fase", "seed", "filtro", "righe_train", "t_s")}))
