"""Amendment 1, E2 summary: ΔAUC of the coherence-only filter (no rule A) and the domain-only filter vs M0, and of the
original filter vs M0 (check against the frozen numbers), for 6c and 6c-S. Same bootstrap as fase6c_report.py
(2000 replicates, stratified by outcome, default_rng(20261113), same draw for all comparisons). Also seed-level t interval.
Output: results/E_generators/E2_coherence_only_filter.csv (aggregated only)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

R = Path("/path/to/researcher_home/TIMA_NEJMAI/04_predizione")
W = Path("/path/to/researcher_home/TIMA_NEJMAI_COMPUTATIONAL_VALIDATION")
SEEDS = [20261113, 20261114, 20261115, 20261116, 20261117]
rows, info = [], []
for fase in ("fase6c", "fase6cs"):
    def pr(arm, s):
        return pd.read_csv(R / fase / "TSTR" / arm / f"s{s}_5x" / "pred_LR.csv")
    base = pd.read_csv(R / fase / "TRTR" / "-" / "reale" / "pred_LR.csv")
    y, ids = base.y.to_numpy(), base.PAZ_ID.to_numpy()
    P = {}
    for s in SEEDS:
        for a in ("M0", "M0-filt", "M1"):
            d = pr(a, s); assert (d.PAZ_ID.to_numpy() == ids).all(); P[(a, s)] = d.p.to_numpy()
        for k in ("coh", "dom"):
            od = W / "work/private/E2" / fase / f"{k}_s{s}"
            d = pd.read_csv(od / "pred_LR.csv"); assert (d.PAZ_ID.to_numpy() == ids).all(); P[(k, s)] = d.p.to_numpy()
            j = json.load(open(od / "done.json"))
            info.append(dict(fase=fase, seed=s, filtro=k, righe_train=j["righe_train"], sotto_5x=j["sotto_5x"],
                             accettate_10x_pct=100 * j["accettate_10x"] / j["righe_10x"], prev_train_pct=j["prev_train_pct"],
                             righe_filtro_originale=j["righe_originale_filtro"],
                             prev_filtro_originale_pct=j["prev_originale_filtro_pct"], AUC=j.get("auc", np.nan),
                             cv_auc=j["cv_auc"]))
    rng = np.random.default_rng(20261113)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    BOOT = [np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))] for _ in range(2000)]
    for A, B, lab in [("M0-filt", "M0", "original filter (A+G) − M0 [frozen H1c]"),
                      ("coh", "M0", "coherence-only filter (G1-G14) − M0"),
                      ("dom", "M0", "domain-only filter (A) − M0"),
                      ("coh", "M1", "coherence-only filter − M1"),
                      ("M0-filt", "coh", "original filter − coherence-only filter")]:
        d = np.array([roc_auc_score(y, P[(A, s)]) - roc_auc_score(y, P[(B, s)]) for s in SEEDS])
        bd = np.array([np.mean([roc_auc_score(y[b], P[(A, s)][b]) - roc_auc_score(y[b], P[(B, s)][b]) for s in SEEDS])
                       for b in BOOT])
        se = d.std(ddof=1) / np.sqrt(5); tq = stats.t.ppf(.975, 4)
        rows.append(dict(analysis=fase, comparison=lab, dAUC_mean=d.mean(), SD_between_seeds=d.std(ddof=1),
                         boot_CI_low=np.percentile(bd, 2.5), boot_CI_high=np.percentile(bd, 97.5),
                         seed_t_CI_low=d.mean() - tq * se, seed_t_CI_high=d.mean() + tq * se,
                         **{f"dAUC_s{s}": v for s, v in zip(SEEDS, d)},
                         **{f"AUC_{A}_mean": np.mean([roc_auc_score(y, P[(A, s)]) for s in SEEDS])}))
out = W / "results/E_generators"; out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / "E2_coherence_only_filter.csv", index=False)
pd.DataFrame(info).to_csv(out / "E2_training_sets.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(pd.DataFrame(rows).iloc[:, :8].round(4).to_string())
print(pd.DataFrame(info).round(2).to_string())
