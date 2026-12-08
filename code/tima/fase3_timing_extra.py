"""FASE 3: solo cronometraggio, per la stima dei tempi delle fasi 4-6. Nessun risultato usato per scelte analitiche.
- TVAE e Gaussian Copula con parametri SDV di default (epoche TVAE 300) e batch come CTGAN, su G0 e G-cur r1f1.
- Modelli predittivi con griglie PROVVISORIE (il piano non fissa le griglie: vanno decise prima della fase 6),
  CV interna 5 fold, su un sintetico 5x del pilota."""
import json
import time

from tima_prep import *
import torch
from sdv.single_table import GaussianCopulaSynthesizer, TVAESynthesizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

log = get_logger("fase3", "fase3.log")
OUT = ROOT / "02_generazione" / "pilota"
T = int(os.environ["OMP_NUM_THREADS"])
res = {}
for br, num, bs in [("G0", COVID_NUM, 190), ("G-cur", GCUR_NUM, 240)]:
    tr = pd.read_pickle(OUT / f"train_{br}.pkl")
    md = make_metadata(tr, num)
    torch.manual_seed(SEED)
    t0 = time.time(); TVAESynthesizer(md, batch_size=bs, enable_gpu=True).fit({"t": tr}); res[f"TVAE_{br}_s"] = round(time.time() - t0, 1)
    t0 = time.time(); GaussianCopulaSynthesizer(md).fit({"t": tr}); res[f"GC_{br}_s"] = round(time.time() - t0, 1)

# modelli predittivi: X da un sintetico 5x del pilota (G0, 1000 epoche), predittori di ammissione
syn = pd.read_pickle(OUT / "syn_calib_G0_1000.pkl")
y = syn.Death.values
X = pd.get_dummies(syn.drop(columns=["PAZ_ID", "Death", "HospitalDays", "ICUlength", "Intubation"]), dtype=float).values
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
grids = {
    "LR_elasticnet": (make_pipeline(StandardScaler(), LogisticRegression(solver="saga", penalty="elasticnet", max_iter=5000)),
                      {"logisticregression__C": np.logspace(-3, 2, 10), "logisticregression__l1_ratio": [0, .25, .5, .75, 1]}),
    "RF": (RandomForestClassifier(n_estimators=500, n_jobs=T, random_state=SEED),
           {"max_features": ["sqrt", 0.3], "min_samples_leaf": [1, 5, 10]}),
    "XGB": (XGBClassifier(device="cuda", tree_method="hist", n_estimators=300, random_state=SEED, verbosity=0),
            {"max_depth": [2, 4, 6], "learning_rate": [0.03, 0.1], "subsample": [0.8]}),
}
for k, (est, g) in grids.items():
    t0 = time.time()
    GridSearchCV(est, g, cv=cv, scoring="roc_auc", n_jobs=(T if k == "LR_elasticnet" else 1)).fit(X, y)
    res[f"tuning_{k}_5x_s"] = round(time.time() - t0, 1)
    res[f"grid_{k}_n"] = int(np.prod([len(v) for v in g.values()]))
json.dump(res, open(OUT / "timing_extra.json", "w"), indent=1)
log.info("TIMING_EXTRA " + json.dumps(res))
print(res)
