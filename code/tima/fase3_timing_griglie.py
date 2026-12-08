"""FASE 3: solo cronometraggio delle griglie congelate (PI 4/11/2026 sera), per la stima dei tempi della fase 6.
Sintetici del pilota a 30000 epoche (G0 COVID, G-cur GIROC); 10x ottenuto concatenando 5x due volte (solo per il tempo)."""
import json
import time
from tima_prep import *
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

OUT = ROOT / "02_generazione" / "pilota"
T = int(os.environ["OMP_NUM_THREADS"])
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
GR = {
    "LR": (make_pipeline(StandardScaler(), LogisticRegression(solver="saga", penalty="elasticnet", max_iter=5000)),
           {"logisticregression__C": [0.01, 0.03, 0.1, 0.3, 1, 3], "logisticregression__l1_ratio": [0, 0.5, 1]}, T),
    "RF": (RandomForestClassifier(n_estimators=500, max_features="sqrt", n_jobs=T, random_state=SEED),
           {"min_samples_leaf": [1, 5, 10], "class_weight": [None, "balanced"]}, 1),
    "XGB": (XGBClassifier(device="cuda", tree_method="hist", n_estimators=300, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, random_state=SEED, verbosity=0),
            {"max_depth": [2, 3, 4], "min_child_weight": [1, 5]}, 1),
}
DROP = {"covid": ["PAZ_ID", "Death", "HospitalDays", "ICUlength", "Intubation"],
        "giroc": ["PAZ_ID", "DECESSO_EARLY", "EUROSCORE_IMPUTATO", "VALVOLE_IMPUTATE"]}
res = {}
for coorte, br in [("covid", "G0"), ("giroc", "G-cur")]:
    y = OUTCOME[coorte]
    tr = pd.read_pickle(OUT / f"train_{br}.pkl")
    s5 = pd.read_pickle(OUT / f"syn_curva_{br}_30000.pkl")
    sets = {"TRTR": tr, "TSTR_1x": s5.head(len(tr)), "TSTR_5x": s5, "TSTR_10x": pd.concat([s5, s5]),
            "TRSTR_5x": pd.concat([tr, s5])}
    for nm, d in sets.items():
        X = pd.get_dummies(d.drop(columns=DROP[coorte]), dtype=float).values
        for m, (est, g, nj) in GR.items():
            t0 = time.time()
            GridSearchCV(est, g, cv=cv, scoring="roc_auc", n_jobs=nj).fit(X, d[y].values)
            res[f"{coorte}|{nm}|{m}"] = round(time.time() - t0, 1)
            print(coorte, nm, m, res[f"{coorte}|{nm}|{m}"], flush=True)
json.dump(res, open(OUT / "timing_griglie.json", "w"), indent=1)
get_logger("fase3", "fase3.log").info("TIMING_GRIGLIE " + json.dumps(res))
