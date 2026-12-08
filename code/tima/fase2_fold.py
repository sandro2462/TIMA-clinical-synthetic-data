"""FASE 2: 50 split (5 fold stratificati sull'outcome x 10 ripetizioni) per coorte, definiti su PAZ_ID.
GIROC: un solo file, valido per G-raw, G-cur e G-TIMA (stessi PAZ_ID e stesso outcome, verificato in fase 1)."""
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from tima_common import *

log = get_logger("fase2", "fase2.log")
log.info(f"=== FASE 2 FOLD === seed {SEED}, RepeatedStratifiedKFold(n_splits=5, n_repeats=10)")
for coorte, df in [("covid", load_covid()), ("giroc", load_giroc_cur())]:
    y = OUTCOME[coorte]
    df = df[["PAZ_ID", y]].sort_values("PAZ_ID").reset_index(drop=True)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    rows = []
    for k, (_, te) in enumerate(rskf.split(df, df[y])):
        rep, fold = k // 5 + 1, k % 5 + 1
        rows.append(pd.DataFrame({"PAZ_ID": df.PAZ_ID.values[te], "ripetizione": rep, "fold": fold}))
    out = pd.concat(rows).sort_values(["ripetizione", "PAZ_ID"]).reset_index(drop=True)
    # controlli: ogni paziente esattamente una volta in test per ripetizione
    assert (out.groupby("ripetizione").PAZ_ID.nunique() == len(df)).all()
    assert (out.groupby(["ripetizione", "PAZ_ID"]).size() == 1).all()
    f = ROOT / "01_fold" / f"fold_{coorte}.csv"
    out.to_csv(f, index=False)
    m = out.merge(df, on="PAZ_ID")
    tab = m.groupby(["ripetizione", "fold"]).agg(N_test=("PAZ_ID", "size"), eventi_test=(y, "sum"))
    tab["N_train"] = len(df) - tab.N_test
    tab["eventi_train"] = int(df[y].sum()) - tab.eventi_test
    tab.to_csv(ROOT / "01_fold" / f"fold_{coorte}_conteggi.csv")
    log.info(f"{coorte}: file {f.name} ({len(out)} righe), SHA256 {sha256(f)}")
    log.info(f"{coorte}: N_test {tab.N_test.min()}-{tab.N_test.max()}, eventi_test {tab.eventi_test.min()}-{tab.eventi_test.max()}, "
             f"N_train {tab.N_train.min()}-{tab.N_train.max()}, eventi_train {tab.eventi_train.min()}-{tab.eventi_train.max()}")
    log.info(f"{coorte}: distribuzione eventi_test sui 50 fold: {tab.eventi_test.value_counts().sort_index().to_dict()}")
    log.info(f"{coorte} ripetizione 1:\n{tab.loc[1].to_string()}")
    # ripetizioni diverse fra loro
    piv = out.pivot(index="PAZ_ID", columns="ripetizione", values="fold")
    log.info(f"{coorte}: ripetizioni con assegnazione identica alla 1: {sum((piv[1]==piv[r]).all() for r in range(2,11))}")
log.info("FASE 2 COMPLETATA")
