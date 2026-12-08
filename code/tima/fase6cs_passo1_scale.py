"""ADDENDUM 6c-S, passo 1 (richiesta PI 6/12/2026): per centro, sviluppo e test della 6c, LOGISTIC_EUROSCORE e FE osservati
prima dell'imputazione (valori armonizzati come in fase6c_armonizza: EuroSCORE 'missing'/vuoto/0/>100 -> mancante;
FE < 5 o > 90 -> mancante). Nessun esito. Output: 02_generazione/fase6c/preparazione/scale_per_centro.csv"""
import numpy as np
import pandas as pd
from tima_common import *
from fase6c_armonizza import armonizza

h, *_ = armonizza()
raw = pd.read_excel(INPUT / "SALSANO.xlsx", "analisi2", dtype=str, keep_default_na=False)
raw.insert(0, "PAZ_ID", np.arange(1, len(raw) + 1))
c = raw.set_index("PAZ_ID").loc[h.PAZ_ID, "CENTRO"].str.strip().values
h = h.assign(CENTRO=np.where(pd.Series(c).isin(["", "NA"]), "(centro vuoto)", c))
rows = []
for (g, ce), d in h.groupby(["GRUPPO", "CENTRO"]):
    le, fe = d.LOGISTIC_EUROSCORE.dropna(), d.FE.dropna()
    rows.append(dict(gruppo=g, centro=ce, pazienti=len(d),
                     ES_oss=len(le), ES_mediana=le.median(), ES_min=le.min(), ES_max=le.max(),
                     ES_pct_lt1=100 * (le < 1).mean() if len(le) else np.nan,
                     ES_pct_gt79=100 * (le > 79).mean() if len(le) else np.nan,
                     FE_oss=len(fe), FE_mediana=fe.median(), FE_min=fe.min(), FE_max=fe.max(),
                     FE_pct_lt10=100 * (fe < 10).mean() if len(fe) else np.nan,
                     FE_pct_gt80=100 * (fe > 80).mean() if len(fe) else np.nan))
t = pd.DataFrame(rows).sort_values(["gruppo", "centro"])
t.to_csv(ROOT / "02_generazione/fase6c/preparazione/scale_per_centro.csv", index=False)
pd.set_option("display.width", 250)
print(t.round(2).to_string(index=False))
