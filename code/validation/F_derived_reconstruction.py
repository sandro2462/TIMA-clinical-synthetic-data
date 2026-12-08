#!/usr/bin/env python
"""Investigation F: deterministic reconstruction of derived columns (G-base-TIMA / M0 / M0-filt).
Applies the project's reconstruction (copy of fase6b_job.derive_base, lines 50-57, which uses tima_prep.derive_valves)
to the real curated single-centre data and to the 6c development/test data; counts mismatching cells per column.
Read-only; aggregated output results/F_leakage/F_derived_reconstruction.csv."""
import sys
sys.path.insert(0, '/path/to/researcher_home/TIMA_NEJMAI/scripts')
import pandas as pd
from tima_common import VALV
from tima_prep import derive_valves
P = '/path/to/researcher_home/TIMA_NEJMAI/'
VK = list(VALV)
DER = [f"IE_{v}" for v in VK] + [f"PROTESI_{v}_TESTUALE" for v in VK] + ["N_VALVOLE_COINVOLTE", "IE_MULTIVALVOLARE", "SEDE_IE", "PREGRESSAPROTESI_DER"]

def derive_base(d):
    d = d.copy()
    for v in VK:
        d[f"IE_{v}"] = (d[f"LESIONE_{v}"] != "nessuna").astype(int)
        d[f"PROTESI_{v}_TESTUALE"] = (d[f"LESIONE_{v}"] == "non specificata").astype(int)
    d["PREGRESSAPROTESI_DER"] = (d.TIPO_PREGRESSAPROTESI_DER != "nessuna").astype(int)
    return derive_valves(d)

rows = []
for name, df in [('single-centre curated (303)', pd.read_csv(P + '00_input/GIROC_SANDON_FINALE.csv')),
                 ('6c development', pd.read_pickle(P + '02_generazione/fase6c/dati/sviluppo.pkl')),
                 ('6c test', pd.read_pickle(P + '02_generazione/fase6c/dati/test.pkl'))]:
    base = df.drop(columns=[c for c in DER if c in df.columns])
    rec = derive_base(base)
    for c in DER:
        rows.append(dict(data=name, column=c, n=len(df), mismatches=int((rec[c].astype(str).values != df[c].astype(str).values).sum())))
out = pd.DataFrame(rows)
out.to_csv('/path/to/researcher_home/TIMA_NEJMAI_COMPUTATIONAL_VALIDATION/results/F_leakage/F_derived_reconstruction.csv', index=False)
print(out.groupby('data').mismatches.sum())
print(out[out.mismatches > 0])
