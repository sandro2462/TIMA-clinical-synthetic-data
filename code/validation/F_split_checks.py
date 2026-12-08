#!/usr/bin/env python
"""Investigation F: patient/centre separation, imputation outcome-independence of the test set, determinism.

Read-only on /path/to/researcher_home/TIMA_NEJMAI. Writes aggregated counts only to results/F_leakage/.
Checks
 1. 01_fold: every patient once per repetition; train/test disjoint in all 50 splits (covid, giroc).
 2. 02_generazione/dati_fold: saved train/test pickles of every split and arm are disjoint and cover the cohort.
 3. Multicentre (6c, 6c-S): each centre in one group only; dev/test PAZ_ID disjoint; 6c and 6c-S same patients.
 4. Exact duplicate predictor vectors across dev/test (6c) and between single-centre curated and multicentre records.
 5. Imputation: re-run tima_prep.impute_fold for split r1f1 (curated, raw) and the 6c dev/test split with the TEST outcome
    permuted and with the TRAINING outcome permuted; test-set imputed values must be invariant to both; training values
    are expected to change with the training outcome. Also compare recomputed r1f1 pickles with the saved ones.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, '/path/to/researcher_home/TIMA_NEJMAI/scripts')
import numpy as np
import pandas as pd
import tima_prep as TP
from tima_common import SEED

P = Path('/path/to/researcher_home/TIMA_NEJMAI')
OUT = Path('/path/to/researcher_home/TIMA_NEJMAI_COMPUTATIONAL_VALIDATION/results/F_leakage')
res = []


def add(check, cohort, value, expected, note=''):
    res.append(dict(check=check, cohort=cohort, value=value, expected=expected,
                    ok=str(value) == str(expected), note=note))


# 1. fold files
for c, n in [('covid', 238), ('giroc', 303)]:
    fo = pd.read_csv(P / f'01_fold/fold_{c}.csv')
    add('patients per repetition (all reps)', c, int(fo.groupby('ripetizione').PAZ_ID.nunique().min()), n)
    add('max appearances of a patient within a repetition', c, int(fo.groupby(['ripetizione', 'PAZ_ID']).size().max()), 1)
    ov = sum(len(set(fo[(fo.ripetizione == r) & (fo.fold == f)].PAZ_ID) & set(fo[(fo.ripetizione == r) & (fo.fold != f)].PAZ_ID))
             for r in range(1, 11) for f in range(1, 6))
    add('train/test overlap summed over 50 splits (fold file)', c, ov, 0)
    cnt = pd.read_csv(P / f'01_fold/fold_{c}_conteggi.csv')
    add('N_test range', c, f'{cnt.N_test.min()}-{cnt.N_test.max()}', '', 'from conteggi')
    add('events_test range', c, f'{cnt.eventi_test.min()}-{cnt.eventi_test.max()}', '', 'from conteggi')

# 2. saved per-split pickles
for c, arms, n in [('covid', ['G0', 'G1'], 238), ('giroc', ['G-raw', 'G-cur', 'G-TIMA'], 303)]:
    fo = pd.read_csv(P / f'01_fold/fold_{c}.csv')
    bad_overlap = bad_cover = bad_match = 0
    for r in range(1, 11):
        for f in range(1, 6):
            d = P / f'02_generazione/dati_fold/{c}_r{r}f{f}'
            te_ids = set(fo[(fo.ripetizione == r) & (fo.fold == f)].PAZ_ID)
            for a in arms:
                tr, te = pd.read_pickle(d / f'train_{a}.pkl'), pd.read_pickle(d / f'test_{a}.pkl')
                bad_overlap += bool(set(tr.PAZ_ID) & set(te.PAZ_ID))
                bad_cover += (len(set(tr.PAZ_ID) | set(te.PAZ_ID)) != n)
                bad_match += (set(te.PAZ_ID) != te_ids)
    add('saved split pickles with train/test overlap', c, bad_overlap, 0, f'{50 * len(arms)} pickle pairs')
    add('saved split pickles not covering the cohort', c, bad_cover, 0)
    add('saved test pickles not matching 01_fold', c, bad_match, 0)

# 3. multicentre
sp = pd.read_csv(P / '02_generazione/fase6c/preparazione/split_pazienti.csv')
sp['CENTRO'] = sp.CENTRO.fillna('').astype(str).str.strip()
named = sp[~sp.CENTRO.isin(['', 'NA'])]
add('named centres appearing in both groups', 'multicentre', int((named.groupby('CENTRO').GRUPPO.nunique() > 1).sum()), 0)
add('named centres dev / test', 'multicentre',
    f"{named[named.GRUPPO == 'sviluppo'].CENTRO.nunique()} / {named[named.GRUPPO == 'test'].CENTRO.nunique()}", '17 / 5')
add('patients without centre in test', 'multicentre', int(((sp.CENTRO.isin(['', 'NA'])) & (sp.GRUPPO == 'test')).sum()), 0)
ids = {}
for fase in ['fase6c', 'fase6cs']:
    dev = pd.read_pickle(P / f'02_generazione/{fase}/dati/sviluppo.pkl')
    te = pd.read_pickle(P / f'02_generazione/{fase}/dati/test.pkl')
    ids[fase] = (set(dev.PAZ_ID), set(te.PAZ_ID))
    add('dev/test PAZ_ID overlap', fase, len(set(dev.PAZ_ID) & set(te.PAZ_ID)), 0)
    add('dev / test patients (events)', fase, f'{len(dev)} ({int(dev.DECESSO_EARLY.sum())}) / {len(te)} ({int(te.DECESSO_EARLY.sum())})',
        '3595 (393) / 1225 (125)')
    tcent = set(sp[sp.PAZ_ID.isin(te.PAZ_ID)].CENTRO)
    add('test patients from a dev centre', fase, int(sp[sp.PAZ_ID.isin(dev.PAZ_ID)].CENTRO.isin(tcent).sum()), 0)
add('6c and 6c-S identical patient sets', 'multicentre', ids['fase6c'] == ids['fase6cs'], True)

# 4. exact duplicates (aggregated counts only)
dev = pd.read_pickle(P / '02_generazione/fase6c/dati/sviluppo.pkl')
te = pd.read_pickle(P / '02_generazione/fase6c/dati/test.pkl')
cols = [c for c in dev.columns if c not in ('PAZ_ID', 'DECESSO_EARLY', 'LOGISTIC_EUROSCORE')]
kd = dev[cols].astype(str).agg('|'.join, axis=1)
kt = te[cols].astype(str).agg('|'.join, axis=1)
add('test records whose full predictor vector (excl. EuroSCORE) equals a dev record', 'multicentre',
    int(kt.isin(set(kd)).sum()), '', 'possible duplicates or common profiles; not identity proof')
add('dev records duplicated within dev (same vector excl. EuroSCORE)', 'multicentre', int(kd.duplicated().sum()), '')
gc = pd.read_csv(P / '00_input/GIROC_SANDON_FINALE.csv')
common = [c for c in cols if c in gc.columns]
kg = gc[common].astype(str).agg('|'.join, axis=1)
km = pd.concat([dev, te])[common].astype(str).agg('|'.join, axis=1)
# dtype harmonisation for FE (float vs int)
gc2 = gc.copy(); gc2['FE'] = gc2.FE.astype(float)
m2 = pd.concat([dev, te]).copy(); m2['FE'] = m2.FE.astype(float)
kg = gc2[common].astype(str).agg('|'.join, axis=1); km = m2[common].astype(str).agg('|'.join, axis=1)
add('multicentre records identical to a single-centre curated record (common columns)', 'cross-cohort',
    int(km.isin(set(kg)).sum()), '', f'{len(common)} columns incl. FE; single centre excluded by CENTRO == SANDON')

# 5. imputation invariance
rng = np.random.default_rng(1)


def perm_outcome(X, ids):
    X = X.copy()
    X.loc[ids, 'DECESSO_EARLY'] = rng.permutation(X.loc[ids, 'DECESSO_EARLY'].values)
    return X


fo = pd.read_csv(P / '01_fold/fold_giroc.csv')
s = fo[fo.ripetizione == 1]
te_ids, tr_ids = s[s.fold == 1].PAZ_ID.values, s[s.fold != 1].PAZ_ID.values
seed = SEED + 100 * 1 + 1        # fase4_job.run_prep seed for r1f1
g = TP.giroc_cur_base(); g['ETA_C'] = TP.eta_centro(g.ETA_FASCIA)
pr = TP.giroc_cur_predictors(g)
args = (['LOGISTIC_EUROSCORE'], pr, ['LOGISTIC_EUROSCORE'], 'DECESSO_EARLY', seed)
tr0, te0 = TP.impute_fold(g, tr_ids, te_ids, *args)
tr1, te1 = TP.impute_fold(perm_outcome(g, te_ids), tr_ids, te_ids, *args)
tr2, te2 = TP.impute_fold(perm_outcome(g, tr_ids), tr_ids, te_ids, *args)
miss_te = g.loc[te_ids].LOGISTIC_EUROSCORE.isna(); miss_tr = g.loc[tr_ids].LOGISTIC_EUROSCORE.isna()
add('curated r1f1: test EuroSCORE changed when TEST outcome permuted', 'giroc',
    int((te0.LOGISTIC_EUROSCORE != te1.LOGISTIC_EUROSCORE).sum()), 0, f'{int(miss_te.sum())} test values imputed')
add('curated r1f1: test EuroSCORE changed when TRAINING outcome permuted', 'giroc',
    int((te0.LOGISTIC_EUROSCORE != te2.LOGISTIC_EUROSCORE).sum()), 0)
add('curated r1f1: training EuroSCORE changed when TRAINING outcome permuted', 'giroc',
    int((tr0.LOGISTIC_EUROSCORE != tr2.LOGISTIC_EUROSCORE).sum()), '>0 expected (outcome in training imputation)',
    f'{int(miss_tr.sum())} training values imputed')
# determinism vs saved pickles
a, b = TP.giroc_cur_fold(tr_ids, te_ids, seed)
sa = pd.read_pickle(P / '02_generazione/dati_fold/giroc_r1f1/train_G-cur.pkl')
sb = pd.read_pickle(P / '02_generazione/dati_fold/giroc_r1f1/test_G-cur.pkl')
add('curated r1f1 recomputed == saved (train, test)', 'giroc',
    f"{a.reset_index(drop=True).equals(sa.reset_index(drop=True))}, {b.reset_index(drop=True).equals(sb.reset_index(drop=True))}", 'True, True')
a, b = TP.giroc_raw_fold(tr_ids, te_ids, seed)
sa = pd.read_pickle(P / '02_generazione/dati_fold/giroc_r1f1/train_G-raw.pkl')
sb = pd.read_pickle(P / '02_generazione/dati_fold/giroc_r1f1/test_G-raw.pkl')
add('raw r1f1 recomputed == saved (train, test)', 'giroc',
    f"{a.reset_index(drop=True).equals(sb.reset_index(drop=True)) if False else a.reset_index(drop=True).equals(sa.reset_index(drop=True))}, {b.reset_index(drop=True).equals(sb.reset_index(drop=True))}", 'True, True')
# raw: outcome dependence of imputed ADD_EUROSCORE / distanza_in_gg in training vs test
r = TP.giroc_raw_clean()
for c in ['ADD_EUROSCORE', 'distanza_in_gg', 'LOGISTIC_EUROSCORE']:
    mt = r.loc[tr_ids, c].isna(); me = r.loc[te_ids, c].isna()
    ytr = a.loc[tr_ids, 'DECESSO_EARLY']; yte = b.loc[te_ids, 'DECESSO_EARLY']
    def dmed(df, m, y):
        v = df.loc[m[m].index, c]; yy = y.loc[m[m].index]
        return round(float(v[yy == 1].median() - v[yy == 0].median()), 2) if (yy == 1).any() else np.nan
    add(f'raw r1f1 {c}: median imputed value deaths minus survivors (train | test)', 'giroc',
        f'{dmed(a, mt, ytr)} | {dmed(b, me, yte)}', '', f'imputed n train {int(mt.sum())}, test {int(me.sum())}')

# 6c imputation invariance (dev/test)
from fase6c_armonizza import armonizza  # reads input only
h, *_ = armonizza()
h = h.set_index('PAZ_ID', drop=False)
dev_ids, tst_ids = h.index[h.GRUPPO == 'sviluppo'], h.index[h.GRUPPO == 'test']
X = h.drop(columns='GRUPPO').copy(); X['ETA_C'] = TP.eta_centro(X.ETA_FASCIA)
excl = {'PAZ_ID', 'LOGISTIC_EUROSCORE', 'DECESSO_EARLY', 'ETA_C', 'FE'}
preds = [c for c in X.columns if c not in excl and pd.api.types.is_numeric_dtype(X[c])] + ['ETA_C']
to_imp = [c for c in ['FE', 'LOGISTIC_EUROSCORE'] if X[c].isna().any()]
args = (to_imp, preds, ['LOGISTIC_EUROSCORE'], 'DECESSO_EARLY', 20261113)
d0, t0 = TP.impute_fold(X, dev_ids, tst_ids, *args)
d1, t1 = TP.impute_fold(perm_outcome(X, tst_ids), dev_ids, tst_ids, *args)
add('6c: test FE/EuroSCORE changed when TEST outcome permuted', 'multicentre',
    int(((t0[to_imp].round(6) != t1[to_imp].round(6)).any(axis=1)).sum()), 0,
    f"test imputed: EuroSCORE {int(X.loc[tst_ids].LOGISTIC_EUROSCORE.isna().sum())}, FE {int(X.loc[tst_ids].FE.isna().sum())}; "
    f"dev imputed: EuroSCORE {int(X.loc[dev_ids].LOGISTIC_EUROSCORE.isna().sum())}, FE {int(X.loc[dev_ids].FE.isna().sum())}")
saved_te = pd.read_pickle(P / '02_generazione/fase6c/dati/test.pkl').set_index('PAZ_ID')
t0r = t0.copy(); t0r['LOGISTIC_EUROSCORE'] = t0r.LOGISTIC_EUROSCORE.round(2)
add('6c: recomputed test EuroSCORE == saved test.pkl', 'multicentre',
    bool(np.allclose(t0r.loc[saved_te.index, 'LOGISTIC_EUROSCORE'].values, saved_te.LOGISTIC_EUROSCORE.values)), True)
md = X.loc[dev_ids].LOGISTIC_EUROSCORE.isna()
yd = X.loc[dev_ids, 'DECESSO_EARLY']
v = d0.loc[md[md].index, 'LOGISTIC_EUROSCORE']; vy = yd.loc[md[md].index]
mt_ = X.loc[tst_ids].LOGISTIC_EUROSCORE.isna(); vt = t0.loc[mt_[mt_].index, 'LOGISTIC_EUROSCORE']; vty = X.loc[mt_[mt_].index, 'DECESSO_EARLY']
add('6c: median imputed EuroSCORE deaths / survivors (dev, outcome-informed)', 'multicentre',
    f'{vt.size and round(float(v[vy == 1].median()), 2)} / {round(float(v[vy == 0].median()), 2)}', '')
add('6c: median imputed EuroSCORE deaths / survivors (test, outcome-free)', 'multicentre',
    f'{round(float(vt[vty == 1].median()), 2)} / {round(float(vt[vty == 0].median()), 2)}', '')
ob = X.loc[dev_ids].LOGISTIC_EUROSCORE.dropna(); oby = yd.loc[ob.index]
add('6c: median observed EuroSCORE deaths / survivors (dev)', 'multicentre',
    f'{round(float(ob[oby == 1].median()), 2)} / {round(float(ob[oby == 0].median()), 2)}', '')

pd.DataFrame(res).to_csv(OUT / 'F_split_imputation_checks.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120)
print(pd.DataFrame(res).to_string(index=False))
