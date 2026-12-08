"""Investigation A: recompute rule-violation burdens on the ORIGINAL saved synthetic datasets with the project's
own rule functions (tima_common.covid_rules / giroc_rules, tima_prep.raw_rules / cur_extra_rules, fase6c_job.rules6c).
Read-only on ~/TIMA_NEJMAI. Writes aggregated CSVs only (no patient-level rows) to results/A_rules/.
Usage: python A_rules_burden.py"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, '/path/to/researcher_home/TIMA_NEJMAI/scripts')
import numpy as np, pandas as pd
from tima_prep import covid_rules, giroc_rules, giroc_allowed_cats, cur_extra_rules, raw_rules, giroc_raw_clean, \
    load_covid, load_giroc_cur
from fase6c_job import rules6c            # import only; no function with side effects is called

P = Path('/path/to/researcher_home/TIMA_NEJMAI')
G = P / '02_generazione'
OUT = Path('/path/to/researcher_home/TIMA_NEJMAI_COMPUTATIONAL_VALIDATION/results/A_rules')
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- proposed classification (see 02 report)
# i math, ii structural, iii defensible clinical, iv context-dependent, v domain restriction
CLASS = {
    'covid': {'B1': 'iv', 'B2': 'i', 'B3': 'ii', 'B4': 'ii', 'B5': 'iv', 'B6': 'iv', 'B7': 'iv', 'B8': 'ii', 'A': 'v'},
    'raw':   {'G10': 'ii', 'G11': 'ii', 'G12': 'iv', 'G13': 'iv', 'R1': 'iv', 'R2': 'ii', 'A': 'v'},
    'cur':   {'G1': 'ii', 'G2': 'v', 'G3': 'ii', 'G4': 'ii', 'G5': 'ii', 'G6': 'ii', 'G7': 'iii', 'G8': 'iv',
              'G9': 'ii', 'G10': 'ii', 'G11': 'ii', 'G12': 'iv', 'G13': 'iv', 'G14': 'ii', 'A': 'v',
              'R1': 'iv', 'R2': 'ii'},
}
# original "coherence" set as used in the manuscript (Table S4 / S17): domain A excluded; R2 excluded; R1 only in raw
ORIG = {'covid': [f'B{i}' for i in range(1, 9)],
        'raw': ['G10', 'G11', 'G12', 'G13', 'R1'],
        'cur': [f'G{i}' for i in range(1, 15)]}
# borderline rules whose alternative class is (iv): removed in the 'strict core' sensitivity set
BORDER = {'covid': ['B8'], 'raw': ['G10'], 'cur': ['G10']}


def sets_for(ctx):
    c, o = CLASS[ctx], ORIG[ctx]
    s = {'S1_any_original': o,
         'S2_math_struct': [k for k in o if c[k] in ('i', 'ii')],
         'S3_math_struct_clin': [k for k in o if c[k] in ('i', 'ii', 'iii')],
         'S4_context_dep': [k for k in o if c[k] == 'iv'],
         'S5_domain': ['A'] + [k for k in o if c[k] == 'v'],
         'S5a_domain_A_only': ['A'],
         'S5b_cohort_def_G2': [k for k in o if c[k] == 'v'],
         'S3s_strict_core': [k for k in o if c[k] in ('i', 'ii', 'iii') and k not in BORDER[ctx]],
         'S_struct_orig': {'covid': [], 'raw': [], 'cur': ['G1', 'G2', 'G3', 'G4', 'G5', 'G9']}[ctx],
         'S_clin_orig': {'covid': o, 'raw': o, 'cur': ['G6', 'G7', 'G8', 'G10', 'G11', 'G12', 'G13', 'G14']}[ctx],
         'S_any_incl_A': o + ['A']}
    return {k: v for k, v in s.items() if len(v)}


def matrix(rr):
    return pd.concat([v.rename(k) for k, v in rr.items()], axis=1).fillna(False).astype(bool)


def summarise(V, ctx, meta):
    n = len(V)
    rec = dict(meta, n=n)
    for k in V.columns:
        rec[f'pct_{k}'] = 100 * V[k].mean()
    for s, ks in sets_for(ctx).items():
        ks = [k for k in ks if k in V.columns]
        rec[f'pct_{s}'] = 100 * V[ks].any(axis=1).mean() if ks else np.nan
        rec[f'n_{s}'] = int(V[ks].any(axis=1).sum()) if ks else 0
    cnt = V[ORIG[ctx]].sum(axis=1)
    rec['mean_rules_violated'] = cnt.mean()
    rec['pct_ge2_rules'] = 100 * (cnt >= 2).mean()
    rec['pct_ge3_rules'] = 100 * (cnt >= 3).mean()
    rec['mean_rules_among_violators'] = cnt[cnt > 0].mean() if (cnt > 0).any() else 0.0
    rec['sum_rule_pct'] = sum(100 * V[k].mean() for k in ORIG[ctx])     # >= any-rule %, gap = overlap
    # records violating ONLY context-dependent/domain rules (would be reclassified as possible)
    s = sets_for(ctx)
    core = V[s['S3_math_struct_clin']].any(axis=1) if 'S3_math_struct_clin' in s else pd.Series(False, index=V.index)
    rec['pct_only_context_or_cohort'] = 100 * (V[ORIG[ctx]].any(axis=1) & ~core).mean()
    return rec


def ctx_of(arm):
    if arm in ('G0', 'G1', 'G0n', 'G0n-filt'):
        return 'covid'
    return 'raw' if arm == 'G-raw' else 'cur'


def rules_phase4(arm, d, train):
    if ctx_of(arm) == 'covid':
        return covid_rules(d)
    if arm == 'G-raw':
        return raw_rules(d, set(train.ETA_FASCIA))
    r = giroc_rules(d, giroc_allowed_cats(train)); r.update(cur_extra_rules(d))
    return r


rows = []
t0 = time.time()
# ---------------------------------------------------------------- real data (single centre)
c = load_covid(); rows.append(summarise(matrix(covid_rules(c)), 'covid', dict(phase='real', cohort='covid', gen='REAL', arm='real', size='-')))
g = load_giroc_cur(); rr = giroc_rules(g, giroc_allowed_cats(g)); rr.update(cur_extra_rules(g))
rows.append(summarise(matrix(rr), 'cur', dict(phase='real', cohort='giroc_cur', gen='REAL', arm='real', size='-')))
rw = giroc_raw_clean(); rows.append(summarise(matrix(raw_rules(rw, set(rw.ETA_FASCIA))), 'raw', dict(phase='real', cohort='giroc_raw', gen='REAL', arm='real', size='-')))

# ---------------------------------------------------------------- phase 4 (primary analysis), 5x, all seeds
for gen in ['CTGAN', 'TVAE', 'GC']:
    for arm in ['G0', 'G1', 'G-raw', 'G-cur', 'G-TIMA']:
        coorte = 'covid' if arm in ('G0', 'G1') else 'giroc'
        for d in sorted((G / gen / arm).glob('r*f*_s*')):
            j = json.load(open(d / 'done.json'))
            train = pd.read_pickle(G / 'dati_fold' / f"{coorte}_r{j['r']}f{j['f']}" / f'train_{arm}.pkl')
            s = pd.read_pickle(d / 'syn_5x.pkl').reset_index(drop=True)
            V = matrix(rules_phase4(arm, s, train))
            rows.append(summarise(V, ctx_of(arm), dict(phase='4', cohort=coorte if arm != 'G-raw' else 'giroc_raw', gen=gen, arm=arm,
                        r=j['r'], f=j['f'], seed=j['seed'], tipo='primary' if j['seed'] == 20261104 else 'seed_sensitivity', size='5x')))
    print(gen, 'done', round(time.time() - t0), flush=True)

# ---------------------------------------------------------------- phase 6b (before filter)
for arm, coorte, sch, rarm in [('G0n', 'covid', 'G0', 'G0'), ('G-base-TIMA', 'giroc', 'G-cur', 'G-TIMA'), ('G0n-filt', 'covid', 'G0', 'G0')]:
    for d in sorted((G / 'fase6b' / 'CTGAN' / arm).glob('r*f*_s*')):
        j = json.load(open(d / 'done.json'))
        train = pd.read_pickle(G / 'dati_fold' / f"{coorte}_r{j['r']}f{j['f']}" / f'train_{sch}.pkl')
        n = len(train)
        s10 = pd.read_pickle(d / 'syn_10x_nonfiltrato.pkl').reset_index(drop=True)
        variants = {'10x_unfiltered': s10, '5x_unfiltered_first5n': s10.head(5 * n)}
        if arm != 'G0n':
            variants['5x_saved_file'] = pd.read_pickle(d / 'syn_5x.pkl').reset_index(drop=True)
        if arm == 'G0n-filt':
            variants = {'5x_saved_file': variants['5x_saved_file']}
        for size, s in variants.items():
            V = matrix(rules_phase4(rarm, s, train))
            rows.append(summarise(V, ctx_of(rarm), dict(phase='6b', cohort=coorte, gen='CTGAN', arm=arm, r=j['r'], f=j['f'],
                                                         seed=j['seed'], tipo='primary', size=size)))
print('6b done', round(time.time() - t0), flush=True)

# ---------------------------------------------------------------- phase 6c / 6c-S (before filter), M1 raw draws
real_mc = []
for fase in ['fase6c', 'fase6cs']:
    dev = pd.read_pickle(G / fase / 'dati' / 'sviluppo.pkl').reset_index(drop=True)
    te = pd.read_pickle(G / fase / 'dati' / 'test.pkl').reset_index(drop=True)
    for lab, dd in [('development', dev), ('test', te)]:
        V = matrix(rules6c(dd, dev))
        rec = summarise(V, 'cur', dict(phase=fase, cohort='multicentre', gen='REAL', arm=f'real_{lab}', size='-'))
        rows.append(rec)
        real_mc.append(dict(phase=fase, set=lab, n=len(V), **{k: int(V[k].sum()) for k in V.columns},
                            any_G1_G14=int(V[ORIG['cur']].any(axis=1).sum()), any_incl_A=int(V[ORIG['cur'] + ['A']].any(axis=1).sum())))
    for s_ in [20261113, 20261114, 20261115, 20261116, 20261117]:
        d = G / fase / 'CTGAN' / 'M0' / f's{s_}'
        s10 = pd.read_pickle(d / 'syn_10x_nonfiltrato.pkl').reset_index(drop=True)
        for size, s in {'5x_unfiltered_first5n': s10.head(5 * len(dev)), '10x_unfiltered': s10}.items():
            rows.append(summarise(matrix(rules6c(s, dev)), 'cur', dict(phase=fase, cohort='multicentre', gen='CTGAN', arm='M0', seed=s_, tipo='primary', size=size)))
        sf = pd.read_pickle(G / fase / 'CTGAN' / 'M0-filt' / f's{s_}' / 'syn_5x.pkl').reset_index(drop=True)
        rows.append(summarise(matrix(rules6c(sf, dev)), 'cur', dict(phase=fase, cohort='multicentre', gen='CTGAN', arm='M0-filt', seed=s_, tipo='primary', size='5x_saved_file')))
        raw = pd.read_pickle(G / fase / 'CTGAN' / 'M1' / f's{s_}' / 'estrazioni_nonfiltrate.pkl').reset_index(drop=True)
        rows.append(summarise(matrix(rules6c(raw, dev)), 'cur', dict(phase=fase, cohort='multicentre', gen='CTGAN', arm='M1_raw_draws', seed=s_, tipo='primary', size='all_draws')))
        print(fase, s_, round(time.time() - t0), flush=True)

R = pd.DataFrame(rows)
R.to_csv(OUT / 'per_file_burden.csv', index=False)
pd.DataFrame(real_mc).to_csv(OUT / 'real_multicentre_violations.csv', index=False)

# classification table
cl = []
for ctx, d in CLASS.items():
    for k, v in d.items():
        cl.append(dict(context=ctx, rule=k, proposed_class=v, in_original_coherence_set=k in ORIG[ctx],
                       borderline_alt_iv=k in BORDER[ctx]))
pd.DataFrame(cl).to_csv(OUT / 'rule_classification_used.csv', index=False)

# summary by phase/cohort/gen/arm/tipo/size: mean over files (as manuscript), min, max, pooled
num = [c for c in R.columns if c.startswith('pct_') or c in ('mean_rules_violated', 'mean_rules_among_violators', 'sum_rule_pct')]
keys = ['phase', 'cohort', 'gen', 'arm', 'tipo', 'size']
Rk = R.copy(); Rk['tipo'] = Rk['tipo'].fillna('-')
agg = Rk.groupby(keys, dropna=False)[num].agg(['mean', 'min', 'max'])
agg.columns = [f'{a}__{b}' for a, b in agg.columns]
agg['files'] = Rk.groupby(keys, dropna=False).size()
agg['records'] = Rk.groupby(keys, dropna=False)['n'].sum()
agg.reset_index().to_csv(OUT / 'summary_burden.csv', index=False)
print('total s', round(time.time() - t0))
