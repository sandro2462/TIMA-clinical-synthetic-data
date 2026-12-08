#!/usr/bin/env python
"""Investigation F: outcome-dependent selection by the post-generation filter and by rejection sampling.

Read-only. For every saved unfiltered 10x synthetic sample (phase 6b G0n / G-base-TIMA, 50 splits; phase 6c and 6c-S M0,
5 seeds) and every saved M1 draw set (6c, 6c-S), recompute the enforced-rule violation matrix with the project's own rule
functions and cross-tabulate rejection by the synthetic outcome. Outputs are aggregated only (no records).
Output: results/F_leakage/F_outcome_selection_by_file.csv, F_outcome_selection_summary.csv, F_rule_by_outcome.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, '/path/to/researcher_home/TIMA_NEJMAI/scripts')
import numpy as np
import pandas as pd
from tima_common import covid_rules, giroc_rules, giroc_allowed_cats  # pure functions, no side effects
from tima_prep import cur_extra_rules  # noqa: F401  (pure)

P = Path('/path/to/researcher_home/TIMA_NEJMAI')
OUT = Path('/path/to/researcher_home/TIMA_NEJMAI_COMPUTATIONAL_VALIDATION/results/F_leakage')
OUT.mkdir(parents=True, exist_ok=True)
ENF_COVID = ['A'] + [f'B{i}' for i in range(1, 9)]          # fase4_job.ENFORCED['G1']
ENF_GIROC = ['A'] + [f'G{i}' for i in range(1, 15)]         # fase4_job.ENFORCED['G-TIMA'] / fase6c_job.ENF


def vm(rules, keys):
    return pd.concat([rules[k].rename(k) for k in keys], axis=1).fillna(False).astype(bool)


def rules6c(d, dev):  # copy of fase6c_job.rules6c (lines 49-55), to avoid importing torch/SDV
    d2 = d.copy()
    d2['ACCESSO'] = np.where(d.ACCESSO.astype(str).isin(set(dev.ACCESSO.astype(str))), 0, -1)
    return giroc_rules(d2, giroc_allowed_cats(dev))


rows, rulerows = [], []


def record(phase, arm, unit, d, V, y):
    bad = V.any(axis=1).values
    y = pd.to_numeric(y).astype(int).values
    nd, ns = int(y.sum()), int((1 - y).sum())
    rd, rs = int((bad & (y == 1)).sum()), int((bad & (y == 0)).sum())
    rows.append(dict(phase=phase, arm=arm, unit=unit, n=len(y), deaths=nd,
                     prev_before_pct=100 * nd / len(y),
                     prev_accepted_pct=100 * (nd - rd) / max(1, (len(y) - bad.sum())),
                     reject_pct=100 * bad.mean(), reject_deaths_pct=100 * rd / max(nd, 1),
                     reject_survivors_pct=100 * rs / max(ns, 1)))
    for k in V.columns:
        v = V[k].values
        rulerows.append(dict(phase=phase, arm=arm, unit=unit, rule=k, viol_deaths=int((v & (y == 1)).sum()), deaths=nd,
                             viol_survivors=int((v & (y == 0)).sum()), survivors=ns))


# phase 6b: Covid G0n (filter = G1 rules) and endocarditis G-base-TIMA (unfiltered 10x saved)
for arm, coorte, sch in [('G0n', 'covid', 'G0'), ('G-base-TIMA', 'giroc', 'G-cur')]:
    for d_ in sorted((P / '02_generazione/fase6b/CTGAN' / arm).glob('r*f*_s20261110')):
        s10 = pd.read_pickle(d_ / 'syn_10x_nonfiltrato.pkl')
        r, f = d_.name.split('_')[0][1:].split('f')
        if coorte == 'covid':
            V = vm(covid_rules(s10), ENF_COVID); y = s10.Death
        else:
            train = pd.read_pickle(P / f'02_generazione/dati_fold/giroc_r{r}f{f}/train_G-cur.pkl')
            V = vm(giroc_rules(s10, giroc_allowed_cats(train)), ENF_GIROC); y = s10.DECESSO_EARLY
        record('6b', arm, d_.name, s10, V, y)

# phase 6c and 6c-S
for fase in ['fase6c', 'fase6cs']:
    dev = pd.read_pickle(P / f'02_generazione/{fase}/dati/sviluppo.pkl')
    for seed in range(20261113, 20261118):
        s10 = pd.read_pickle(P / f'02_generazione/{fase}/CTGAN/M0/s{seed}/syn_10x_nonfiltrato.pkl')
        record(fase, 'M0 (filter)', f's{seed}', s10, vm(rules6c(s10, dev), ENF_GIROC), s10.DECESSO_EARLY)
        raw = pd.read_pickle(P / f'02_generazione/{fase}/CTGAN/M1/s{seed}/estrazioni_nonfiltrate.pkl')
        record(fase, 'M1 (rejection)', f's{seed}', raw, vm(rules6c(raw, dev), ENF_GIROC), raw.DECESSO_EARLY)

by = pd.DataFrame(rows)
by.to_csv(OUT / 'F_outcome_selection_by_file.csv', index=False)
summ = by.groupby(['phase', 'arm']).agg(files=('unit', 'size'), prev_before_mean=('prev_before_pct', 'mean'),
                                         prev_accepted_mean=('prev_accepted_pct', 'mean'),
                                         reject_mean=('reject_pct', 'mean'),
                                         reject_deaths_mean=('reject_deaths_pct', 'mean'),
                                         reject_survivors_mean=('reject_survivors_pct', 'mean'),
                                         files_reject_deaths_gt_surv=('reject_deaths_pct',
                                                                      lambda s: int((s > by.loc[s.index, 'reject_survivors_pct']).sum()))
                                         ).reset_index()
summ.round(3).to_csv(OUT / 'F_outcome_selection_summary.csv', index=False)
rr = pd.DataFrame(rulerows).groupby(['phase', 'arm', 'rule'])[['viol_deaths', 'deaths', 'viol_survivors', 'survivors']].sum().reset_index()
rr['viol_deaths_pct'] = 100 * rr.viol_deaths / rr.deaths
rr['viol_survivors_pct'] = 100 * rr.viol_survivors / rr.survivors
rr.round(3).to_csv(OUT / 'F_rule_by_outcome.csv', index=False)
print(summ.round(2).to_string(index=False))
print(rr[rr.viol_deaths + rr.viol_survivors > 0].round(2).to_string(index=False))
