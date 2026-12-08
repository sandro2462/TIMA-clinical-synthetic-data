"""Investigation B (exploratory addition): fidelity metrics recomputed with the project's phase-5 functions on the
SAVED phase-6b files, before vs after the filter, same generator and seed (no new generation, no training of generators).
Arms: Covid G0n 5x (first 5n of the 10x sample, unfiltered) vs G0n-filt 5x (saved file);
      endocarditis G-base-TIMA first 5n of the 10x sample (unfiltered) vs saved filtered 5x file.
Also: 'violators removed without refill' (G0n 5x minus violating rows) to separate removal from refill.
Reference = training data of the split (as in phase 5). Metrics: SDV quality, column shapes, column pair trends (SDV report),
real-vs-synthetic HistGB AUC and pMSE (fase5_job.distinguishability, seed 20261104), pair trends on all pairs (sdmetrics,
thresholds 0, computed in memory, no file written).
Output: results/B_metrics/filter_matched_metrics_per_file.csv"""
import os, sys, json, time, warnings
os.environ.setdefault('TIMA_THREADS', '4')
sys.path.insert(0, '/path/to/researcher_home/TIMA_NEJMAI/scripts')
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd
import fase5_job as F5                       # import only: functions used are pure (no file writes)
from sdv.evaluation import evaluate_quality
from sdmetrics.reports.single_table._properties.column_pair_trends import ColumnPairTrends
from tima_prep import make_metadata, covid_rules, giroc_rules, giroc_allowed_cats, COVID_NUM, GCUR_NUM

G = Path('/path/to/researcher_home/TIMA_NEJMAI/02_generazione')
OUT = Path('/path/to/researcher_home/TIMA_NEJMAI_COMPUTATIONAL_VALIDATION/results/B_metrics'); OUT.mkdir(parents=True, exist_ok=True)
G_TECH = ['EUROSCORE_IMPUTATO', 'VALVOLE_IMPUTATE']


def metrics(real, syn, num):
    md = make_metadata(real, num)
    qr = evaluate_quality(real, syn, md, verbose=False)
    props = {p.Property: float(p.Score) for p in qr.get_properties().itertuples()}
    pt = ColumnPairTrends().get_score(real, syn, md.to_dict()['tables']['t'])
    out = dict(quality=float(qr.get_score()), column_shapes=props.get('Column Shapes'),
               column_pair_trends=props.get('Column Pair Trends'), pt_all=float(pt))
    out.update(F5.distinguishability(real, syn, num))
    return out


rows = []
t0 = time.time()
for arm, coorte, sch in [('G0n', 'covid', 'G0'), ('G-base-TIMA', 'giroc', 'G-cur')]:
    num = COVID_NUM if coorte == 'covid' else GCUR_NUM
    for d in sorted((G / 'fase6b' / 'CTGAN' / arm).glob('r*f*_s*')):
        j = json.load(open(d / 'done.json'))
        r, f = j['r'], j['f']
        real = pd.read_pickle(G / 'dati_fold' / f'{coorte}_r{r}f{f}' / f'train_{sch}.pkl').reset_index(drop=True)
        n = len(real)
        s10 = pd.read_pickle(d / 'syn_10x_nonfiltrato.pkl').reset_index(drop=True)
        unf = s10.head(5 * n).reset_index(drop=True)
        filt = pd.read_pickle((G / 'fase6b' / 'CTGAN' / ('G0n-filt' if arm == 'G0n' else arm) / d.name) / 'syn_5x.pkl').reset_index(drop=True)
        if coorte == 'giroc':
            real = real.drop(columns=G_TECH)
            rr = giroc_rules(unf, giroc_allowed_cats(real))
            keys = ['A'] + [f'G{i}' for i in range(1, 15)]
        else:
            rr = covid_rules(unf); keys = ['A'] + [f'B{i}' for i in range(1, 9)]
        bad = pd.concat([rr[k] for k in keys], axis=1).fillna(False).any(axis=1).values
        variants = {'unfiltered_5x': unf, 'filtered_5x_refilled': filt, 'violators_removed_no_refill': unf[~bad].reset_index(drop=True)}
        for v, s in variants.items():
            s = s[real.columns]
            rec = dict(arm=arm, cohort=coorte, r=r, f=f, seed=j['seed'], variant=v, n_real=n, n_syn=len(s),
                       pct_violating_in_unfiltered_5x=100 * bad.mean())
            rec.update(metrics(real, s, num))
            rows.append(rec)
        print(arm, r, f, round(time.time() - t0), flush=True)
        pd.DataFrame(rows).to_csv(OUT / 'filter_matched_metrics_per_file.csv', index=False)
print('done', round(time.time() - t0))
