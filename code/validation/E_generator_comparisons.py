"""Investigation E: constraints vs filtering. Matched analyses of retained sample size and synthetic outcome prevalence
against delta AUC, from SAVED outputs only (no generation, no model training).
Sources: 04_predizione/fase6c|fase6cs/riepilogo/t2_prestazioni_per_seed.csv, t5_generazione_per_seed.csv;
04_predizione/fase6b/TSTR/*/done.json, fase6b/riepilogo/s2_righe_prevalenza_per_file.csv;
04_predizione/esplorativa_filtro/per_split.csv; riepilogo_fase6/fase6_per_lavoro_modello.csv,
riepilogo_fase6/t8_prevalenza_decessi_per_file.csv; 02_generazione/riepilogo_fase4/addestramenti.csv;
synthetic 10x samples of 6c/6c-S M0 (outcome-specific violation rates; aggregated only).
Bootstrap: 2000, seed 20261206, clusters = repetitions (50-split analyses). Output: results/E_generators/*.csv"""
import sys, json
from pathlib import Path
sys.path.insert(0, '/path/to/researcher_home/TIMA_NEJMAI/scripts')
import numpy as np, pandas as pd
from scipy.stats import spearmanr

P = Path('/path/to/researcher_home/TIMA_NEJMAI'); V = Path('/path/to/researcher_home/TIMA_NEJMAI_COMPUTATIONAL_VALIDATION')
OUT = V / 'results/E_generators'; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261206); B = 2000
ORIG = [f'G{i}' for i in range(1, 15)]


def sp(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); ok = ~(np.isnan(x) | np.isnan(y))
    return spearmanr(x[ok], y[ok]).statistic if ok.sum() >= 4 and np.std(x[ok]) > 0 and np.std(y[ok]) > 0 else np.nan


def cl_boot(df, fn, clus):
    uc = np.unique(clus); out = []
    for _ in range(B):
        idx = np.concatenate([np.where(clus == c)[0] for c in rng.choice(uc, len(uc))])
        out.append(fn(df.iloc[idx]))
    return np.array(out, float)


# ---------------------------------------------------------------- 1. multicentre, per seed (6c and 6c-S)
mrows = []
for fase in ['fase6c', 'fase6cs']:
    t2 = pd.read_csv(P / f'04_predizione/{fase}/riepilogo/t2_prestazioni_per_seed.csv')
    t5 = pd.read_csv(P / f'04_predizione/{fase}/riepilogo/t5_generazione_per_seed.csv')
    for _, g in t5.iterrows():
        s = int(g.seed)
        rec = dict(phase=fase, seed=s, real_prev=g.prev_reale_sviluppo_pct, M0_rows=g.M0_righe_5x, M0_prev=g.M0_prev_5x_pct,
                   M0filt_rows=g.M0filt_righe, M0filt_retained_frac_of_5n=g.M0filt_righe / g.M0_righe_5x,
                   M0filt_accepted_10x_pct=g.M0filt_accettate_10x_pct, M0filt_prev=g.M0filt_prev_pct,
                   M1_rejection_pct=g.M1_rifiuto_pct, M1_prev_draws=g.M1_prev_estrazioni_pct, M1_prev=g.M1_prev_5x_pct,
                   M0_pct_viol_incl_A=g.M0_pct_5x_con_violazioni)
        for mod in ['LR', 'XGB', 'RF']:
            a = t2[(t2.modello == mod)].set_index(['braccio', 'seed']).AUC
            rec[f'{mod}_M0'] = a[('M0', float(s))]; rec[f'{mod}_M0filt'] = a[('M0-filt', float(s))]; rec[f'{mod}_M1'] = a[('M1', float(s))]
            rec[f'{mod}_dAUC_H1c'] = rec[f'{mod}_M0filt'] - rec[f'{mod}_M0']; rec[f'{mod}_dAUC_H2c'] = rec[f'{mod}_M0filt'] - rec[f'{mod}_M1']
        rec['dprev_filt_minus_M0'] = rec['M0filt_prev'] - rec['M0_prev']
        rec['dprev_filt_minus_M1'] = rec['M0filt_prev'] - rec['M1_prev']
        rec['abs_prev_err_M0'] = abs(rec['M0_prev'] - rec['real_prev']); rec['abs_prev_err_M0filt'] = abs(rec['M0filt_prev'] - rec['real_prev'])
        rec['abs_prev_err_M1'] = abs(rec['M1_prev'] - rec['real_prev'])
        mrows.append(rec)
MC = pd.DataFrame(mrows)

# outcome-specific violation (filter removal) rates in the 10x M0 samples (aggregated)
from fase6c_job import rules6c
orow = []
for fase in ['fase6c', 'fase6cs']:
    dev = pd.read_pickle(P / f'02_generazione/{fase}/dati/sviluppo.pkl').reset_index(drop=True)
    for s in MC[MC.phase == fase].seed:
        d = pd.read_pickle(P / f'02_generazione/{fase}/CTGAN/M0/s{s}/syn_10x_nonfiltrato.pkl').reset_index(drop=True)
        rr = rules6c(d, dev); Vm = pd.concat([rr[k].rename(k) for k in ['A'] + ORIG], axis=1).fillna(False).astype(bool)
        bad = Vm.any(axis=1); y = d.DECESSO_EARLY.astype(int)
        orow.append(dict(phase=fase, seed=s, removed_pct_deaths=100 * bad[y == 1].mean(), removed_pct_survivors=100 * bad[y == 0].mean(),
                         removed_pct_deaths_coherence_only=100 * Vm[ORIG].any(axis=1)[y == 1].mean(),
                         removed_pct_survivors_coherence_only=100 * Vm[ORIG].any(axis=1)[y == 0].mean(),
                         removed_pct_deaths_A_only=100 * Vm['A'][y == 1].mean(), removed_pct_survivors_A_only=100 * Vm['A'][y == 0].mean()))
MC = MC.merge(pd.DataFrame(orow), on=['phase', 'seed'])
MC.to_csv(OUT / 'multicentre_per_seed.csv', index=False)

assoc = []
for fase in ['fase6c', 'fase6cs', 'both']:
    d = MC if fase == 'both' else MC[MC.phase == fase]
    for y in ['LR_dAUC_H1c', 'XGB_dAUC_H1c', 'RF_dAUC_H1c', 'LR_dAUC_H2c']:
        xs = ['M0filt_retained_frac_of_5n', 'M0filt_accepted_10x_pct', 'dprev_filt_minus_M0', 'M0_prev', 'abs_prev_err_M0'] if 'H1c' in y else \
             ['dprev_filt_minus_M1', 'M1_rejection_pct', 'M1_prev', 'abs_prev_err_M1', 'M0filt_retained_frac_of_5n']
        for x in xs:
            assoc.append(dict(phase=fase, outcome=y, predictor=x, n_units=len(d), spearman=sp(d[x], d[y]),
                              pearson=np.corrcoef(d[x], d[y])[0, 1], note='n=5 (or 10): descriptive only'))
pd.DataFrame(assoc).to_csv(OUT / 'multicentre_assoc.csv', index=False)

# ---------------------------------------------------------------- 2. replication 6b, G0n vs G0n-filt, 50 splits
auc = []
for arm in ['G0n', 'G0n-filt']:
    for p in sorted((P / '04_predizione/fase6b/TSTR' / arm).glob('r*f*_5x')):
        j = json.load(open(p / 'done.json'))
        auc.append(dict(arm=arm, r=j['r'], f=j['f'], n_sint=j['n_sint'], ev=j['eventi_sint'], **{m: j['modelli'][m]['auc'] for m in ['LR', 'XGB', 'RF']}))
auc = pd.DataFrame(auc)
s2 = pd.read_csv(P / '04_predizione/fase6b/riepilogo/s2_righe_prevalenza_per_file.csv')
s2 = s2[s2.braccio == 'G0n']
a0 = auc[auc.arm == 'G0n'].set_index(['r', 'f']); a1 = auc[auc.arm == 'G0n-filt'].set_index(['r', 'f'])
R6 = s2.set_index(['r', 'f'])[['n_train', 'prev_reale_train', 'pct_accettate_10x', 'righe_5x_filtrato', 'prev_5x_nonfiltrato', 'prev_5x_filtrato']].copy()
for m in ['LR', 'XGB', 'RF']:
    R6[f'{m}_unf'] = a0[m]; R6[f'{m}_filt'] = a1[m]; R6[f'{m}_dAUC'] = a1[m] - a0[m]
R6['dprev'] = R6.prev_5x_filtrato - R6.prev_5x_nonfiltrato
R6['size_ratio'] = R6.righe_5x_filtrato / (5 * R6.n_train)
R6['abs_prev_err_unf'] = (R6.prev_5x_nonfiltrato - R6.prev_reale_train).abs()
R6['d_abs_prev_err'] = (R6.prev_5x_filtrato - R6.prev_reale_train).abs() - R6.abs_prev_err_unf
R6 = R6.reset_index(); R6.to_csv(OUT / 'replication_6b_per_split.csv', index=False)
clus = R6.r.values
rows = []
for m in ['LR', 'XGB', 'RF']:
    y = f'{m}_dAUC'
    for x in ['pct_accettate_10x', 'dprev', 'd_abs_prev_err', 'abs_prev_err_unf', 'prev_5x_nonfiltrato', 'size_ratio']:
        bs = cl_boot(R6, lambda d: sp(d[x], d[y]), clus)
        rows.append(dict(analysis='6b G0n-filt minus G0n', model=m, outcome='dAUC', predictor=x, n=len(R6), spearman=sp(R6[x], R6[y]),
                         ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5)))
    # OLS dAUC ~ dprev + accepted (centred); intercept = dAUC at mean shift
    def coefs(d):
        Xd = d[['dprev', 'pct_accettate_10x']].values.astype(float); Xd = Xd - Xd.mean(axis=0)
        Xd = np.column_stack([np.ones(len(Xd)), Xd]); yv = d[y].values
        beta = np.linalg.lstsq(Xd, yv, rcond=None)[0]; res = yv - Xd @ beta
        return np.r_[beta, 1 - res.var() / yv.var()]
    est = coefs(R6)
    bs = np.array([coefs(R6.iloc[np.concatenate([np.where(clus == c)[0] for c in rng.choice(np.unique(clus), 10)])]) for _ in range(B)])
    for i, nm in enumerate(['intercept(dAUC at mean)', 'dprev (per pp)', 'accepted_10x (per pp)']):
        rows.append(dict(analysis='6b OLS dAUC ~ dprev + accepted', model=m, outcome='dAUC', predictor=nm, n=len(R6), estimate=est[i],
                         ci_lo=np.percentile(bs[:, i], 2.5), ci_hi=np.percentile(bs[:, i], 97.5), r2=est[3]))
    # subgroup: dAUC by tertile of accepted fraction
    for lab, sub in R6.groupby(pd.qcut(R6.pct_accettate_10x, 3, labels=['low accept', 'mid', 'high accept']), observed=True):
        rows.append(dict(analysis='6b dAUC by tertile of accepted %', model=m, predictor=str(lab), n=len(sub), estimate=sub[y].mean(),
                         accepted_range=f'{sub.pct_accettate_10x.min():.1f}-{sub.pct_accettate_10x.max():.1f}'))
pd.DataFrame(rows).to_csv(OUT / 'replication_6b_assoc.csv', index=False)

# ---------------------------------------------------------------- 3. phase-4 exploratory filter (no refill): G0 vs G0-filt, G-cur vs G-cur-filt
ex = pd.read_csv(P / '04_predizione/esplorativa_filtro/per_split.csv')
ex['dAUC'] = ex.auc - ex.auc_originale; ex['dprev'] = ex.prev_dopo - ex.prev_prima
erows = []
for arm, d in ex.groupby('braccio'):
    d = d.reset_index(drop=True); c = d.r.values
    erows.append(dict(arm=arm, predictor='(mean dAUC)', n=len(d), estimate=d.dAUC.mean(), ci_lo=np.percentile(cl_boot(d, lambda z: z.dAUC.mean(), c), 2.5),
                      ci_hi=np.percentile(cl_boot(d, lambda z: z.dAUC.mean(), c), 97.5), retained_pct_mean=d.pct_rimaste.mean()))
    for x in ['pct_rimaste', 'righe_dopo', 'dprev']:
        bs = cl_boot(d, lambda z: sp(z[x], z.dAUC), c)
        erows.append(dict(arm=arm, predictor=x, n=len(d), spearman=sp(d[x], d.dAUC), ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5)))
pd.DataFrame(erows).to_csv(OUT / 'phase4_exploratory_filter_assoc.csv', index=False)

# ---------------------------------------------------------------- 4. H1 / H5: constraint arms vs no-rule arms, phase 4 (CTGAN, LR, 5x)
pr = pd.read_csv(P / '04_predizione/riepilogo_fase6/fase6_per_lavoro_modello.csv')
pr = pr[(pr.regime == 'TSTR') & (pr.dim == '5x') & (pr.modello == 'LR') & (pr.gen == 'CTGAN') & (pr.seed == 20261104)]
pv = pd.read_csv(P / '04_predizione/riepilogo_fase6/t8_prevalenza_decessi_per_file.csv')
pv = pv[(pv.dim == '5x') & (pv.gen == 'CTGAN') & (pv.seed == 20261104)]
ad = pd.read_csv(P / '02_generazione/riepilogo_fase4/addestramenti.csv'); ad = ad[(ad.gen == 'CTGAN') & (ad.seed == 20261104)]
hrows, per = [], []
for a, b_ in [('G1', 'G0'), ('G-TIMA', 'G-cur'), ('G-TIMA', 'G-raw'), ('G-cur', 'G-raw')]:
    x = pr[pr.braccio == a].set_index(['r', 'f']); y = pr[pr.braccio == b_].set_index(['r', 'f'])
    px = pv[pv.braccio == a].set_index(['r', 'f']).prev_sint; py = pv[pv.braccio == b_].set_index(['r', 'f']).prev_sint
    rj = ad[ad.braccio == a].set_index(['r', 'f']).rifiuto_pct
    d = pd.DataFrame({'dAUC': x.auc - y.auc, 'dprev': px - py, 'prev_a': px, 'real_prev': pv[pv.braccio == a].set_index(['r', 'f']).prev_reale_train,
                      'rejection_a': rj}).dropna(subset=['dAUC']).reset_index()
    d['abs_prev_err_a'] = (d.prev_a - d.real_prev).abs()
    d['contrast'] = f'{a} - {b_}'; per.append(d)
    c = d.r.values
    for xv in ['dprev', 'abs_prev_err_a', 'rejection_a', 'prev_a']:
        if d[xv].notna().sum() < 4:
            continue
        bs = cl_boot(d, lambda z: sp(z[xv], z.dAUC), c)
        hrows.append(dict(contrast=f'{a} - {b_}', predictor=xv, n=len(d), mean_dAUC=d.dAUC.mean(), spearman=sp(d[xv], d.dAUC),
                          ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5)))
pd.concat(per).to_csv(OUT / 'phase4_constraint_contrasts_per_split.csv', index=False)
pd.DataFrame(hrows).to_csv(OUT / 'phase4_constraint_contrasts_assoc.csv', index=False)
print('ok')
