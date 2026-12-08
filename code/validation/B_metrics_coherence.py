"""Investigation B: standard fidelity metrics vs clinical-coherence burden (exploratory).
Sources (read-only): 03_metriche_fedelta/riepilogo_fase5/fase5_per_sintetico.csv (per-file metrics, phase 4),
04_predizione/riepilogo_fase6/fase6_per_lavoro_modello.csv (TSTR AUC, LR), results/A_rules/per_file_burden.csv,
results/B_metrics/filter_matched_metrics_per_file.csv (6b, recomputed metrics), 04_predizione/fase6b/TSTR/*/done.json.
Bootstrap: 2000 replicates, seed 20261206; clusters = repetitions (r) for CTGAN (10), splits for TVAE/GC (10, 2 reps only).
Output: results/B_metrics/*.csv"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

P = Path('/path/to/researcher_home/TIMA_NEJMAI'); V = Path('/path/to/researcher_home/TIMA_NEJMAI_COMPUTATIONAL_VALIDATION')
OUT = V / 'results/B_metrics'; OUT.mkdir(parents=True, exist_ok=True)
B, SEED = 2000, 20261206
rng = np.random.default_rng(SEED)
METRICS = ['quality', 'column_shapes', 'column_pair_trends', 'pt_tutte', 'pt_comune', 'dist_auc', 'pmse', 'tstr_auc_lr']
BURD = ['pct_S1_any_original', 'pct_S2_math_struct', 'pct_S3_math_struct_clin', 'pct_S3s_strict_core']

f5 = pd.read_csv(P / '03_metriche_fedelta/riepilogo_fase5/fase5_per_sintetico.csv')
f5 = f5[(f5.dim == '5x')].rename(columns={'braccio': 'arm'})
pr = pd.read_csv(P / '04_predizione/riepilogo_fase6/fase6_per_lavoro_modello.csv')
pr = pr[(pr.regime == 'TSTR') & (pr.dim == '5x') & (pr.modello == 'LR')].rename(columns={'braccio': 'arm', 'auc': 'tstr_auc_lr'})
pr['seed'] = pr.seed.astype(int)
A = pd.read_csv(V / 'results/A_rules/per_file_burden.csv')
A = A[(A.phase == '4') & (A['size'] == '5x')].copy()
for c in ['r', 'f', 'seed']:
    A[c] = A[c].astype(int)
M = f5.merge(A[['gen', 'arm', 'r', 'f', 'seed'] + BURD + ['mean_rules_violated']], on=['gen', 'arm', 'r', 'f', 'seed'], how='left')
M = M.merge(pr[['gen', 'arm', 'r', 'f', 'seed', 'tstr_auc_lr']], on=['gen', 'arm', 'r', 'f', 'seed'], how='left')
assert M[BURD[0]].notna().all()
M['cohort'] = np.where(M.arm.isin(['G0', 'G1']), 'covid', 'endocarditis')
M.to_csv(OUT / 'per_file_metrics_burden.csv', index=False)
Mp = M[M.tipo == 'primario']


def sp(x, y):
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 4 or np.nanstd(x[ok]) == 0 or np.nanstd(y[ok]) == 0:
        return np.nan
    return spearmanr(x[ok], y[ok]).statistic


# ---------------------------------------------------------------- (a) within cohort x generator x group
rows = []
for (gen, arm), d in Mp.groupby(['gen', 'arm']):
    d = d.reset_index(drop=True)
    clus = d.r.values if gen == 'CTGAN' else np.arange(len(d))
    uc = np.unique(clus)
    for b in BURD:
        for m in METRICS:
            est = sp(d[b].values, d[m].values)
            if np.isnan(est):
                rows.append(dict(gen=gen, arm=arm, burden=b, metric=m, n_files=len(d), rho=np.nan)); continue
            bs = []
            for _ in range(B):
                pick = rng.choice(uc, len(uc), replace=True)
                idx = np.concatenate([np.where(clus == c)[0] for c in pick])
                bs.append(sp(d[b].values[idx], d[m].values[idx]))
            bs = np.array(bs, float)
            rows.append(dict(gen=gen, arm=arm, burden=b, metric=m, n_files=len(d), clusters=len(uc),
                             cluster_unit='repetition' if gen == 'CTGAN' else 'split', rho=est,
                             ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5),
                             burden_mean=d[b].mean(), burden_min=d[b].min(), burden_max=d[b].max()))
W = pd.DataFrame(rows); W.to_csv(OUT / 'within_group_spearman.csv', index=False)

# ---------------------------------------------------------------- (b) between groups (units = gen x arm)
U = Mp.groupby(['cohort', 'gen', 'arm'])[METRICS + BURD].mean().reset_index()
U.to_csv(OUT / 'unit_means.csv', index=False)
brow = []
VARS = METRICS + BURD
cubes = {}
for gen, dg in Mp.groupby('gen'):
    arms = sorted(dg.arm.unique())
    piv = {a: dg[dg.arm == a].set_index(['r', 'f'])[VARS] for a in arms}
    idx = sorted(set.intersection(*[set(v.index) for v in piv.values()]))
    cubes[gen] = (arms, np.stack([piv[a].loc[idx].values for a in arms], axis=1))   # split x arm x var
boot_units = []
for _ in range(B):
    rec = []
    for gen, (arms, cube) in cubes.items():
        pick = rng.integers(0, cube.shape[0], cube.shape[0])
        mm = np.nanmean(cube[pick], axis=0)
        for i, a in enumerate(arms):
            rec.append([gen, a] + list(mm[i]))
    boot_units.append(pd.DataFrame(rec, columns=['gen', 'arm'] + VARS))
for coh in ['covid', 'endocarditis', 'all']:
    Uc = U if coh == 'all' else U[U.cohort == coh]
    keep = set(zip(Uc.gen, Uc.arm))
    bsub = [Ub[[(g_, a_) in keep for g_, a_ in zip(Ub.gen, Ub.arm)]] for Ub in boot_units]
    for b in BURD:
        for m in METRICS:
            est = sp(Uc[b].values, Uc[m].values)
            bs = []
            for Ub in bsub:
                bs.append(sp(Ub[b].values, Ub[m].values))
            bs = np.array(bs, float)
            brow.append(dict(cohort=coh, burden=b, metric=m, units=len(Uc), rho=est,
                             ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5)))
pd.DataFrame(brow).to_csv(OUT / 'between_group_spearman.csv', index=False)

# ---------------------------------------------------------------- (c) paired contrasts, same split and generator
crow = []
for gen in ['CTGAN', 'TVAE', 'GC']:
    for a, b_ in [('G0', 'G1'), ('G-cur', 'G-TIMA'), ('G-cur', 'G-raw')]:
        x = Mp[(Mp.gen == gen) & (Mp.arm == a)].set_index(['r', 'f']); y = Mp[(Mp.gen == gen) & (Mp.arm == b_)].set_index(['r', 'f'])
        common = x.index.intersection(y.index)
        x, y = x.loc[common], y.loc[common]
        clus = np.array([i[0] for i in common]) if gen == 'CTGAN' else np.arange(len(common))
        uc = np.unique(clus)
        for m in METRICS + BURD:
            dlt = (x[m] - y[m]).values
            sd = np.sqrt((x[m].var() + y[m].var()) / 2)
            bs = []
            for _ in range(B):
                pick = rng.choice(uc, len(uc), replace=True)
                idx = np.concatenate([np.where(clus == c)[0] for c in pick])
                bs.append(np.nanmean(dlt[idx]))
            crow.append(dict(gen=gen, contrast=f'{a} - {b_}', metric=m, n_splits=len(common), mean_a=x[m].mean(), mean_b=y[m].mean(),
                             delta=np.nanmean(dlt), ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5),
                             sd_between_splits=sd, std_delta=np.nanmean(dlt) / sd if sd > 0 else np.nan,
                             splits_a_higher=int((dlt > 0).sum())))
pd.DataFrame(crow).to_csv(OUT / 'paired_contrasts.csv', index=False)

# ---------------------------------------------------------------- (d) 6b filter-matched (same generator and seed)
fm = V / 'results/B_metrics/filter_matched_metrics_per_file.csv'
if fm.exists():
    F = pd.read_csv(fm)
    auc = []
    for arm in ['G0n', 'G0n-filt', 'G-base-TIMA']:
        for p in sorted((P / '04_predizione/fase6b/TSTR' / arm).glob('r*f*_5x')):
            j = json.load(open(p / 'done.json'))
            auc.append(dict(arm=arm, r=j['r'], f=j['f'], tstr_auc_lr=j['modelli']['LR']['auc'] if j.get('stimabile') else np.nan))
    auc = pd.DataFrame(auc)
    frow = []
    for arm, unf, fil in [('G0n', 'unfiltered_5x', 'filtered_5x_refilled'), ('G0n', 'unfiltered_5x', 'violators_removed_no_refill'),
                          ('G-base-TIMA', 'unfiltered_5x', 'filtered_5x_refilled'), ('G-base-TIMA', 'unfiltered_5x', 'violators_removed_no_refill')]:
        x = F[(F.arm == arm) & (F.variant == unf)].set_index(['r', 'f']); y = F[(F.arm == arm) & (F.variant == fil)].set_index(['r', 'f'])
        common = x.index.intersection(y.index); x, y = x.loc[common], y.loc[common]
        if len(common) < 4:
            continue
        clus = np.array([i[0] for i in common]); uc = np.unique(clus)
        for m in ['quality', 'column_shapes', 'column_pair_trends', 'pt_all', 'dist_auc', 'pmse', 'n_syn']:
            dlt = (y[m] - x[m]).values
            bs = [np.mean(dlt[np.concatenate([np.where(clus == c)[0] for c in rng.choice(uc, len(uc))])]) for _ in range(B)]
            rho = sp(x.pct_violating_in_unfiltered_5x.values, dlt)
            frow.append(dict(arm=arm, comparison=f'{fil} - {unf}', metric=m, n_splits=len(common), mean_unfiltered=x[m].mean(),
                             mean_other=y[m].mean(), delta=dlt.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                             sd_unfiltered_between_splits=x[m].std(), splits_other_higher=int((dlt > 0).sum()),
                             spearman_delta_vs_pct_violating=rho, pct_violating_mean=x.pct_violating_in_unfiltered_5x.mean()))
    pd.DataFrame(frow).to_csv(OUT / 'filter_matched_contrasts.csv', index=False)
    # TSTR delta vs pct violating (G0n-filt - G0n)
    a0 = auc[auc.arm == 'G0n'].set_index(['r', 'f']).tstr_auc_lr; a1 = auc[auc.arm == 'G0n-filt'].set_index(['r', 'f']).tstr_auc_lr
    pv = F[(F.arm == 'G0n') & (F.variant == 'unfiltered_5x')].set_index(['r', 'f']).pct_violating_in_unfiltered_5x
    dd = pd.DataFrame({'d_auc': a1 - a0, 'pct_viol': pv, 'auc_unf': a0}).dropna()
    clus = np.array([i[0] for i in dd.index]); uc = np.unique(clus)
    bs = [sp(dd.pct_viol.values[idx], dd.d_auc.values[idx]) for idx in
          (np.concatenate([np.where(clus == c)[0] for c in rng.choice(uc, len(uc))]) for _ in range(B))]
    bs2 = [sp(dd.pct_viol.values[idx], dd.auc_unf.values[idx]) for idx in
           (np.concatenate([np.where(clus == c)[0] for c in rng.choice(uc, len(uc))]) for _ in range(B))]
    pd.DataFrame([dict(analysis='6b G0n: spearman(pct violating, dAUC filt-unf)', n=len(dd), rho=sp(dd.pct_viol.values, dd.d_auc.values),
                       ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5)),
                  dict(analysis='6b G0n: spearman(pct violating, AUC unfiltered)', n=len(dd), rho=sp(dd.pct_viol.values, dd.auc_unf.values),
                       ci_lo=np.nanpercentile(bs2, 2.5), ci_hi=np.nanpercentile(bs2, 97.5))]).to_csv(OUT / 'tstr_vs_violation_6b.csv', index=False)

# ---------------------------------------------------------------- manuscript statement check
chk = []
def g(gen, arm, m, tipo='primary'):
    return M[(M.gen == gen) & (M.arm == arm) & (M.tipo == ('primario' if tipo == 'primary' else 'sensibilità seed'))][m].mean()
for gen, arm, m, claim in [('CTGAN', 'G0', 'quality', 0.893), ('CTGAN', 'G1', 'quality', 0.897), ('CTGAN', 'G-cur', 'quality', 0.920),
                           ('CTGAN', 'G-TIMA', 'quality', 0.915), ('GC', 'G-cur', 'quality', 0.914), ('CTGAN', 'G0', 'dist_auc', 0.840),
                           ('CTGAN', 'G1', 'dist_auc', 0.819), ('CTGAN', 'G-cur', 'dist_auc', 0.894), ('CTGAN', 'G-TIMA', 'dist_auc', 0.895),
                           ('CTGAN', 'G0', 'pmse', 0.053), ('CTGAN', 'G1', 'pmse', 0.043), ('CTGAN', 'G-raw', 'quality', 0.900),
                           ('CTGAN', 'G-cur', 'pmse', 0.069), ('CTGAN', 'G-TIMA', 'pmse', 0.066)]:
    chk.append(dict(statement=f'{gen} {arm} {m}', manuscript=claim, recomputed_mean_primary=g(gen, arm, m),
                    burden_S1=g(gen, arm, 'pct_S1_any_original')))
pd.DataFrame(chk).to_csv(OUT / 'manuscript_statement_check.csv', index=False)
print('ok')
