"""Diagnostic figures for Investigations A, B, E (aggregated results only). Palette: dataviz reference categorical slots 1-3."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
V = Path('/path/to/researcher_home/TIMA_NEJMAI_COMPUTATIONAL_VALIDATION'); FIG = V / 'diagnostic_figures'; FIG.mkdir(exist_ok=True)
C = ['#257de0', '#f47230', '#00b894', '#f2a600']
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666666',
                     'axes.labelcolor': '#191919', 'xtick.color': '#666666', 'ytick.color': '#666666'})

# ---- A: burden by rule set
s = pd.read_csv(V / 'results/A_rules/summary_burden.csv')
sel = [('4', 'CTGAN', 'G0', '5x', 'Covid G0, CTGAN'), ('4', 'TVAE', 'G0', '5x', 'Covid G0, TVAE'), ('4', 'GC', 'G0', '5x', 'Covid G0, GC'),
       ('4', 'CTGAN', 'G-raw', '5x', 'Raw, CTGAN'), ('4', 'TVAE', 'G-raw', '5x', 'Raw, TVAE'), ('4', 'GC', 'G-raw', '5x', 'Raw, GC'),
       ('4', 'CTGAN', 'G-cur', '5x', 'Curated, CTGAN'), ('4', 'TVAE', 'G-cur', '5x', 'Curated, TVAE'), ('4', 'GC', 'G-cur', '5x', 'Curated, GC'),
       ('6b', 'CTGAN', 'G0n', '10x_unfiltered', 'Covid G0n (6b)'), ('6b', 'CTGAN', 'G-base-TIMA', '10x_unfiltered', 'G-base-TIMA (6b)'),
       ('fase6c', 'CTGAN', 'M0', '5x_unfiltered_first5n', 'Multicentre M0 (6c)'), ('fase6cs', 'CTGAN', 'M0', '5x_unfiltered_first5n', 'Multicentre M0 (6c-S)')]
rows = []
for ph, g, a, sz, lab in sel:
    r = s[(s.phase.astype(str) == ph) & (s.gen == g) & (s.arm == a) & (s['size'] == sz) & (s.tipo.isin(['primary', '-']))].iloc[0]
    rows.append([lab, r['pct_S1_any_original__mean'], r['pct_S3_math_struct_clin__mean'], r['pct_S3s_strict_core__mean'], r['pct_S4_context_dep__mean']])
d = pd.DataFrame(rows, columns=['lab', 'Any original rule', 'Math + structural + clinical (S3)', 'Strict core', 'Context-dependent only set (S4)'])
fig, ax = plt.subplots(figsize=(8, 6.5))
y = np.arange(len(d)); h = 0.2
for i, col in enumerate(d.columns[1:]):
    ax.barh(y + (i - 1.5) * h, d[col], height=h - 0.02, color=C[i], label=col)
ax.set_yticks(y); ax.set_yticklabels(d.lab); ax.invert_yaxis(); ax.set_xlabel('Synthetic records violating, % (mean over files)')
ax.legend(frameon=False, loc='lower right'); ax.grid(axis='x', color='#e5e5e5'); ax.set_axisbelow(True)
ax.set_title('Rule-violation burden by rule set (unfiltered synthetic data)', loc='left')
fig.tight_layout(); fig.savefig(FIG / 'A_burden_by_rule_set.png', dpi=160); plt.close(fig)

# ---- B: quality and classifier AUC vs burden, per file (primary, 5x)
M = pd.read_csv(V / 'results/B_metrics/per_file_metrics_burden.csv'); M = M[M.tipo == 'primario']
fig, axs = plt.subplots(2, 3, figsize=(11, 6.5), sharey='row')
for j, gen in enumerate(['CTGAN', 'TVAE', 'GC']):
    for i, m in enumerate(['quality', 'dist_auc']):
        ax = axs[i, j]
        for k, arm in enumerate(['G0', 'G1', 'G-raw', 'G-cur', 'G-TIMA']):
            x = M[(M.gen == gen) & (M.arm == arm)]
            mk = 'o' if arm in ('G0', 'G1') else 's'
            col = {'G0': C[0], 'G1': C[1], 'G-raw': C[2], 'G-cur': C[3], 'G-TIMA': '#6a4ce2'}[arm]
            ax.scatter(x.pct_S1_any_original, x[m], s=14, color=col, alpha=0.7, marker=mk, label=arm, edgecolor='white', linewidth=0.4)
        ax.set_title(f'{gen}', loc='left'); ax.grid(color='#eeeeee'); ax.set_axisbelow(True)
        if j == 0: ax.set_ylabel({'quality': 'SDV quality score', 'dist_auc': 'Real-vs-synthetic AUC'}[m])
        if i == 1: ax.set_xlabel('Records violating any original rule, %')
axs[0, 2].legend(frameon=False, fontsize=8, loc='lower left')
fig.suptitle('Fidelity metrics vs violation burden, one point per synthetic file (5x, primary seed)', x=0.01, ha='left')
fig.tight_layout(); fig.savefig(FIG / 'B_metrics_vs_burden.png', dpi=160); plt.close(fig)

fm = V / 'results/B_metrics/filter_matched_metrics_per_file.csv'
if fm.exists():
    F = pd.read_csv(fm)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, m, lab in zip(axs, ['quality', 'dist_auc', 'pmse'], ['SDV quality', 'Real-vs-synthetic AUC', 'pMSE']):
        for k, arm in enumerate(['G0n', 'G-base-TIMA']):
            u = F[(F.arm == arm) & (F.variant == 'unfiltered_5x')].set_index(['r', 'f'])
            f_ = F[(F.arm == arm) & (F.variant == 'filtered_5x_refilled')].set_index(['r', 'f'])
            c = u.index.intersection(f_.index)
            ax.scatter(u.loc[c, m], f_.loc[c, m], s=14, color=C[k], label=arm, edgecolor='white', linewidth=0.4)
        lo, hi = ax.get_xlim(); lo = min(lo, ax.get_ylim()[0]); hi = max(hi, ax.get_ylim()[1])
        ax.plot([lo, hi], [lo, hi], color='#999999', lw=1, ls='--'); ax.set_xlabel(f'{lab}, unfiltered'); ax.set_ylabel(f'{lab}, filtered')
        ax.grid(color='#eeeeee'); ax.set_axisbelow(True)
    axs[0].legend(frameon=False)
    fig.suptitle('Same generator and seed (6b): metrics before vs after removing rule-violating records', x=0.01, ha='left')
    fig.tight_layout(); fig.savefig(FIG / 'B_filter_matched_metrics.png', dpi=160); plt.close(fig)

# ---- E
R = pd.read_csv(V / 'results/E_generators/replication_6b_per_split.csv')
MC = pd.read_csv(V / 'results/E_generators/multicentre_per_seed.csv')
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
axs[0].scatter(R.pct_accettate_10x, R.LR_dAUC, s=14, color=C[0], edgecolor='white', linewidth=0.4)
axs[0].set_xlabel('Accepted % of 10x sample'); axs[0].set_ylabel('ΔAUC, G0n-filt − G0n (LR)'); axs[0].set_title('6b, 50 splits', loc='left')
axs[1].scatter(R.dprev, R.LR_dAUC, s=14, color=C[0], edgecolor='white', linewidth=0.4)
axs[1].set_xlabel('Δ synthetic death rate, pp'); axs[1].set_title('6b, 50 splits', loc='left')
for k, ph in enumerate(['fase6c', 'fase6cs']):
    x = MC[MC.phase == ph]
    axs[2].scatter(100 * x.M0filt_retained_frac_of_5n, x.LR_dAUC_H1c, s=30, color=C[k], label={'fase6c': '6c', 'fase6cs': '6c-S'}[ph], edgecolor='white')
axs[2].set_xlabel('M0-filt rows, % of 5n'); axs[2].set_ylabel('ΔAUC H1c (LR)'); axs[2].set_title('Multicentre, 5 seeds each', loc='left'); axs[2].legend(frameon=False)
for ax in axs:
    ax.axhline(0, color='#999999', lw=1); ax.grid(color='#eeeeee'); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(FIG / 'E_dAUC_vs_prevalence_retention.png', dpi=160); plt.close(fig)
print('figures ok')
