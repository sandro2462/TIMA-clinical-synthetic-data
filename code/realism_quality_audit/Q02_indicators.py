"""Response-quality audit, step 2: deterministic computation of the frozen criteria (FROZEN_RESPONSE_QUALITY_CRITERIA.md,
SHA-256 845e6f8a...). Single run after this script is hashed. Uses ONLY blinded/ (no answer key, no accuracy).
Permutation seed 20261207, 20,000 permutations.
Outputs (indicators/):
  Q_index_worksheets.csv          criterion 0.3 index worksheet per file
  Q_c1_completeness.csv           criterion 1
  Q_c2_c4_pattern_tests.csv       criteria 2 and 4: 24 tests per index worksheet with Holm
  Q_c3_degeneracy.csv             criterion 3 (+ IRV descriptive)
  Q_c2_descriptive.csv            criterion 2 descriptive items (exact run probability, other raters, halves)
  Q_c4_nonindex_descriptive.csv   criterion 4 on non-index filled worksheets (descriptive)
  Q_c6_within_file_pairs.csv      criterion 6
  Q_c7_cross_file_pairs.csv       criterion 7 (all filled worksheets; flags on index pairs)
  Q_c8_annotations.csv            criterion 8 material for coding by assessors (verbatim)
  Q_c9_metadata_flags.csv         criterion 9 (descriptive only)
  Q_c10_signatures.csv            criterion 10
  Q_c11_profile_content.csv       criterion 11
  Q_provisional_codes.csv         algorithmic provisional codes (B1-B4, B5 unsigned clause, B7, C3-C5) with evidence
  WITHHELD_c5_confidence_appendix.csv   criterion 5 (descriptive; released to assessors only after their hashes)
"""
import itertools, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

W = Path('/path/to/researcher_home/TIMA_REALISM_QUALITY_AUDIT_WORK'); B = W / 'blinded'; O = W / 'indicators'; O.mkdir(exist_ok=True)
SEED, NPERM, MINLEN, ALPHA = 20261207, 20000, 20, 0.05
rng = np.random.default_rng(SEED)
resp = pd.read_csv(B / 'responses_all_sheets.csv', dtype=str).fillna('')
inv = pd.read_csv(B / 'sheet_inventory.csv')
meta = pd.read_csv(B / 'workbook_metadata.csv')
instr = pd.read_csv(B / 'instructions_diff.csv').fillna('')
pcc = pd.read_csv(B / 'profile_content_check.csv').fillna('')
resp['a'] = resp.answer.where(resp.answer.isin(['R', 'S']), '')
resp['c'] = pd.to_numeric(resp.confidence.where(resp.confidence.isin(list('12345')), ''), errors='coerce')
resp = resp.sort_values(['rater', 'sheet_position', 'profile'])
PROF = sorted(resp.profile.unique()); assert len(PROF) == 100
raters = sorted(resp.rater.unique())

def vecs(r, sheet):
    g = resp[(resp.rater == r) & (resp.sheet == sheet)].set_index('profile').reindex(PROF)
    a = np.array([1.0 if x == 'R' else (0.0 if x == 'S' else np.nan) for x in g.a])
    c = g.c.values.astype(float)
    return a, c, g

# ---------- 0.2 filled worksheets, 0.3 index worksheet
inv['n_valid_a'] = [int(np.sum(~np.isnan(vecs(r, s)[0]))) for r, s in zip(inv.rater, inv.sheet)]
inv['n_valid_c'] = [int(np.sum(~np.isnan(vecs(r, s)[1]))) for r, s in zip(inv.rater, inv.sheet)]
raw_nonempty = resp.assign(ne=(resp.answer_raw.str.strip() != '') | (resp.confidence_raw.str.strip() != '')).groupby(['rater', 'sheet']).ne.sum()
inv['filled'] = [raw_nonempty.get((r, s), 0) > 0 for r, s in zip(inv.rater, inv.sheet)]
inv['signed_match'] = inv.signed.astype(bool) & (inv.name_field_matches_this_file.astype(str) == 'True')
idx = {}
for r, g in inv[inv.filled].groupby('rater'):
    g = g.sort_values(['n_valid_a', 'n_valid_c', 'signed_match', 'sheet_position'], ascending=[False, False, False, True])
    idx[r] = g.sheet.iloc[0]
IDX = pd.DataFrame([dict(rater=r, index_sheet=idx.get(r, ''), index_sheet_position=int(inv[(inv.rater == r) & (inv.sheet == idx[r])].sheet_position.iloc[0]) if r in idx else '',
                         n_filled_sheets=int(inv[(inv.rater == r)].filled.sum())) for r in raters])
IDX.to_csv(O / 'Q_index_worksheets.csv', index=False)

# ---------- helpers
def longest_run(x):
    best = cur = 0; prev = None
    for v in x:
        if np.isnan(v): cur = 0; prev = None; continue
        cur = cur + 1 if v == prev else 1; prev = v; best = max(best, cur)
    return best
def n_runs(x):  # runs among valid values; non-valid break runs (each valid segment starts a run)
    runs = 0; prev = None
    for v in x:
        if np.isnan(v): prev = None; continue
        if v != prev: runs += 1
        prev = v
    return runs
def acf_abs(x, k):
    m = np.nanmean(x); y = x - m; den = np.nansum(y ** 2)
    pr = y[:-k] * y[k:]; ok = ~np.isnan(pr)
    if den == 0 or ok.sum() < 2: return np.nan
    return abs(np.sum(pr[ok]) / den)
def perm_stats(x):
    s = {'L': longest_run(x), 'runs': n_runs(x)}
    for k in range(1, 11): s[f'acf{k}'] = acf_abs(x, k)
    return s
def perm_tests(x, label):
    """within-rater permutation of valid values among valid positions (non-valid fixed)"""
    pos = np.where(~np.isnan(x))[0]; vals = x[pos]
    out = []
    if len(pos) < MINLEN or len(np.unique(vals)) < 2:
        why = 'not assessable (<20 valid)' if len(pos) < MINLEN else 'undefined (degenerate column)'
        for t in ['L'] + ['runs'] + [f'acf{k}' for k in range(1, 11)]:
            out.append(dict(variable=label, test=t, observed=np.nan, p=np.nan, note=why))
        return out
    obs = perm_stats(x)
    P = {t: [] for t in obs}
    y = x.copy()
    for _ in range(NPERM):
        y[pos] = rng.permutation(vals); s = perm_stats(y)
        for t in s: P[t].append(s[t])
    for t in obs:
        a = np.array(P[t], float)
        if t == 'L': p = (1 + np.sum(a >= obs[t])) / (1 + NPERM); side = 'upper'
        elif t == 'runs':
            mu = a.mean(); p = (1 + np.sum(np.abs(a - mu) >= abs(obs[t] - mu) - 1e-12)) / (1 + NPERM); side = 'two-sided'
        else: p = (1 + np.sum(a >= obs[t] - 1e-12)) / (1 + NPERM); side = 'upper (absolute ACF)'
        out.append(dict(variable=label, test=t, observed=obs[t], p=p, note=side))
    return out
def holm(ps):
    ps = np.asarray(ps, float); ok = ~np.isnan(ps); m = ok.sum(); rej = np.zeros(len(ps), bool); thr = np.full(len(ps), np.nan)
    order = np.argsort(np.where(ok, ps, np.inf)); stop = False
    for i, j in enumerate(order[:m]):
        thr[j] = ALPHA / (m - i)
        if not stop and ps[j] <= thr[j]: rej[j] = True
        else: stop = True
    return rej, thr, m
def exact_longest_run_prob(x, L):
    """P(longest run >= L) for an iid sequence of len(valid) with the rater's own category probabilities (descriptive)."""
    v = x[~np.isnan(x)]; n = len(v)
    if n == 0 or L <= 1: return np.nan
    cats, cnt = np.unique(v, return_counts=True); p = cnt / n
    # state: (last category, current run length < L); probability of never reaching L
    st = {(k, 1): p[k] for k in range(len(cats))}
    for _ in range(n - 1):
        new = {}
        for (k, l), pr in st.items():
            for k2 in range(len(cats)):
                if k2 == k:
                    if l + 1 >= L: continue
                    key = (k, l + 1)
                else: key = (k2, 1)
                new[key] = new.get(key, 0) + pr * p[k2]
        st = new
    return 1 - sum(st.values()) if L > 1 else 1.0
def joint(a, c):
    return np.where(np.isnan(a) | np.isnan(c), np.nan, a * 10 + c)
def longest_common_block(j1, j2):
    best = cur = 0
    for u, v in zip(j1, j2):
        if not (np.isnan(u) or np.isnan(v)) and u == v: cur += 1; best = max(best, cur)
        else: cur = 0
    return best
def longest_recurring_block(j):
    n = len(j); best = 0
    for s in range(1, n):
        cur = 0
        for t in range(n - s):
            u, v = j[t], j[t + s]
            if not (np.isnan(u) or np.isnan(v)) and u == v: cur += 1; best = max(best, cur)
            else: cur = 0
    return best
def miss_location(x):
    m = np.isnan(x)
    if not m.any(): return 'none'
    if m.all(): return 'all missing'
    w = np.where(~m)[0]; first, last = w[0], w[-1]
    lead, trail = first, len(x) - 1 - last
    interior = m[first:last + 1].sum()
    parts = []
    if lead: parts.append(f'leading block {lead}')
    if trail: parts.append(f'terminal block {trail}')
    if interior:
        segs = np.diff(np.concatenate([[0], m[first:last + 1].astype(int), [0]]))
        nseg = int((segs == 1).sum()); parts.append(f'interior {int(interior)} in {nseg} segment(s)')
    return '; '.join(parts)

# ---------- criteria 1-4 on index worksheets
c1, c3, tests, c2d, nonidx = [], [], [], [], []
V = {}
for r in raters:
    s = idx[r]; a, c, g = vecs(r, s); V[r] = (a, c)
    raw = resp[(resp.rater == r) & (resp.sheet == s)]
    inval_a = raw[raw.answer == 'INVALID'].answer_raw.tolist(); inval_c = raw[raw.confidence == 'INVALID'].confidence_raw.tolist()
    c1.append(dict(rater=r, index_sheet=s, valid_answers=int((~np.isnan(a)).sum()), valid_confidences=int((~np.isnan(c)).sum()),
                   empty_answers=int((raw.answer_raw.str.strip() == '').sum()), empty_confidences=int((raw.confidence_raw.str.strip() == '').sum()),
                   invalid_answers=len(inval_a), invalid_confidences=len(inval_c), invalid_values_verbatim=' | '.join(map(str, inval_a + inval_c)),
                   answer_without_valid_conf=int((~np.isnan(a) & np.isnan(c)).sum()), conf_without_valid_answer=int((np.isnan(a) & ~np.isnan(c)).sum()),
                   missing_location_answers=miss_location(a), missing_location_conf=miss_location(c),
                   protocol_100_met=bool((~np.isnan(a)).sum() == 100 and (~np.isnan(c)).sum() == 100)))
    va, vc = a[~np.isnan(a)], c[~np.isnan(c)]
    c3.append(dict(rater=r, index_sheet=s, n_valid_answers=len(va), n_valid_conf=len(vc),
                   degenerate_RS=bool(len(va) >= MINLEN and len(np.unique(va)) == 1),
                   degenerate_conf=bool(len(vc) >= MINLEN and len(np.unique(vc)) == 1),
                   pct_R=100 * va.mean() if len(va) else np.nan, conf_SD_IRV=vc.std(ddof=1) if len(vc) > 1 else np.nan,
                   n_conf_categories_used=len(np.unique(vc)),
                   conf_distribution=' '.join(f'{int(k)}:{int((vc == k).sum())}' for k in range(1, 6))))
    T = perm_tests(a, 'RS') + perm_tests(c, 'confidence')
    rej, thr, m = holm([t['p'] for t in T])
    for t, rj, th in zip(T, rej, thr): tests.append(dict(rater=r, index_sheet=s, **t, holm_threshold=th, holm_family_size=m, holm_reject=bool(rj)))
    # criterion 2 descriptive
    for lab, x in [('RS', a), ('confidence', c)]:
        L = longest_run(x)
        # where is the longest run? positions
        best = cur = 0; end = -1; prev = None
        for i, v in enumerate(x):
            if np.isnan(v): cur = 0; prev = None; continue
            cur = cur + 1 if v == prev else 1; prev = v
            if cur > best: best, end = cur, i
        st = end - best + 1
        others = 0
        for r2 in raters:
            if r2 == r: continue
            a2, c2_ = vecs(r2, idx[r2])[:2]; x2 = a2 if lab == 'RS' else c2_
            if best and longest_run(x2[st:end + 1]) >= math.ceil(best / 2): others += 1
        h1, h2 = x[:50], x[50:]
        c2d.append(dict(rater=r, variable=lab, longest_run=L, run_profiles=f'{PROF[st]}-{PROF[end]}' if best else '',
                        exact_iid_prob_longest_run_ge_obs=exact_longest_run_prob(x, L),
                        n_other_raters_with_run_ge_half_same_positions=others,
                        L_first50=longest_run(h1), L_last50=longest_run(h2),
                        SD_first50=np.nanstd(h1, ddof=1) if np.sum(~np.isnan(h1)) > 1 else np.nan,
                        SD_last50=np.nanstd(h2, ddof=1) if np.sum(~np.isnan(h2)) > 1 else np.nan))
    # criterion 4 on non-index filled worksheets (descriptive)
    for s2 in inv[(inv.rater == r) & inv.filled & (inv.sheet != s)].sheet:
        a2, c2_, _ = vecs(r, s2)
        T2 = perm_tests(a2, 'RS') + perm_tests(c2_, 'confidence'); rej2, _, m2 = holm([t['p'] for t in T2])
        nonidx.append(dict(rater=r, sheet=s2, n_valid_answers=int((~np.isnan(a2)).sum()), holm_family_size=m2,
                           n_holm_reject=int(rej2.sum()), rejected_tests=' '.join(f"{t['variable']}:{t['test']}" for t, rj in zip(T2, rej2) if rj),
                           longest_recurring_joint_block=longest_recurring_block(joint(a2, c2_))))
    nonidx.append(dict(rater=r, sheet=s + ' (INDEX)', n_valid_answers=int((~np.isnan(a)).sum()), holm_family_size=m,
                       n_holm_reject=int(rej.sum()), rejected_tests=' '.join(f"{t['variable']}:{t['test']}" for t, rj in zip(T, rej) if rj),
                       longest_recurring_joint_block=longest_recurring_block(joint(a, c))))
pd.DataFrame(c1).to_csv(O / 'Q_c1_completeness.csv', index=False)
pd.DataFrame(c3).to_csv(O / 'Q_c3_degeneracy.csv', index=False)
TT = pd.DataFrame(tests); TT.to_csv(O / 'Q_c2_c4_pattern_tests.csv', index=False)
pd.DataFrame(c2d).to_csv(O / 'Q_c2_descriptive.csv', index=False)
pd.DataFrame(nonidx).to_csv(O / 'Q_c4_nonindex_descriptive.csv', index=False)

# ---------- criterion 7 (computed first: C4 facts feed the criterion 6 reference)
filled = inv[inv.filled][['rater', 'sheet']].values.tolist()
sha = meta.set_index('rater').file_sha256
def pair_stats(r1, s1, r2, s2):
    a1, c1_, _ = vecs(r1, s1); a2, c2_, _ = vecs(r2, s2)
    okA = ~np.isnan(a1) & ~np.isnan(a2)
    j1, j2 = joint(a1, c1_), joint(a2, c2_); okJ = ~np.isnan(j1) & ~np.isnan(j2)
    nA, nJ = int(okA.sum()), int(okJ.sum())
    agr = float(np.mean(a1[okA] == a2[okA])) if nA else np.nan
    if nA:
        pa, pb = a1[okA].mean(), a2[okA].mean(); pe = pa * pb + (1 - pa) * (1 - pb)
        kap = (agr - pe) / (1 - pe) if pe < 1 else np.nan
    else: kap = np.nan
    Jk = int(np.sum(j1[okJ] == j2[okJ])) if nJ else 0
    # expected joint agreement from each rater's own marginals (over the 10 joint categories)
    cats = [x * 10 + y for x in (0, 1) for y in range(1, 6)]
    v1, v2 = j1[~np.isnan(j1)], j2[~np.isnan(j2)]
    eJ = sum((np.mean(v1 == k) if len(v1) else 0) * (np.mean(v2 == k) if len(v2) else 0) for k in cats)
    eitherJ = ~np.isnan(j1) | ~np.isnan(j2)
    exact_identity = bool(eitherJ.sum() >= MINLEN and np.all(okJ[eitherJ]) and np.all(j1[eitherJ] == j2[eitherJ])
                          and len(np.unique(a1[~np.isnan(a1)])) >= 2 and len(np.unique(c1_[~np.isnan(c1_)])) >= 2)
    # disagreement in either column, for criterion 6
    okC = ~np.isnan(c1_) & ~np.isnan(c2_)
    return dict(n_valid_both_RS=nA, RS_agreement=agr, RS_disagreement=1 - agr if nA else np.nan, kappa=kap, n_valid_both_joint=nJ,
                J_count=Jk, J=Jk / nJ if nJ else np.nan, e_J=eJ, B_max=longest_common_block(j1, j2),
                n_conf_disagreements=int(np.sum(c1_[okC] != c2_[okC])), exact_joint_identity_qualifying=exact_identity)
cross = []
for (r1, s1), (r2, s2) in itertools.combinations(filled, 2):
    if r1 == r2: continue
    d = pair_stats(r1, s1, r2, s2)
    cross.append(dict(rater1=r1, sheet1=s1, rater2=r2, sheet2=s2, both_index=(idx[r1] == s1 and idx[r2] == s2),
                      identical_file_sha256=bool(sha[r1] == sha[r2]), **d))
X = pd.DataFrame(cross)
Xi = X[X.both_index & (X.n_valid_both_joint >= MINLEN)].copy()
q1, q3 = Xi.J.quantile(.25), Xi.J.quantile(.75); fence = q3 + 3 * (q3 - q1); npairs = len(Xi)
X['tukey_far_fence_J'] = fence; X['n_index_pairs_assessable'] = npairs
X['binom_upper_p'] = [stats.binom.sf(k - 1, n, e) if n else np.nan for k, n, e in zip(X.J_count, X.n_valid_both_joint, X.e_J)]
X['binom_upper_p_bonferroni'] = np.minimum(1, X.binom_upper_p * npairs)
X['cond1_J_above_fence'] = X.J > fence
X['cond2_binom_bonf_lt_005'] = X.binom_upper_p_bonferroni < 0.05
X['cond3_Bmax_ge_10'] = X.B_max >= 10
X['STAT_near_duplicate_flag'] = X.both_index & (X.n_valid_both_joint >= MINLEN) & X.cond1_J_above_fence & X.cond2_binom_bonf_lt_005 & X.cond3_Bmax_ge_10
X['C4_objective_fact'] = X.identical_file_sha256 | (X.both_index & X.exact_joint_identity_qualifying)
X.to_csv(O / 'Q_c7_cross_file_pairs.csv', index=False)

# ---------- criterion 6
ref = X[X.both_index & ~X.C4_objective_fact & (X.n_valid_both_RS >= MINLEN)]
d_min = ref.RS_disagreement.min()
within = []
for r in raters:
    fs = inv[(inv.rater == r) & inv.filled].sheet.tolist()
    for s1, s2 in itertools.combinations(fs, 2):
        d = pair_stats(r, s1, r, s2)
        if d['n_valid_both_RS'] < MINLEN: cls = 'not assessable'
        elif d['RS_disagreement'] == 0 and d['n_conf_disagreements'] == 0: cls = 'identical'
        elif d['RS_disagreement'] < d_min or (d['RS_disagreement'] == 0 and d['n_conf_disagreements'] > 0): cls = 'near-identical'
        else: cls = 'divergent'
        within.append(dict(rater=r, sheet1=s1, sheet2=s2, involves_index=idx[r] in (s1, s2), d_min_between_raters=d_min, classification=cls,
                           **{k: v for k, v in d.items() if k not in ('exact_joint_identity_qualifying',)}))
WF = pd.DataFrame(within); WF.to_csv(O / 'Q_c6_within_file_pairs.csv', index=False)

# ---------- criteria 8-11
ann = instr[instr.kind != 'none'][['rater', 'kind', 'text']].assign(source='instructions_diff.csv')
ex = inv[inv.n_extra_cells > 0][['rater', 'sheet', 'extra_cells']]
ann = pd.concat([ann, ex.assign(kind='extra cells', text=ex.extra_cells, source='sheet_inventory.csv')[['rater', 'kind', 'text', 'source']]])
(ann if len(ann) else pd.DataFrame([dict(rater='', kind='none', text='', source='')])).to_csv(O / 'Q_c8_annotations.csv', index=False)
mf = []
for _, m in meta.iterrows():
    mf.append(dict(rater=m.rater, created=m.created, created_differs_from_modal_template=str(m.created)[:10] != meta.created.astype(str).str[:10].mode()[0],
                   modified=m.modified, modified_outside_13_15_Nov=not ('2026-11-13' <= str(m.modified)[:10] <= '2026-11-15'),
                   zip_entry_datetime=m.zip_entry_datetime, lastModifiedBy_class=m.lastModifiedBy_class,
                   lastModifiedBy_hash8_shared_with=' '.join(meta[(meta.lastModifiedBy_hash8 == m.lastModifiedBy_hash8) & (meta.rater != m.rater)].rater) if isinstance(m.lastModifiedBy_hash8, str) else '',
                   application=m.application, n_sheets=m.n_sheets, n_sheets_ne_11=m.n_sheets != 11,
                   sheet_order_nonstandard=m.sheet_order != 'Istruzioni ' + ' '.join(f'Clinico_{i:02d}' for i in range(1, 11)),
                   sheet_order=m.sheet_order, nonstandard_sheets=m.nonstandard_sheets if isinstance(m.nonstandard_sheets, str) else ''))
pd.DataFrame(mf).to_csv(O / 'Q_c9_metadata_flags.csv', index=False)
inv[['rater', 'sheet', 'sheet_position', 'filled', 'n_valid_a', 'n_valid_c', 'signed', 'name_field_matches_this_file', 'name_field_matches_other_file', 'specialty']].to_csv(O / 'Q_c10_signatures.csv', index=False)
pcc.to_csv(O / 'Q_c11_profile_content.csv', index=False)

# ---------- criterion 5 (withheld appendix)
c5 = []
for r in raters:
    a, c = V[r]; ok = ~np.isnan(c); posn = np.arange(100)
    rho_pos = stats.spearmanr(posn[ok], c[ok]).correlation if ok.sum() > 2 and np.unique(c[ok]).size > 1 else np.nan
    cr, cs = c[(a == 1) & ok], c[(a == 0) & ok]
    mw = stats.mannwhitneyu(cr, cs).pvalue if len(cr) and len(cs) else np.nan
    oth = np.nanmean(np.vstack([V[r2][1] for r2 in raters if r2 != r]), axis=0)
    ok2 = ok & ~np.isnan(oth)
    rho_oth = stats.spearmanr(c[ok2], oth[ok2]).correlation if ok2.sum() > 2 and np.unique(c[ok2]).size > 1 else np.nan
    c5.append(dict(rater=r, spearman_conf_vs_position=rho_pos, conf_mean_first50=np.nanmean(c[:50]), conf_mean_last50=np.nanmean(c[50:]),
                   conf_mean_R=cr.mean() if len(cr) else np.nan, conf_mean_S=cs.mean() if len(cs) else np.nan, mw_p_conf_R_vs_S=mw,
                   spearman_conf_vs_LOO_mean_conf_others=rho_oth))
pd.DataFrame(c5).to_csv(O / 'WITHHELD_c5_confidence_appendix.csv', index=False)

# ---------- provisional algorithmic codes
pc = []
for r in raters:
    codes, ev = [], []
    s = idx[r]; row = inv[(inv.rater == r) & (inv.sheet == s)].iloc[0]
    if inv[(inv.rater == r)].n_valid_a.sum() == 0: codes.append('C5'); ev.append('no valid R/S answer on any worksheet')
    if str(row.name_field_matches_other_file) == 'True': codes.append('C3'); ev.append(f'{s}: name_field_matches_other_file=True')
    c4 = X[X.C4_objective_fact & ((X.rater1 == r) | (X.rater2 == r))]
    if len(c4): codes.append('C4'); ev.append('C4 pairs: ' + '; '.join(f'{a}/{b}-{c}/{d}' for a, b, c, d in c4[['rater1', 'sheet1', 'rater2', 'sheet2']].values))
    cc = pd.DataFrame(c1).set_index('rater').loc[r]
    if not cc.protocol_100_met: codes.append('B1'); ev.append(f'{s}: {cc.valid_answers} valid answers, {cc.valid_confidences} valid confidences')
    rj = TT[(TT.rater == r) & TT.holm_reject]
    d3 = pd.DataFrame(c3).set_index('rater').loc[r]
    if len(rj) or d3.degenerate_RS or d3.degenerate_conf:
        codes.append('B2'); ev.append('Holm-surviving: ' + (', '.join(f'{v}:{t} p={p:.2g}' for v, t, p in rj[['variable', 'test', 'p']].values) or 'none')
                                       + f'; degenerate RS={d3.degenerate_RS}, conf={d3.degenerate_conf}')
    dv = WF[(WF.rater == r) & WF.involves_index & (WF.classification == 'divergent')] if len(WF) else WF
    if len(dv): codes.append('B3'); ev.append('divergent pairs with index: ' + '; '.join(f'{a}~{b} d_w={d:.2f} (n={n}; d_min={dm:.2f})' for a, b, d, n, dm in dv[['sheet1', 'sheet2', 'RS_disagreement', 'n_valid_both_RS', 'd_min_between_raters']].values))
    fl = X[X.STAT_near_duplicate_flag & ((X.rater1 == r) | (X.rater2 == r))]
    if len(fl): codes.append('B4'); ev.append('near-duplicate flags: ' + '; '.join(f'{a}-{b}' for a, b in fl[['rater1', 'rater2']].values))
    lmb = meta.set_index('rater').loc[r].lastModifiedBy_class
    if not bool(row.signed) and lmb != 'name matches this rater':
        codes.append('B5(unsigned clause)'); ev.append(f'{s}: unsigned; lastModifiedBy_class={lmb}')
    o7 = inv[(inv.rater == r) & inv.filled & (inv.sheet != s) & (inv.name_field_matches_other_file.astype(str) == 'True')]
    if len(o7): codes.append('B7'); ev.append('non-index sheets naming another rater: ' + ' '.join(o7.sheet))
    pc.append(dict(rater=r, index_sheet=s, provisional_codes=' '.join(codes) or '(none)', evidence=' || '.join(ev),
                   annotations_to_code=' | '.join(ann[ann.rater == r].text.astype(str)) if len(ann) else ''))
PC = pd.DataFrame(pc); PC.to_csv(O / 'Q_provisional_codes.csv', index=False)
print(IDX.to_string()); print(PC[['rater', 'index_sheet', 'provisional_codes']].to_string())
print('d_min', d_min, 'fence', fence, 'n index pairs', npairs)
