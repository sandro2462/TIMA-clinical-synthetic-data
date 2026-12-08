"""FIGURE SUPPLEMENTARI S1, S2 e S3 (NEJM AI). Solo lettura di predizioni e risultati già salvati:
nessun nuovo addestramento e nessuna nuova analisi. Stile delle figure 2-4 (figure_2_3_4.py).

Tutte: regressione logistica, CTGAN, TSTR, sintetici 5x, test sui pazienti reali; "Real data" = TRTR.
  S1  curve di calibrazione loess sulle predizioni out-of-fold riunite per ripetizione (pred_LR.csv):
      una curva per ripetizione, poi media delle 10 ripetizioni punto per punto, sul tratto di rischio
      predetto coperto da tutte e 10. Loess = regressione locale lineare, pesi tricubici, span 2/3,
      senza iterazioni robuste (come lowess con iter = 0, scelta abituale per esiti binari).
      Sotto: istogramma del rischio predetto (10 ripetizioni riunite).
  S2  net benefit fra 0,05 e 0,40: valori salvati in fase6b/riepilogo/s4_decision_curve.csv
      (riuniti per ripetizione, media delle 10 ripetizioni), più "Treat all" e "Treat none".
  S3  AUC sui 50 split: valore salvato in done.json di ogni split (verificato contro pred_LR.csv).

Gruppi (nomi del manoscritto -> braccio salvato):
  Covid-19      Real data = TRTR G0 | No rules = G0n (seed 20261110, comparatore diretto del filtro) in S1 e S2;
                in S3 sia G0 (seed 20261104) sia G0n
                Rules imposed during training = G1 (seed 20261104)
                Post-generation filter = G0n-filt (fase 6b, seed 20261110)
  Endocardite   Real data = TRTR sui dati grezzi in S1 e S2; in S3 sia grezzi ("Real data, raw") sia curati
                ("Real data, curated") | Raw data = G-raw | Curated data = G-cur
                Curated data, rules imposed during training = G-TIMA (seed 20261104)
                Base columns, post-generation filter = G-base-TIMA (fase 6b, seed 20261110)
Output: 07_tabelle_figure/supplemento/figura_S{1,2,3}.pdf (vettoriale, font incorporati), .png (600 dpi)
        e i dati tracciati in figura_S*_dati*.csv."""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score

from tima_common import ROOT

P = ROOT / "04_predizione"
OUT = ROOT / "07_tabelle_figure" / "supplemento"
OUT.mkdir(parents=True, exist_ok=True)
for f in ["arial.ttf", "arialbd.ttf", "ariali.ttf"]:
    try:
        font_manager.fontManager.addfont(f"/mnt/c/Windows/Fonts/{f}")
    except Exception:
        pass
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.5,
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "legend.frameon": False})
W2 = 6.9
OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73", purple="#CC79A7", vermilion="#D55E00",
          sky="#56B4E9", black="#000000", grey="#999999")
S6, S6B = 20261104, 20261110
REPS, FOLDS = range(1, 11), range(1, 6)
DASH = (0, (4, 2.5))
IDEAL = dict(color="#BDBDBD", lw=0.7, ls="-")   # diagonale: grigio chiaro continuo sottile, diversa da ogni gruppo

# chiave -> (etichetta, braccio, colore, tratto, simbolo). Il colore segue il gruppo in tutte le figure:
# viola = regole durante l'addestramento, blu = filtro dopo la generazione.
G = {
    "real_c": ("Real data", "TRTR:G0", OI["black"], "-", "o"),
    "norules": ("No rules", "G0", OI["orange"], "-", "s"),
    "norules_n": ("No rules", "G0n", OI["orange"], "-", "s"),
    "rules": ("Rules imposed during training", "G1", OI["purple"], (0, (5, 1.5)), "^"),
    "filter": ("Post-generation filter", "G0n-filt", OI["blue"], (0, (4, 1.2, 1, 1.2)), "D"),
    "real_g": ("Real data", "TRTR:G-raw", OI["black"], "-", "o"),
    "real_g_cur": ("Real data, curated", "TRTR:G-cur", "#555555", "-", "o"),
    "raw": ("Raw data", "G-raw", OI["vermilion"], "-", "s"),
    "cur": ("Curated data", "G-cur", OI["green"], (0, (1.2, 1.2)), "v"),
    "cur_rules": ("Curated data, rules imposed during training", "G-TIMA", OI["purple"], (0, (5, 1.5)), "^"),
    "base_filter": ("Base columns, post-generation filter", "G-base-TIMA", OI["blue"], (0, (4, 1.2, 1, 1.2)), "D"),
}
PAN = {"A": ["real_c", "norules_n", "rules", "filter"],
       "B": ["real_g", "raw", "cur", "cur_rules", "base_filter"]}
COHORT = {"A": "Covid-19", "B": "Endocarditis"}


def jdir(arm, r, f):
    if arm.startswith("TRTR:"):
        return P / "TRTR" / arm[5:] / f"r{r}f{f}"
    if arm in ("G0n", "G0n-filt", "G-base-TIMA"):
        return P / "fase6b" / "TSTR" / arm / f"r{r}f{f}_s{S6B}_5x"
    return P / "TSTR" / "CTGAN" / arm / f"r{r}f{f}_s{S6}_5x"


def pooled(arm, r):
    """predizioni out-of-fold dei 5 fold di una ripetizione (ogni paziente una volta)."""
    d = pd.concat([pd.read_csv(jdir(arm, r, f) / "pred_LR.csv") for f in FOLDS])
    assert d.PAZ_ID.is_unique, (arm, r)
    return d.sort_values("PAZ_ID").reset_index(drop=True)


def loess(x, y, grid, span=2 / 3):
    """regressione locale lineare, pesi tricubici sui k = span*n punti più vicini, senza iterazioni robuste."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    k = int(np.ceil(span * len(x)))
    out = np.full(len(grid), np.nan)
    for i, g in enumerate(grid):
        d = np.abs(x - g)
        h = np.sort(d)[k - 1]
        if h <= 0:
            continue
        w = np.clip(1 - (d / h) ** 3, 0, None) ** 3
        sw = w.sum()
        xm = (w * x).sum() / sw
        sxx = (w * (x - xm) ** 2).sum()
        ym = (w * y).sum() / sw
        out[i] = ym if sxx < 1e-12 else ym + (w * (x - xm) * y).sum() / sxx * (g - xm)
    return out


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=600)
    plt.close(fig)
    print("->", OUT / f"{name}.pdf / .png")


def letter(ax, s, x=-0.14, y=1.03):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


# ---------------------------------------------------------------- Figura S1
LIM = {"A": 1.0, "B": 0.6}
GRID = np.round(np.arange(0.0, 1.0001, 0.005), 3)
cal, dist, rows1 = {}, {}, []
for pan, keys in PAN.items():
    for k in keys:
        arm = G[k][1]
        curves, ps = [], []
        for r in REPS:
            d = pooled(arm, r)
            p, y = d.p.to_numpy(), d.y.to_numpy()
            c = loess(p, y, GRID)
            c[(GRID < p.min()) | (GRID > p.max())] = np.nan     # nessuna estrapolazione
            curves.append(c)
            ps.append(p)
        C = np.array(curves)
        ok = np.isfinite(C).all(axis=0)                          # tratto coperto da tutte le ripetizioni
        assert ok.any(), k
        m = np.full(len(GRID), np.nan)
        m[ok] = C[:, ok].mean(axis=0)
        cal[k] = (GRID[ok], np.clip(m[ok], 0, 1))
        dist[k] = np.concatenate(ps)
        for g_, v_, lo_, hi_ in zip(GRID[ok], m[ok], C[:, ok].min(axis=0), C[:, ok].max(axis=0)):
            rows1.append(dict(panel=pan, group=G[k][0], braccio=arm, predicted=g_, observed_loess_mean=v_,
                              min_ripetizioni=lo_, max_ripetizioni=hi_))
        print(f"S1 {pan} {G[k][0]:45s} tratto {GRID[ok].min():.3f}-{GRID[ok].max():.3f} | rischio predetto: "
              f"mediana {np.median(dist[k]):.3f}, p99 {np.quantile(dist[k], .99):.3f}, max {dist[k].max():.3f}, "
              f"quota oltre il limite dell'asse {np.mean(dist[k] > LIM[pan]):.4f}")
pd.DataFrame(rows1).to_csv(OUT / "figura_S1_dati.csv", index=False)

fig = plt.figure(figsize=(W2, 5.15))
outer = fig.add_gridspec(1, 2, wspace=0.30)
STRIP = 2.75   # altezza totale degli istogrammi, uguale nei due pannelli
for j, (pan, keys) in enumerate(PAN.items()):
    n = len(keys)
    gs = outer[j].subgridspec(n + 1, 1, height_ratios=[4.6] + [STRIP / n] * n, hspace=0.14)
    ax = fig.add_subplot(gs[0])
    L = LIM[pan]
    ax.plot([0, L], [0, L], label="Ideal calibration", zorder=1, **IDEAL)
    for k in keys:
        lab, _, col, ls, _ = G[k]
        x, v = cal[k]
        s = x <= L
        ax.plot(x[s], v[s], color=col, lw=1.3 if k.startswith("real") else 1.1, ls=ls, label=lab)
    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_aspect("equal", adjustable="box")
    tk = np.arange(0, L + 1e-9, 0.2)
    ax.set_xticks(tk)
    ax.set_yticks(tk)
    ax.set_ylabel("Observed proportion of deaths")
    ax.tick_params(labelbottom=False)
    hl = ax.get_legend_handles_labels()
    letter(ax, pan)
    bins = np.linspace(0, L, 51)
    first = None
    for i, k in enumerate(keys):
        a = fig.add_subplot(gs[i + 1], sharex=ax, sharey=first)
        first = first or a
        v = dist[k]
        a.hist(np.clip(v, 0, L - 1e-9), bins=bins, color=G[k][2], alpha=0.6 if k.startswith("real") else 0.85,
               weights=np.full(len(v), 1 / len(v)))
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        a.text(0.995, 0.92, G[k][0], transform=a.transAxes, ha="right", va="top", fontsize=6.3)
        if i < n - 1:
            a.tick_params(labelbottom=False)
        else:
            a.set_xlabel("Predicted risk of death")
    fig.canvas.draw()
    b = ax.get_position()
    for a in fig.axes[-n:]:
        pa = a.get_position()
        a.set_position([b.x0, pa.y0, b.width, pa.height])
    # legenda sotto il pannello: dentro il riquadro coprirebbe le curve
    fig.axes[-1].legend(*hl, loc="upper left", bbox_to_anchor=(-0.02, -0.52 / (fig.axes[-1].get_position().height * fig.get_figheight())),
                        handlelength=2.4,
                        borderaxespad=0, labelspacing=0.35)
save(fig, "figura_S1")

# ---------------------------------------------------------------- Figura S2
dc = pd.read_csv(P / "fase6b" / "riepilogo" / "s4_decision_curve.csv")
dc = dc[dc.modello == "LR"]
rows2 = []
fig, axs = plt.subplots(1, 2, figsize=(W2, 3.0), sharey=True, gridspec_kw=dict(wspace=0.10))
for ax, (pan, keys) in zip(axs, PAN.items()):
    ta = None
    for k in keys:
        lab, arm, col, ls, _ = G[k]
        reg, br = ("TRTR", arm[5:]) if arm.startswith("TRTR:") else ("TSTR", arm)
        d = dc[(dc.regime == reg) & (dc.braccio == br)].sort_values("soglia")
        assert len(d) == 36, (k, len(d))
        ax.plot(d.soglia, d.net_benefit, color=col, lw=1.3 if k.startswith("real") else 1.1, ls=ls, label=lab)
        if ta is None:
            ta = d[["soglia", "tratta_tutti"]].reset_index(drop=True)
        else:   # stessi pazienti di test in tutti i gruppi del pannello -> stesso "Treat all"
            assert np.allclose(ta.tratta_tutti, d.tratta_tutti.to_numpy(), atol=1e-12), k
        rows2 += [dict(panel=pan, group=lab, braccio=arm, threshold=t, net_benefit=v)
                  for t, v in zip(d.soglia, d.net_benefit)]
    ax.plot(ta.soglia, ta.tratta_tutti, color=OI["grey"], lw=0.9, ls=DASH, label="Treat all")
    ax.axhline(0, color=OI["grey"], lw=0.9, label="Treat none", zorder=1)
    rows2 += [dict(panel=pan, group="Treat all", braccio="-", threshold=t, net_benefit=v)
              for t, v in zip(ta.soglia, ta.tratta_tutti)]
    ax.set_xlim(0.05, 0.40)
    ax.set_ylim(-0.05, 0.13)
    ax.set_xticks(np.arange(0.05, 0.401, 0.05))
    ax.set_xlabel("Risk threshold")
    ax.legend(loc="upper right", handlelength=2.4, borderaxespad=0.0, labelspacing=0.3)
    letter(ax, pan, x=-0.14 if pan == "A" else -0.05)
axs[0].set_ylabel("Net benefit")
pd.DataFrame(rows2).to_csv(OUT / "figura_S2_dati.csv", index=False)
save(fig, "figura_S2")

# ---------------------------------------------------------------- Figura S3
PAN3 = {"A": [("norules", f"No rules\n(seed {S6})"), ("norules_n", f"No rules\n(seed {S6B})"),
              ("filter", "Post-generation filter"), ("rules", "Rules imposed\nduring training"),
              ("real_c", "Real data")],
        "B": [("raw", "Raw data"), ("cur", "Curated data"),
              ("cur_rules", "Curated data, rules\nimposed during training"),
              ("base_filter", "Base columns,\npost-generation filter"), ("real_g", "Real data, raw"),
              ("real_g_cur", "Real data, curated")]}
rows3 = []
rng = np.random.default_rng(S6)   # solo per lo spostamento verticale dei punti
fig, axs = plt.subplots(2, 1, figsize=(5.2, 5.7), sharex=True,
                        gridspec_kw=dict(hspace=0.15, height_ratios=[5, 6]))
for ax, (pan, items) in zip(axs, PAN3.items()):
    for i, (k, lab) in enumerate(items):
        arm, col, mk = G[k][1], G[k][2], G[k][4]
        aucs = []
        for r in REPS:
            for f in FOLDS:
                d = jdir(arm, r, f)
                a = json.load(open(d / "done.json"))["modelli"]["LR"]["auc"]
                pr = pd.read_csv(d / "pred_LR.csv")
                assert abs(a - roc_auc_score(pr.y, pr.p)) < 1e-9, (arm, r, f)
                aucs.append(a)
                rows3.append(dict(panel=pan, group=lab.replace("\n", " "), braccio=arm, r=r, f=f, auc=a))
        aucs = np.array(aucs)
        y0 = len(items) - 1 - i
        ax.boxplot(aucs, positions=[y0], orientation="horizontal", widths=0.56, showfliers=False, whis=1.5,
                   boxprops=dict(lw=0.8, color="black"), whiskerprops=dict(lw=0.8, color="black"),
                   capprops=dict(lw=0.8, color="black"), medianprops=dict(lw=1.4, color="black"), zorder=3)
        ax.scatter(aucs, y0 + rng.uniform(-0.2, 0.2, len(aucs)), s=7, color=col, marker="o", alpha=0.75,
                   linewidths=0, zorder=2)
        q = np.percentile(aucs, [0, 25, 50, 75, 100])
        print(f"S3 {pan} {lab.replace(chr(10), ' '):48s} n={len(aucs)} media {aucs.mean():.3f} min {q[0]:.3f} "
              f"q1 {q[1]:.3f} mediana {q[2]:.3f} q3 {q[3]:.3f} max {q[4]:.3f} | <0.50: {(aucs < 0.5).sum()}")
    ax.axvline(0.5, color=OI["grey"], lw=0.8, ls=DASH, zorder=1)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([lab for _, lab in items][::-1])
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.3, 1.0)
    ax.text(-0.42, 1.02, pan, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
axs[1].set_xlabel("AUC in real test patients")
pd.DataFrame(rows3).to_csv(OUT / "figura_S3_dati.csv", index=False)
save(fig, "figura_S3")
