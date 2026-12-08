"""FIGURE 2, 3 e 4 del paper (NEJM AI). Solo lettura dei risultati già salvati; nessuna nuova analisi.
  Figura 2  A: % di righe 5x con almeno una violazione (Wilson), B: SDV quality score (media, min-max fra addestramenti)
            fonte 03_metriche_fedelta/riepilogo_fase5/t1_violazioni.csv, t2_fedelta.csv (seed primario)
  Figura 3  forest plot dei ΔAUC (LR, TSTR, 5x) delle fasi 6, 6b, 6c
            fonte 04_predizione/riepilogo_fase6/t3_confronti.csv, fase6b/riepilogo/c1_confermative.csv,
                  fase6c/riepilogo/t1_confermative_e_confronti.csv
            versione principale: IC dell'inferenza prespecificata di ogni fase (Nadeau-Bengio nelle fasi 6 e 6b,
            bootstrap nella 6c); variante figura_3_bootstrap: IC bootstrap salvato per tutte le fasi.
            Fase 6: IC NB = ΔAUC ± t(0.975; 49) · ΔAUC / t_NB (t_NB salvato), come in fase6b_report.
  Figura 4  calibrazione sul test esterno 6c (LR): predizioni salvate pred_LR.csv; per ogni seed 10 gruppi di
            uguale numerosità per rischio predetto (rischio medio predetto vs proporzione osservata), poi media
            gruppo per gruppo sui 5 seed; TRTR è un modello unico. Sotto: distribuzione del rischio predetto
            (istogramma, i 5 seed riuniti).
Output: 07_tabelle_figure/figura_{2,3,4}[...].pdf (vettoriale, font incorporati) e .png (600 dpi)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import stats

from tima_common import ROOT

OUT = ROOT / "07_tabelle_figure"
for f in ["arial.ttf", "arialbd.ttf", "ariali.ttf"]:
    p = f"/mnt/c/Windows/Fonts/{f}"
    try:
        font_manager.fontManager.addfont(p)
    except Exception:
        pass
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.5,
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "legend.frameon": False})
W1, W2 = 3.35, 6.9   # una colonna (85 mm) e due colonne (175 mm), in pollici
# Okabe-Ito
OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73", purple="#CC79A7", vermilion="#D55E00",
          sky="#56B4E9", black="#000000", grey="#999999")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=600)
    plt.close(fig)
    print("->", OUT / f"{name}.pdf / .png")


def panel(ax, letter):
    ax.text(-0.12, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


# ---------------------------------------------------------------- Figura 2
R5 = ROOT / "03_metriche_fedelta" / "riepilogo_fase5"
viol = pd.read_csv(R5 / "t1_violazioni.csv")
viol = viol[(viol.dim == "5x") & (viol.tipo == "primario") & (viol.regola == "almeno_una")]
fed = pd.read_csv(R5 / "t2_fedelta.csv")
fed = fed[(fed.dim == "5x") & (fed.tipo == "primario")]
ARMS = ["G0", "G1", "G-raw", "G-cur", "G-TIMA"]
GENS = [("CTGAN", "CTGAN", OI["blue"], "o"), ("GC", "Gaussian copula", OI["orange"], "s"),
        ("TVAE", "TVAE", OI["green"], "^")]
xpos = np.array([0, 1, 2.6, 3.6, 4.6])          # spazio fra coorte COVID e GIROC
off = {"CTGAN": -0.22, "GC": 0.0, "TVAE": 0.22}

fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw=dict(wspace=0.32))
ax = axs[0]
for g, lab, col, _ in GENS:
    d = viol[viol.gen == g].set_index("braccio").loc[ARMS]
    x = xpos + off[g]
    ax.bar(x, d.pct, width=0.21, color=col, label=lab, edgecolor="none")
    ax.errorbar(x, d.pct, yerr=[d.pct - d.wilson_lo, d.wilson_hi - d.pct], fmt="none", ecolor="black",
                elinewidth=0.6, capsize=1.2, capthick=0.6)
for a in ["G1", "G-TIMA"]:
    ax.text(xpos[ARMS.index(a)], 1.5, "0", ha="center", va="bottom", fontsize=6.5)
ax.set_ylabel("Synthetic rows with ≥1 rule violation (%)")
ax.set_ylim(0, 100)
ax.legend(loc="upper left", ncol=1, handlelength=1, borderaxespad=0)
panel(ax, "A")
ax = axs[1]
for g, lab, col, mk in GENS:
    d = fed[fed.gen == g].set_index("braccio").loc[ARMS]
    x = xpos + off[g]
    ax.errorbar(x, d.quality_media, yerr=[d.quality_media - d.quality_min, d.quality_max - d.quality_media],
                fmt=mk, color=col, ms=3.6, mec=col, mfc=col, elinewidth=0.7, capsize=0, label=lab)
ax.set_ylabel("SDV overall quality score")
ax.set_ylim(0.6, 1.0)
panel(ax, "B")
for ax in axs:
    ax.set_xticks(xpos)
    ax.set_xticklabels(ARMS)
    ax.set_xlim(-0.6, 5.2)
    for lab, xs in [("COVID-19 cohort", xpos[:2]), ("Endocarditis cohort (GIROC)", xpos[2:])]:
        ax.annotate("", xy=(xs[0] - 0.35, -0.13), xytext=(xs[-1] + 0.35, -0.13), xycoords=("data", "axes fraction"),
                    textcoords=("data", "axes fraction"), arrowprops=dict(arrowstyle="-", lw=0.6))
        ax.text(xs.mean(), -0.16, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7)
save(fig, "figura_2")

# ---------------------------------------------------------------- Figura 3
P = ROOT / "04_predizione"
t6 = pd.read_csv(P / "riepilogo_fase6" / "t3_confronti.csv")
t6 = t6[(t6.gen == "CTGAN") & (t6.regime == "TSTR") & (t6.dim == "5x") & (t6.modello == "LR")].set_index("confronto")
tq = stats.t.ppf(0.975, 49)
c6b = pd.read_csv(P / "fase6b" / "riepilogo" / "c1_confermative.csv").set_index("confronto")
c6c = pd.read_csv(P / "fase6c" / "riepilogo" / "t1_confermative_e_confronti.csv")
c6c = c6c[c6c.modello == "LR"].set_index("confronto")


def r6(c, lab, hyp, conf, res):
    d = t6.loc[c]
    se = d.dAUC / d.nb_t
    return dict(fase="Phase 6", lab=lab, hyp=hyp, conf=conf, res=res, est=d.dAUC,
                lo=d.dAUC - tq * se, hi=d.dAUC + tq * se, blo=d.ic_lo, bhi=d.ic_hi, ci="NB")


def r6b(c, lab, hyp, conf, res):
    d = c6b.loc[c]
    return dict(fase="Phase 6b", lab=lab, hyp=hyp, conf=conf, res=res, est=d.dAUC, lo=d.nb_ic_lo, hi=d.nb_ic_hi,
                blo=d.boot_ic_lo, bhi=d.boot_ic_hi, ci="NB")


def r6c(c, lab, hyp, conf, res):
    d = c6c.loc[c]
    return dict(fase="Phase 6c", lab=lab, hyp=hyp, conf=conf, res=res, est=d.dAUC_media, lo=d.IC_inf, hi=d.IC_sup,
                blo=d.IC_inf, bhi=d.IC_sup, ci="boot")


rows = [r6("G1 - G0", "G1 − G0", "H1", True, "H0 not rejected"),
        r6("G-TIMA - G-raw", "G-TIMA − G-raw", "H2", False, "not tested (hierarchy stopped)"),
        r6("G-cur - G-raw", "G-cur − G-raw", "H5a", False, "not tested (hierarchy stopped)"),
        r6b("G0n-filt - G0n", "G0n-filt − G0n", "H1b", True, "non-inferiority not shown"),
        r6b("G0n-filt - G1", "G0n-filt − G1", "H2b", False, "not tested (hierarchy stopped)"),
        r6c("M0-filt − M0", "M0-filt − M0", "H1c", True, "non-inferiority shown"),
        r6c("M0-filt − M1", "M0-filt − M1", "H2c", True, "superiority not shown")]
F = pd.DataFrame(rows)
F.to_csv(OUT / "figura_3_dati.csv", index=False)
SUB = {"Phase 6": "Internal validation, 50 splits (COVID-19 and GIROC)",
       "Phase 6b": "Replication, 50 splits (COVID-19)",
       "Phase 6c": "External validation, 5 test centers (multicenter GIROC)"}


def forest(variant):
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory
    fig = plt.figure(figsize=(W2, 4.0))
    ax = fig.add_axes([0.385, 0.11, 0.34, 0.80])
    T = blended_transform_factory(fig.transFigure, ax.transData)
    y, ys, heads = 0, [], []
    for fase in ["Phase 6", "Phase 6b", "Phase 6c"]:
        heads.append((y, fase))
        y -= 1
        for _ in range((F.fase == fase).sum()):
            ys.append(y)
            y -= 1.25
        y -= 0.2
    ax.set_ylim(y + 0.6, 0.9)
    ax.set_xlim(-0.30, 0.30)
    for yy, (_, r) in zip(ys, F.iterrows()):
        lo, hi = (r.lo, r.hi) if variant == "main" else (r.blo, r.bhi)
        ax.plot([lo, hi], [yy, yy], color="black", lw=0.9, solid_capstyle="butt")
        ax.plot(r.est, yy, marker="D" if r.conf else "o", ms=4.2, color="black",
                mfc="black" if r.conf else "white", mew=0.8, zorder=3)
        fig.text(0.02, yy, r.lab, transform=T, va="center", fontsize=7)
        fig.text(0.155, yy + 0.2, f"{r.hyp}, {'confirmatory' if r.conf else 'descriptive'}", transform=T,
                 va="center", fontsize=7)
        fig.text(0.155, yy - 0.25, r.res, transform=T, va="center", fontsize=6.3, color="#444444")
        tail = "" if variant != "main" else ("\u1d43" if r.ci == "NB" else "\u1d47")
        fig.text(0.74, yy, f"{r.est:+.3f} ({lo:+.3f} to {hi:+.3f}){tail}".replace("-", "\u2212"), transform=T,
                 va="center", fontsize=7)
    for yy, fase in heads:
        fig.text(0.0, yy, f"{fase}: {SUB[fase]}", transform=T, va="center", fontsize=7, fontweight="bold")
    ax.axvline(0, color="black", lw=0.6)
    ax.axvline(-0.03, color=OI["vermilion"], lw=0.8, ls=(0, (4, 2.5)))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    tk = np.round(np.arange(-0.3, 0.31, 0.1), 1)
    ax.set_xticks(tk)
    ax.set_xticklabels(["0" if v == 0 else f"{v:+.1f}".replace("-", "\u2212") for v in tk])
    ax.set_xlabel("Difference in AUC")
    ax.text(-0.033, 0.75, "Non-inferiority margin (\u22120.03)", color=OI["vermilion"], ha="right", va="center",
            fontsize=6.3)
    ax.text(-0.29, y + 0.75, "\u2190 Favors second arm", fontsize=6.3, va="center", ha="left")
    ax.text(0.29, y + 0.75, "Favors first arm \u2192", fontsize=6.3, va="center", ha="right")
    top = 1.45
    fig.text(0.02, top, "Comparison", transform=T, fontsize=7, fontweight="bold", va="center")
    fig.text(0.155, top, "Hypothesis and result", transform=T, fontsize=7, fontweight="bold", va="center")
    fig.text(0.74, top, "\u0394AUC (95% CI)", transform=T, fontsize=7, fontweight="bold", va="center")
    h = [Line2D([], [], marker="D", ls="none", color="black", mfc="black", ms=4, label="Confirmatory"),
         Line2D([], [], marker="o", ls="none", color="black", mfc="white", ms=4, label="Descriptive")]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=2, handletextpad=0.3)
    save(fig, "figura_3" if variant == "main" else "figura_3_bootstrap")


forest("main")
forest("boot")

# ---------------------------------------------------------------- Figura 4
SEEDS = [20261113, 20261114, 20261115, 20261116, 20261117]
ARM4 = [("TRTR", "Real data (TRTR)", OI["black"], "o"), ("M0", "M0 (unconstrained CTGAN)", OI["orange"], "s"),
        ("M0-filt", "M0-filt (post hoc TIMA filter)", OI["blue"], "D"),
        ("M1", "M1 (constraints during generation)", OI["purple"], "^")]


def pred(arm, s):
    d = P / "fase6c" / ("TRTR/-/reale" if arm == "TRTR" else f"TSTR/{arm}/s{s}_5x")
    return pd.read_csv(d / "pred_LR.csv")


def groups(df, k=10):
    df = df.sort_values("p", kind="mergesort").reset_index(drop=True)
    g = np.floor(np.arange(len(df)) * k / len(df)).astype(int)
    return df.groupby(g).agg(p=("p", "mean"), o=("y", "mean"))


cal, dist = {}, {}
for arm, *_ in ARM4:
    ss = [None] if arm == "TRTR" else SEEDS
    gs = [groups(pred(arm, s)) for s in ss]
    cal[arm] = pd.concat(gs).groupby(level=0).mean()
    dist[arm] = np.concatenate([pred(arm, s).p.to_numpy() for s in ss])
    cal[arm].to_csv(OUT / f"figura_4_dati_{arm}.csv")
prev = pred("TRTR", None).y.mean()

fig = plt.figure(figsize=(W1, 4.6))
gs = fig.add_gridspec(5, 1, height_ratios=[4.2, 0.55, 0.55, 0.55, 0.55], hspace=0.12)
ax = fig.add_subplot(gs[0])
LIM = 0.6
ax.plot([0, LIM], [0, LIM], color=OI["grey"], lw=0.8, ls=(0, (4, 2.5)), label="Ideal calibration")
for arm, lab, col, mk in ARM4:
    c = cal[arm]
    ax.plot(c.p, c.o, marker=mk, color=col, ms=3.2, lw=0.9, label=lab, mfc=col if arm != "TRTR" else "white",
            mew=0.8)
ax.axhline(prev, color=OI["grey"], lw=0.5, ls=":")
ax.text(LIM, prev + 0.006, f"Observed mortality, {100 * prev:.1f}%", ha="right", va="bottom", fontsize=6.3,
        color="#555555")
ax.set_xlim(0, LIM)
ax.set_ylim(0, LIM)
ax.set_aspect("equal", adjustable="box")
ax.set_ylabel("Observed proportion of deaths")
ax.tick_params(labelbottom=False)
ax.legend(loc="upper left", handlelength=1.6, borderaxespad=0.2)
bins = np.linspace(0, LIM, 49)
for i, (arm, lab, col, _) in enumerate(ARM4):
    a = fig.add_subplot(gs[i + 1], sharex=ax, sharey=None if i == 0 else fig.axes[1])
    a.hist(np.clip(dist[arm], 0, LIM - 1e-9), bins=bins, color=col, alpha=0.85 if arm != "TRTR" else 0.6,
           weights=np.full(len(dist[arm]), 1 / len(dist[arm])))
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.text(-0.02, 0.5, arm, transform=a.transAxes, ha="right", va="center", fontsize=6.5)
    if i < 3:
        a.tick_params(labelbottom=False)
    else:
        a.set_xlabel("Predicted risk of death")
# allinea il riquadro di calibrazione (aspect uguale) agli istogrammi
fig.canvas.draw()
b = ax.get_position()
for a in fig.axes[1:]:
    pa = a.get_position()
    a.set_position([b.x0, pa.y0, b.width, pa.height])
save(fig, "figura_4")
print("rischio predetto oltre 0.6 (quota, 5 seed riuniti):",
      {a: round(float((dist[a] > LIM).mean()), 4) for a in dist})
