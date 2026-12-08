"""FASE 4: un singolo lavoro.
  python fase4_job.py prep COORTE R F            -> dati di training/test dei bracci per lo split (imputazione in-fold)
  python fase4_job.py gen GEN BRACCIO R F SEED   -> addestramento + sintetici 1x/5x/10x (checkpoint)
GEN in {CTGAN, TVAE, GC}. Un lavoro è completo solo se esiste done.json (scritto per ultimo, atomico).
TIMA_TEST=1: epoche ridotte e output in 02_generazione/_test (solo verifica del codice)."""
import json
import random
import sys
import time

from tima_prep import *   # limiti di thread per primi
import torch
from sdv.cag import Inequality
from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer, TVAESynthesizer

torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
TEST = os.environ.get("TIMA_TEST") == "1"
GEN_ROOT = ROOT / "02_generazione" / ("_test" if TEST else "")
EPOCHS_CTGAN = 20 if TEST else 30000          # congelato (PI 4/11/2026)
BATCH = {"covid": 190, "giroc": 240}           # congelato
MULTS = [1, 5, 10]
MAX_DRAWS = 5_000_000
ARMS = {"covid": ["G0", "G1"], "giroc": ["G-raw", "G-cur", "G-TIMA"]}
ENFORCED = {"G1": ["A"] + [f"B{i}" for i in range(1, 9)],
            "G-TIMA": ["A"] + [f"G{i}" for i in range(1, 15)]}


def coorte_of(arm):
    return "covid" if arm in ARMS["covid"] else "giroc"


def split_dir(coorte, r, f):
    return GEN_ROOT / "dati_fold" / f"{coorte}_r{r}f{f}"


def gen_dir(gen, arm, r, f, seed):
    return GEN_ROOT / gen / arm / f"r{r}f{f}_s{seed}"


def atomic_pickle(df, path):
    tmp = path.with_suffix(".tmp")
    df.to_pickle(tmp)
    os.replace(tmp, path)


def atomic_json(obj, path):
    tmp = path.with_suffix(".tmp")
    json.dump(obj, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, path)


def ids_of(coorte, r, f):
    fo = pd.read_csv(ROOT / "01_fold" / f"fold_{coorte}.csv")
    s = fo[fo.ripetizione == r]
    te, tr = s[s.fold == f].PAZ_ID.values, s[s.fold != f].PAZ_ID.values
    assert len(set(te) & set(tr)) == 0
    return tr, te


# ------------------------------------------------------------------ prep
def run_prep(coorte, r, f):
    d = split_dir(coorte, r, f)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "done.json").exists():
        return
    t0 = time.time()
    tr, te = ids_of(coorte, r, f)
    seed_imp = SEED + 100 * r + f
    out = {}
    if coorte == "covid":
        a, b = covid_fold(tr, te)
        out = {"G0": (a, b), "G1": (a, b)}
    else:
        a, b = giroc_cur_fold(tr, te, seed_imp)
        out = {"G-cur": (a, b), "G-TIMA": (a, b)}
        out["G-raw"] = giroc_raw_fold(tr, te, seed_imp)
    meta = dict(coorte=coorte, r=r, f=f, n_train=len(tr), n_test=len(te), seed_imputazione=seed_imp)
    for arm, (a, b) in out.items():
        assert set(a.PAZ_ID) == set(tr) and set(b.PAZ_ID) == set(te)
        assert a.drop(columns="PAZ_ID").isna().sum().sum() == 0 or arm == "G-raw"
        atomic_pickle(a, d / f"train_{arm}.pkl")
        atomic_pickle(b, d / f"test_{arm}.pkl")
    meta["eventi_train"] = int(a[OUTCOME[coorte]].sum())
    meta["t_s"] = round(time.time() - t0, 1)
    atomic_json(meta, d / "done.json")


# ------------------------------------------------------------------ gen
def rules_of(arm, d, train):
    if coorte_of(arm) == "covid":
        return covid_rules(d)
    if arm == "G-raw":
        return raw_rules(d, set(train.ETA_FASCIA))
    r = giroc_rules(d, giroc_allowed_cats(train))
    r.update(cur_extra_rules(d))
    return r


def run_gen(gen, arm, r, f, seed):
    coorte = coorte_of(arm)
    od = gen_dir(gen, arm, r, f, seed)
    if (od / "done.json").exists():
        return
    od.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(split_dir(coorte, r, f) / f"train_{arm}.pkl")
    n = len(train)
    fit_df = train.drop(columns=G_DERIVED) if arm == "G-TIMA" else train
    num = GRAW_CONT if arm == "G-raw" else {"covid": COVID_NUM, "giroc": GCUR_NUM}[coorte]
    md = make_metadata(fit_df, num)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if gen == "CTGAN":
        syn = CTGANSynthesizer(md, epochs=EPOCHS_CTGAN, batch_size=BATCH[coorte], enable_gpu=True, verbose=False)
    elif gen == "TVAE":
        syn = TVAESynthesizer(md, batch_size=BATCH[coorte], enable_gpu=True, **({"epochs": 5} if TEST else {}))
    else:
        syn = GaussianCopulaSynthesizer(md)
    if arm == "G1":
        syn.add_constraints([Inequality(low_column_name="ICUlength", high_column_name="HospitalDays")])
    t0 = time.time()
    syn.fit({"t": fit_df})
    t_fit = time.time() - t0

    # campionamento del 10x (con rifiuto nei bracci con constraint); 1x e 5x = prime righe del 10x
    target = max(MULTS) * n
    t0 = time.time()
    enf = ENFORCED.get(arm)
    draws, acc, kept, per_rule = 0, 0, [], {}
    while acc < target:
        b = syn.sample(max(2 * target, 5000))["t"]
        if arm == "G-TIMA":
            b = derive_valves(b)[train.columns]
        b = b.reset_index(drop=True)
        rr = rules_of(arm, b, train)
        draws += len(b)
        for k, v in rr.items():
            per_rule[k] = per_rule.get(k, 0) + int(v.sum())
        if enf:
            b = b[~pd.concat([rr[k] for k in enf], axis=1).any(axis=1)]
        kept.append(b)
        acc += len(b)
        if draws >= MAX_DRAWS:
            raise RuntimeError(f"rifiuto: solo {acc}/{target} righe accettate in {draws} estrazioni")
    s10 = pd.concat(kept).head(target).reset_index(drop=True)
    s10["PAZ_ID"] = np.arange(1, len(s10) + 1)          # id sintetici, nessun legame con i reali
    t_sample = time.time() - t0

    rr = rules_of(arm, s10, train)
    viol = {k: int(v.sum()) for k, v in rr.items()}
    if enf:
        assert all(viol[k] == 0 for k in enf), f"violazioni residue: {viol}"
    for m in MULTS:
        atomic_pickle(s10.head(m * n), od / f"syn_{m}x.pkl")
    syn.save(str(od / "model.pkl"))
    res = dict(gen=gen, braccio=arm, coorte=coorte, r=r, f=f, seed=seed, n_train=n,
               epoche=EPOCHS_CTGAN if gen == "CTGAN" else None, batch_size=BATCH[coorte] if gen != "GC" else None,
               t_fit_s=round(t_fit, 1), t_sample_s=round(t_sample, 1), estrazioni=draws, accettati=acc,
               tasso_rifiuto_pct=round(100 * (1 - acc / draws), 3) if enf else None,
               rifiuto_per_regola_pct={k: round(100 * per_rule[k] / draws, 3) for k in enf} if enf else None,
               violazioni_draws_pct={k: round(100 * v / draws, 3) for k, v in per_rule.items()},
               violazioni_10x={k: v for k, v in viol.items()}, n_10x=len(s10),
               threads=int(os.environ["OMP_NUM_THREADS"]), gpu=torch.cuda.get_device_name(0) if gen != "GC" else None)
    atomic_json(res, od / "done.json")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prep":
        run_prep(a[1], int(a[2]), int(a[3]))
    else:
        run_gen(a[1], a[2], int(a[3]), int(a[4]), int(a[5]))
