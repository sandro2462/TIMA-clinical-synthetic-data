"""SENSIBILITÀ ESPLORATIVA S1-S2 sul braccio G-raw (DEVIAZIONI.md, 11/11/2026; logs/fase_corrente = 6s): orchestratore.
Stessa robustezza delle fasi 4-6b:
- salta i lavori già completati (done.json) e riprende dopo un'interruzione;
- blocco anti doppia istanza (flock su logs/.fase6s.lock);
- logs/fase6s_avanzamento.txt aggiornato a ogni lavoro concluso (solo conteggi e tempi, nessun risultato);
- logs/fase6s.log: solo esito OK/FALLITO e durata dei lavori.
Stadio 1: 100 imputazioni in-fold e 100 addestramenti CTGAN (S1, S2 x 50 split), 4 processi da 2 thread; un
addestramento parte quando l'imputazione del suo split è completa.
Stadio 2: 200 lavori di logistica (TSTR 5x e TRTR, S1 e S2 x 50 split), 6 processi da 1 thread.
Uso: python fase6s_run.py [--test]   (--test: split r1f1, 20 epoche, output in _test)"""
import fcntl
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta

from tima_common import ROOT, SEED, N_CORES_MAX, get_logger

TEST = "--test" in sys.argv
P_GEN, T_GEN = 4, 2
P_PRED, T_PRED = min(6, N_CORES_MAX), 1
log = get_logger("fase6srun", "fase6s_test.log" if TEST else "fase6s.log")
PROG = ROOT / "logs" / ("fase6s_avanzamento_test.txt" if TEST else "fase6s_avanzamento.txt")
lock = open(ROOT / "logs" / (".fase6s_test.lock" if TEST else ".fase6s.lock"), "w")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("un'altra istanza dell'orchestratore S1-S2 è già attiva")

BASE = ROOT / "02_generazione" / ("_test" if TEST else "") / "sensibilita_graw"
OUT = ROOT / "04_predizione" / ("_test" if TEST else "") / "sensibilita_graw"
VARS = ["S1", "S2"]
splits = [(1, 1)] if TEST else [(r, f) for r in range(1, 11) for f in range(1, 6)]
stage1 = []
for (r, f) in splits:
    stage1 += [("prep", v, r, f) for v in VARS] + [("gen", v, r, f) for v in VARS]
stage2 = [(reg, v, r, f) for (r, f) in splits for v in VARS for reg in ("TSTR", "TRTR")]
jobs = stage1 + stage2
PRIOR = {"prep": 90, "gen": 3200, "pred": 30}


def done_path(j):
    k, v, r, f = j
    if k == "prep":
        return BASE / "dati_fold" / f"{v}_r{r}f{f}" / "done.json"
    if k == "gen":
        return BASE / "CTGAN" / v / f"r{r}f{f}_s{SEED}" / "done.json"
    return OUT / k / v / (f"r{r}f{f}_s{SEED}_5x" if k == "TSTR" else f"r{r}f{f}") / "done.json"


def dep(j):
    k, v, r, f = j
    return None if k == "prep" else ("prep", v, r, f) if k in ("gen", "TRTR") else ("gen", v, r, f)


def kind(j):
    return j[0] if j[0] in ("prep", "gen") else "pred"


def complete(j):
    return done_path(j).exists()


def name(j):
    return "_".join(map(str, j))


todo = [j for j in jobs if not complete(j)]
total = len(jobs)
log.info(f"=== S1-S2 {'TEST ' if TEST else ''}avvio: {total} lavori totali, {total - len(todo)} già completati (saltati), "
         f"{len(todo)} da eseguire; stadio 1 P={P_GEN}x{T_GEN} thread, stadio 2 P={P_PRED}x{T_PRED} thread")
durations = {k: [] for k in PRIOR}
failed, running = [], {}
t_start = time.time()
errdir = ROOT / "logs" / ("fase6s_test_err" if TEST else "fase6s_err")
errdir.mkdir(exist_ok=True)


def mean_dur(k):
    return sum(durations[k]) / len(durations[k]) if durations[k] else PRIOR[k]


def write_progress():
    n_done = sum(complete(j) for j in jobs)
    rem = [j for j in jobs if not complete(j) and j not in failed]
    est = sum(mean_dur(kind(j)) for j in rem if kind(j) != "pred") / P_GEN + \
        sum(mean_dur("pred") for j in rem if kind(j) == "pred") / P_PRED
    by = {}
    for j in jobs:
        k = f"{j[0]} {j[1]}"
        by.setdefault(k, [0, 0])
        by[k][1] += 1
        by[k][0] += complete(j)
    txt = (f"aggiornato: {datetime.now():%Y-%m-%d %H:%M:%S}\n"
           f"completati / totali: {n_done} / {total}\n"
           + "".join(f"  {k}: {a} / {b}\n" for k, (a, b) in by.items())
           + f"falliti: {len(failed)}" + (f" ({', '.join(name(j) for j in failed)})" if failed else "") + "\n"
           f"in esecuzione: {', '.join(name(j) for j in running.values())}\n"
           f"tempo trascorso in questa sessione: {timedelta(seconds=int(time.time() - t_start))}\n"
           f"tempo stimato residuo: {timedelta(seconds=int(est))} (fine stimata {datetime.now() + timedelta(seconds=est):%Y-%m-%d %H:%M})\n")
    tmp = PROG.with_suffix(".tmp")
    tmp.write_text(txt)
    os.replace(tmp, PROG)


def launch(j):
    env = dict(os.environ, TIMA_THREADS=str(T_PRED if kind(j) == "pred" else T_GEN))
    if TEST:
        env["TIMA_TEST"] = "1"
    args = [sys.executable, str(ROOT / "scripts" / "fase6s_job.py")] + [str(x) for x in j]
    ef = open(errdir / f"{name(j)}.err", "w")
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=ef, cwd=str(ROOT / "scripts"), env=env)
    p._t0, p._ef = time.time(), ef
    return p


q1 = [j for j in todo if kind(j) != "pred"]
q2 = [j for j in todo if kind(j) == "pred"]
write_progress()
while q1 or q2 or running:
    # bloccati: dipendenza fallita
    for q in (q1, q2):
        for j in [j for j in q if dep(j) in failed]:
            q.remove(j)
            failed.append(j)
            log.error(f"BLOCCATO {name(j)}: dipendenza {name(dep(j))} fallita")
    if q1:
        while len(running) < P_GEN:
            idx = next((i for i, j in enumerate(q1) if dep(j) is None or complete(dep(j))), None)
            if idx is None:
                break
            j = q1.pop(idx)
            running[launch(j)] = j
    elif not any(kind(j) != "pred" for j in running.values()):
        while len(running) < P_PRED and q2:
            j = q2.pop(0)
            running[launch(j)] = j
    time.sleep(5)
    for p in [p for p in running if p.poll() is not None]:
        j = running.pop(p)
        p._ef.close()
        dt = time.time() - p._t0
        if p.returncode == 0 and complete(j):
            durations[kind(j)].append(dt)
            os.remove(errdir / f"{name(j)}.err")
            log.info(f"OK {name(j)} in {dt:.0f} s")
        else:
            failed.append(j)
            tail = open(errdir / f"{name(j)}.err").read().strip().splitlines()[-3:]
            log.error(f"FALLITO {name(j)} (exit {p.returncode}) in {dt:.0f} s: {' | '.join(tail)}")
        write_progress()
    if q1 and not running and all(dep(j) is not None and not complete(dep(j)) and dep(j) not in failed for j in q1) \
            and not any(dep(j) in q1 for j in q1):
        log.error("lavori bloccati senza dipendenze in coda: mi fermo")
        failed += q1 + q2
        q1, q2 = [], []
write_progress()
log.info(f"=== S1-S2 {'TEST ' if TEST else ''}fine: completati {sum(complete(j) for j in jobs)}/{total}, falliti {len(failed)}")
