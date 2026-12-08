"""FASE 6c (ADDENDUM_FASE_6C.md): orchestratore. Stessa robustezza delle fasi 4-6s:
- salta i lavori già completati (done.json) e riprende dopo un'interruzione;
- blocco anti doppia istanza (flock su logs/.fase6c.lock), compatibile con l'avvio automatico (logs/fase_corrente = 6c);
- logs/fase6c_avanzamento.txt aggiornato a ogni lavoro concluso (solo conteggi e tempi, nessun risultato);
- logs/fase6c.log: solo esito OK/FALLITO e durata dei lavori.
Lavori: 1 prep; 10 addestramenti (M0 e M1 x 5 seed; M0-filt scritto dal lavoro di M0), 4 processi da 2 thread;
16 lavori di predizione (TRTR; TSTR M0, M0-filt, M1 x 5 seed), 6 processi da 1 thread, dopo la generazione.
Uso: python fase6c_run.py [--test]   (--test: 20 epoche, un seed, output in _test)"""
import fcntl
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta

from tima_common import ROOT, N_CORES_MAX, get_logger

TEST = "--test" in sys.argv
P_GEN, T_GEN = 4, 2
P_PRED, T_PRED = min(6, N_CORES_MAX), 1
log = get_logger("fase6crun", "fase6c_test.log" if TEST else "fase6c.log")
PROG = ROOT / "logs" / ("fase6c_avanzamento_test.txt" if TEST else "fase6c_avanzamento.txt")
lock = open(ROOT / "logs" / (".fase6c_test.lock" if TEST else ".fase6c.lock"), "w")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("un'altra istanza dell'orchestratore della fase 6c è già attiva")

SEEDS = [20261113] if TEST else [20261113, 20261114, 20261115, 20261116, 20261117]
G = ROOT / "02_generazione" / ("_test" if TEST else "") / "fase6c"
O = ROOT / "04_predizione" / ("_test" if TEST else "") / "fase6c"
jobs = [("prep", "-", 0)] + [("gen", a, s) for s in SEEDS for a in ("M0", "M1")] + [("TRTR", "-", 0)] + \
       [("TSTR", a, s) for s in SEEDS for a in ("M0", "M0-filt", "M1")]
PRIOR = {"prep": 120, "gen": 3600, "pred": 900}


def done_path(j):
    k, a, s = j
    if k == "prep":
        return G / "dati" / "done.json"
    if k == "gen":
        return G / "CTGAN" / a / f"s{s}" / "done.json"
    return O / k / a / (f"s{s}_5x" if k == "TSTR" else "reale") / "done.json"


def dep(j):
    k, a, s = j
    if k == "prep":
        return None
    if k in ("gen", "TRTR"):
        return ("prep", "-", 0)
    return ("gen", "M0" if a == "M0-filt" else a, s)


def kind(j):
    return j[0] if j[0] in ("prep", "gen") else "pred"


def complete(j):
    return done_path(j).exists()


def name(j):
    return "_".join(map(str, j))


todo = [j for j in jobs if not complete(j)]
total = len(jobs)
log.info(f"=== FASE 6c {'TEST ' if TEST else ''}avvio: {total} lavori totali, {total - len(todo)} già completati (saltati), "
         f"{len(todo)} da eseguire; generazione P={P_GEN}x{T_GEN} thread, predizione P={P_PRED}x{T_PRED} thread")
durations = {k: [] for k in PRIOR}
failed, running = [], {}
t_start = time.time()
errdir = ROOT / "logs" / ("fase6c_test_err" if TEST else "fase6c_err")
errdir.mkdir(exist_ok=True)


def mean_dur(k):
    return sum(durations[k]) / len(durations[k]) if durations[k] else PRIOR[k]


def write_progress():
    n_done = sum(complete(j) for j in jobs)
    rem = [j for j in jobs if not complete(j) and j not in failed]
    est = sum(mean_dur(kind(j)) for j in rem if kind(j) == "prep") + \
        sum(mean_dur("gen") for j in rem if kind(j) == "gen") / P_GEN + \
        sum(mean_dur("pred") for j in rem if kind(j) == "pred") / P_PRED
    by = {}
    for j in jobs:
        k = j[0] if j[0] in ("prep", "TRTR") else f"{j[0]} {j[1]}"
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
    k, a, s = j
    args = [sys.executable, str(ROOT / "scripts" / "fase6c_job.py")] + \
        (["prep"] if k == "prep" else ["gen", a, str(s)] if k == "gen" else [k, a, str(s)])
    ef = open(errdir / f"{name(j)}.err", "w")
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=ef, cwd=str(ROOT / "scripts"), env=env)
    p._t0, p._ef = time.time(), ef
    return p


q1 = [j for j in todo if kind(j) != "pred"]
q2 = [j for j in todo if kind(j) == "pred"]
write_progress()
while q1 or q2 or running:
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
write_progress()
log.info(f"=== FASE 6c {'TEST ' if TEST else ''}fine: completati {sum(complete(j) for j in jobs)}/{total}, falliti {len(failed)}")
