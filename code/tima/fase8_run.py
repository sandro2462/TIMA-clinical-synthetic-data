"""FASE 8: orchestratore (SHAP §8.5 ed equità §8.6; decisioni del PI del 6/12/2026 in DEVIAZIONI.md).
Lavori: SHAP per regime e split (TRTR G0, G-raw, G-cur e TSTR CTGAN 5x di 8 bracci: 550) ed equità per regime e
modello (11 x 3 = 33). P processi paralleli da 1 thread; salta i lavori completati (done.json / <modello>.json);
blocco anti doppia istanza (flock su logs/.fase8.lock); logs/fase8_avanzamento.txt a ogni lavoro (solo conteggi e
tempi). Rilanciabile dopo un'interruzione (avvio automatico con logs/fase_corrente = 8). A fine fase, se tutto è
completo e nessun lavoro è fallito: fase8_riepilogo.py. Poi si ferma (i report si scrivono a mano; fasi 9-10 non
approvate).
SALVAGUARDIA: senza --test parte solo se esiste logs/fase8_via, scritto al lancio approvato dal PI (fase7_run.py
avvierebbe questo file da solo appena esiste).
Uso: python fase8_run.py [--test]"""
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta

from tima_common import ROOT, SEED, N_CORES_MAX, get_logger

TEST = "--test" in sys.argv
if not TEST and not (ROOT / "logs" / "fase8_via").exists():
    fc = ROOT / "logs" / "fase_corrente"           # fase7_run.py può aver scritto 8 prima di avviarmi: rimetto 7
    lines = fc.read_text().splitlines()
    if lines and lines[0].strip() == "8":
        fc.write_text("\n".join(["7"] + lines[1:]) + "\n")
    sys.exit("fase 8: logs/fase8_via assente, lancio non approvato: non parto")
P, THREADS = min(6, N_CORES_MAX), 1
LOGN = "fase8_test.log" if TEST else "fase8.log"
log = get_logger("fase8run", LOGN)
PROG = ROOT / "logs" / ("fase8_avanzamento_test.txt" if TEST else "fase8_avanzamento.txt")
lock = open(ROOT / "logs" / (".fase8_test.lock" if TEST else ".fase8.lock"), "w")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("un'altra istanza dell'orchestratore della fase 8 è già attiva")

os.environ["TIMA_THREADS"] = str(THREADS)
if TEST:
    os.environ["TIMA_TEST"] = "1"
sys.path.insert(0, str(ROOT / "scripts"))
OUT_ROOT = ROOT / "04_predizione" / ("_test" if TEST else "") / "fase8"
ARMS = ["G0", "G1", "G0n", "G0n-filt", "G-raw", "G-cur", "G-TIMA", "G-base-TIMA"]
REGIMES = [("TRTR", a) for a in ("G0", "G-raw", "G-cur")] + [("TSTR", a) for a in ARMS]
SPLITS = [(r, f) for r in range(1, 11) for f in range(1, 6)]
jobs = [("eq", g, a, m) for g, a in REGIMES for m in ("LR", "XGB", "RF")] + \
       [("shap", g, a, r, f) for g, a in REGIMES for r, f in SPLITS]
if TEST:
    jobs = [j for j in jobs if j[0] == "eq" and j[3] == "LR" and j[2] in ("G0", "G-TIMA")] + \
           [j for j in jobs if j[0] == "shap" and j[3] == 1 and j[4] in (1, 2)]
PRIOR = 10.0   # secondi per lavoro, finché mancano misure


def done_path(j):
    if j[0] == "eq":
        return OUT_ROOT / "equita" / j[1] / j[2] / f"{j[3]}.json"
    return OUT_ROOT / "shap" / j[1] / j[2] / f"r{j[3]}f{j[4]}" / "done.json"


def complete(j):
    try:
        json.load(open(done_path(j)))
        return True
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def name(j):
    return "_".join(map(str, j))


todo = [j for j in jobs if not complete(j)]
total = len(jobs)
log.info(f"=== FASE 8 {'TEST ' if TEST else ''}avvio: {total} lavori totali, {total - len(todo)} già completati "
         f"(saltati), {len(todo)} da eseguire; P={P}, thread/processo={THREADS}")
durations, failed, running = [], [], {}
t_start = time.time()
errdir = ROOT / "logs" / ("fase8_test_err" if TEST else "fase8_err")
errdir.mkdir(exist_ok=True)


def write_progress():
    n_done = sum(complete(j) for j in jobs)
    rem = total - n_done - len(failed)
    est = rem * (sum(durations) / len(durations) if durations else PRIOR) / P
    by = {}
    for j in jobs:
        k = f"{j[0]} {j[1]}" + (f" {j[2]}" if j[0] == "shap" else "")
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
    args = [sys.executable, str(ROOT / "scripts" / "fase8_job.py")] + [str(x) for x in j]
    ef = open(errdir / f"{name(j)}.err", "w")
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=ef, cwd=str(ROOT / "scripts"))
    p._t0, p._ef = time.time(), ef
    return p


queue = list(todo)
write_progress()
while queue or running:
    while len(running) < P and queue:
        j = queue.pop(0)
        running[launch(j)] = j
    time.sleep(1)
    for p in [p for p in running if p.poll() is not None]:
        j = running.pop(p)
        p._ef.close()
        dt = time.time() - p._t0
        if p.returncode == 0 and complete(j):
            durations.append(dt)
            os.remove(errdir / f"{name(j)}.err")
            log.info(f"OK {name(j)} in {dt:.0f} s")
        else:
            failed.append(j)
            tail = open(errdir / f"{name(j)}.err").read().strip().splitlines()[-3:]
            log.error(f"FALLITO {name(j)} (exit {p.returncode}) in {dt:.0f} s: {' | '.join(tail)}")
        write_progress()
write_progress()
n_ok = sum(complete(j) for j in jobs)
log.info(f"=== FASE 8 {'TEST ' if TEST else ''}fine: completati {n_ok}/{total}, falliti {len(failed)}")
if n_ok == total and not failed:
    rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "fase8_riepilogo.py")] + (["--test"] if TEST else []),
                         cwd=str(ROOT / "scripts"))
    log.info(f"riepilogo della fase 8: exit {rc}")
    log.info("fase 8 completata: fermarsi (report da scrivere; fasi 9-10 non approvate)")
else:
    log.error("fase 8 incompleta: niente riepilogo")
