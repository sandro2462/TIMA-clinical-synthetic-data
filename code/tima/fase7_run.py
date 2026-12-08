"""FASE 7: orchestratore (privacy, §8.4). Un lavoro per addestramento della fase 4 (400 lavori, ciascuno su 1x, 5x, 10x).
P processi paralleli da 1 thread (CPU condivisa: totale <= metà dei core); salta i lavori già completati (done.json);
blocco anti doppia istanza (flock su logs/.fase7.lock); aggiorna logs/fase7_avanzamento.txt a ogni lavoro concluso
(solo conteggi e tempi). Rilanciabile dopo un'interruzione (avvio automatico con logs/fase_corrente = 7).
A fine fase, se tutti i lavori sono completi e nessuno è fallito: tabelle di riepilogo (fase7_riepilogo.py); poi,
solo se esiste scripts/fase8_run.py (scritto dopo le decisioni del PI sulle scelte della fase 8), logs/fase_corrente
= 8 e avvio della fase 8 (approvazione del PI del 15/11/2026: fasi 7 e 8 una dopo l'altra).
Uso: python fase7_run.py [--test]"""
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta

from tima_common import ROOT, SEED, N_CORES_MAX, get_logger

TEST = "--test" in sys.argv
P, THREADS = min(6, N_CORES_MAX), 1
LOGN = "fase7_test.log" if TEST else "fase7.log"
log = get_logger("fase7run", LOGN)
PROG = ROOT / "logs" / ("fase7_avanzamento_test.txt" if TEST else "fase7_avanzamento.txt")
lock = open(ROOT / "logs" / (".fase7_test.lock" if TEST else ".fase7.lock"), "w")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("un'altra istanza dell'orchestratore della fase 7 è già attiva")

os.environ["TIMA_THREADS"] = str(THREADS)
if TEST:
    os.environ["TIMA_TEST"] = "1"
sys.path.insert(0, str(ROOT / "scripts"))
GEN_ROOT = ROOT / "02_generazione"
OUT_ROOT = ROOT / "05_privacy" / ("_test" if TEST else "")
COORTE = {"G0": "covid", "G1": "covid", "G-raw": "giroc", "G-cur": "giroc", "G-TIMA": "giroc"}

# elenco dei lavori dai sintetici completati della fase 4; 5x (primaria) per primo
src = []
for gen in ["CTGAN", "TVAE", "GC"]:
    for arm in COORTE:
        for d in sorted((GEN_ROOT / gen / arm).glob("r*f*_s*")):
            if (d / "done.json").exists():
                r, f = d.name.split("_s")[0][1:].split("f")
                src.append((gen, arm, int(r), int(f), int(d.name.split("_s")[1])))
if len(src) != 400 and not TEST:
    log.error(f"attesi 400 addestramenti completati della fase 4, trovati {len(src)}: mi fermo")
    sys.exit(1)
jobs = sorted(src, key=lambda j: (j[0] != "CTGAN", j[4] != SEED, j))   # CTGAN seed primario per primo
if TEST:
    jobs = [j for j in jobs if j[2] == 1 and j[3] in (1, 2) and j[4] == SEED]
PRIOR = 20.0   # secondi per lavoro, finché mancano misure


def done_path(j):
    g, a, r, f, s = j
    return OUT_ROOT / g / a / f"r{r}f{f}_s{s}" / "done.json"


def complete(j):
    try:
        return json.load(open(done_path(j))).get("righe") == 6
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def name(j):
    return "_".join(map(str, j))


todo = [j for j in jobs if not complete(j)]
total = len(jobs)
log.info(f"=== FASE 7 {'TEST ' if TEST else ''}avvio: {total} lavori totali, {total - len(todo)} già completati "
         f"(saltati), {len(todo)} da eseguire; P={P}, thread/processo={THREADS}")
durations, failed, running = [], [], {}
t_start = time.time()
errdir = ROOT / "logs" / ("fase7_test_err" if TEST else "fase7_err")
errdir.mkdir(exist_ok=True)


def write_progress():
    n_done = sum(complete(j) for j in jobs)
    rem = total - n_done - len(failed)
    est = rem * (sum(durations) / len(durations) if durations else PRIOR) / P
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
    args = [sys.executable, str(ROOT / "scripts" / "fase7_job.py")] + [str(x) for x in j]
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
log.info(f"=== FASE 7 {'TEST ' if TEST else ''}fine: completati {n_ok}/{total}, falliti {len(failed)}")
if n_ok == total and not failed:
    rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "fase7_riepilogo.py")] + (["--test"] if TEST else []),
                         cwd=str(ROOT / "scripts"))
    log.info(f"riepilogo della fase 7: exit {rc}")
    f8 = ROOT / "scripts" / "fase8_run.py"
    if rc == 0 and not TEST:
        if f8.exists():
            fc = ROOT / "logs" / "fase_corrente"
            lines = fc.read_text().splitlines()
            fc.write_text("\n".join(["8"] + lines[1:]) + "\n")
            log.info("logs/fase_corrente = 8: avvio della fase 8 (approvazione PI 15/11/2026)")
            lock.close()
            os.execv(sys.executable, [sys.executable, str(f8)])
        else:
            log.info("fase 8 non avviata: scripts/fase8_run.py non esiste (scelte della fase 8 in attesa del PI)")
else:
    log.error("fase 7 incompleta: niente riepilogo, la fase 8 non parte")
