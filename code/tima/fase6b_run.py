"""FASE 6b: orchestratore (ADDENDUM_FASE_6B.md). Stessa robustezza delle fasi 4-6:
- salta i lavori già completati (done.json) e riprende dopo un'interruzione;
- blocco anti doppia istanza (flock su logs/.fase6b.lock);
- logs/fase6b_avanzamento.txt aggiornato a ogni lavoro concluso (solo conteggi e tempi, nessun risultato);
- logs/fase6b.log: solo esito OK/FALLITO e durata dei lavori.
Stadio 1: 100 addestramenti CTGAN (G0n e G-base-TIMA x 50 split), 4 processi da 2 thread (come la fase 4).
Stadio 2: 300 lavori di predizione (TSTR e TRSTR a 5x per G0n, G0n-filt, G-base-TIMA x 50 split), 6 processi da
1 thread (come la fase 6). Lo stadio 2 parte quando lo stadio 1 è finito.
Uso: python fase6b_run.py [--test]   (--test: split r1f1, 20 epoche, output in _test)"""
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
LOGN = "fase6b_test.log" if TEST else "fase6b.log"
log = get_logger("fase6brun", LOGN)
PROG = ROOT / "logs" / ("fase6b_avanzamento_test.txt" if TEST else "fase6b_avanzamento.txt")
lock = open(ROOT / "logs" / (".fase6b_test.lock" if TEST else ".fase6b.lock"), "w")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("un'altra istanza dell'orchestratore della fase 6b è già attiva")

SEED6B = 20261110
GEN6B = ROOT / "02_generazione" / ("_test" if TEST else "") / "fase6b"
OUT6B = ROOT / "04_predizione" / ("_test" if TEST else "") / "fase6b"
splits = [(1, 1)] if TEST else [(r, f) for r in range(1, 11) for f in range(1, 6)]
gen = [("gen", a, r, f) for (r, f) in splits for a in ("G0n", "G-base-TIMA")]
pred = [(reg, a, r, f) for (r, f) in splits for a in ("G0n", "G0n-filt", "G-base-TIMA") for reg in ("TSTR", "TRSTR")]
jobs = gen + pred
PRIOR = {"gen_G0n": 3150, "gen_G-base-TIMA": 3200, "pred": 76}   # s per lavoro (fasi 4 e 6), finché mancano misure


def done_path(j):
    if j[0] == "gen":
        return GEN6B / "CTGAN" / j[1] / f"r{j[2]}f{j[3]}_s{SEED6B}" / "done.json"
    return OUT6B / j[0] / j[1] / f"r{j[2]}f{j[3]}_s{SEED6B}_5x" / "done.json"


def kind(j):
    return f"gen_{j[1]}" if j[0] == "gen" else "pred"


def complete(j):
    return done_path(j).exists()


def name(j):
    return "_".join(map(str, j))


todo = [j for j in jobs if not complete(j)]
total = len(jobs)
log.info(f"=== FASE 6b {'TEST ' if TEST else ''}avvio: {total} lavori totali, {total - len(todo)} già completati "
         f"(saltati), {len(todo)} da eseguire; generazione P={P_GEN}x{T_GEN} thread, predizione P={P_PRED}x{T_PRED} thread")
durations = {k: [] for k in PRIOR}
failed, running = [], {}
t_start = time.time()
errdir = ROOT / "logs" / ("fase6b_test_err" if TEST else "fase6b_err")
errdir.mkdir(exist_ok=True)


def mean_dur(k):
    return sum(durations[k]) / len(durations[k]) if durations[k] else PRIOR[k]


def write_progress():
    n_done = sum(complete(j) for j in jobs)
    rem = [j for j in jobs if not complete(j) and j not in failed]
    est_gen = sum(mean_dur(kind(j)) for j in rem if j[0] == "gen") / P_GEN
    est_pred = sum(mean_dur("pred") for j in rem if j[0] != "gen") / P_PRED
    est = est_gen + est_pred
    by = {}
    for j in jobs:
        k = "generazione " + j[1] if j[0] == "gen" else f"{j[0]} {j[1]}"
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
    env = dict(os.environ, TIMA_THREADS=str(T_GEN if j[0] == "gen" else T_PRED))
    if TEST:
        env["TIMA_TEST"] = "1"
    args = [sys.executable, str(ROOT / "scripts" / "fase6b_job.py")] + [str(x) for x in j]
    ef = open(errdir / f"{name(j)}.err", "w")
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=ef, cwd=str(ROOT / "scripts"), env=env)
    p._t0, p._ef = time.time(), ef
    return p


q_gen = [j for j in todo if j[0] == "gen"]
q_pred = [j for j in todo if j[0] != "gen"]
write_progress()
while q_gen or q_pred or running:
    gen_active = q_gen or any(j[0] == "gen" for j in running.values())
    if q_gen:
        while len(running) < P_GEN and q_gen:
            j = q_gen.pop(0)
            running[launch(j)] = j
    elif not gen_active:
        if any(not complete(j) for j in gen):              # generazione fallita: la predizione di quello split è bloccata
            blocked = [j for j in q_pred if not complete(("gen", "G0n" if j[1] == "G0n-filt" else j[1], j[2], j[3]))]
            for j in blocked:
                q_pred.remove(j)
                failed.append(j)
                log.error(f"BLOCCATO {name(j)}: generazione dello split non completata")
        while len(running) < P_PRED and q_pred:
            j = q_pred.pop(0)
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
log.info(f"=== FASE 6b {'TEST ' if TEST else ''}fine: completati {sum(complete(j) for j in jobs)}/{total}, falliti {len(failed)}")
