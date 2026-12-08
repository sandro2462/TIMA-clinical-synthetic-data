#!/bin/bash
# AVVIO AUTOMATICO GENERICO (nome del file invariato: lo chiama l'attività pianificata di Windows "TIMA fase4 avvio"
# all'accesso dell'utente). Modificato il 2026-11-09 su indicazione del PI.
# - avvia l'heartbeat (una sola istanza, flock proprio);
# - legge la fase approvata dal PI in logs/fase_corrente (prima riga: un numero, eventualmente seguito da una lettera, es. 6b; dal 2026-11-10); il file si cambia SOLO dopo
#   l'approvazione del PI: questo script non avvia mai una fase diversa da quella scritta lì;
# - se l'orchestratore di quella fase non è attivo (flock logs/.faseN.lock libero) lo avvia in primo piano: riprende
#   dai lavori mancanti (se è già finito, salta tutto e termina subito);
# - se è già attivo non avvia nulla e attende che finisca;
# - poi resta in attesa finché l'heartbeat è vivo: wsl.exe resta aperto e tiene viva WSL anche fra una fase e l'altra.
# Prova: TIMA_FASE_FILE=<file> bash fase4_avvio.sh   (file alternativo per la fase, solo per test)
R=/path/to/researcher_home/TIMA_NEJMAI
PY=/path/to/researcher_home/miniconda3/envs/GIANMARCONEJMAI/bin/python
L=$R/logs
FASE_FILE=${TIMA_FASE_FILE:-$L/fase_corrente}
log() { echo "$(date '+%F %T') $*" >> "$L/fase4_avvio.log"; }
log "avvio automatico chiamato (pid $$)"
setsid nohup flock -n "$L/.fase4_heartbeat.lock" bash "$R/scripts/fase4_heartbeat.sh" >/dev/null 2>&1 </dev/null &
N=$(head -1 "$FASE_FILE" 2>/dev/null | tr -d '[:space:]')
if ! [[ "$N" =~ ^[0-9]+[a-z]{0,2}$ ]]; then
  log "fase corrente non definita in $FASE_FILE ('$N'): non avvio nessun orchestratore"
elif [ ! -f "$R/scripts/fase${N}_run.py" ]; then
  log "fase $N: orchestratore scripts/fase${N}_run.py inesistente: non avvio nulla"
elif flock -n "$L/.fase${N}.lock" true; then
  log "fase $N: orchestratore non attivo: lo avvio"
  cd "$R/scripts" && "$PY" "fase${N}_run.py" >> "$L/fase${N}_orchestratore.out" 2>&1 </dev/null
  log "fase $N: orchestratore terminato (exit $?)"
else
  log "fase $N: orchestratore già attivo: non avvio nulla, attendo che finisca"
  flock "$L/.fase${N}.lock" true
  log "fase $N: orchestratore terminato"
fi
[ -n "$TIMA_FASE_FILE" ] && exit 0      # in prova non resta in attesa
sleep 5
log "resto in attesa finché l'heartbeat è attivo (tiene viva WSL)"
flock "$L/.fase4_heartbeat.lock" true
log "heartbeat terminato: esco"
