#!/bin/bash
# HEARTBEAT (nome invariato). Ogni 30 minuti aggiunge una riga a logs/fase4_heartbeat.txt (solo lettura dello stato,
# non tocca i lavori). Dal 2026-11-09 è generico: la fase è letta a ogni riga da logs/fase_corrente e indicata nella
# riga; avanzamento da logs/faseN_avanzamento.txt, processi faseN_run.py / faseN_job.py, ultima riga di logs/faseN.log.
# Uso: bash fase4_heartbeat.sh [--una]   (--una: una sola riga, per prova)
R=/path/to/researcher_home/TIMA_NEJMAI
HB=$R/logs/fase4_heartbeat.txt
H2="# dal 2026-11-09: data ora | fase N | completati/totali (faseN_avanzamento.txt) | orchestratore | lavori in corso | GPU util% memMiB/totMiB temp°C W | RAM WSL usata/tot MiB, disponibile, swap usata | load 1/5/15 | RAM Windows libera GB | ultima riga faseN.log"
[ -s "$HB" ] || echo "$H2" > "$HB"
grep -qF "$H2" "$HB" || echo "$H2" >> "$HB"
riga() {
  local ts n f orc nj gpu ram load win last
  ts=$(date '+%F %T')
  f=$(head -1 "$R/logs/fase_corrente" 2>/dev/null | tr -d '[:space:]'); f=${f:-?}
  n=$(sed -n 's/^completati \/ totali: *\([0-9]*\) *\/ *\([0-9]*\).*/\1\/\2/p' "$R/logs/fase${f}_avanzamento.txt" 2>/dev/null); n=${n:-n.d.}
  orc=$(pgrep -f "bin/python fase${f}_run\.py" | head -1); orc=${orc:+"attivo pid $orc"}; orc=${orc:-"NON ATTIVO"}
  nj=$(pgrep -fc "bin/python [^ ]*fase${f}_job\.py")
  gpu=$(timeout 30 nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits 2>&1 | head -1 | tr -d ' ' | awk -F, 'NF>=5{printf "%s%% %s/%sMiB %s°C %sW",$1,$2,$3,$4,$5;next}{print "ERRORE: "$0}')
  ram=$(free -m | awk '/^Mem:/{m=$3"/"$2" disp "$7} /^Swap:/{s=$3} END{print m", swap "s}')
  load=$(cut -d' ' -f1-3 /proc/loadavg)
  win=$(cd /mnt/c 2>/dev/null && timeout 60 powershell.exe -NoProfile -Command '[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,1)' 2>/dev/null | tr -d '\r')
  last=$(tail -1 "$R/logs/fase${f}.log" 2>/dev/null | cut -c1-140)
  echo "$ts | fase $f | $n | $orc | $nj | $gpu | $ram | $load | ${win:-n.d.} | ${last:-n.d.}" >> "$HB"
}
if [ "$1" = "--una" ]; then riga; exit; fi
while true; do riga; sleep 1800; done
