#!/bin/bash
# Curva epoche del pilota: 5 bracci x {1000, 3000, 10000, 30000}, seed unico 20261104, split r1f1.
# Uso: ./fase3_curva.sh P   (P processi paralleli; budget CPU totale 8 thread)
P=$1; T=$(( 8 / P )); [ $T -lt 1 ] && T=1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate GIANMARCONEJMAI
cd /path/to/researcher_home/TIMA_NEJMAI/scripts
echo "curva: P=$P threads=$T inizio $(date '+%F %T')" >> ../logs/fase3.log
( while true; do echo "$(date +%T),$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)" >> ../logs/curva_vram.txt; sleep 10; done ) & MON=$!
for E in 30000 10000 3000 1000; do for B in G0 G1 G-raw G-cur G-TIMA; do echo "$B $E"; done; done | \
  xargs -P $P -L 1 bash -c 'TIMA_THREADS='$T' python fase3_job.py $0 $1 20261104 curva_$0_$1 >> ../logs/curva_$0_$1.out 2>&1'
kill $MON
echo "curva: fine $(date '+%F %T')" >> ../logs/fase3.log
echo CURVA_FATTA >> ../logs/fase3.log
