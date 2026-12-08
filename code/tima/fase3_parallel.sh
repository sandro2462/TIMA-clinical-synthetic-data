#!/bin/bash
# Test di parallelismo: P addestramenti CTGAN simultanei (G0 COVID e G-TIMA GIROC alternati, 300 epoche),
# budget CPU totale 8 thread (TIMA_THREADS = 8 / P). Campiona la VRAM totale ogni 2 s.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate GIANMARCONEJMAI
cd /path/to/researcher_home/TIMA_NEJMAI/scripts
LOG=../logs/fase3_parallelo.log
for P in 1 2 4 6 8; do
  T=$(( 8 / P )); [ $T -lt 1 ] && T=1
  echo "P=$P threads/processo=$T inizio $(date +%T)" >> $LOG
  ( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits >> ../logs/par_vram_P$P.txt; sleep 2; done ) & MON=$!
  t0=$(date +%s)
  for i in $(seq 1 $P); do
    if [ $((i % 2)) -eq 1 ]; then B=G0; else B=G-TIMA; fi
    TIMA_THREADS=$T python fase3_job.py $B 300 $((100+i)) par_P${P}_${i}_$B > /dev/null 2>&1 &
  done
  wait $(jobs -p | grep -v $MON) 2>/dev/null
  while [ $(pgrep -f "fase3_job.py .* par_P${P}_" | wc -l) -gt 0 ]; do sleep 1; done
  kill $MON
  echo "P=$P fine $(date +%T) wall_s=$(( $(date +%s) - t0 ))" >> $LOG
done
echo FATTO >> $LOG
