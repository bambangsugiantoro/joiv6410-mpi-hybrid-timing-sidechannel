#!/bin/bash
# Menjalankan kampanye kanal samping waktu. Jalankan dari folder n14_keamanan.
# Env: NP (total proses, default nproc), K (pengamat, default 2), DUR (detik/run, 10), REPS (10), OUT (hasil/side_<host>)
set -uo pipefail
BINDOPT=${BINDOPT:---bind-to none}; NP=${NP:-$(nproc)}; K=${K:-2}; DUR=${DUR:-10}; REPS=${REPS:-10}
OUT=${OUT:-hasil/side_$(hostname)_$(date +%Y%m%d_%H%M%S)}; mkdir -p "$OUT"
BIN=${BIN:-./tsc_probe}; mpicxx -O2 -std=c++17 -o "$BIN" src/tsc_probe.cpp
{ date; uname -a; lscpu; cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null; mpirun --version | head -1; free -h;
  cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null; true; } > "$OUT/machine.txt" 2>&1
RUNOPT=""; [ "$(id -u)" = 0 ] && RUNOPT="--allow-run-as-root"
for rep in $(seq 1 $REPS); do
  for cls in $(printf "idle\ncompute\nmemory\ncomm\nmixed\n" | shuf); do   # urutan acak tiap repetisi
    echo "rep=$rep cls=$cls"
    mpirun $RUNOPT --oversubscribe $BINDOPT -np $NP "$BIN" $K $cls $DUR "$OUT/s" $rep
  done
done
echo "SELESAI -> $OUT"; python3 scripts/analisis_sidechannel.py "$OUT" "$OUT/hasil" 0.05 || echo "analisis ditunda (pustaka Python tidak ada); data mentah tetap utuh"
