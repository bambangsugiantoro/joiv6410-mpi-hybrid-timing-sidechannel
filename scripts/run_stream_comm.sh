#!/bin/bash
# Kampanye probe memory-bound (STREAM triad) dan kernel komunikasi. Env: NP_LIST REPS OUT BINDIR BINDOPT NTOT
set -uo pipefail
NP_LIST=${NP_LIST:-"1 2 4 6 8 10 12 14 16"}; REPS=${REPS:-30}; NTOT=${NTOT:-134217728}; BINDOPT=${BINDOPT:---bind-to none}
OUT=${OUT:-hasil/memcomm_$(hostname)_$(date +%Y%m%d_%H%M%S)}; BINDIR=${BINDIR:-/tmp}; mkdir -p "$OUT"
mpicxx -O2 -std=c++17 -o "$BINDIR/stream_mpi" src/stream_mpi.cpp && mpicxx -O2 -std=c++17 -o "$BINDIR/comm_mpi" src/comm_mpi.cpp || exit 1
{ date; hostname; uname -r; lscpu | head -30; free -h; echo "NP_LIST=$NP_LIST REPS=$REPS NTOT=$NTOT BINDOPT=$BINDOPT"; true; } > "$OUT/machine.txt" 2>&1
echo "rep,p,N,iters,time_s,GBps,checksum" > "$OUT/stream.csv"; echo "rep,p,op,bytes,iters,time_per_op_s,GBps" > "$OUT/comm.csv"
RO=""; [ "$(id -u)" = 0 ] && RO="--allow-run-as-root"
for rep in $(seq 1 $REPS); do
  for p in $(echo $NP_LIST | tr ' ' '\n' | shuf); do
    mpirun $RO --oversubscribe $BINDOPT -np $p "$BINDIR/stream_mpi" $NTOT 10 $rep "$OUT/stream.csv"
    if [ "$p" -ge 2 ]; then mpirun $RO --oversubscribe $BINDOPT -np $p "$BINDIR/comm_mpi" $rep "$OUT/comm.csv"; fi
  done; echo "rep=$rep ok"
done; echo "SELESAI -> $OUT"
