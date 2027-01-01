#!/bin/bash
#SBATCH -J joiv_side
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 03:00:00
#SBATCH -o joiv_side_%j.out
# SATU PERINTAH di login node HPC (dari folder ini):  sbatch scripts/hpc_submit.sh
# Otomatis: memuat MPI, mencatat spesifikasi node (lscpu, perf_event_paranoid, hypervisor), menjalankan 3 kondisi, lalu
# membungkus hasil ke hasil_hpc.tar.gz. Tidak memakai file milik pengguna lain.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
command -v module >/dev/null 2>&1 && { module load openmpi 2>/dev/null || module load OpenMPI 2>/dev/null || module load mpi 2>/dev/null || true; }
command -v mpicxx >/dev/null || { echo "mpicxx tidak ditemukan: jalankan 'module avail' lalu muat modul MPI"; exit 1; }
NPN=$(nproc); echo "node=$(hostname) nproc=$NPN"
mkdir -p hasil_hpc
{ echo "== lscpu"; lscpu; echo "== hypervisor/virt"; (systemd-detect-virt 2>&1 || true); grep -c hypervisor /proc/cpuinfo;
  echo "== perf_event_paranoid"; cat /proc/sys/kernel/perf_event_paranoid; echo "== numactl"; (numactl -H 2>&1 || true);
  echo "== kernel"; uname -a; echo "== sinfo"; (sinfo 2>&1 | head -20); echo "== governor";
  cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>&1; echo "== mpirun"; mpirun --version | head -2; } > hasil_hpc/spesifikasi_node.txt 2>&1
export BIN=${TMPDIR:-/tmp}/tsc_probe_$$ NP=$NPN DUR=10 REPS=10
K=2 OUT=hasil_hpc/side_hpc_K2_unpinned bash scripts/run_sidechannel.sh
K=2 BINDOPT='--bind-to core' OUT=hasil_hpc/side_hpc_K2_pinned bash scripts/run_sidechannel.sh
K=4 OUT=hasil_hpc/side_hpc_K4_unpinned bash scripts/run_sidechannel.sh
tar czf hasil_hpc.tar.gz hasil_hpc && echo "SELESAI: hasil_hpc.tar.gz"
