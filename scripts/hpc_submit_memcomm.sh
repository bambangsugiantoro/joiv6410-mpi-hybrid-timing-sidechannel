#!/bin/bash
#SBATCH -J joiv_memcomm
#SBATCH -p l40s
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 01:30:00
#SBATCH -o joiv_memcomm_%j.out
cd "$SLURM_SUBMIT_DIR"; module load OpenMPI/5.0.8-GCC-14.3.0
BINDIR=/tmp/joiv_$SLURM_JOB_ID; mkdir -p $BINDIR
BINDIR=$BINDIR REPS=30 OUT=hasil_hpc/memcomm_hpc bash scripts/run_stream_comm.sh
echo ALL_DONE
