# Code and data: hardware-normalized MPI scalability and timing side-channel analysis on a hybrid P-core/E-core processor

Companion repository of the article submitted to *JOIV: International Journal on Informatics Visualization* (manuscript 6410),
"Hardware Normalized Scalability and Timing Side Channel Security Analysis of Compute Bound Memory Bound and Communication Bound
MPI Kernels on a Hybrid Performance and Efficiency Core Processor" (B. Sugiantoro, I. Solekhudin).

Citation: see `CITATION.cff` (GitHub: "Cite this repository"). Archive DOI: see the Zenodo record linked from the latest release of this repository.

## Contents
| Path | What it is |
|---|---|
| `src/matmul_mpi.cpp`, `src/montecarlo_pi_mpi.cpp` | The two scalability kernels (matrix multiplication, Monte Carlo pi) |
| `src/comm_mpi.cpp`, `src/stream_mpi.cpp` | Communication (latency/bandwidth) and STREAM-style memory probes |
| `src/tsc_probe.cpp` | Timing side-channel probe: observer ranks time their own work quanta while tenant ranks run a workload class (idle, compute, memory, comm, mixed). Observers never read tenant memory or messages. |
| `scripts/run_sidechannel.sh`, `scripts/analisis_sidechannel.py` | Side-channel campaign (class order shuffled per repetition) and analysis (window features, random forest, leave-one-repetition-out, label-permutation control) |
| `scripts/run_stream_comm.sh`, `scripts/hpc_submit*.sh` | Memory/communication campaign and SLURM submission for the bare-metal node |
| `scripts/sens_probe.py` | Probe-sensitivity analysis of the platform/application efficiency decomposition |
| `data/scaling/raw_runs_1620.csv` (+ `.xlsx`) | All 1,620 verified scalability runs: 2 kernels x 3 sizes x 9 process counts x 30 repetitions, laptop, 7 Oct 2026 |
| `data/sidechannel_summaries/` | Per-condition results of the side-channel experiments (summary JSON, confusion matrix, class features, machine description) |
| `data/comm_stream/` | Communication and STREAM measurements, alpha-beta fits, probe sensitivity table, WSL status |

The raw per-quantum side-channel logs are large (about 700 MB of CSV for the laptop conditions) and are archived on Zenodo
instead of Git: see the DOI above (`data/sidechannel_raw/` is the expected location when restored).

## Platforms
- Laptop: Intel Core i7-1260P (4 P-cores + 8 E-cores, 16 threads), 32 GB, Windows 11, WSL2 Ubuntu 22.04, Open MPI 4.1.2, GCC 11.4.0 -O2, `mpirun --oversubscribe --bind-to none`.
- Bare-metal HPC node (two-socket Xeon 6530P, 32 cores): see the article for configuration; `perf_event_paranoid = 4`, so no hardware counters were available on either platform.

## Reproducing
```
# scalability kernels (example)
mpicxx -O2 -o matmul_mpi src/matmul_mpi.cpp && mpirun --oversubscribe --bind-to none -np 8 ./matmul_mpi 1000
# side channel (laptop)
NP=16 K=2 DUR=10 REPS=10 OUT=results/side_wsl2 bash scripts/run_sidechannel.sh
# analysis of an existing results folder
python3 scripts/analisis_sidechannel.py results/side_wsl2 results/side_wsl2/hasil 0.05
# probe sensitivity (run from repository root)
python3 scripts/sens_probe.py .
```
Check each program's header/usage line for arguments. Requires Open MPI, a C++17 compiler, Python 3 with pandas, numpy, scikit-learn, openpyxl.

## Scope and ethics
Measurements were made only on the authors' own machines and allocated nodes, with processes the authors started. The side-channel probe measures the duration of
the observer's own work and does not access other tenants' data; it characterizes leakage of workload class through timing, and is not an attack tool against third-party systems.

## Licences
Code: MIT (`LICENSE`). Data and documentation: CC BY 4.0. The authors may change these before the first public release.
