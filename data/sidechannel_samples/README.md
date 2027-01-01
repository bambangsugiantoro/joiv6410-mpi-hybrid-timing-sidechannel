# Side-channel raw-timing samples

One raw timing trace per workload class (comm, compute, idle, memory, mixed) for each of the three main scenarios
(K2 unpinned, K2 pinned, K4 unpinned), gzip-compressed. Each file is `s_<class>_rep01_obs00.csv.gz` with columns
`t_start_s,dur_us` (start time of each timed probe in seconds, probe duration in microseconds).

The full raw logs (about 660 MB, 104 / 104 / 172 traces per scenario) are not deposited; they are available from the corresponding author on reasonable request.
Summary tables for all traces are in `../sidechannel_summaries/`.

Read a sample:  `pandas.read_csv("K2_unpinned/s_comm_rep01_obs00.csv.gz")`
