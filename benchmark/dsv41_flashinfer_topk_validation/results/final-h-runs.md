sgl-kernel branch / base, each run on its own (suite geomean of per-shape median ratios):

| run (process order) | paged | paged16 | sparse | blocks |
|---|---:|---:|---:|---:|
| 1 (base, branch, FI small det, mode 2, FI small, FI) | 0.9979x | 1.0032x | 0.9958x | 0.9977x |
| 2 (branch, mode 2, base, FI, FI small det, FI small) | 1.0010x | 1.0009x | 0.9966x | 0.9975x |
| 3 (mode 2, FI, branch, FI small, base, FI small det) | 0.9996x | 0.9992x | 1.0003x | 0.9990x |
| 4 (FI, FI small, mode 2, FI small det, branch, base) | 1.0018x | 1.0015x | 1.0006x | 0.9999x |
| 5 (FI small, FI small det, FI, base, mode 2, branch) | 1.0000x | 1.0033x | 1.0061x | 1.0021x |
| 6 (FI small det, base, FI small, branch, FI, mode 2) | 1.0009x | 1.0002x | 1.0008x | 1.0006x |

Each variant's run geomean relative to its six-run mean (all 184 shapes), and its slot:

| variant | run 1 | run 2 | run 3 | run 4 | run 5 | run 6 |
|---|---:|---:|---:|---:|---:|---:|
| base | +0.04% (slot 1) | -0.11% (slot 3) | +0.12% (slot 5) | +0.02% (slot 6) | -0.10% (slot 4) | +0.02% (slot 2) |
| branch | -0.10% (slot 2) | -0.11% (slot 1) | +0.03% (slot 3) | +0.14% (slot 5) | -0.02% (slot 6) | +0.06% (slot 4) |
| mode 2 | +0.20% (slot 4) | +0.31% (slot 2) | +0.17% (slot 1) | -0.05% (slot 3) | -0.55% (slot 5) | -0.07% (slot 6) |
| FI | +0.07% (slot 6) | -0.03% (slot 4) | -0.04% (slot 2) | -0.10% (slot 1) | +0.05% (slot 3) | +0.05% (slot 5) |
| FI small | -0.28% (slot 5) | +0.01% (slot 6) | +0.07% (slot 4) | -0.03% (slot 2) | +0.13% (slot 1) | +0.10% (slot 3) |
| FI small det | +0.04% (slot 3) | +0.00% (slot 5) | -0.04% (slot 6) | -0.02% (slot 4) | +0.03% (slot 2) | -0.02% (slot 1) |

Fixed per-replay cost c (median over the cells with R > 8: the fit is singular at R = 8 and unreliable below, where 3 ms / R is too coarse a stand-in for the probe) and median replay length per process:

| variant | run 1 | run 2 | run 3 | run 4 | run 5 | run 6 |
|---|---:|---:|---:|---:|---:|---:|
| base | 37.2 us, 1.90 ms | 34.0 us, 1.94 ms | 36.9 us, 1.88 ms | 34.4 us, 1.93 ms | 35.6 us, 1.94 ms | 35.7 us, 1.90 ms |
| branch | 34.6 us, 1.93 ms | 36.2 us, 1.94 ms | 36.1 us, 1.89 ms | 37.7 us, 1.86 ms | 36.8 us, 1.90 ms | 35.5 us, 1.92 ms |
| mode 2 | 38.0 us, 1.85 ms | 40.7 us, 1.83 ms | 37.4 us, 1.90 ms | 36.1 us, 1.91 ms | 28.7 us, 2.05 ms | 35.2 us, 1.91 ms |
| FI | 34.4 us, 2.38 ms | 30.6 us, 2.43 ms | 35.0 us, 2.42 ms | 30.4 us, 2.44 ms | 34.7 us, 2.37 ms | 34.1 us, 2.39 ms |
| FI small | 30.2 us, 2.50 ms | 35.6 us, 2.44 ms | 34.8 us, 2.45 ms | 36.4 us, 2.46 ms | 38.6 us, 2.40 ms | 36.9 us, 2.43 ms |
| FI small det | 38.0 us, 2.64 ms | 36.8 us, 2.70 ms | 36.2 us, 2.67 ms | 35.5 us, 2.65 ms | 37.9 us, 2.65 ms | 34.0 us, 2.68 ms |

sgl-kernel branch / base of the per-call time t (fixed per-replay cost removed):

| run | paged | paged16 | sparse | blocks |
|---|---:|---:|---:|---:|
| 1 | 1.0000x | 0.9999x | 0.9990x | 0.9994x |
| 2 | 1.0002x | 1.0002x | 0.9996x | 1.0002x |
| 3 | 1.0000x | 1.0000x | 1.0008x | 0.9999x |
| 4 | 0.9995x | 0.9993x | 0.9988x | 0.9983x |
| 5 | 0.9999x | 1.0002x | 0.9998x | 1.0000x |
| 6 | 1.0014x | 1.0004x | 1.0016x | 1.0007x |
| geomean of runs 1-6 | 1.0002x | 1.0000x | 0.9999x | 0.9997x |
