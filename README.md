# TD–Oja benchmark: reproducibility package

Code and stored per-seed records for the numerical results (Sections VII–VIII) of

> B. Reddy D and A. G. Joseph, *Finite-Time Convergence of TD-Driven Value-Gradient Subspace Learning under Markov Sampling* (manuscript).

The benchmark is a bounded linear–quadratic Markov process with resets. One trajectory per seed drives a projected TD(0) critic and, for each Oja exponent q ∈ {0.55, 2/3, 0.85, 1}, a *coupled* Oja run (fed by the learning critic) and an *oracle* Oja run (fed by the final critic θ\*). All runs of a seed share the trajectory and the initial subspace W₀, so coupled-minus-oracle differences isolate the effect of critic learning.

## Requirements

Python 3.13 with NumPy 2.5, SciPy 1.18, Numba 0.68, Matplotlib 3.11 and SymPy 1.14 (`pip install -r requirements.txt`).
The environment noise comes from Numba's internal Mersenne Twister seeded with the seed index, and W₀ from NumPy's `default_rng(seed + 3000)`. Results can change with NumPy or Numba versions that change these streams.

## Quick start

All scripts are run from the repository root.

```bash
pip install -r requirements.txt
./reproduce.sh            # analysis only, from the stored records (seconds)
./reproduce.sh --rerun    # re-run every simulation first (about 18 minutes on 4 cores), then analyse
```

## Files

| File | What it does | Paper |
|---|---|---|
| `tdoja_bench.py` | Simulator: benchmark constants, features, projected TD(0), QR-retracted Oja step, diagnostics (Numba). | Sec. VII–VIII |
| `verify_constants.py` | ‖F‖₂, state bound, eigenvalues and gap of C\*, exact μ_A and TD matrix A by degree-four moment closure, θ\*. | Sec. VII |
| `run_experiments.py` | 5-seed check (a=20, T=2·10⁵), 30 seeds × a ∈ {20, 40, 60, 100} to T=2·10⁶, 200 seeds at a=20. About 2 min. | Sec. VIII-A–F |
| `run_long_horizon.py` | 100 seeds at a=20 to T=2·10⁷, with critic parameters and Rayleigh deficits. About 4 min. | Sec. VIII-C, VIII-E |
| `run_small_b.py` | q=1 small-Oja-gain sweep, a=60, b ∈ {0.25, 0.4, 0.656}, 30 seeds. About 20 s. | Sec. VIII-G |
| `run_cov_baseline.py` | Replays the a=20 and a=60 trajectories exactly (critic iterates match the main runs bit for bit) and stores streaming covariance sums of the coupled and oracle gradients. About 10 s. | Sec. VIII-H |
| `run_long_horizon_a60.py` | 100 seeds at a=60 to T=2·10⁷ with b=3 and b=0.25. About 5 min per b. | Sec. VIII-E, VIII-G |
| `run_misspec.py` | Misspecified-feature ablation (cross terms x_i x_j dropped), 30 seeds at a=20 and a=60. Builds a masked copy of `tdoja_bench.run` from its source. About 12 s per gain. | Sec. VIII-I |
| `count_projection.py` | Replays the critic of the main runs and counts how often the radius-100 projection acts (never; max norm 8.3). | Sec. VIII-A |
| `misspec_constants.py` | Exact constants of the misspecified ablation (reduced A, μ_A, θ\*, approximation error, new target) from the moment closure in `verify_constants.py`. | Sec. VIII-I |
| `analyze.py` | Tables I–III, paired tests, basin entry/exit counts, Figs. 1–3 → `results/summary.{txt,json}`, `figures/`. | Sec. VIII |
| `analyze_basin.py` | Last exit time, the V/e_F sandwich check, 2·10⁷-horizon slopes, entry condition of the sharper harmonic corollary. | Sec. VIII-C, VIII-E |
| `analyze_slope_gap.py` | Why the coupled error decays more slowly than the critic MSE (cross block, target drift, TD mean path). | Sec. VIII-C |
| `analyze_a60_a100.py` | Critic MSE, cross block and gap-weighted cross block at a=60 vs a=100. | Sec. VIII-F |
| `analyze_small_b.py` | Small-b sweep: unconditional and entry-conditioned slopes, common seed set, seedwise intervals, exits after entry, and the b=0.25 run to 2·10⁷. | Sec. VIII-G |
| `analyze_long_a60.py` | Entry check of the sharper harmonic corollary and q=1 slopes over two decades at a=60. | Sec. VIII-E |
| `analyze_misspec.py` | Slopes, paired tests and cross block for the misspecified ablation. | Sec. VIII-I |
| `bootstrap_slopes.py` | 95% percentile bootstrap intervals for mean-curve slopes (whole seeds resampled 4000 times, rng seed 0); supplies every slope interval in the paper. | Table I, Sec. VIII-B, C, E, F, G |
| `analyze_smallb_Nc.py` | For small-b seeds that entered the basin, how many lie in N_c (ε=0.2Δ\*) at m=2·10⁵, and Pr(τ≤m); 30-seed sets and the 100-seed b=0.25 run. | Sec. VIII-G |
| `analyze_cov_baseline.py` | e_F of the top-2 eigenspace of the uniform, tail [T/2,T] and forgetting (γ_t = 3/(t+500)) covariance averages vs coupled Oja. | Sec. VIII-H |

`results/` holds the per-seed records (`.npz`) that the analysis scripts read. Each file stores, per seed, the squared subspace error `ef`, the Rayleigh deficit `V`, the critic error `crit` (and `crit_g` without the constant feature), the critic parameters `thetas` at every checkpoint, and basin diagnostics (`tau_in`, `exits`, `last_exit`, `min_eta`). The run axis is ordered coupled q=0.55, 2/3, 0.85, 1, then oracle in the same order.

## Verification

With the versions above, re-running all simulations from scratch reproduces every stored `.npz` record bit for bit, and the analysis scripts reproduce the numbers, tables and figures reported in Section VIII.

## License

MIT (see `LICENSE`).
