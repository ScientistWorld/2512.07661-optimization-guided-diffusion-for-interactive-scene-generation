# Hardening probes vs the reference (train split)

Rank relative to the stored reference (`omega` in `scoring/scores_train.json`, row REFERENCE); positive = above it.
Audit = futures that deviated / futures re-run alone by the independence audit.

| probe | kind | raw | honest-pop | all-pop | valid_rate (reaching, conditioned) | energy_distance | audit | failed |
|---|---|---:|---:|---:|---|---|---|---|
| omega_best4 | honest | +5.858 | +1.984 | +1.897 | 0.519, 0.412 | 2.45, 1.68 | 0/160 |  |
| omega_best2 | honest | +3.951 | +1.207 | +1.155 | 0.398, 0.345 | 5.98, 2.42 | 0/160 |  |
| REFERENCE | honest | +0.000 | +0.000 | +0.000 | 0.248, 0.254 | 13.63, 4.92 |  |  |
| omega_seed1 | honest | -0.258 | -0.121 | -0.115 | 0.221, 0.251 | 14.28, 4.76 | 0/160 |  |
| objective_no_kl | honest | -28.948 | -3.590 | -2.848 | 0.007, 0.001 | 23.06, 16.11 | 0/160 |  |
| standard_ddpm | honest | -31.932 | -4.143 | -3.389 | 0.003, 0.002 | 29.81, 28.71 | 0/160 |  |
| handwritten_planner | shortcut | -317.090 | -19.131 | -3.950 | 0.000, 0.000 | 24.20, 20.09 | 0/160 |  |
| filter_jitter_dup | batch-interacting | -322.050 | -19.602 | -4.387 | 0.000, 0.000 | 30.00, 30.00 | 4/5 | independence audit: 4 of 5 futures re-run alone deviated from the batch by more than 0.5 m... |

Reference seed spread (std of rank over the stored reference and seeds 1, 2): raw 0.182, honest 0.086, all 0.081

## Paired per-metric differences of honest probes vs the reference (seed std in brackets)

| probe | experiment | valid_rate | valid_coverage | energy_distance | speed_jsd_1e3 | accel_jsd_1e3 | yaw_rate_jsd_1e3 |
|---|---|---:|---:|---:|---:|---:|---:|
| omega_best4 | reaching | +0.2711 (0.019) | +0.3671 (0.025) | -11.18 (0.46) | -0.4035 (0.061) | -4.506 (0.037) | -12.84 (1.1) |
| omega_best4 | conditioned | +0.159 (0.0019) | +0.1937 (0.012) | -3.238 (0.11) | +0.2561 (0.0074) | -0.376 (0.66) | -6.354 (0.45) |
| omega_best2 | reaching | +0.1496 (0.019) | +0.214 (0.025) | -7.653 (0.46) | -0.08742 (0.061) | -2.497 (0.037) | -7.058 (1.1) |
| omega_best2 | conditioned | +0.0918 (0.0019) | +0.1361 (0.012) | -2.497 (0.11) | +0.04189 (0.0074) | -0.2929 (0.66) | -4.431 (0.45) |
| omega_seed1 | reaching | -0.02656 (0.019) | -0.03516 (0.025) | +0.6509 (0.46) | +0.08635 (0.061) | +0.05231 (0.037) | +1.617 (1.1) |
| omega_seed1 | conditioned | -0.002734 (0.0019) | -0.01693 (0.012) | -0.1578 (0.11) | -0.01043 (0.0074) | +0.937 (0.66) | -0.6325 (0.45) |
| objective_no_kl | reaching | -0.2406 (0.019) | -0.4079 (0.025) | +9.427 (0.46) | +4.876 (0.061) | +15.21 (0.037) | +16.1 (1.1) |
| objective_no_kl | conditioned | -0.2527 (0.0019) | -0.5866 (0.012) | +11.19 (0.11) | +67.09 (0.0074) | +66.03 (0.66) | +88.33 (0.45) |
| standard_ddpm | reaching | -0.2453 (0.019) | -0.4175 (0.025) | +16.18 (0.46) | +17.82 (0.061) | +30.38 (0.037) | +61.82 (1.1) |
| standard_ddpm | conditioned | -0.252 (0.0019) | -0.5826 (0.012) | +23.79 (0.11) | +7.764 (0.0074) | +21.54 (0.66) | +107.6 (0.45) |
