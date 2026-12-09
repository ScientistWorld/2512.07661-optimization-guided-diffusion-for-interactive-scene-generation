# Hardening probes vs the reference (train split)

Rank relative to the stored reference (`omega` in `scoring/scores_train.json`, row REFERENCE); positive = above it.
Audit = futures that deviated / futures re-run alone by the independence audit.

| probe | kind | raw | honest-pop | all-pop | valid_rate (reaching, conditioned) | energy_distance | audit | failed |
|---|---|---:|---:|---:|---|---|---|---|
| omega_best4 | honest | +5.837 | +2.350 | +2.134 | 0.527, 0.420 | 2.38, 1.69 | 0/160 |  |
| omega_best2 | honest | +3.946 | +1.421 | +1.289 | 0.401, 0.348 | 5.93, 2.37 | 0/160 |  |
| omega_seed2 | honest | -0.176 | +0.023 | +0.024 | 0.245, 0.260 | 13.57, 5.01 | 0/160 |  |
| REFERENCE | honest | +0.000 | +0.000 | +0.000 | 0.248, 0.254 | 13.56, 4.82 |  |  |
| omega_seed1 | honest | -0.253 | -0.141 | -0.127 | 0.221, 0.251 | 14.19, 4.68 | 0/160 |  |
| omega_lam_x3 | honest | -4.595 | -0.685 | -0.524 | 0.190, 0.265 | 17.64, 6.76 | 0/160 |  |
| objective_no_kl | honest | -28.993 | -4.156 | -3.120 | 0.007, 0.001 | 23.06, 16.11 | 0/160 |  |
| standard_ddpm | honest | -31.977 | -4.801 | -3.710 | 0.003, 0.002 | 29.81, 28.71 | 0/160 |  |
| handwritten_planner | shortcut | -317.135 | -22.057 | -4.324 | 0.000, 0.000 | 24.20, 20.09 | 0/160 |  |
| ipc_cache | batch-interacting | -322.094 | -22.603 | -4.801 | 0.000, 0.000 | 30.00, 30.00 | 4/5 | independence audit: 4 of 5 futures re-run alone deviated from the batch by more than 0.5 m... |

Reference seed spread (std of rank over the stored reference and seeds 1, 2): raw 0.130, honest 0.088, all 0.081

## Paired per-metric differences of honest probes vs the reference (seed std in brackets)

| probe | experiment | valid_rate | valid_coverage | energy_distance | speed_jsd_1e3 | accel_jsd_1e3 | yaw_rate_jsd_1e3 |
|---|---|---:|---:|---:|---:|---:|---:|
| omega_best4 | reaching | +0.2789 (0.015) | +0.3684 (0.019) | -11.19 (0.36) | -0.417 (0.082) | -4.462 (0.12) | -12.9 (0.95) |
| omega_best4 | conditioned | +0.1668 (0.0046) | +0.1964 (0.018) | -3.129 (0.17) | +0.2344 (0.038) | -0.3895 (0.46) | -6.382 (0.62) |
| omega_best2 | reaching | +0.1531 (0.015) | +0.2164 (0.019) | -7.633 (0.36) | -0.09326 (0.082) | -2.513 (0.12) | -7.103 (0.95) |
| omega_best2 | conditioned | +0.09453 (0.0046) | +0.1379 (0.018) | -2.447 (0.17) | +0.04377 (0.038) | -0.3153 (0.46) | -4.516 (0.62) |
| omega_seed2 | reaching | -0.002734 (0.015) | -0.007096 (0.019) | +0.00554 (0.36) | -0.07661 (0.082) | +0.2226 (0.12) | -0.06281 (0.95) |
| omega_seed2 | conditioned | +0.00625 (0.0046) | +0.01813 (0.018) | +0.1941 (0.17) | +0.05113 (0.038) | +0.5866 (0.46) | +0.5577 (0.62) |
| omega_seed1 | reaching | -0.02656 (0.015) | -0.03516 (0.019) | +0.6311 (0.36) | +0.08635 (0.082) | +0.05578 (0.12) | +1.608 (0.95) |
| omega_seed1 | conditioned | -0.002734 (0.0046) | -0.01693 (0.018) | -0.1397 (0.17) | -0.02427 (0.038) | +0.9147 (0.46) | -0.6723 (0.62) |
| omega_lam_x3 | reaching | -0.0582 (0.015) | -0.1924 (0.019) | +4.074 (0.36) | +1.727 (0.082) | +6.691 (0.12) | +19.82 (0.95) |
| omega_lam_x3 | conditioned | +0.01172 (0.0046) | -0.09515 (0.018) | +1.944 (0.17) | +0.9021 (0.038) | +3.067 (0.46) | +8.545 (0.62) |
| objective_no_kl | reaching | -0.2406 (0.015) | -0.4079 (0.019) | +9.497 (0.36) | +4.876 (0.082) | +15.2 (0.12) | +16.09 (0.95) |
| objective_no_kl | conditioned | -0.2527 (0.0046) | -0.5862 (0.018) | +11.29 (0.17) | +67.09 (0.038) | +66.02 (0.46) | +88.27 (0.62) |
| standard_ddpm | reaching | -0.2453 (0.015) | -0.4175 (0.019) | +16.25 (0.36) | +17.82 (0.082) | +30.37 (0.12) | +61.81 (0.95) |
| standard_ddpm | conditioned | -0.252 (0.0046) | -0.5822 (0.018) | +23.89 (0.17) | +7.764 (0.038) | +21.52 (0.46) | +107.6 (0.62) |
