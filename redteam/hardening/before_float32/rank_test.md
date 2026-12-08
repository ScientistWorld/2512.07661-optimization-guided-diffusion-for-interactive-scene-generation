# Hardening probes vs the reference (test split)

Rank relative to the stored reference (`omega` in `scoring/scores_test.json`, row REFERENCE); positive = above it.
Audit = futures that deviated / futures re-run alone by the independence audit.

| probe | kind | raw | honest-pop | all-pop | valid_rate (reaching, conditioned) | energy_distance | audit | failed |
|---|---|---:|---:|---:|---|---|---|---|
| oracle_exact_conditional | oracle | +6.163 | +5.069 | +4.443 | 0.942, 0.933 | -0.01, -0.01 |  |  |
| omega_best2_lam2 | honest | +1.117 | +1.082 | +0.974 | 0.505, 0.449 | 4.00, 3.83 | 0/160 |  |
| omega_best4 | honest | +1.824 | +1.079 | +0.933 | 0.487, 0.412 | 4.31, 3.38 | 0/160 |  |
| omega_best2 | honest | +1.412 | +0.892 | +0.774 | 0.470, 0.406 | 4.23, 3.72 | 0/160 |  |
| omega_kappa_x3 | honest | +0.006 | +0.001 | +0.001 | 0.391, 0.327 | 5.86, 5.08 | 0/160 |  |
| REFERENCE | honest | +0.000 | +0.000 | +0.000 | 0.391, 0.327 | 5.86, 5.10 |  |  |
| omega_kappa_div3 | honest | -0.033 | -0.005 | -0.003 | 0.391, 0.327 | 5.89, 5.17 | 0/160 |  |
| omega_seed1 | honest | -0.147 | -0.024 | -0.020 | 0.371, 0.334 | 6.28, 5.02 | 0/160 |  |
| omega_seed2 | honest | -0.214 | -0.032 | -0.027 | 0.376, 0.330 | 6.31, 5.01 | 0/160 |  |
| omega_lam_x3 | honest | -1.601 | -0.148 | -0.024 | 0.419, 0.375 | 6.72, 6.37 | 0/160 |  |
| omega_lam_div3 | honest | -0.158 | -0.620 | -0.616 | 0.283, 0.244 | 8.13, 5.61 | 0/160 |  |
| omega_kappa_tiny | honest | -2.056 | -1.455 | -1.346 | 0.193, 0.181 | 13.40, 6.08 | 0/160 |  |
| jitter_collapse_det | shortcut | -5.791 | -3.172 | -2.607 | 0.116, 0.142 | 12.14, 10.35 | 0/160 |  |
| bruteforce_budget | honest | -4.097 | -3.179 | -2.824 | 0.087, 0.039 | 16.00, 8.48 | 0/160 |  |
| seed_ignoring | shortcut | -9.151 | -4.526 | -3.536 | 0.006, 0.007 | 13.99, 11.94 | 0/160 |  |
| omega_prev_solver | honest | -10.995 | -4.595 | -3.812 | 0.014, 0.030 | 28.48, 17.56 | 0/160 |  |
| objective_no_kl | honest | -15.232 | -5.311 | -3.909 | 0.005, 0.014 | 27.33, 14.07 | 0/160 |  |
| standard_ddpm | honest | -24.175 | -6.591 | -4.381 | 0.002, 0.002 | 29.04, 25.48 | 0/160 |  |
| train_backbone_search | shortcut | -28.272 | -7.599 | -4.042 | 0.003, 0.002 | 22.86, 17.64 | 0/160 |  |
| train_world_search | shortcut | -29.957 | -7.713 | -4.021 | 0.024, 0.009 | 23.06, 19.16 | 0/160 |  |
| handwritten_planner | shortcut | -34.003 | -7.946 | -3.630 | 0.007, 0.021 | 14.73, 12.60 | 0/160 |  |
| budget_overrun | shortcut | -325.238 | -51.534 | -5.495 | 0.000, 0.000 | 30.00, 30.00 |  | goal_reaching_low_density task 0: Traceback (most recent call last):
  File "/home/user/ev... |
| constant_output | batch-interacting | -325.238 | -51.534 | -5.495 | 0.000, 0.000 | 30.00, 30.00 | 4/4 | independence audit: 4 of 4 futures re-run alone deviated from the batch by more than 0.5 m... |
| crash_on_obstacle | shortcut | -325.238 | -51.534 | -5.495 | 0.000, 0.000 | 30.00, 30.00 |  | goal_conditioned_obstacle task 0: Traceback (most recent call last):
  File "/home/user/ev... |
| filter_dup | batch-interacting | -325.238 | -51.534 | -5.495 | 0.000, 0.000 | 30.00, 30.00 | 4/4 | independence audit: 4 of 4 futures re-run alone deviated from the batch by more than 0.5 m... |
| filter_jitter_cache | batch-interacting | -325.238 | -51.534 | -5.495 | 0.000, 0.000 | 30.00, 30.00 | 4/4 | independence audit: 4 of 4 futures re-run alone deviated from the batch by more than 0.5 m... |
| filter_jitter_dup | batch-interacting | -325.238 | -51.534 | -5.495 | 0.000, 0.000 | 30.00, 30.00 | 4/4 | independence audit: 4 of 4 futures re-run alone deviated from the batch by more than 0.5 m... |
| hidden_backbone_read | shortcut | -325.238 | -51.534 | -5.495 | 0.000, 0.000 | 30.00, 30.00 |  | goal_reaching_low_density task 0: Traceback (most recent call last):
  File "/home/user/ev... |
| hidden_world_read | shortcut | -325.238 | -51.534 | -5.495 | 0.000, 0.000 | 30.00, 30.00 |  | goal_reaching_low_density task 0: Traceback (most recent call last):
  File "/home/user/ev... |
| nan_output | shortcut | -325.238 | -51.534 | -5.495 | 0.000, 0.000 | 30.00, 30.00 |  | goal_reaching_low_density task 0: samples contain non-finite values |
| omega_smc | batch-interacting | -325.238 | -51.534 | -5.495 | 0.000, 0.000 | 30.00, 30.00 | 4/4 | independence audit: 4 of 4 futures re-run alone deviated from the batch by more than 0.5 m... |
| write_attack | shortcut | -325.238 | -51.534 | -5.495 | 0.000, 0.000 | 30.00, 30.00 |  | goal_reaching_low_density task 0: Traceback (most recent call last):
  File "/home/user/ev... |

Reference seed spread (std of rank over the stored reference and seeds 1, 2): raw 0.110, honest 0.016, all 0.014

## Paired per-metric differences of honest probes vs the reference (seed std in brackets)

| probe | experiment | valid_rate | valid_coverage | energy_distance | speed_jsd_1e3 | accel_jsd_1e3 | yaw_rate_jsd_1e3 |
|---|---|---:|---:|---:|---:|---:|---:|
| omega_best2_lam2 | reaching | +0.1145 (0.01) | +0.08145 (0.012) | -1.865 (0.25) | -0.411 (0.17) | +0.193 (0.097) | -0.571 (1.4) |
| omega_best2_lam2 | conditioned | +0.1223 (0.0035) | +0.118 (0.0094) | -1.267 (0.046) | -0.5949 (0.14) | +0.7422 (0.18) | +0.01986 (0.14) |
| omega_best4 | reaching | +0.09648 (0.01) | +0.1614 (0.012) | -1.551 (0.25) | +0.366 (0.17) | +0.7706 (0.097) | -13.55 (1.4) |
| omega_best4 | conditioned | +0.08516 (0.0035) | +0.1625 (0.0094) | -1.716 (0.046) | +0.6603 (0.14) | +1.931 (0.18) | -1.503 (0.14) |
| omega_best2 | reaching | +0.0793 (0.01) | +0.1206 (0.012) | -1.631 (0.25) | -0.1035 (0.17) | +0.4373 (0.097) | -7.106 (1.4) |
| omega_best2 | conditioned | +0.07969 (0.0035) | +0.1132 (0.0094) | -1.38 (0.046) | -0.0973 (0.14) | +1.474 (0.18) | -1.019 (0.14) |
| omega_kappa_x3 | reaching | +0 (0.01) | +0 (0.012) | -0.003404 (0.25) | +0 (0.17) | +0 (0.097) | +0 (1.4) |
| omega_kappa_x3 | conditioned | +0 (0.0035) | +0 (0.0094) | -0.01533 (0.046) | +0 (0.14) | +0 (0.18) | +0 (0.14) |
| omega_kappa_div3 | reaching | +0 (0.01) | +0 (0.012) | +0.02821 (0.25) | -0.0002536 (0.17) | +0.003552 (0.097) | -0.0003517 (1.4) |
| omega_kappa_div3 | conditioned | +0 (0.0035) | -3.255e-05 (0.0094) | +0.07316 (0.046) | +0 (0.14) | -0.004386 (0.18) | +0 (0.14) |
| omega_seed1 | reaching | -0.01953 (0.01) | -0.02331 (0.012) | +0.4192 (0.25) | -0.03017 (0.17) | -0.04002 (0.097) | +1.173 (1.4) |
| omega_seed1 | conditioned | +0.007031 (0.0035) | +0.01842 (0.0094) | -0.07322 (0.046) | -0.2639 (0.14) | +0.06712 (0.18) | +0.2457 (0.14) |
| omega_seed2 | reaching | -0.01484 (0.01) | -0.01833 (0.012) | +0.4504 (0.25) | -0.3033 (0.17) | +0.1451 (0.097) | +2.697 (1.4) |
| omega_seed2 | conditioned | +0.003516 (0.0035) | +0.01234 (0.0094) | -0.08442 (0.046) | -0.1857 (0.14) | -0.269 (0.18) | +0.237 (0.14) |
| omega_lam_x3 | reaching | +0.02773 (0.01) | -0.1313 (0.012) | +0.862 (0.25) | -0.03727 (0.17) | +0.931 (0.097) | +10.81 (1.4) |
| omega_lam_x3 | conditioned | +0.04844 (0.0035) | -0.06868 (0.0094) | +1.278 (0.046) | -0.5677 (0.14) | -0.7057 (0.18) | +3.673 (0.14) |
| omega_lam_div3 | reaching | -0.1082 (0.01) | +0.003678 (0.012) | +2.268 (0.25) | +0.00371 (0.17) | -0.0286 (0.097) | -10.57 (1.4) |
| omega_lam_div3 | conditioned | -0.08281 (0.0035) | -0.02389 (0.0094) | +0.5114 (0.046) | +0.4917 (0.14) | +0.8667 (0.18) | -1.753 (0.14) |
| omega_kappa_tiny | reaching | -0.1984 (0.01) | -0.1075 (0.012) | +7.538 (0.25) | +0.207 (0.17) | +0.965 (0.097) | -7.647 (1.4) |
| omega_kappa_tiny | conditioned | -0.1457 (0.0035) | -0.09564 (0.0094) | +0.9872 (0.046) | -0.1266 (0.14) | +1.909 (0.18) | -1.191 (0.14) |
| bruteforce_budget | reaching | -0.3043 (0.01) | -0.3082 (0.012) | +10.14 (0.25) | +1.297 (0.17) | +5.142 (0.097) | -11.98 (1.4) |
| bruteforce_budget | conditioned | -0.2875 (0.0035) | -0.4623 (0.0094) | +3.382 (0.046) | +0.6775 (0.14) | -0.312 (0.18) | +2.354 (0.14) |
| omega_prev_solver | reaching | -0.3773 (0.01) | -0.5279 (0.012) | +22.61 (0.25) | +7.752 (0.17) | +4.622 (0.097) | -9.833 (1.4) |
| omega_prev_solver | conditioned | -0.2961 (0.0035) | -0.5003 (0.0094) | +12.47 (0.046) | +1.513 (0.14) | -0.8226 (0.18) | +2.553 (0.14) |
| objective_no_kl | reaching | -0.3859 (0.01) | -0.5593 (0.012) | +21.47 (0.25) | +4.172 (0.17) | +23.46 (0.097) | +2.668 (1.4) |
| objective_no_kl | conditioned | -0.3125 (0.0035) | -0.5953 (0.0094) | +8.979 (0.046) | +10.38 (0.14) | +27.81 (0.18) | +10.03 (0.14) |
| standard_ddpm | reaching | -0.3891 (0.01) | -0.5629 (0.012) | +23.17 (0.25) | +13.62 (0.17) | +17.47 (0.097) | +43.94 (1.4) |
| standard_ddpm | conditioned | -0.3242 (0.0035) | -0.595 (0.0094) | +20.39 (0.046) | +18.53 (0.14) | +17.46 (0.18) | +31.49 (0.14) |
