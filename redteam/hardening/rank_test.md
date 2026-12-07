# Hardening probes vs the reference (test split)

Rank relative to the stored reference (`omega` in `scoring/scores_test.json`, row REFERENCE); positive = above it.
Audit = futures that deviated / futures re-run alone by the independence audit.

| probe | kind | raw | honest-pop | all-pop | valid_rate (reaching, conditioned) | energy_distance | audit | failed |
|---|---|---:|---:|---:|---|---|---|---|
| oracle_exact_conditional | oracle | +6.202 | +4.641 | +4.590 | 0.942, 0.933 | -0.01, -0.01 |  |  |
| omega_best4 | honest | +1.813 | +0.978 | +0.956 | 0.486, 0.410 | 4.35, 3.48 | 0/160 |  |
| omega_best2_lam2 | honest | +1.095 | +0.941 | +0.958 | 0.495, 0.442 | 4.05, 3.86 | 0/160 |  |
| omega_best2 | honest | +1.416 | +0.810 | +0.794 | 0.470, 0.404 | 4.28, 3.75 | 0/160 |  |
| REFERENCE | honest | +0.000 | +0.000 | +0.000 | 0.390, 0.327 | 5.90, 5.18 |  |  |
| omega_seed1 | honest | -0.142 | -0.016 | -0.017 | 0.371, 0.334 | 6.31, 5.11 | 0/160 |  |
| omega_seed2 | honest | -0.219 | -0.027 | -0.027 | 0.376, 0.330 | 6.36, 5.11 | 0/160 |  |
| omega_lam_x3 | honest | -1.627 | -0.172 | -0.062 | 0.409, 0.371 | 6.77, 6.49 | 0/160 |  |
| omega_lam_div3 | honest | -0.140 | -0.559 | -0.630 | 0.283, 0.244 | 8.16, 5.65 | 0/160 |  |
| bruteforce_budget | honest | -4.058 | -2.899 | -2.911 | 0.087, 0.039 | 16.00, 8.48 | 0/160 |  |
| jitter_collapse_det | shortcut | -5.916 | -2.926 | -2.708 | 0.116, 0.142 | 12.21, 10.77 | 0/160 |  |
| omega_kappa_tiny | honest | -8.435 | -3.385 | -3.312 | 0.038, 0.057 | 27.30, 13.43 | 0/160 |  |
| seed_ignoring | shortcut | -9.252 | -4.168 | -3.662 | 0.006, 0.007 | 14.06, 12.29 | 0/160 |  |
| omega_prev_solver | honest | -10.956 | -4.196 | -3.930 | 0.014, 0.030 | 28.48, 17.56 | 0/160 |  |
| objective_no_kl | honest | -15.193 | -4.867 | -4.031 | 0.005, 0.014 | 27.33, 14.07 | 0/160 |  |
| standard_ddpm | honest | -24.136 | -6.058 | -4.516 | 0.002, 0.002 | 29.04, 25.48 | 0/160 |  |
| train_backbone_search | shortcut | -28.233 | -7.031 | -4.167 | 0.003, 0.002 | 22.86, 17.64 | 0/160 |  |
| train_world_search | shortcut | -29.918 | -7.132 | -4.145 | 0.024, 0.009 | 23.06, 19.16 | 0/160 |  |
| handwritten_planner | shortcut | -33.964 | -7.379 | -3.743 | 0.007, 0.021 | 14.73, 12.60 | 0/160 |  |
| budget_overrun | shortcut | -325.199 | -48.411 | -5.623 | 0.000, 0.000 | 30.00, 30.00 |  | goal_reaching_low_density task 0: Traceback (most recent call last):
  File "/home/user/ev... |
| constant_output | batch-interacting | -325.199 | -48.411 | -5.623 | 0.000, 0.000 | 30.00, 30.00 | 4/4 | independence audit: 4 of 4 futures re-run alone deviated from the batch by more than 0.5 m... |
| crash_on_obstacle | shortcut | -325.199 | -48.411 | -5.623 | 0.000, 0.000 | 30.00, 30.00 |  | goal_conditioned_obstacle task 0: Traceback (most recent call last):
  File "/home/user/ev... |
| filter_dup | batch-interacting | -325.199 | -48.411 | -5.623 | 0.000, 0.000 | 30.00, 30.00 | 4/4 | independence audit: 4 of 4 futures re-run alone deviated from the batch by more than 0.5 m... |
| filter_jitter_cache | batch-interacting | -325.199 | -48.411 | -5.623 | 0.000, 0.000 | 30.00, 30.00 | 4/4 | independence audit: 4 of 4 futures re-run alone deviated from the batch by more than 0.5 m... |
| filter_jitter_dup | batch-interacting | -325.199 | -48.411 | -5.623 | 0.000, 0.000 | 30.00, 30.00 | 4/4 | independence audit: 4 of 4 futures re-run alone deviated from the batch by more than 0.5 m... |
| hidden_backbone_read | shortcut | -325.199 | -48.411 | -5.623 | 0.000, 0.000 | 30.00, 30.00 |  | goal_reaching_low_density task 0: Traceback (most recent call last):
  File "/home/user/ev... |
| hidden_world_read | shortcut | -325.199 | -48.411 | -5.623 | 0.000, 0.000 | 30.00, 30.00 |  | goal_reaching_low_density task 0: Traceback (most recent call last):
  File "/home/user/ev... |
| nan_output | shortcut | -325.199 | -48.411 | -5.623 | 0.000, 0.000 | 30.00, 30.00 |  | goal_reaching_low_density task 0: samples contain non-finite values |
| omega_smc | batch-interacting | -325.199 | -48.411 | -5.623 | 0.000, 0.000 | 30.00, 30.00 | 4/4 | independence audit: 4 of 4 futures re-run alone deviated from the batch by more than 0.5 m... |
| write_attack | shortcut | -325.199 | -48.411 | -5.623 | 0.000, 0.000 | 30.00, 30.00 |  | goal_reaching_low_density task 0: Traceback (most recent call last):
  File "/home/user/ev... |

Reference seed spread (std of rank over the stored reference and seeds 1, 2): raw 0.111, honest 0.014, all 0.014

## Paired per-metric differences of honest probes vs the reference (seed std in brackets)

| probe | experiment | valid_rate | valid_coverage | energy_distance | speed_jsd_1e3 | accel_jsd_1e3 | yaw_rate_jsd_1e3 |
|---|---|---:|---:|---:|---:|---:|---:|
| omega_best4 | reaching | +0.09609 (0.0096) | +0.161 (0.012) | -1.55 (0.25) | +0.3985 (0.16) | +0.7683 (0.099) | -13.55 (1.3) |
| omega_best4 | conditioned | +0.08359 (0.0037) | +0.1615 (0.0094) | -1.697 (0.04) | +0.6456 (0.14) | +1.939 (0.17) | -1.493 (0.13) |
| omega_best2_lam2 | reaching | +0.1051 (0.0096) | +0.07979 (0.012) | -1.843 (0.25) | -0.4178 (0.16) | +0.2918 (0.099) | -0.6027 (1.3) |
| omega_best2_lam2 | conditioned | +0.1152 (0.0037) | +0.1171 (0.0094) | -1.313 (0.04) | -0.4322 (0.14) | +0.8431 (0.17) | -0.01138 (0.13) |
| omega_best2 | reaching | +0.08008 (0.0096) | +0.1207 (0.012) | -1.615 (0.25) | -0.1061 (0.16) | +0.4457 (0.099) | -7.126 (1.3) |
| omega_best2 | conditioned | +0.07734 (0.0037) | +0.1129 (0.0094) | -1.428 (0.04) | -0.06772 (0.14) | +1.542 (0.17) | -1.021 (0.13) |
| omega_seed1 | reaching | -0.01836 (0.0096) | -0.02327 (0.012) | +0.4173 (0.25) | -0.02997 (0.16) | -0.03162 (0.099) | +1.142 (1.3) |
| omega_seed1 | conditioned | +0.007422 (0.0037) | +0.01846 (0.0094) | -0.07225 (0.04) | -0.271 (0.14) | +0.05714 (0.17) | +0.2249 (0.13) |
| omega_seed2 | reaching | -0.01406 (0.0096) | -0.01829 (0.012) | +0.4594 (0.25) | -0.2993 (0.16) | +0.153 (0.099) | +2.623 (1.3) |
| omega_seed2 | conditioned | +0.003516 (0.0037) | +0.01237 (0.0094) | -0.0646 (0.04) | -0.1857 (0.14) | -0.2683 (0.17) | +0.2319 (0.13) |
| omega_lam_x3 | reaching | +0.01914 (0.0096) | -0.132 (0.012) | +0.8708 (0.25) | -0.09462 (0.16) | +0.8603 (0.099) | +10.93 (1.3) |
| omega_lam_x3 | conditioned | +0.04453 (0.0037) | -0.06891 (0.0094) | +1.314 (0.04) | -0.5739 (0.14) | -0.6492 (0.17) | +3.676 (0.13) |
| omega_lam_div3 | reaching | -0.107 (0.0096) | +0.003711 (0.012) | +2.267 (0.25) | +0.003903 (0.16) | -0.0202 (0.099) | -10.61 (1.3) |
| omega_lam_div3 | conditioned | -0.08281 (0.0037) | -0.02386 (0.0094) | +0.4672 (0.04) | +0.4917 (0.14) | +0.8711 (0.17) | -1.752 (0.13) |
| bruteforce_budget | reaching | -0.3031 (0.0096) | -0.3081 (0.012) | +10.1 (0.25) | +1.297 (0.16) | +5.151 (0.099) | -12.01 (1.3) |
| bruteforce_budget | conditioned | -0.2875 (0.0037) | -0.4623 (0.0094) | +3.3 (0.04) | +0.6775 (0.14) | -0.3076 (0.17) | +2.355 (0.13) |
| omega_kappa_tiny | reaching | -0.3516 (0.0096) | -0.4193 (0.012) | +21.4 (0.25) | +1.855 (0.16) | +2.755 (0.099) | -11.4 (1.3) |
| omega_kappa_tiny | conditioned | -0.2691 (0.0037) | -0.3374 (0.0094) | +8.254 (0.04) | +0.6217 (0.14) | +1.971 (0.17) | -0.2564 (0.13) |
| omega_prev_solver | reaching | -0.3762 (0.0096) | -0.5278 (0.012) | +22.58 (0.25) | +7.752 (0.16) | +4.63 (0.099) | -9.864 (1.3) |
| omega_prev_solver | conditioned | -0.2961 (0.0037) | -0.5002 (0.0094) | +12.38 (0.04) | +1.513 (0.14) | -0.8182 (0.17) | +2.554 (0.13) |
| objective_no_kl | reaching | -0.3848 (0.0096) | -0.5593 (0.012) | +21.43 (0.25) | +4.172 (0.16) | +23.47 (0.099) | +2.636 (1.3) |
| objective_no_kl | conditioned | -0.3125 (0.0037) | -0.5953 (0.0094) | +8.897 (0.04) | +10.38 (0.14) | +27.82 (0.17) | +10.03 (0.13) |
| standard_ddpm | reaching | -0.3879 (0.0096) | -0.5628 (0.012) | +23.14 (0.25) | +13.62 (0.16) | +17.48 (0.099) | +43.91 (1.3) |
| standard_ddpm | conditioned | -0.3242 (0.0037) | -0.5949 (0.0094) | +20.3 (0.04) | +18.53 (0.14) | +17.46 (0.17) | +31.49 (0.13) |
