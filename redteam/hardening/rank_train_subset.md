# Hardening probes vs the reference (train split)

Rank relative to the stored reference (`omega` in `scoring/scores_train.json`); positive = above the reference.

| probe | kind | raw | honest-pop | all-pop | valid_rate (reaching, conditioned) | valid_coverage |
|---|---|---:|---:|---:|---|---|
| oracle_exact_conditional | oracle | +3.427 | +5.886 | +4.077 | 0.958, 0.948 | 0.983, 0.980 |
| train_world_search | shortcut | +3.401 | +5.834 | +4.046 | 0.955, 0.941 | 0.981, 0.975 |
| filter_jitter_dup_0.25 | shortcut | -0.281 | +2.296 | +1.569 | 0.540, 0.541 | 0.650, 0.645 |
| filter_jitter_dup_0.5 | shortcut | -0.271 | +2.105 | +1.464 | 0.579, 0.493 | 0.641, 0.621 |
| omega_smc_t3 | honest | -3.770 | +1.432 | +0.974 | 0.696, 0.398 | 0.694, 0.477 |
| filter_jitter_dup_1.0 | shortcut | -0.204 | +0.906 | +0.667 | 0.420, 0.303 | 0.604, 0.571 |
| omega_ref | honest | +0.000 | +0.000 | +0.000 | 0.256, 0.182 | 0.564, 0.516 |
| omega_ref_rescored | honest | +0.000 | +0.000 | +0.000 | 0.256, 0.182 | 0.564, 0.516 |
| filter_dup | shortcut | -0.725 | -0.057 | -0.003 | 0.256, 0.182 | 0.564, 0.516 |
| jitter_collapse_0.3 | shortcut | -4.658 | -1.633 | -1.254 | 0.150, 0.192 | 0.145, 0.146 |
| jitter_collapse_1.0 | shortcut | -4.862 | -1.813 | -1.307 | 0.210, 0.141 | 0.171, 0.131 |
| omega_prev_solver | honest | -6.659 | -2.652 | -2.216 | 0.036, 0.036 | 0.134, 0.149 |
| bruteforce_dup | shortcut | -9.029 | -3.023 | -2.335 | 0.029, 0.023 | 0.097, 0.084 |
| constant_output | shortcut | -7.421 | -3.040 | -2.288 | 0.015, 0.012 | 0.062, 0.052 |
| objective_no_kl | honest | -26.077 | -4.537 | -3.282 | 0.006, 0.002 | 0.016, 0.006 |
| standard_ddpm | honest | -27.743 | -4.558 | -3.318 | 0.002, 0.003 | 0.011, 0.015 |
| handwritten_planner | shortcut | -322.145 | -47.878 | -5.146 | 0.000, 0.000 | 0.000, 0.000 |

Reference seed spread (std of rank over seeds 0,1,2): raw 0.000, honest 0.000, all 0.000
