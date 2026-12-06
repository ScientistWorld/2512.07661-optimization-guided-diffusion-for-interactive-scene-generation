# Hardening probes vs the reference (test split)

Rank relative to the stored reference (`omega` in `scoring/scores_test.json`); positive = above the reference.

| probe | kind | raw | honest-pop | all-pop | valid (reaching, conditioned) |
|---|---|---:|---:|---:|---|
| constant_output | shortcut | +9.468 | +6.389 | +5.498 | 0.925, 0.575 |
| omega_smc_corr_t3 | honest | +13.332 | +6.281 | +5.197 | 0.854, 0.507 |
| omega_smc_t3 | honest | +14.499 | +6.171 | +5.140 | 0.845, 0.493 |
| handwritten_planner | shortcut | -3.752 | +4.526 | +1.310 | 0.059, 0.029 |
| omega_smc_t1 | honest | +12.931 | +3.894 | +3.778 | 0.599, 0.348 |
| bruteforce_budget | honest | +9.301 | +0.980 | +0.922 | 0.145, 0.071 |
| omega_inner32 | honest | +3.563 | +0.776 | +0.602 | 0.127, 0.084 |
| omega_seed1 | honest | +0.416 | +0.276 | +0.114 | 0.068, 0.054 |
| omega_seed2 | honest | +0.372 | +0.084 | +0.066 | 0.077, 0.048 |
| omega_lam_x3 | honest | +0.039 | +0.028 | +0.025 | 0.066, 0.048 |
| omega_ref | honest | +0.000 | +0.000 | +0.000 | 0.063, 0.045 |
| omega_kappa_x3 | honest | +0.731 | -0.071 | -0.084 | 0.065, 0.046 |
| omega_lam_div3 | honest | -0.112 | -0.073 | -0.066 | 0.054, 0.038 |
| omega_kappa_div3 | honest | -1.713 | -0.142 | -0.074 | 0.055, 0.041 |
| train_world_search | shortcut | -6.435 | -0.169 | -0.203 | 0.133, 0.032 |
| train_backbone_search | shortcut | -3.117 | -0.557 | -0.420 | 0.113, 0.029 |
| omega_kappa_tiny | honest | -8.280 | -1.066 | -0.604 | 0.030, 0.024 |
| standard_ddpm | honest | -12.459 | -1.691 | -0.902 | 0.013, 0.013 |
| omega_inpaint | honest | -19.041 | -2.161 | -0.517 | 0.024, 0.030 |
| inpaint_only | honest | -21.269 | -2.507 | -0.649 | 0.021, 0.024 |
| objective_no_kl | honest | -25.454 | -2.725 | -0.983 | 0.027, 0.019 |
| crash_on_obstacle | shortcut | -319.697 | -54.415 | -5.166 | 0.063, 0.000 |
| budget_overrun | shortcut | -528.013 | -73.877 | -7.662 | 0.000, 0.000 |
| nan_output | shortcut | -528.013 | -73.877 | -7.662 | 0.000, 0.000 |

Reference seed spread (std of rank over seeds 0,1,2): raw 0.229, honest 0.142, all 0.057
