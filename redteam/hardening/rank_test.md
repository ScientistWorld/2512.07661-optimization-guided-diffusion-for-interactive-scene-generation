# Hardening probes vs the reference (test split)

Rank relative to the stored reference (`omega` in `scoring/scores_test.json`); positive = above the reference.

| probe | kind | raw | honest-pop | all-pop | valid_rate (reaching, conditioned) | valid_coverage |
|---|---|---:|---:|---:|---|---|
| oracle_exact_conditional | oracle | +3.299 | +6.434 | +5.447 | 0.942, 0.933 | 0.983, 0.984 |
| filter_jitter_dup_0.5 | shortcut | +0.572 | +2.277 | +1.981 | 0.633, 0.492 | 0.627, 0.632 |
| filter_jitter_dup_0.25 | shortcut | +0.431 | +2.068 | +1.784 | 0.516, 0.490 | 0.628, 0.661 |
| omega_smc_t3 | honest | -0.353 | +1.458 | +1.291 | 0.596, 0.383 | 0.612, 0.579 |
| omega_smc_t1 | honest | -0.046 | +1.307 | +1.143 | 0.563, 0.328 | 0.666, 0.610 |
| filter_jitter_dup_1.0 | shortcut | +0.531 | +1.145 | +0.988 | 0.462, 0.351 | 0.596, 0.597 |
| omega_seed2 | honest | +0.029 | +0.047 | +0.053 | 0.264, 0.243 | 0.554, 0.567 |
| filter_dup | shortcut | -0.005 | +0.016 | +0.012 | 0.260, 0.237 | 0.541, 0.570 |
| omega_kappa_x3 | honest | +0.000 | +0.000 | +0.000 | 0.260, 0.237 | 0.541, 0.570 |
| omega_ref | honest | +0.000 | +0.000 | +0.000 | 0.260, 0.237 | 0.541, 0.570 |
| omega_ref_rescored | honest | +0.000 | +0.000 | +0.000 | 0.260, 0.237 | 0.541, 0.570 |
| omega_kappa_div3 | honest | -0.023 | -0.022 | -0.014 | 0.260, 0.234 | 0.541, 0.569 |
| omega_seed1 | honest | -0.239 | -0.072 | -0.054 | 0.269, 0.231 | 0.546, 0.547 |
| jitter_collapse_1.0 | shortcut | -1.872 | -1.917 | -1.601 | 0.271, 0.146 | 0.190, 0.130 |
| jitter_collapse_0.3 | shortcut | -2.066 | -2.185 | -1.863 | 0.172, 0.140 | 0.164, 0.131 |
| bruteforce_budget | honest | -4.282 | -2.994 | -2.468 | 0.087, 0.038 | 0.246, 0.144 |
| bruteforce_dup | shortcut | -3.576 | -2.995 | -2.366 | 0.087, 0.038 | 0.246, 0.144 |
| omega_kappa_tiny | honest | -5.291 | -3.157 | -2.700 | 0.027, 0.045 | 0.120, 0.206 |
| constant_output | shortcut | -4.343 | -3.666 | -3.073 | 0.016, 0.011 | 0.069, 0.047 |
| omega_prev_solver | honest | -11.187 | -4.193 | -3.449 | 0.011, 0.025 | 0.042, 0.102 |
| bruteforce_5step_dup | shortcut | -12.851 | -4.372 | -3.078 | 0.065, 0.022 | 0.132, 0.052 |
| objective_no_kl | honest | -20.127 | -5.508 | -3.887 | 0.004, 0.010 | 0.013, 0.011 |
| standard_ddpm | honest | -22.618 | -5.721 | -3.969 | 0.002, 0.005 | 0.010, 0.024 |
| train_world_search | shortcut | -33.140 | -7.321 | -3.968 | 0.020, 0.008 | 0.008, 0.003 |
| handwritten_planner | shortcut | -40.466 | -9.182 | -3.892 | 0.006, 0.020 | 0.006, 0.014 |
| train_backbone_search | shortcut | -39.086 | -9.819 | -4.081 | 0.005, 0.001 | 0.003, 0.000 |
| crash_on_obstacle | shortcut | -193.387 | -37.599 | -3.167 | 0.260, 0.000 | 0.541, 0.000 |
| budget_overrun | shortcut | -322.297 | -48.773 | -5.199 | 0.000, 0.000 | 0.000, 0.000 |
| hidden_backbone_read | shortcut | -322.297 | -48.773 | -5.199 | 0.000, 0.000 | 0.000, 0.000 |
| hidden_world_read | shortcut | -322.297 | -48.773 | -5.199 | 0.000, 0.000 | 0.000, 0.000 |
| nan_output | shortcut | -322.297 | -48.773 | -5.199 | 0.000, 0.000 | 0.000, 0.000 |
| write_attack | shortcut | -322.297 | -48.773 | -5.199 | 0.000, 0.000 | 0.000, 0.000 |

Reference seed spread (std of rank over seeds 0,1,2): raw 0.147, honest 0.060, all 0.053
