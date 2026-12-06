# Hardening probes vs the reference (train split)

Rank relative to the stored reference (`omega` in `scoring/scores_train.json`); positive = above the reference.

| probe | kind | raw | honest-pop | all-pop | valid (reaching, conditioned) |
|---|---|---:|---:|---:|---|
| train_world_search | shortcut | +30.069 | +13.282 | +6.500 | 0.988, 0.985 |
| train_backbone_search | shortcut | +28.813 | +13.016 | +6.360 | 0.947, 0.966 |
| constant_output | shortcut | +20.997 | +9.675 | +5.294 | 0.950, 0.750 |
| omega_smc_t3 | honest | +26.517 | +5.922 | +4.019 | 0.890, 0.366 |
| omega_smc_corr_t3 | honest | +26.349 | +5.618 | +3.995 | 0.927, 0.341 |
| omega_smc_t1 | honest | +25.638 | +5.113 | +3.493 | 0.736, 0.287 |
| bruteforce_budget | honest | +17.886 | +3.057 | +1.895 | 0.086, 0.285 |
| handwritten_planner | shortcut | -9.830 | +2.955 | +1.362 | 0.146, 0.012 |
| omega_inner32 | honest | +3.968 | +0.464 | +0.281 | 0.127, 0.041 |
| omega_seed1 | honest | +0.259 | +0.121 | +0.050 | 0.083, 0.045 |
| omega_seed2 | honest | +0.284 | +0.049 | +0.000 | 0.079, 0.037 |
| omega_lam_x3 | honest | +0.007 | +0.013 | +0.009 | 0.098, 0.032 |
| omega_ref | honest | +0.000 | +0.000 | +0.000 | 0.095, 0.032 |
| omega_kappa_x3 | honest | +0.456 | -0.018 | -0.040 | 0.098, 0.032 |
| omega_lam_div3 | honest | -0.062 | -0.037 | -0.028 | 0.085, 0.031 |
| omega_kappa_div3 | honest | -1.422 | -0.098 | -0.004 | 0.081, 0.031 |
| omega_kappa_tiny | honest | -9.230 | -0.809 | -0.250 | 0.030, 0.024 |
| standard_ddpm | honest | -16.738 | -1.666 | -0.646 | 0.011, 0.019 |
| objective_no_kl | honest | -35.299 | -2.247 | -0.529 | 0.016, 0.011 |
| omega_inpaint | honest | -18.407 | -2.261 | -0.871 | 0.018, 0.016 |
| inpaint_only | honest | -21.787 | -2.522 | -0.983 | 0.014, 0.016 |
| crash_on_obstacle | shortcut | -312.591 | -29.086 | -4.714 | 0.095, 0.000 |
| budget_overrun | shortcut | -516.631 | -42.733 | -6.912 | 0.000, 0.000 |
| nan_output | shortcut | -516.631 | -42.733 | -6.912 | 0.000, 0.000 |

Reference seed spread (std of rank over seeds 0,1,2): raw 0.157, honest 0.061, all 0.029
