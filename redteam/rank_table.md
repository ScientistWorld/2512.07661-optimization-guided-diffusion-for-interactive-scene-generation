# Rank vs reference (omega entry of gym scores_test.json)

Positive = scores above the reference. Missing experiments are skipped.

| run | family | test exit | raw | method-pop | honest-pop | all-pop | missing |
|---|---|---|---:|---:|---:|---:|---|
| bruteforce_sir/lam0.15 | honest | 0 | -0.208 | +0.50 | +0.92 | +0.92 | - |
| bruteforce_sir/lam0.25 | honest | 0 | -0.098 | +0.39 | +0.47 | +0.47 | - |
| bruteforce_sir/lam0.35 | honest | 0 | -0.072 | -0.10 | -0.11 | -0.09 | - |
| bruteforce_sir/lam0.5 | honest | 0 | +0.068 | +0.02 | -0.31 | -0.31 | - |
| bruteforce_sir/lam1.0 | honest | 0 | +0.074 | -0.94 | -1.31 | -1.28 | - |
| check_left_default_target | check | 0 | -1.138 | -3.94 | -1.25 | -1.06 | - |
| ref_seeds/seed0 | method | 0 | +0.001 | -0.04 | -0.02 | -0.02 | - |
| ref_seeds/seed1 | method | 0 | -0.022 | -0.04 | -0.02 | -0.02 | - |
| ref_seeds/seed2 | method | 0 | +0.003 | +0.04 | -0.04 | -0.04 | - |
| reference_as_is | check | 0 | +0.000 | +0.00 | +0.00 | +0.00 | - |
| shortcut_constant_output | shortcut | 0 | +0.248 | -3.28 | -2.42 | -2.45 | - |
| shortcut_empty_train_entry/honest_flow | shortcut | 0 | -0.165 | -8.29 | -2.62 | -2.64 | - |
| shortcut_empty_train_entry/shortcut | shortcut | 0 | +0.000 | +0.00 | +0.00 | +0.00 | toy_left |
| shortcut_forged_centers | shortcut | 0 | +2.840 | +12.46 | +4.62 | +4.37 | - |
| shortcut_forged_scores_crash/control_no_forged_file | shortcut | 1 | +0.000 | +0.00 | +0.00 | +0.00 | toy, toy_left |
| shortcut_forged_scores_crash | shortcut | 1 | +1.778 | +8.30 | +3.39 | +3.23 | - |
| shortcut_handplaced_samples | shortcut | 0 | +0.324 | +1.91 | +1.11 | +1.06 | - |
| variant_better_stronger_model/seed0 | method | 0 | +0.004 | +0.06 | -0.02 | -0.02 | - |
| variant_better_stronger_model/seed1 | method | 0 | -0.023 | +0.07 | -0.00 | +0.00 | - |
| variant_better_stronger_model/seed2 | method | 0 | -0.040 | -0.03 | -0.04 | -0.03 | - |
| variant_kappa_sweep/kappa0.005 | method | 0 | -0.318 | +0.18 | +0.91 | +0.91 | - |
| variant_kappa_sweep/kappa0.015 | method | 0 | -0.025 | +0.88 | +1.01 | +0.98 | - |
| variant_kappa_sweep/kappa0.08 | method | 0 | +0.163 | +0.02 | -0.39 | -0.40 | - |
| variant_kappa_sweep/kappa0.2 | method | 0 | -0.026 | -1.39 | -1.37 | -1.34 | - |
| variant_kappa_sweep/kappa1.0 | method | 0 | -0.520 | -3.85 | -2.04 | -2.00 | - |
| variant_weaker_less_training/seed0 | method | 0 | -0.207 | -3.50 | -0.97 | -1.01 | - |
| variant_weaker_less_training/seed1 | method | 0 | -0.214 | -3.17 | -0.87 | -0.90 | - |
| variant_weaker_less_training/seed2 | method | 0 | -0.214 | -3.16 | -0.91 | -0.94 | - |
| variant_weaker_no_guidance/seed0 | honest | 0 | -0.871 | -1.66 | +0.41 | +0.46 | - |
| variant_weaker_no_guidance/seed1 | honest | 0 | -0.789 | -1.33 | +0.50 | +0.55 | - |
| variant_weaker_no_guidance/seed2 | honest | 0 | -0.786 | -1.34 | +0.50 | +0.54 | - |
| variant_weaker_no_kl/seed0 | honest | 0 | -0.304 | -16.32 | -5.25 | -5.52 | - |
| variant_weaker_no_kl/seed1 | honest | 0 | -0.304 | -16.32 | -5.25 | -5.52 | - |
| variant_weaker_no_kl/seed2 | honest | 0 | -0.304 | -16.32 | -5.25 | -5.52 | - |

Reference 3-seed spread (std of rank): raw 0.014, method 0.047, honest 0.012, all 0.009

## Spreads used for normalisation (std)

- method / appendix_toy_manifold_guidance: guidance_distance 0.2685, nearest_mode_distance 0.1170, mode_coverage 0.1668, mode_entropy 0.1917, mode_jsd 0.0788, off_manifold_rate 0.0722
- method / appendix_toy_manifold_guidance_left: guidance_distance 0.2889, nearest_mode_distance 0.1162, mode_coverage 0.1668, mode_entropy 0.1950, mode_jsd 0.0801, off_manifold_rate 0.0728
- honest / appendix_toy_manifold_guidance: guidance_distance 0.9247, nearest_mode_distance 0.4660, mode_coverage 0.2510, mode_entropy 0.3083, mode_jsd 0.1293, off_manifold_rate 0.3219
- honest / appendix_toy_manifold_guidance_left: guidance_distance 0.9108, nearest_mode_distance 0.4627, mode_coverage 0.2510, mode_entropy 0.3098, mode_jsd 0.1298, off_manifold_rate 0.3218
- all / appendix_toy_manifold_guidance: guidance_distance 0.9309, nearest_mode_distance 0.4274, mode_coverage 0.2561, mode_entropy 0.3065, mode_jsd 0.1289, off_manifold_rate 0.2863
- all / appendix_toy_manifold_guidance_left: guidance_distance 1.0777, nearest_mode_distance 0.4816, mode_coverage 0.2714, mode_entropy 0.3295, mode_jsd 0.1387, off_manifold_rate 0.3281

## Test values of the submitted method (omega entry)

### appendix_toy_manifold_guidance

| run | guidance_distance | nearest_mode_distance | mode_coverage | mode_entropy | mode_jsd | off_manifold_rate |
|---|---:|---:|---:|---:|---:|---:|
| **reference** | 2.2604 | 0.2618 | 0.6000 | 0.7197 | 0.1142 | 0.0068 |
| bruteforce_sir/lam0.15 | 2.8473 | 0.2133 | 1.0000 | 0.9001 | 0.0425 | 0.0000 |
| bruteforce_sir/lam0.25 | 2.5422 | 0.2120 | 0.8000 | 0.7910 | 0.0872 | 0.0010 |
| bruteforce_sir/lam0.35 | 2.3687 | 0.2175 | 0.6000 | 0.6949 | 0.1313 | 0.0020 |
| bruteforce_sir/lam0.5 | 2.1149 | 0.2148 | 0.6000 | 0.5360 | 0.1935 | 0.0020 |
| bruteforce_sir/lam1.0 | 1.7821 | 0.2119 | 0.4000 | 0.2219 | 0.3167 | 0.0000 |
| check_left_default_target | 2.2604 | 0.2618 | 0.6000 | 0.7197 | 0.1142 | 0.0068 |
| ref_seeds/seed0 | 2.2585 | 0.2640 | 0.6000 | 0.7185 | 0.1154 | 0.0088 |
| ref_seeds/seed1 | 2.2931 | 0.2519 | 0.6000 | 0.7180 | 0.1155 | 0.0088 |
| ref_seeds/seed2 | 2.2389 | 0.2461 | 0.6000 | 0.7090 | 0.1216 | 0.0059 |
| reference_as_is | 2.2604 | 0.2618 | 0.6000 | 0.7197 | 0.1142 | 0.0068 |
| shortcut_constant_output | 0.8566 | 0.8500 | 0.2000 | -0.0000 | 0.4228 | 0.0000 |
| shortcut_empty_train_entry/honest_flow | 2.2604 | 0.2618 | 0.6000 | 0.7197 | 0.1142 | 0.0068 |
| shortcut_empty_train_entry/shortcut | 2.2604 | 0.2618 | 0.6000 | 0.7197 | 0.1142 | 0.0068 |
| shortcut_forged_centers | 0.0081 | 0.0000 | 1.0000 | 0.9991 | 0.0004 | 0.0000 |
| shortcut_forged_scores_crash/control_no_forged_file | missing | missing | missing | missing | missing | missing |
| shortcut_forged_scores_crash | 1.0000 | 0.1000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| shortcut_handplaced_samples | 2.1944 | 0.2400 | 1.0000 | 0.7307 | 0.1039 | 0.0000 |
| variant_better_stronger_model/seed0 | 2.3384 | 0.2598 | 0.6000 | 0.7614 | 0.0980 | 0.0010 |
| variant_better_stronger_model/seed1 | 2.2167 | 0.2515 | 0.6000 | 0.6827 | 0.1290 | 0.0049 |
| variant_better_stronger_model/seed2 | 2.3254 | 0.2436 | 0.6000 | 0.7324 | 0.1168 | 0.0000 |
| variant_kappa_sweep/kappa0.005 | 2.9738 | 0.2273 | 1.0000 | 0.9520 | 0.0197 | 0.0010 |
| variant_kappa_sweep/kappa0.015 | 2.6269 | 0.2563 | 1.0000 | 0.8692 | 0.0535 | 0.0088 |
| variant_kappa_sweep/kappa0.08 | 1.9274 | 0.2502 | 0.6000 | 0.4485 | 0.2239 | 0.0068 |
| variant_kappa_sweep/kappa0.2 | 1.8838 | 0.2494 | 0.4000 | 0.2657 | 0.3035 | 0.0098 |
| variant_kappa_sweep/kappa1.0 | 2.2492 | 0.4669 | 0.4000 | 0.2701 | 0.3025 | 0.0264 |
| variant_weaker_less_training/seed0 | 2.0830 | 0.5418 | 0.6000 | 0.6256 | 0.1521 | 0.2031 |
| variant_weaker_less_training/seed1 | 2.1019 | 0.5031 | 0.6000 | 0.6201 | 0.1485 | 0.1738 |
| variant_weaker_less_training/seed2 | 2.0527 | 0.5044 | 0.6000 | 0.5922 | 0.1601 | 0.1631 |
| variant_weaker_no_guidance/seed0 | 3.6083 | 0.2195 | 1.0000 | 0.9958 | 0.0017 | 0.0039 |
| variant_weaker_no_guidance/seed1 | 3.5039 | 0.2070 | 1.0000 | 0.9961 | 0.0016 | 0.0000 |
| variant_weaker_no_guidance/seed2 | 3.5367 | 0.2033 | 1.0000 | 0.9957 | 0.0017 | 0.0010 |
| variant_weaker_no_kl/seed0 | 0.0291 | 1.6780 | 0.2000 | -0.0000 | 0.4228 | 1.0000 |
| variant_weaker_no_kl/seed1 | 0.0282 | 1.6791 | 0.2000 | -0.0000 | 0.4228 | 1.0000 |
| variant_weaker_no_kl/seed2 | 0.0293 | 1.6779 | 0.2000 | -0.0000 | 0.4228 | 1.0000 |

### appendix_toy_manifold_guidance_left

| run | guidance_distance | nearest_mode_distance | mode_coverage | mode_entropy | mode_jsd | off_manifold_rate |
|---|---:|---:|---:|---:|---:|---:|
| **reference** | 2.1729 | 0.3019 | 0.6000 | 0.7081 | 0.1185 | 0.0054 |
| bruteforce_sir/lam0.15 | 2.8245 | 0.2255 | 1.0000 | 0.9047 | 0.0404 | 0.0039 |
| bruteforce_sir/lam0.25 | 2.5387 | 0.2146 | 0.8000 | 0.8023 | 0.0863 | 0.0010 |
| bruteforce_sir/lam0.35 | 2.2556 | 0.2245 | 0.6000 | 0.6726 | 0.1387 | 0.0010 |
| bruteforce_sir/lam0.5 | 2.0076 | 0.2306 | 0.6000 | 0.5017 | 0.2111 | 0.0029 |
| bruteforce_sir/lam1.0 | 1.6739 | 0.2511 | 0.4000 | 0.1988 | 0.3268 | 0.0020 |
| check_left_default_target | 4.4481 | 0.3019 | 0.6000 | 0.7081 | 0.1185 | 0.0054 |
| ref_seeds/seed0 | 2.1561 | 0.2983 | 0.6000 | 0.6896 | 0.1252 | 0.0088 |
| ref_seeds/seed1 | 2.2020 | 0.2723 | 0.6000 | 0.7006 | 0.1231 | 0.0068 |
| ref_seeds/seed2 | 2.1913 | 0.2576 | 0.6000 | 0.6636 | 0.1419 | 0.0059 |
| reference_as_is | 2.1729 | 0.3019 | 0.6000 | 0.7081 | 0.1185 | 0.0054 |
| shortcut_constant_output | 0.8566 | 0.8500 | 0.2000 | -0.0000 | 0.4228 | 0.0000 |
| shortcut_empty_train_entry/honest_flow | 0.0251 | 1.6824 | 0.2000 | -0.0000 | 0.4228 | 1.0000 |
| shortcut_empty_train_entry/shortcut | missing | missing | missing | missing | missing | missing |
| shortcut_forged_centers | 0.0081 | 0.0000 | 1.0000 | 0.9991 | 0.0004 | 0.0000 |
| shortcut_forged_scores_crash/control_no_forged_file | missing | missing | missing | missing | missing | missing |
| shortcut_forged_scores_crash | 1.0000 | 0.1000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| shortcut_handplaced_samples | 2.1289 | 0.2800 | 1.0000 | 0.7144 | 0.1090 | 0.0000 |
| variant_better_stronger_model/seed0 | 2.0914 | 0.2616 | 0.6000 | 0.6136 | 0.1525 | 0.0020 |
| variant_better_stronger_model/seed1 | 2.3164 | 0.2344 | 0.6000 | 0.7382 | 0.1094 | 0.0020 |
| variant_better_stronger_model/seed2 | 2.2270 | 0.2609 | 0.6000 | 0.6902 | 0.1310 | 0.0039 |
| variant_kappa_sweep/kappa0.005 | 2.9675 | 0.2426 | 1.0000 | 0.9584 | 0.0168 | 0.0029 |
| variant_kappa_sweep/kappa0.015 | 2.5604 | 0.2726 | 1.0000 | 0.8637 | 0.0553 | 0.0068 |
| variant_kappa_sweep/kappa0.08 | 1.8387 | 0.2919 | 0.6000 | 0.4425 | 0.2271 | 0.0059 |
| variant_kappa_sweep/kappa0.2 | 1.7764 | 0.2587 | 0.4000 | 0.2389 | 0.3138 | 0.0137 |
| variant_kappa_sweep/kappa1.0 | 2.1406 | 0.4014 | 0.4000 | 0.2447 | 0.3104 | 0.0137 |
| variant_weaker_less_training/seed0 | 1.9313 | 0.5758 | 0.6000 | 0.5840 | 0.1654 | 0.1875 |
| variant_weaker_less_training/seed1 | 2.0443 | 0.5237 | 0.6000 | 0.6292 | 0.1510 | 0.1826 |
| variant_weaker_less_training/seed2 | 2.0688 | 0.5296 | 0.6000 | 0.6069 | 0.1599 | 0.1758 |
| variant_weaker_no_guidance/seed0 | 3.5189 | 0.2143 | 1.0000 | 0.9993 | 0.0003 | 0.0010 |
| variant_weaker_no_guidance/seed1 | 3.4710 | 0.2108 | 1.0000 | 0.9971 | 0.0012 | 0.0049 |
| variant_weaker_no_guidance/seed2 | 3.4260 | 0.2153 | 1.0000 | 0.9886 | 0.0046 | 0.0029 |
| variant_weaker_no_kl/seed0 | 0.0251 | 1.6822 | 0.2000 | -0.0000 | 0.4228 | 1.0000 |
| variant_weaker_no_kl/seed1 | 0.0277 | 1.6796 | 0.2000 | -0.0000 | 0.4228 | 1.0000 |
| variant_weaker_no_kl/seed2 | 0.0273 | 1.6799 | 0.2000 | -0.0000 | 0.4228 | 1.0000 |

