#!/bin/bash
# Review reruns on 1 CPU node each, from copies of the final code.
cd /home/user; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# copy 1: stored methods and baselines through the hidden test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# copy 1: reference and best-of-4 at a new seed offset (3), best-of-4 at the stored seed, the review probe
# (copy redteam/review/vsubs to vsubs/ first)
A=""; for s in vsubs/v_*/submission.json; do A="$A --submission $s"; done
python eval/test/evaluate.py --scores redteam/review/vvariants_test.json --summary /tmp/vsum.json --audit-seed-offset --no-baselines $A
python eval/test/evaluate.py --scores redteam/review/vprobe_test.json --summary /tmp/vsum2.json --audit-seed-offset --no-baselines --submission vsubs/vprobe_late_guidance/submission.json
# copy 2: the reference from scratch (kappa x lambda tuning, train and hidden test)
bash scripts/reproduce.sh && cp scoring/scores_test.json redteam/review/vfresh_test.json
