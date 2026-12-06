# Baselines

The comparison baselines are fixed by the evaluator, not by this folder, so
that no submission can change the other side of a comparison:

- `standard_ddpm` - ancestral DDPM sampling of the frozen backbone, no guidance.
- `objective_no_kl` - at every reverse step the predicted clean future is pushed
  to maximise the task objective with no trust region (Appendix B, regime b).

Their code lives in `eval/train/baselines.py` (visible copy) and in the hidden
test's own copy.  `scripts/baseline.sh` scores only them on the train split.
