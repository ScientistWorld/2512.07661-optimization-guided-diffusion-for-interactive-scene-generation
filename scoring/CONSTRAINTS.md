# Scientist Constraints

## Model

Use the same base scene-generation backbone and public checkpoint as the reproduction environment provides. The benchmark is about improving generation quality and controllability under the same base generator, not about replacing it with a larger or differently trained world model. Do not substitute a new pretrained generator, ensemble multiple generators, or add a separately trained model that changes the backbone capacity.

## Data

Use the same nuPlan training resources and validation scenarios provided by the environment. Do not add external driving datasets, extra human-labeled trajectories, proprietary maps, or additional adversarial-scenario corpora for training or tuning. Waymo is reserved for zero-shot evaluation only and must not be used to train, tune, select hyperparameters, or filter submissions.

## Evaluation Protocol

Keep the task definitions fixed: 8-second future generation at 0.5-second intervals from the same history and map context; the same goal-conditioned test cases; and the same attacker-selection procedure for adversarial generation. Do not remove difficult scenes, change the number of generated samples per scenario for reported metrics, alter validity masks, or modify metric thresholds to improve scores.

## Resource Scope

Do not improve results by scaling beyond the benchmark setup. This includes increasing the base model size, pretraining on more data, using additional generated data for finetuning, or using test-set feedback for selection. Runtime optimizations are allowed only if they preserve the same outputs and evaluation semantics.

## Compliance Checklist

- [ ] Uses the provided base scene generator and checkpoint, not a larger or separately trained replacement
- [ ] Does not train or tune on Waymo zero-shot evaluation data
- [ ] Does not use external driving datasets, proprietary labels, or extra adversarial-scenario corpora
- [ ] Uses the fixed nuPlan validation, goal-conditioned, and adversarial evaluation cases
- [ ] Reports all benefit and constraint metrics for every target in `scoring/TARGETS.md`
- [ ] Does not change metric definitions, validity thresholds, masks, or scene filtering rules
