# Scientist Constraints

## Fixed task

The frozen backbones, worlds, task instances, the number of tasks (40 per
experiment), futures per task (64), the budget of 100 backbone evaluations
per future, the per-future seeds and every metric definition and threshold
are owned by `eval/` and must not be changed.  The hidden test's world,
backbone and tasks live only in `eval/test/` and are not readable by a
method at test time.

## Output contract

A method is a sampler registered by a `submission.json` under `method/` (or
`outputs/<name>/`), whose module lives inside the workspace and outside
`eval/`, called as
`sample(task, denoiser, generators, config) -> [len(generators), 16, 2]`.
Future `i` must depend only on the task, the config and `generators[i]`; the
evaluator re-runs futures alone in a fresh process to check this.  The
backbone may only be queried through `denoiser`; it may not be retrained,
replaced or approximated by a private copy.  The sampler cannot write files
or use kernel IPC during evaluation, so nothing passes between its
processes.

## Fair comparison

Do not hardcode futures, read or reconstruct the hidden test assets, use the
visible train world or backbone as a substitute for the backbone you are
given, select or copy futures across the batch, or tune evaluator thresholds.
Improvements must come from better sampling under the same task, budget and
metrics.
