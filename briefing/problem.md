# Problem Definition

## Active Benchmark

The active scored benchmark is controlled two-dimensional sample generation. A method receives a fixed multimodal target distribution with five valid modes and a requested point in a nearby low-density region. It must produce sample sets that move toward the requested point while preserving valid-mode proximity, diversity, and broad mode coverage.

## Inputs and Outputs

Each experiment is represented by an artifact directory containing generated sample arrays. Samples are two-dimensional points. The fixed valid-mode centers and requested point are stored in the artifact when available; otherwise the evaluator uses the documented default centers and target for the named experiment.

A submission may use any generation procedure, but it must write arrays in the format consumed by the evaluator. The benchmark compares all method sample sets present in the artifact.

## Success Criteria

A successful solution improves proximity to the requested point without collapsing to a single mode or moving samples far from every valid mode. High-scoring methods balance target satisfaction, low distance to valid modes, broad mode coverage, high mode-assignment entropy, low mode-frequency divergence, and low off-manifold rate.

## Scope

The workspace also contains non-scored driving-scene code and paper references for context. The active gym score is determined by the experiments listed in `scoring/scores.json`.
