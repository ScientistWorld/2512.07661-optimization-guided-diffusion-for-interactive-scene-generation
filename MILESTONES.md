# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-01 19:05] - method_runs
- The Appendix B toy DDPM and OMEGA sampler executed end-to-end in compute jobs.

### [2026-06-01 19:10] - core_claim
- The toy experiment showed that KL-constrained OMEGA moves samples toward guidance while preserving the learned manifold far better than objective-only guidance.

### [2026-06-01 19:13] - core_claim_plus
- Job `a15a2e4f-912` reproduced the Appendix B toy claim on both the original guidance point and a mirrored low-density guidance point.
- In both settings, objective-only guidance collapsed off manifold, while KL-constrained OMEGA improved guidance over unguided DDPM and preserved manifold fidelity.

## Stop Justification
- Stopped at `core_claim_plus`. The runnable environment reproduces the paper's core OMEGA re-anchoring mechanism on Appendix B's controlled toy setting and one additional mirrored setting. Full nuPlan/Waymo driving-scene reproduction remains blocked by unavailable public Nexus/OMEGA driving assets in the provided paper workspace.
