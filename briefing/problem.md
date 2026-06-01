# Problem Definition

## Research Question

How can a traffic-scene generator synthesize realistic, diverse, multi-agent driving futures from observed history while preserving physical plausibility, map compliance, and natural interactions? The benchmark covers three task settings: unconstrained future generation, goal-conditioned generation for selected agents, and generation of safety-critical attacker-ego interactions.

## Why It Matters

Real driving logs contain few rare safety-critical events, yet autonomous-driving systems need many plausible long-tail scenarios for evaluation and training. A useful generator should create new multi-agent scenes that are realistic enough to stress downstream systems without relying on scripted or physically invalid behavior.

## Success Criteria

A successful solution generates future scenes whose trajectory statistics match real driving logs, keeps agents collision-free, on-road, and kinematically feasible in normal settings, satisfies user-specified goal conditions when provided, and can increase safety-critical ego interactions while still maintaining physically plausible motion.
