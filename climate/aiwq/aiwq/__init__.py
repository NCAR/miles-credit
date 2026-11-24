"""AI Weather Quest (AIWQ) subseasonal ensemble pipeline for CAMulator on CREDIT gen2.

GEFS initial conditions -> CESM2 random-perturbation ensemble -> batched gen2 rollout -> weekly quintile
products. See ``AIWQ_GEN2_STATUS.md`` next to this package for the audit, decisions and progress.
"""
