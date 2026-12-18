"""Paper 3 (RLVR-Graph): Eliminating Graph Soft-Prompt Collapse via GSPO and Counterfactual NSR."""

from __future__ import annotations

from generative_eval import (
    compute_pass_at_k_curve,
    evaluate_generative_policy,
    evaluate_spurious_reward_gap,
    pass_at_k,
    record_generative_eval_to_ledger,
    verify_rationale_and_answer,
)
from gspo_nsr_loss import (
    GSPONSRLoss,
    compute_counterfactual_advantages,
    compute_importance_ratios,
)
from stochastic_projector import (
    GraphLatentPolicy,
    StochasticGraphProjector,
    compute_token_diagnostics,
    effective_rank,
    ensure_core_lock,
    inter_node_cosine_dispersion,
)

__all__ = [
    "ensure_core_lock",
    "StochasticGraphProjector",
    "GraphLatentPolicy",
    "effective_rank",
    "inter_node_cosine_dispersion",
    "compute_token_diagnostics",
    "compute_importance_ratios",
    "compute_counterfactual_advantages",
    "GSPONSRLoss",
    "pass_at_k",
    "compute_pass_at_k_curve",
    "verify_rationale_and_answer",
    "evaluate_spurious_reward_gap",
    "evaluate_generative_policy",
    "record_generative_eval_to_ledger",
]
