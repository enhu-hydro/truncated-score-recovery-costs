"""GraphLLM-Core: Frozen, verified protocol, data, encoder, metric, and ledger package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from core.ledger import (
    append_locked_record,
    canonicalize_json_floats,
    load_jsonl_records,
    paired_arm_comparison,
    verify_core_lock,
)
from core.protocol import DATASET_REGISTRY, DatasetSpec, build_tag_prompt

if TYPE_CHECKING:
    from core.data_loader import (
        GraphBundle,
        load_cora_planetoid_raw,
        load_local_npz,
        symmetric_norm_adj,
    )
    from core.encoders import (
        EgoSepGCN,
        OrthogonalSpectralBank,
        build_active_param_groups,
    )
    from core.llm_scoring import CandidateLabelScorer, PreTokenizedPrompts
    from core.metrics import BestValTracker, compute_task_metrics

CORE_PROTOCOL_VERSION = "1.0.0"

_LAZY_SUBMODULES = {
    "GraphBundle": ("core.data_loader", "GraphBundle"),
    "symmetric_norm_adj": ("core.data_loader", "symmetric_norm_adj"),
    "load_local_npz": ("core.data_loader", "load_local_npz"),
    "load_cora_planetoid_raw": ("core.data_loader", "load_cora_planetoid_raw"),
    "EgoSepGCN": ("core.encoders", "EgoSepGCN"),
    "OrthogonalSpectralBank": ("core.encoders", "OrthogonalSpectralBank"),
    "build_active_param_groups": ("core.encoders", "build_active_param_groups"),
    "compute_task_metrics": ("core.metrics", "compute_task_metrics"),
    "BestValTracker": ("core.metrics", "BestValTracker"),
    "PreTokenizedPrompts": ("core.llm_scoring", "PreTokenizedPrompts"),
    "CandidateLabelScorer": ("core.llm_scoring", "CandidateLabelScorer"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_SUBMODULES.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    mod = importlib.import_module(target[0])
    val = getattr(mod, target[1])
    globals()[name] = val
    return val


__all__ = [
    "CORE_PROTOCOL_VERSION",
    "DATASET_REGISTRY",
    "DatasetSpec",
    "build_tag_prompt",
    "GraphBundle",
    "symmetric_norm_adj",
    "load_local_npz",
    "load_cora_planetoid_raw",
    "EgoSepGCN",
    "OrthogonalSpectralBank",
    "build_active_param_groups",
    "compute_task_metrics",
    "BestValTracker",
    "append_locked_record",
    "canonicalize_json_floats",
    "load_jsonl_records",
    "paired_arm_comparison",
    "verify_core_lock",
    "PreTokenizedPrompts",
    "CandidateLabelScorer",
]
