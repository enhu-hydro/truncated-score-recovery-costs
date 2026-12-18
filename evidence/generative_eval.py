"""Generative evaluation: unbiased pass@k, spurious-reward gap audit, and locked ledger hooks."""

from __future__ import annotations

import os
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

_PKG_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from core.ledger import append_locked_record, load_jsonl_records, paired_arm_comparison
from core.metrics import compute_task_metrics
from core.protocol import DATASET_REGISTRY
from stochastic_projector import compute_token_diagnostics, ensure_core_lock

_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_RATIONALE_TAG_RE = re.compile(r"<rationale>\s*(.*?)\s*</rationale>", re.IGNORECASE | re.DOTALL)
_ANSWER_LINE_RE = re.compile(r"(?:^|\n)\s*Answer\s*:\s*([^\n]+)", re.IGNORECASE)


def pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    """Exact unbiased pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    n = int(num_samples)
    c = int(num_correct)
    kk = int(k)
    if kk < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if n < kk:
        raise ValueError(f"num_samples ({n}) must be >= k ({kk})")
    if c < 0 or c > n:
        raise ValueError(f"num_correct ({c}) must satisfy 0 <= c <= num_samples ({n})")
    if n - c < kk:
        return 1.0
    if c == 0:
        return 0.0
    prod = 1.0
    for i in range(kk):
        prod *= 1.0 - float(c) / float(n - i)
    return float(1.0 - prod)


def compute_pass_at_k_curve(
    correct_matrix: Union[np.ndarray, torch.Tensor],
    ks: Sequence[int] = (1, 2, 4, 8, 16),
) -> Dict[str, float]:
    """Compute mean unbiased pass@k over [N, n_samples] binary outcome matrix."""
    arr = correct_matrix.detach().cpu().numpy() if isinstance(correct_matrix, torch.Tensor) else np.asarray(correct_matrix)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D binary matrix [N, n_samples], got {arr.shape}")
    arr_bin = (arr > 0.5).astype(np.int64)
    n_samples = int(arr_bin.shape[1])
    correct_counts = arr_bin.sum(axis=1)

    results: Dict[str, float] = {}
    for k in ks:
        kk = int(k)
        if kk > n_samples:
            continue
        vals = [pass_at_k(n_samples, int(c), kk) for c in correct_counts]
        results[f"pass@{kk}"] = float(np.mean(vals))
    return results


def extract_tagged_answer(output_text: str) -> Tuple[Optional[str], bool]:
    """Extract verifiable answer string and whether a non-empty rationale is present."""
    text = (output_text or "").strip()
    if not text:
        return None, False

    rat_match = _RATIONALE_TAG_RE.search(text)
    has_rationale = bool(rat_match and rat_match.group(1).strip())

    ans_match = _ANSWER_TAG_RE.search(text)
    if ans_match:
        ans = ans_match.group(1).strip()
        if not has_rationale:
            prefix = text[: ans_match.start()].strip()
            has_rationale = len(prefix) > 0
        return (ans if ans else None), has_rationale

    line_match = _ANSWER_LINE_RE.search(text)
    if line_match:
        ans = line_match.group(1).strip()
        if not has_rationale:
            prefix = text[: line_match.start()].strip()
            has_rationale = len(prefix) > 0
        return (ans if ans else None), has_rationale

    return None, False


def _normalize_token_str(val: str) -> str:
    return re.sub(r"\s+", "_", val.strip()).lower()


def verify_rationale_and_answer(
    output_text: str,
    target_answer: Union[str, int],
    task_type: str = "node_classification",
    dataset_name: Optional[str] = None,
    require_rationale: bool = False,
) -> Tuple[float, Optional[str], bool]:
    """Verify open-ended rationale + answer against ground truth; returns (reward, parsed, has_rationale)."""
    parsed, has_rationale = extract_tagged_answer(output_text)
    if parsed is None:
        return 0.0, None, has_rationale
    if require_rationale and not has_rationale:
        return 0.0, parsed, has_rationale

    if task_type == "node_classification":
        if dataset_name is not None:
            if dataset_name not in DATASET_REGISTRY:
                raise KeyError(f"Unknown dataset '{dataset_name}'")
            spec = DATASET_REGISTRY[dataset_name]
            canonical_names = spec.class_names
            target_str = (
                canonical_names[int(target_answer)]
                if isinstance(target_answer, (int, np.integer))
                else str(target_answer)
            )
            valid_norm = {_normalize_token_str(c) for c in canonical_names}
            parsed_norm = _normalize_token_str(parsed)
            if parsed_norm not in valid_norm:
                return 0.0, parsed, has_rationale
            is_match = parsed_norm == _normalize_token_str(target_str)
            return (1.0 if is_match else 0.0), parsed, has_rationale

        is_match = _normalize_token_str(parsed) == _normalize_token_str(str(target_answer))
        return (1.0 if is_match else 0.0), parsed, has_rationale

    if task_type in ("multi_hop", "edge_explanation"):
        p_norm = parsed.strip().lower()
        t_norm = str(target_answer).strip().lower()
        bool_aliases = {"yes": "true", "1": "true", "connected": "true", "no": "false", "0": "false", "disconnected": "false"}
        if t_norm in ("true", "false"):
            p_norm = bool_aliases.get(p_norm, p_norm)
        is_match = p_norm == t_norm
        return (1.0 if is_match else 0.0), parsed, has_rationale

    raise ValueError(f"Unsupported task_type: '{task_type}'")


def evaluate_spurious_reward_gap(
    rewards_true: Union[np.ndarray, torch.Tensor],
    rewards_perm: Union[np.ndarray, torch.Tensor],
    ks: Sequence[int] = (1, 2, 4, 8, 16),
) -> Dict[str, Any]:
    """Audit R_true - R_perm spurious-reward gap and pass@k curves (Card 1-6)."""
    r_true_arr = rewards_true.detach().cpu().numpy() if isinstance(rewards_true, torch.Tensor) else np.asarray(rewards_true)
    r_perm_arr = rewards_perm.detach().cpu().numpy() if isinstance(rewards_perm, torch.Tensor) else np.asarray(rewards_perm)
    if r_true_arr.ndim == 1:
        r_true_arr = r_true_arr[:, None]
    if r_perm_arr.ndim == 1:
        r_perm_arr = r_perm_arr[:, None]

    mean_true = float(np.mean(r_true_arr))
    mean_perm = float(np.mean(r_perm_arr))
    gap = mean_true - mean_perm
    pass_true = compute_pass_at_k_curve(r_true_arr, ks=ks)
    pass_perm = compute_pass_at_k_curve(r_perm_arr, ks=ks)
    pass_gap = {f"{k}_gap": pass_true[k] - pass_perm[k] for k in pass_true if k in pass_perm}

    return {
        "R_true": mean_true,
        "R_perm": mean_perm,
        "spurious_reward_gap": gap,
        "spurious_retention_ratio": mean_perm / max(mean_true, 1e-12),
        "pass_at_k_true": pass_true,
        "pass_at_k_perm": pass_perm,
        "pass_at_k_gap": pass_gap,
    }


@torch.no_grad()
def evaluate_generative_policy(
    rewards_true: Union[np.ndarray, torch.Tensor],
    mu: torch.Tensor,
    rewards_perm: Optional[Union[np.ndarray, torch.Tensor]] = None,
    z_samples: Optional[torch.Tensor] = None,
    ks: Sequence[int] = (1, 2, 4, 8, 16),
    dataset_name: Optional[str] = None,
    logits: Optional[Union[np.ndarray, torch.Tensor]] = None,
    labels: Optional[Union[np.ndarray, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Full RLVR-Graph evaluation: pass@k, erank, cosine dispersion, spurious gap, and core task metrics."""
    ensure_core_lock()
    r_true_arr = rewards_true.detach().cpu().numpy() if isinstance(rewards_true, torch.Tensor) else np.asarray(rewards_true)
    if r_true_arr.ndim == 1:
        r_true_arr = r_true_arr[:, None]

    pass_true = compute_pass_at_k_curve(r_true_arr, ks=ks)
    token_diag = compute_token_diagnostics(mu, z=z_samples)

    out: Dict[str, Any] = {
        "R_true": float(np.mean(r_true_arr)),
        "pass_at_k": pass_true,
        **token_diag,
    }

    if rewards_perm is not None:
        spurious = evaluate_spurious_reward_gap(r_true_arr, rewards_perm, ks=ks)
        out["R_perm"] = spurious["R_perm"]
        out["spurious_reward_gap"] = spurious["spurious_reward_gap"]
        out["spurious_retention_ratio"] = spurious["spurious_retention_ratio"]
        out["pass_at_k_perm"] = spurious["pass_at_k_perm"]
        out["pass_at_k_gap"] = spurious["pass_at_k_gap"]

    if dataset_name is not None and logits is not None and labels is not None:
        logits_np = logits.detach().cpu().numpy() if isinstance(logits, torch.Tensor) else np.asarray(logits)
        labels_np = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
        out["task_metrics"] = compute_task_metrics(dataset_name, logits_np, labels_np)

    return out


def compute_pass_at_k_capacity_delta(
    model_eval: Dict[str, Any],
    base_eval: Dict[str, Any],
) -> Dict[str, float]:
    """Compare pass@k boundary difference (model - base) across k=1..16 (Card 2-1)."""
    m_curve = model_eval.get("pass_at_k", {})
    b_curve = base_eval.get("pass_at_k", {})
    return {f"delta_{k}": float(m_curve[k] - b_curve[k]) for k in m_curve if k in b_curve}


def record_generative_eval_to_ledger(
    jsonl_path: str,
    dataset: str,
    arm: str,
    seed: int,
    split_id: int,
    eval_summary: Dict[str, Any],
    val_primary_metric: Optional[float],
    trainable_params: int,
    config: Dict[str, Any],
    primary_metric_override: Optional[float] = None,
    metric_name_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate core lock, honor Platonov metric rules, and append record via core.ledger."""
    ensure_core_lock()

    task_metrics = eval_summary.get("task_metrics")
    if task_metrics is not None:
        metric_name = str(task_metrics["metric_name"])
        primary_metric = float(task_metrics["primary_metric"])
    else:
        if dataset in DATASET_REGISTRY and DATASET_REGISTRY[dataset].primary_metric == "roc_auc":
            if metric_name_override != "roc_auc" or primary_metric_override is None:
                raise ValueError(
                    f"Dataset '{dataset}' enforces Platonov primary_metric='roc_auc'; "
                    "pass logits+labels in evaluate_generative_policy or explicit roc_auc."
                )
        metric_name = metric_name_override or "pass@1"
        primary_metric = float(
            primary_metric_override
            if primary_metric_override is not None
            else eval_summary["pass_at_k"].get("pass@1", eval_summary["R_true"])
        )

    record: Dict[str, Any] = {
        "dataset": dataset,
        "arm": arm,
        "seed": int(seed),
        "split_id": int(split_id),
        "metric_name": metric_name,
        "primary_metric": primary_metric,
        "val_primary_metric": (None if val_primary_metric is None else float(val_primary_metric)),
        "trainable_params": int(trainable_params),
        "config": dict(config),
        "generative_eval": {
            "R_true": eval_summary.get("R_true"),
            "R_perm": eval_summary.get("R_perm"),
            "spurious_reward_gap": eval_summary.get("spurious_reward_gap"),
            "pass_at_k": eval_summary.get("pass_at_k"),
            "erank_centered": eval_summary.get("erank_centered"),
            "erank_raw": eval_summary.get("erank_raw"),
            "cosine_dispersion": eval_summary.get("cosine_dispersion"),
        },
    }
    append_locked_record(jsonl_path, record)
    return record


def paired_generative_comparison(
    jsonl_paths: List[str],
    dataset: str,
    arm_b: str,
    arm_a: str,
    n_boot: int = 5000,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """Compute exact seed-paired difference (arm_b - arm_a) from locked JSONL records."""
    ensure_core_lock()
    records = load_jsonl_records(jsonl_paths)
    return paired_arm_comparison(
        records=records,
        dataset=dataset,
        arm_b=arm_b,
        arm_a=arm_a,
        n_boot=n_boot,
        rng_seed=rng_seed,
    )
