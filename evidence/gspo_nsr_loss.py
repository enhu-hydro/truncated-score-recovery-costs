"""Block-normalized GSPO surrogate and Counterfactual Topology-Permutation NSR loss."""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

_PKG_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from stochastic_projector import ensure_core_lock

_VALID_RATIO_MODES = ("gspo", "coord_ppo", "unnormalized_ppo")
_VALID_ABLATION_MODES = ("full", "no_cf", "psr_only", "nsr_only")


def _to_block_and_coord(
    lp: torch.Tensor,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if lp.ndim == 4:
        return lp.sum(dim=(-2, -1)), lp
    if lp.ndim == 2:
        return lp, None
    raise ValueError(f"Expected log_prob shape [B, G, M, d] or [B, G], got {tuple(lp.shape)}")


def compute_importance_ratios(
    log_prob_new: torch.Tensor,
    log_prob_old: torch.Tensor,
    mode: str = "gspo",
    latent_dim: Optional[int] = None,
    log_ratio_clamp: Optional[float] = 30.0,
) -> torch.Tensor:
    """Compute GSPO block-normalized, coordinate-wise, or unnormalized likelihood ratios."""
    if mode not in _VALID_RATIO_MODES:
        raise ValueError(f"Unknown ratio mode '{mode}'. Expected one of {_VALID_RATIO_MODES}")

    block_new, coord_new = _to_block_and_coord(log_prob_new)
    block_old, coord_old = _to_block_and_coord(log_prob_old.detach())

    if mode == "coord_ppo":
        if coord_new is None or coord_old is None:
            raise ValueError("coord_ppo mode requires 4D per-coordinate log_prob [B, G, M, d].")
        diff = coord_new - coord_old
        if log_ratio_clamp is not None:
            diff = diff.clamp(min=-log_ratio_clamp, max=log_ratio_clamp)
        return torch.exp(diff)

    diff_block = block_new - block_old
    if mode == "gspo":
        if coord_new is not None:
            dim_total = coord_new.shape[-2] * coord_new.shape[-1]
        elif latent_dim is not None and latent_dim > 0:
            dim_total = int(latent_dim)
        else:
            raise ValueError("gspo mode with 2D block log_prob requires latent_dim > 0.")
        scaled = diff_block / float(dim_total)
        if log_ratio_clamp is not None:
            scaled = scaled.clamp(min=-log_ratio_clamp, max=log_ratio_clamp)
        return torch.exp(scaled)

    # unnormalized_ppo: full product pi_theta / pi_old (Proposition 3 explosion baseline)
    if log_ratio_clamp is not None:
        diff_block = diff_block.clamp(min=-log_ratio_clamp, max=log_ratio_clamp)
    return torch.exp(diff_block)


def compute_counterfactual_advantages(
    rewards_true: torch.Tensor,
    rewards_cf: Optional[torch.Tensor] = None,
    eta_cf: float = 1.0,
    cf_baseline_mix: float = 0.6,
    wrong_nsr_floor: float = 0.15,
) -> Dict[str, torch.Tensor]:
    """Compute Dr. GRPO (no std divisor) counterfactual-grounded PSR/NSR advantages."""
    if rewards_true.ndim != 2:
        raise ValueError(f"Expected rewards_true [B, G], got {tuple(rewards_true.shape)}")
    if not (0.0 <= cf_baseline_mix <= 1.0):
        raise ValueError(f"cf_baseline_mix must be in [0, 1], got {cf_baseline_mix}")

    r_true = rewards_true.float()
    r_true_mean = r_true.mean(dim=1, keepdim=True)  # [B, 1]

    if rewards_cf is not None:
        r_cf = rewards_cf.float()
        if r_cf.ndim == 2:
            r_cf_mean = r_cf.mean(dim=1, keepdim=True)
        elif r_cf.ndim == 1:
            r_cf_mean = r_cf.unsqueeze(1)
        else:
            raise ValueError(f"Expected rewards_cf [B, G_cf] or [B], got {tuple(r_cf.shape)}")
    else:
        r_cf_mean = torch.zeros_like(r_true_mean)

    # Counterfactual grounding score R_tilde = R_task - eta_cf * R_cf_bar
    grounding_score = r_true - float(eta_cf) * r_cf_mean

    # Unbiased Dr. GRPO centering (zero std divisor) mixed with counterfactual baseline
    mix = float(cf_baseline_mix) if rewards_cf is not None else 0.0
    adv_dr = r_true - r_true_mean
    advantages = (1.0 - mix) * adv_dr + mix * grounding_score

    if wrong_nsr_floor > 0.0:
        is_wrong = (r_true <= 0.5).float()
        advantages = advantages - float(wrong_nsr_floor) * is_wrong

    psr_adv = advantages.clamp_min(0.0)
    nsr_adv = advantages.clamp_max(0.0)
    spurious_gap = (r_true_mean - r_cf_mean).squeeze(1)

    return {
        "advantages": advantages,
        "psr_adv": psr_adv,
        "nsr_adv": nsr_adv,
        "grounding_score": grounding_score,
        "r_true_mean": r_true_mean.squeeze(1),
        "r_cf_mean": r_cf_mean.squeeze(1),
        "spurious_gap": spurious_gap,
    }


def _clipped_surrogate(
    ratios: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute PPO/GSPO clipped surrogate loss and clip fraction uniformly for 2D/4D ratios."""
    adv = advantages
    if ratios.ndim == 4 and adv.ndim == 2:
        adv = adv.unsqueeze(-1).unsqueeze(-1)
    elif ratios.shape != adv.shape:
        raise ValueError(f"Shape mismatch: ratios {tuple(ratios.shape)} vs adv {tuple(adv.shape)}")

    clipped = torch.clamp(ratios, 1.0 - clip_eps, 1.0 + clip_eps)
    surr1 = ratios * adv
    surr2 = clipped * adv
    loss = -torch.minimum(surr1, surr2).mean()
    with torch.no_grad():
        clipped_mask = (ratios - clipped).abs() > 1e-8
        active_mask = (adv.abs() > 1e-12).expand_as(clipped_mask)
        if active_mask.any():
            clip_frac = (clipped_mask & active_mask).float().sum() / active_mask.float().sum()
        else:
            clip_frac = torch.tensor(0.0, device=ratios.device)
    return loss, clip_frac


class GSPONSRLoss(nn.Module):
    """Block-normalized GSPO + Counterfactual Topology-Permutation PSR/NSR objective."""

    def __init__(
        self,
        clip_eps: float = 0.12,
        eta_cf: float = 1.0,
        cf_baseline_mix: float = 0.65,
        lambda_psr: float = 1.0,
        lambda_nsr: float = 1.1,
        lambda_cf_repel: float = 0.45,
        wrong_nsr_floor: float = 0.08,
        entropy_floor: float = 0.25,
        entropy_coef: float = 0.03,
        ratio_mode: str = "gspo",
        ablation_mode: str = "full",
        log_ratio_clamp: Optional[float] = 30.0,
        verify_lock: bool = True,
    ) -> None:
        super().__init__()
        if verify_lock:
            ensure_core_lock()
        if ratio_mode not in _VALID_RATIO_MODES:
            raise ValueError(f"Unsupported ratio_mode: {ratio_mode}")
        if ablation_mode not in _VALID_ABLATION_MODES:
            raise ValueError(f"Unsupported ablation_mode: {ablation_mode}")
        self.clip_eps = float(clip_eps)
        self.eta_cf = float(eta_cf)
        self.cf_baseline_mix = float(cf_baseline_mix)
        self.lambda_psr = float(lambda_psr)
        self.lambda_nsr = float(lambda_nsr)
        self.lambda_cf_repel = float(lambda_cf_repel)
        self.wrong_nsr_floor = float(wrong_nsr_floor)
        self.entropy_floor = float(entropy_floor)
        self.entropy_coef = float(entropy_coef)
        self.ratio_mode = ratio_mode
        self.ablation_mode = ablation_mode
        self.log_ratio_clamp = log_ratio_clamp

    def forward(
        self,
        log_prob_new: torch.Tensor,
        log_prob_old: torch.Tensor,
        rewards_true: torch.Tensor,
        rewards_cf: Optional[torch.Tensor] = None,
        cf_log_prob_new: Optional[torch.Tensor] = None,
        cf_log_prob_old: Optional[torch.Tensor] = None,
        entropy_per_dim: Optional[torch.Tensor] = None,
        latent_dim: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Compute total RLVR loss and detached diagnostic metrics."""
        use_cf = self.ablation_mode != "no_cf"
        ratios = compute_importance_ratios(
            log_prob_new=log_prob_new,
            log_prob_old=log_prob_old,
            mode=self.ratio_mode,
            latent_dim=latent_dim,
            log_ratio_clamp=self.log_ratio_clamp,
        )

        adv_info = compute_counterfactual_advantages(
            rewards_true=rewards_true,
            rewards_cf=rewards_cf if use_cf else None,
            eta_cf=self.eta_cf,
            cf_baseline_mix=self.cf_baseline_mix if use_cf else 0.0,
            wrong_nsr_floor=self.wrong_nsr_floor,
        )
        psr_adv = adv_info["psr_adv"]
        nsr_adv = adv_info["nsr_adv"]

        zero = torch.zeros((), device=log_prob_new.device, dtype=log_prob_new.dtype)
        loss_psr, clip_psr = (
            _clipped_surrogate(ratios, psr_adv, self.clip_eps)
            if self.ablation_mode != "nsr_only"
            else (zero, zero)
        )
        loss_nsr, clip_nsr = (
            _clipped_surrogate(ratios, nsr_adv, self.clip_eps)
            if self.ablation_mode != "psr_only"
            else (zero, zero)
        )

        # Direct counterfactual negative reinforcement on topology-permuted rollouts (Theorem 2)
        loss_cf_repel = zero
        if (
            use_cf
            and self.ablation_mode != "psr_only"
            and self.lambda_cf_repel > 0.0
            and cf_log_prob_new is not None
            and cf_log_prob_old is not None
            and rewards_cf is not None
        ):
            r_cf_tensor = rewards_cf.float()
            if r_cf_tensor.ndim == 1:
                r_cf_tensor = r_cf_tensor.unsqueeze(1)
            cf_ratios = compute_importance_ratios(
                log_prob_new=cf_log_prob_new,
                log_prob_old=cf_log_prob_old,
                mode=self.ratio_mode,
                latent_dim=latent_dim,
                log_ratio_clamp=self.log_ratio_clamp,
            )
            cf_neg_adv = -self.eta_cf * r_cf_tensor
            loss_cf_repel, _ = _clipped_surrogate(cf_ratios, cf_neg_adv, self.clip_eps)

        # Entropy-floor hinge regularization (Card 1-5: prevent entropy exhaustion)
        loss_entropy = zero
        mean_ent = 0.0
        if entropy_per_dim is not None:
            mean_ent = float(entropy_per_dim.detach().mean().item())
            if self.entropy_coef > 0.0:
                deficit = (self.entropy_floor - entropy_per_dim).clamp_min(0.0)
                loss_entropy = self.entropy_coef * (deficit * deficit).mean()

        loss_total = (
            self.lambda_psr * loss_psr
            + self.lambda_nsr * loss_nsr
            + self.lambda_cf_repel * loss_cf_repel
            + loss_entropy
        )

        with torch.no_grad():
            r_det = ratios.detach().float()
            r_mean = float(r_det.mean().item())
            r_var = float(r_det.var(unbiased=False).item()) if r_det.numel() > 1 else 0.0
            r_max = float(r_det.max().item())
            _, clip_all = _clipped_surrogate(ratios, adv_info["advantages"], self.clip_eps)
            diagnostics: Dict[str, Any] = {
                "loss_total": float(loss_total.item()),
                "loss_psr": float(loss_psr.item()),
                "loss_nsr": float(loss_nsr.item()),
                "loss_cf_repel": float(loss_cf_repel.item()),
                "loss_entropy": float(loss_entropy.item()),
                "ratio_mean": r_mean,
                "ratio_var": r_var,
                "ratio_max": r_max,
                "clip_frac": float(clip_all.item()),
                "clip_frac_psr": float(clip_psr.item()),
                "clip_frac_nsr": float(clip_nsr.item()),
                "mean_r_true": float(adv_info["r_true_mean"].mean().item()),
                "mean_r_cf": float(adv_info["r_cf_mean"].mean().item()),
                "spurious_gap": float(adv_info["spurious_gap"].mean().item()),
                "mean_entropy_per_dim": mean_ent,
                "psr_frac": float((psr_adv > 0.0).float().mean().item()),
                "nsr_frac": float((nsr_adv < 0.0).float().mean().item()),
            }

        return loss_total, diagnostics
