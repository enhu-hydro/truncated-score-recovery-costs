"""Factored continuous Gaussian graph-token policy and Token-Collapse diagnostics."""

from __future__ import annotations

import math
import os
import sys
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

_PKG_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from core.encoders import EgoSepGCN
from core.ledger import verify_core_lock

_LOG_2PI = math.log(2.0 * math.pi)
_CORE_LOCK_VERIFIED = False


def ensure_core_lock(force: bool = False) -> Dict[str, str]:
    """Verify read-only core/specs/tests SHA-256 lock via core.ledger.verify_core_lock()."""
    global _CORE_LOCK_VERIFIED
    if force or not _CORE_LOCK_VERIFIED:
        manifest = verify_core_lock()
        _CORE_LOCK_VERIFIED = True
        return manifest
    return {}


class StochasticGraphProjector(nn.Module):
    """Factored Gaussian continuous graph-token policy pi_theta(Z | h_v) = N(mu, diag(sigma^2))."""

    def __init__(
        self,
        in_dim: int,
        num_tokens: int = 8,
        token_dim: int = 64,
        hidden_dim: int = 128,
        init_log_std: float = -0.5,
        min_log_std: float = -4.5,
        max_log_std: float = 1.5,
        verify_lock: bool = True,
    ) -> None:
        super().__init__()
        if verify_lock:
            ensure_core_lock()
        if num_tokens < 1 or token_dim < 1:
            raise ValueError(f"num_tokens and token_dim must be >= 1, got ({num_tokens}, {token_dim})")
        if min_log_std >= max_log_std:
            raise ValueError(f"min_log_std ({min_log_std}) must be < max_log_std ({max_log_std})")

        self.in_dim = int(in_dim)
        self.num_tokens = int(num_tokens)
        self.token_dim = int(token_dim)
        self.latent_dim = self.num_tokens * self.token_dim
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)

        self.in_norm = nn.LayerNorm(self.in_dim)
        self.trunk = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(hidden_dim, self.latent_dim)
        self.log_std_head = nn.Linear(hidden_dim, self.latent_dim)

        nn.init.orthogonal_(self.mu_head.weight, gain=1.0)
        nn.init.zeros_(self.mu_head.bias)
        nn.init.normal_(self.log_std_head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.log_std_head.bias, float(init_log_std))

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map structural representations h [B, in_dim] to (mu, std, log_std) of shape [B, M, d]."""
        if h.ndim != 2 or h.shape[1] != self.in_dim:
            raise ValueError(f"Expected h of shape [B, {self.in_dim}], got {tuple(h.shape)}")
        feat = self.trunk(self.in_norm(h))
        batch_size = h.shape[0]
        mu = self.mu_head(feat).view(batch_size, self.num_tokens, self.token_dim)
        log_std = self.log_std_head(feat).view(batch_size, self.num_tokens, self.token_dim)
        log_std = log_std.clamp(min=self.min_log_std, max=self.max_log_std)
        std = torch.exp(log_std)
        return mu, std, log_std

    @staticmethod
    def sample_rollouts(
        mu: torch.Tensor,
        std: torch.Tensor,
        num_samples: int = 4,
        reparameterize: bool = False,
    ) -> torch.Tensor:
        """Sample G rollouts Z ~ N(mu, diag(std^2)) returning shape [B, G, M, d]."""
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")
        eps = torch.randn(
            (mu.shape[0], num_samples, mu.shape[1], mu.shape[2]),
            device=mu.device,
            dtype=mu.dtype,
        )
        z = mu.unsqueeze(1) + std.unsqueeze(1) * eps
        return z if reparameterize else z.detach()

    @staticmethod
    def _align_distribution_shape(
        z: torch.Tensor,
        mu: torch.Tensor,
        std: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if z.ndim == 4:
            # z: [B, G, M, d], mu/std: [B, M, d] -> [B, 1, M, d]
            return mu.unsqueeze(1), std.unsqueeze(1)
        if z.ndim == 3:
            return mu, std
        raise ValueError(f"Expected z of shape [B, G, M, d] or [B, M, d], got {tuple(z.shape)}")

    @classmethod
    def coord_log_prob(
        cls,
        z: torch.Tensor,
        mu: torch.Tensor,
        std: torch.Tensor,
    ) -> torch.Tensor:
        """Exact coordinate-wise Gaussian log-density log pi(Z_{m,j} | h_v)."""
        mu_a, std_a = cls._align_distribution_shape(z, mu, std)
        std_safe = std_a.clamp_min(1e-8)
        z_norm = (z - mu_a) / std_safe
        return -0.5 * (_LOG_2PI + 2.0 * torch.log(std_safe) + z_norm * z_norm)

    @classmethod
    def block_log_prob(
        cls,
        z: torch.Tensor,
        mu: torch.Tensor,
        std: torch.Tensor,
    ) -> torch.Tensor:
        """Exact block log-density sum_{m,j} log pi(Z_{m,j} | h_v), shape [B, G] or [B]."""
        return cls.coord_log_prob(z, mu, std).sum(dim=(-2, -1))

    @staticmethod
    def analytic_entropy(
        std: torch.Tensor,
        normalize_by_dim: bool = False,
    ) -> torch.Tensor:
        """Exact closed-form differential entropy H(pi(. | h_v)) per node [B]."""
        std_safe = std.clamp_min(1e-8)
        per_coord = 0.5 * (1.0 + _LOG_2PI + 2.0 * torch.log(std_safe))
        if normalize_by_dim:
            return per_coord.mean(dim=(-2, -1))
        return per_coord.sum(dim=(-2, -1))

    @staticmethod
    def kl_divergence(
        mu_p: torch.Tensor,
        std_p: torch.Tensor,
        mu_q: torch.Tensor,
        std_q: torch.Tensor,
        normalize_by_dim: bool = False,
    ) -> torch.Tensor:
        """Exact closed-form KL(N(mu_p, std_p^2) || N(mu_q, std_q^2)) per node [B]."""
        sp = std_p.clamp_min(1e-8)
        sq = std_q.clamp_min(1e-8)
        var_ratio = (sp * sp) / (sq * sq)
        mean_diff = ((mu_p - mu_q) ** 2) / (sq * sq)
        coord_kl = 0.5 * (var_ratio + mean_diff - 1.0 + 2.0 * (torch.log(sq) - torch.log(sp)))
        if normalize_by_dim:
            return coord_kl.mean(dim=(-2, -1))
        return coord_kl.sum(dim=(-2, -1))


class GraphLatentPolicy(nn.Module):
    """End-to-end structural encoder (core EgoSepGCN) + continuous Gaussian graph-token policy."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        gcn_layers: int = 2,
        dropout: float = 0.1,
        num_tokens: int = 8,
        token_dim: int = 64,
        proj_hidden_dim: int = 128,
        init_log_std: float = -0.5,
        min_log_std: float = -4.5,
        max_log_std: float = 1.5,
        verify_lock: bool = True,
    ) -> None:
        super().__init__()
        if verify_lock:
            ensure_core_lock()
        self.encoder = EgoSepGCN(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_layers=gcn_layers,
            dropout=dropout,
        )
        self.projector = StochasticGraphProjector(
            in_dim=hidden_dim,
            num_tokens=num_tokens,
            token_dim=token_dim,
            hidden_dim=proj_hidden_dim,
            init_log_std=init_log_std,
            min_log_std=min_log_std,
            max_log_std=max_log_std,
            verify_lock=False,
        )

    def encode_nodes(
        self,
        x: torch.Tensor,
        adj_nei: torch.Tensor,
        node_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.encoder(x, adj_nei)
        return h[node_idx] if node_idx is not None else h

    def forward(
        self,
        x: torch.Tensor,
        adj_nei: torch.Tensor,
        node_idx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encode_nodes(x, adj_nei, node_idx=node_idx)
        mu, std, log_std = self.projector(h)
        return mu, std, log_std, h


def _reduce_batch_tokens(tokens: torch.Tensor) -> torch.Tensor:
    if tokens.ndim == 3:
        return tokens.mean(dim=1)
    if tokens.ndim == 2:
        return tokens
    raise ValueError(f"Expected 2D [B, d] or 3D [B, M, d] tokens, got {tuple(tokens.shape)}")


@torch.no_grad()
def effective_rank(
    tokens: torch.Tensor,
    center: bool = True,
    eps: float = 1e-12,
) -> float:
    """Compute effective rank exp(-sum p_i log p_i) on batch token means."""
    mat = _reduce_batch_tokens(tokens).detach().to(torch.float64)
    if mat.shape[0] == 0:
        return 0.0
    if center:
        mat = mat - mat.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(mat)
    total = float(sv.sum().item())
    if total <= eps:
        return 0.0
    probs = sv / total
    probs = probs[probs > eps]
    entropy = -(probs * torch.log(probs)).sum()
    return float(torch.exp(entropy).item())


@torch.no_grad()
def inter_node_cosine_dispersion(
    tokens: torch.Tensor,
    eps: float = 1e-8,
    max_nodes: int = 2048,
) -> Tuple[float, float]:
    """Return (cosine_dispersion = 1 - E_{u != v}[cos], mean_cosine_sim)."""
    mat = _reduce_batch_tokens(tokens).detach().to(torch.float64)
    n = mat.shape[0]
    if n < 2:
        return 0.0, 1.0
    if n > max_nodes:
        idx = torch.linspace(0, n - 1, steps=max_nodes, device=mat.device).long()
        mat = mat[idx]
        n = mat.shape[0]
    norms = mat.norm(dim=1, keepdim=True).clamp_min(eps)
    unit = mat / norms
    sim_mat = unit @ unit.t()
    off_diag_sum = float(sim_mat.sum().item() - sim_mat.diag().sum().item())
    mean_cos = off_diag_sum / float(n * (n - 1))
    return float(1.0 - mean_cos), float(mean_cos)


@torch.no_grad()
def compute_token_diagnostics(
    mu: torch.Tensor,
    z: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Compute comprehensive Token-Collapse diagnostics on batch soft-token means."""
    if mu.ndim != 3:
        raise ValueError(f"Expected mu of shape [B, M, d], got {tuple(mu.shape)}")
    batch_size = mu.shape[0]
    bar_mu = mu.detach().mean(dim=1).to(torch.float64)
    centered = bar_mu - bar_mu.mean(dim=0, keepdim=True)
    raw_energy = float((bar_mu * bar_mu).sum().item())
    centered_energy = float((centered * centered).sum().item())
    disp, mean_cos = inter_node_cosine_dispersion(mu)

    out: Dict[str, float] = {
        "erank_centered": effective_rank(mu, center=True, eps=eps),
        "erank_raw": effective_rank(mu, center=False, eps=eps),
        "erank_flat_centered": effective_rank(mu.reshape(batch_size, -1), center=True, eps=eps),
        "cosine_dispersion": disp,
        "mean_cosine_sim": mean_cos,
        "centered_energy_ratio": centered_energy / (raw_energy + eps),
        "token_mean_norm": float(bar_mu.norm(dim=1).mean().item()) if batch_size > 0 else 0.0,
        "batch_token_std": float(bar_mu.std(dim=0, unbiased=False).mean().item()) if batch_size > 1 else 0.0,
    }
    if z is not None:
        z_eval = z[:, 0, :, :] if z.ndim == 4 else z
        out["erank_sampled_centered"] = effective_rank(z_eval, center=True, eps=eps)
    return out
