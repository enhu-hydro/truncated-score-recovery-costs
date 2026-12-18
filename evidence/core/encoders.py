"""Shared graph encoders, orthogonal spectral bank, and active-parameter optimizer guards."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class EgoSepGCN(nn.Module):
    """Heterophily-safe GCN that separates ego projection from pure neighbor aggregation."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.num_layers = num_layers
        self.dropout = dropout

        self.ego_in = nn.Linear(in_dim, hidden_dim)
        self.nei_in = nn.Linear(in_dim, hidden_dim)
        self.norm_in = nn.LayerNorm(hidden_dim)

        self.ego_layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers - 1)])
        self.nei_layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers - 1)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers - 1)])

    def encode(self, x: torch.Tensor, adj_nei: torch.Tensor) -> torch.Tensor:
        ax = torch.sparse.mm(adj_nei, x)
        h = self.norm_in(F.gelu(self.ego_in(x) + self.nei_in(ax)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        for ego_l, nei_l, ln in zip(self.ego_layers, self.nei_layers, self.norms):
            ah = torch.sparse.mm(adj_nei, h)
            delta = ln(F.gelu(ego_l(h) + nei_l(ah)))
            h = h + F.dropout(delta, p=self.dropout, training=self.training)
        return h

    def forward(self, x: torch.Tensor, adj_nei: torch.Tensor) -> torch.Tensor:
        return self.encode(x, adj_nei)


class OrthogonalSpectralBank:
    """Constructs multi-scale graph bases strictly orthogonal to local representation U on train_idx."""

    def __init__(self, ridge: float = 1e-3, max_hops: int = 4) -> None:
        self.ridge = ridge
        self.max_hops = max_hops
        self.proj_mats: List[torch.Tensor] = []
        self.means: List[torch.Tensor] = []
        self.stds: List[torch.Tensor] = []

    @staticmethod
    def build_raw_spectral_scales(
        x: torch.Tensor,
        adj_nei: torch.Tensor,
        max_hops: int = 4,
    ) -> List[torch.Tensor]:
        """Compute low-pass A^k X and heterophilous high-pass (I - A)^k X scales."""
        scales: List[torch.Tensor] = []
        cur_low = x
        cur_high = x
        for _ in range(1, max_hops + 1):
            cur_low = torch.sparse.mm(adj_nei, cur_low)
            scales.append(cur_low)
            cur_high = cur_high - torch.sparse.mm(adj_nei, cur_high)
            scales.append(cur_high)
        return scales

    @torch.no_grad()
    def fit_transform(
        self,
        u: torch.Tensor,
        x: torch.Tensor,
        adj_nei: torch.Tensor,
        train_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Fit ridge projection P_m strictly on train_idx and return concatenated orthogonal residual V_perp."""
        scales = self.build_raw_spectral_scales(x, adj_nei, max_hops=self.max_hops)
        u_tr = u[train_idx].float()
        # Center U on train_idx so constant offset does not skew residual subspace
        u_mean = u_tr.mean(dim=0, keepdim=True)
        u_c = u - u_mean
        u_tr_c = u_c[train_idx].float()

        gram = u_tr_c.t() @ u_tr_c
        eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
        gram_inv = torch.linalg.solve(gram + self.ridge * eye, u_tr_c.t())

        self.proj_mats = []
        self.means = []
        self.stds = []
        residuals: List[torch.Tensor] = []
        for s_m in scales:
            s_f = s_m.float()
            s_tr = s_f[train_idx]
            s_mean = s_tr.mean(dim=0, keepdim=True)
            s_c = s_f - s_mean
            p_m = gram_inv @ s_c[train_idx]
            v_perp = s_c - u_c.float() @ p_m
            v_tr = v_perp[train_idx]
            v_std = v_tr.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-5)
            v_norm = v_perp / v_std
            self.proj_mats.append(p_m)
            self.means.append(s_mean)
            self.stds.append(v_std)
            residuals.append(v_norm)

        return torch.cat(residuals, dim=1), residuals

    @staticmethod
    def max_train_cosine_leakage(u_tr: torch.Tensor, v_perp_tr: torch.Tensor) -> float:
        """Measure max absolute cosine correlation between centered U_tr columns and V_perp_tr columns."""
        u_c = u_tr.float() - u_tr.float().mean(dim=0, keepdim=True)
        v_c = v_perp_tr.float() - v_perp_tr.float().mean(dim=0, keepdim=True)
        u_norm = u_c / u_c.norm(dim=0, keepdim=True).clamp_min(1e-8)
        v_norm = v_c / v_c.norm(dim=0, keepdim=True).clamp_min(1e-8)
        corr = (u_norm.t() @ v_norm).abs()
        return float(corr.max().item())


def build_active_param_groups(
    module_map: Dict[str, nn.Module],
    active_keys: Iterable[str],
    lr_map: Dict[str, float],
    default_lr: float = 1e-3,
) -> List[Dict]:
    """Freeze all inactive modules and construct optimizer param groups strictly from active_keys."""
    active_set = set(active_keys)
    unknown = active_set - set(module_map.keys())
    if unknown:
        raise KeyError(f"Unknown active module keys: {sorted(unknown)}")

    groups: List[Dict] = []
    seen_ids = set()
    for mod in module_map.values():
        for p in mod.parameters():
            p.requires_grad_(False)
    for name, mod in module_map.items():
        if name in active_set:
            params: List[torch.nn.Parameter] = []
            for p in mod.parameters():
                p.requires_grad_(True)
                if id(p) not in seen_ids:
                    params.append(p)
                    seen_ids.add(id(p))
            if params:
                groups.append({"params": params, "lr": float(lr_map.get(name, default_lr)), "name": name})

    if not groups:
        raise ValueError("build_active_param_groups produced zero active parameter groups.")
    return groups
