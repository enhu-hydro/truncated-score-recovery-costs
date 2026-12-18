#!/usr/bin/env python3
"""Prospective Direct-vs-Learned Anchor Routing Pilot & Confirmation Runner (v17, Paper 3: RLVR-Graph).

Implements the pre-registered comparison protocol on a shared frozen candidate scorer
(CandidateLabelScorer v2_aligned_pos_ids) and split-isolated basis bank:
  1. raw_probe                   : Frozen EgoSepGCN linear probe predictions (no LLM call)
  2. direct_hard_anchor          : One-hot argmax(p_v) on class anchors [:C], residual [C:] == 0
  3. direct_soft_t{0.5,1.0,2.0}  : Temperature-scaled normalized p_v^(1/T) on [:C], residual [C:] == 0
  4. direct_val_best             : Validation-selected single best static baseline from {Hard, Soft(T)}
  5. learned_same_input_c_anchors: GSPO 6+0 (1,920Q) taking same C-dim p_v, C-dim Gaussian action space
                                   (log-ratio & softmax strictly over C dims), zero-padded to [C:] == 0
  6. learned_full_hv_all_anchors : Paper-recommended GSPO 6+0 (1,920Q) taking 64-dim h_v over all d_lat anchors
  7. shared_const_6p0            : Query-matched (1,920Q) shared constant prompt control (fed h_train_mean)
  Optional cross-ablations (--include-cross-ablations):
     - learned_post_all_anchors  : C-dim p_v input + all d_lat anchors
     - learned_hv_c_anchors      : 64-dim h_v input + strictly C class anchors
  Optional backprop baseline (--include-direct-ce):
     - direct_ce                 : Scorer-aligned Direct CE (320 Fwd / 320 Bwd, wd=1e-4)

Design invariants (fail-closed):
  - map_weights_to_llm_embeds takes ALREADY-NORMALIZED weights [N, d_lat] (NO softmax) and applies
    exact Eq. (5) post-blend LayerNorm(llm_hidden) * embed_rms.
  - Strictly separates split_id (data/probe/basis provenance) from independent train_seed (policy init/rollouts).
  - Saves per-node float32 candidate class scores for every arm + runs adaptive FP32 bs=1 reference audit
    (expanding to 100% of test nodes whenever BF16 vs FP32 flips primary ranking between full learned & direct_val_best).
  - Logs all three cost scopes: shared setup, policy training (Fwd/Bwd/sec/VRAM), and deployment latency/throughput.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore", message=".*past_key_values.*")
warnings.filterwarnings("ignore", message=".*torch_dtype.*")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SIBLING_PKG = os.path.join(os.path.dirname(_THIS_DIR), "paper3_rlvr_graph_r6")
PKG_ROOT = _THIS_DIR if os.path.isdir(os.path.join(_THIS_DIR, "core")) else _SIBLING_PKG
for _p in (_THIS_DIR, PKG_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.data_loader import GraphBundle, inspect_split_mask_hashes, load_local_npz
from core.encoders import build_active_param_groups
from core.ledger import (
    compute_data_file_sha256,
    compute_model_identity_sha256,
    compute_sha256,
    make_protocol_fingerprint,
    write_json_atomic,
)
from core import llm_scoring as _llm_scoring_mod
from core.llm_scoring import CandidateLabelScorer, PreTokenizedPrompts

_ORIG_SLICE_REPEAT_KV = _llm_scoring_mod._slice_repeat_kv_cache


def _slice_repeat_kv_cache_compat(pkv: Any, start: int, end: int, repeats: int) -> Any:
    """Transformers v5 DynamicCache-compatible slice+repeat keeping autograd intact and sealed core untouched."""
    if hasattr(pkv, "layers") and not hasattr(pkv, "to_legacy_cache"):
        out = type(pkv)()
        for layer_idx, layer in enumerate(pkv.layers):
            ks = layer.keys[start:end].repeat_interleave(repeats, dim=0)
            vs = layer.values[start:end].repeat_interleave(repeats, dim=0)
            out.update(ks, vs, layer_idx)
        return out
    return _ORIG_SLICE_REPEAT_KV(pkv, start, end, repeats)


_llm_scoring_mod._slice_repeat_kv_cache = _slice_repeat_kv_cache_compat
from core.metrics import BestValTracker, compute_task_metrics
from core.protocol import DATASET_REGISTRY
from gspo_nsr_loss import GSPONSRLoss
from run_rlvr_gpu import LatentSoftTokenAgent, _build_node_prompts
from run_rlvr_rev_gpu import _build_per_split_basis, _stratified_sub
from run_rlvr_v14_rebuttal_gpu import (
    _load_llm,
    _make_scorer_fn,
    _train_frozen_encoder_and_probe,
)
from run_rlvr_v15_micro_gpu import _collect_model_file_provenance
from stochastic_projector import StochasticGraphProjector

TEMP_GRID_DEFAULT: Tuple[float, ...] = (0.5, 1.0, 2.0)
STATIC_TIE_BREAK_ORDER: Tuple[str, ...] = (
    "direct_hard_anchor",
    "direct_soft_t1.0",
    "direct_soft_t0.5",
    "direct_soft_t2.0",
)


def _tensor_sha256_f32(t: torch.Tensor) -> str:
    arr = t.detach().float().cpu().contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _cell_arm_seed(split_id: int, train_seed: int, arm_name: str, offset: int = 0) -> int:
    """Deterministic, collision-resistant independent seed per (split_id, train_seed, arm_name, offset)."""
    payload = f"v17_dvl|s={int(split_id)}|ts={int(train_seed)}|arm={arm_name}|off={int(offset)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _make_generator(seed: int, device: torch.device) -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    return g


def map_weights_to_llm_embeds(
    weights: torch.Tensor,
    basis_bank: torch.Tensor,
    embed_rms: torch.Tensor | float,
    *,
    tol_sum: float = 1e-4,
) -> torch.Tensor:
    """Blend basis_bank [d_lat, P, d_emb] with ALREADY-NORMALIZED weights [N, d_lat] (NO softmax).

    Applies the exact same post-blend LayerNorm over d_emb and embed_rms scaling as Eq. (5) /
    LatentSoftTokenAgent.map_to_llm_embeds, while preserving exact one-hot and zero-residual semantics.
    """
    if weights.ndim != 2:
        raise ValueError(f"Expected 2D weights [N, d_lat], got shape {tuple(weights.shape)}")
    if basis_bank.ndim != 3:
        raise ValueError(f"Expected 3D basis_bank [d_lat, P, d_emb], got shape {tuple(basis_bank.shape)}")
    d_lat, _, llm_hidden = [int(x) for x in basis_bank.shape]
    if int(weights.shape[1]) != d_lat:
        raise ValueError(f"Weight dim {int(weights.shape[1])} != basis_bank d_lat {d_lat}")
    if not bool(torch.isfinite(weights).all().item()):
        raise ValueError("Non-finite values in pre-normalized weights")
    if float(weights.min().item()) < -1e-6:
        raise ValueError(f"Negative weight encountered: min={float(weights.min().item())}")
    row_sums = weights.float().sum(dim=-1)
    max_sum_err = float((row_sums - 1.0).abs().max().item()) if int(row_sums.numel()) > 0 else 0.0
    if max_sum_err > tol_sum:
        raise ValueError(f"Pre-normalized weights do not sum to 1 (max_err={max_sum_err:.6g})")

    out = torch.einsum("nd,dmk->nmk", weights.to(dtype=basis_bank.dtype), basis_bank)
    rms_val = embed_rms if isinstance(embed_rms, torch.Tensor) else torch.tensor(float(embed_rms), device=out.device, dtype=out.dtype)
    return F.layer_norm(out, (llm_hidden,)) * rms_val.to(device=out.device, dtype=out.dtype)


def build_hard_anchor_weights(probe_probs: torch.Tensor, d_lat: int) -> torch.Tensor:
    """Build exact one-hot weights [N, d_lat] over class anchors [:C] with residual [C:] strictly 0."""
    n, num_classes = [int(x) for x in probe_probs.shape]
    if d_lat < num_classes:
        raise ValueError(f"d_lat={d_lat} < num_classes={num_classes}")
    pred_cls = torch.argmax(probe_probs, dim=-1)  # deterministic smallest-index tie-break
    w = torch.zeros((n, d_lat), dtype=torch.float32, device=probe_probs.device)
    w.scatter_(1, pred_cls.unsqueeze(1), 1.0)
    return w


def build_soft_anchor_weights(probe_probs: torch.Tensor, d_lat: int, temperature: float = 1.0) -> torch.Tensor:
    """Build temperature-scaled normalized posterior weights [N, d_lat] on [:C] with residual [C:] strictly 0."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite > 0, got {temperature}")
    n, num_classes = [int(x) for x in probe_probs.shape]
    if d_lat < num_classes:
        raise ValueError(f"d_lat={d_lat} < num_classes={num_classes}")
    p_safe = probe_probs.float().clamp_min(1e-12)
    scaled = p_safe.pow(1.0 / float(temperature))
    w_cls = scaled / scaled.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    w = torch.zeros((n, d_lat), dtype=torch.float32, device=probe_probs.device)
    w[:, :num_classes] = w_cls
    return w


class RestrictedAnchorSoftTokenAgent(nn.Module):
    """Stochastic routing policy restricted strictly to the first active_dim (C) class anchors.

    Samples, computes Gaussian log-ratios, and normalizes softmax weights STRICTLY over the C active
    dimensions (zero inactive tail dimensions in log-ratio or entropy), then zero-pads residual [C:]
    dimensions to exact 0.0 before passing into map_weights_to_llm_embeds (Eq. 5).
    """

    def __init__(
        self,
        basis_bank: torch.Tensor,
        embed_rms: float,
        in_dim: int,
        active_dim: int,
        hidden_dim: int = 64,
        init_log_std: float = -0.10,
        use_in_norm: bool = True,
    ) -> None:
        super().__init__()
        d_lat, phrase_tokens, llm_hidden = [int(x) for x in basis_bank.shape]
        if active_dim <= 0 or active_dim > d_lat:
            raise ValueError(f"active_dim={active_dim} must satisfy 1 <= active_dim <= d_lat={d_lat}")
        self.num_tokens = 1
        self.phrase_tokens = phrase_tokens
        self.d_lat = d_lat
        self.active_dim = int(active_dim)
        self.token_dim = int(active_dim)  # exact action dimension for log-ratio & entropy
        self.llm_hidden = llm_hidden
        self.register_buffer("basis_bank", basis_bank.detach().clone())
        self.register_buffer("embed_rms", torch.tensor(float(embed_rms), dtype=torch.float32))
        self.projector = StochasticGraphProjector(
            in_dim=int(in_dim),
            num_tokens=1,
            token_dim=int(active_dim),
            hidden_dim=int(hidden_dim),
            init_log_std=float(init_log_std),
            min_log_std=-4.0,
            max_log_std=1.5,
            verify_lock=False,
        )
        if not use_in_norm:
            self.projector.in_norm = nn.Identity()

    def encode_params(self, h_feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.projector(h_feats)

    def weights_from_z(self, z_active: torch.Tensor) -> torch.Tensor:
        """Convert C-dim latent action z_active [..., active_dim] to zero-padded [N_flat, d_lat] weights."""
        zf = z_active.reshape(-1, self.active_dim)
        w_active = F.softmax(zf, dim=-1)
        if self.active_dim == self.d_lat:
            return w_active
        pad = torch.zeros(
            (int(zf.shape[0]), self.d_lat - self.active_dim),
            dtype=w_active.dtype,
            device=w_active.device,
        )
        return torch.cat([w_active, pad], dim=-1)

    def map_to_llm_embeds(self, z_active: torch.Tensor) -> torch.Tensor:
        w_full = self.weights_from_z(z_active)
        return map_weights_to_llm_embeds(w_full, self.basis_bank, self.embed_rms)


def _compute_embed_dispersion(embeds: torch.Tensor) -> float:
    """Mean pairwise cosine distance 1 - cos(e_i, e_j) across nodes for [N, P, d_emb] soft prompts."""
    flat = embeds.detach().float().reshape(int(embeds.shape[0]), -1)
    n = int(flat.shape[0])
    if n <= 1:
        return 0.0
    normed = F.normalize(flat, dim=-1)
    sim = normed @ normed.T
    off_sum = float(sim.sum().item() - sim.diagonal().sum().item())
    mean_off = off_sum / float(n * (n - 1))
    return float(1.0 - mean_off)


@torch.no_grad()
def _score_nodes_fp32_unpadded(
    llm_fp32: nn.Module,
    embed_layer_fp32: nn.Module,
    scorer: CandidateLabelScorer,
    ptok: PreTokenizedPrompts,
    node_idx: torch.Tensor,
    soft_tokens: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Unpadded batch_size=1 FP32 reference candidate scoring for exact precision verification."""
    out_rows = []
    for i in range(int(node_idx.numel())):
        nb_1 = node_idx[i : i + 1]
        st_1 = soft_tokens[i : i + 1].to(device=device, dtype=torch.float32)
        emb_1, mask_1 = ptok.build_left_padded_inputs(embed_layer_fp32, nb_1, soft_tokens=st_1, device=device)
        sc_1, _ = scorer.score_batch(llm_fp32, emb_1, mask_1, kv_chunk_rows=1, need_hidden=False)
        out_rows.append(sc_1.float().cpu())
    return torch.cat(out_rows, dim=0)


@torch.no_grad()
def _score_and_measure_deploy_cost(
    score_nodes_fn,
    test_eval_idx: torch.Tensor,
    soft_tokens_test: torch.Tensor,
    device: torch.device,
    n_single: int = 8,
    make_single_soft_fn=None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Score full test set ONCE while measuring batched throughput and single-node (scorer & E2E) latency (ms)."""
    n_test = int(test_eval_idx.numel())
    k_s = min(int(n_single), n_test)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    sc_test_np = score_nodes_fn(test_eval_idx, soft_tokens_test).float().cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    batch_s = max(1e-6, time.perf_counter() - t1)

    t0 = time.perf_counter()
    for i in range(k_s):
        _ = score_nodes_fn(test_eval_idx[i : i + 1], soft_tokens_test[i : i + 1])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    single_ms = ((time.perf_counter() - t0) / max(1, k_s)) * 1000.0

    route_only_ms = 0.0
    e2e_single_ms = single_ms
    if make_single_soft_fn is not None and k_s > 0:
        tr0 = time.perf_counter()
        for i in range(k_s):
            _ = make_single_soft_fn(test_eval_idx[i : i + 1])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        route_only_ms = ((time.perf_counter() - tr0) / max(1, k_s)) * 1000.0

        te0 = time.perf_counter()
        for i in range(k_s):
            nb_1 = test_eval_idx[i : i + 1]
            st_1 = make_single_soft_fn(nb_1)
            _ = score_nodes_fn(nb_1, st_1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        e2e_single_ms = ((time.perf_counter() - te0) / max(1, k_s)) * 1000.0

    return sc_test_np, {
        "deploy_single_node_ms": float(single_ms),
        "deploy_route_only_single_node_ms": float(route_only_ms),
        "deploy_e2e_single_node_ms": float(e2e_single_ms),
        "deploy_batch_sec": float(batch_s),
        "deploy_batch_nodes_per_sec": float(n_test / batch_s),
    }


def _select_stratified_local_positions(labels: np.ndarray, max_n: int, seed: int) -> np.ndarray:
    """Deterministic class-stratified local position selector for FP32 audit (balanced across all present classes)."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    n_total = int(y.shape[0])
    if max_n <= 0 or max_n >= n_total:
        return np.arange(n_total, dtype=np.int64)
    rng = np.random.RandomState(int(seed))
    classes = sorted(int(c) for c in np.unique(y).tolist())
    pools: Dict[int, List[int]] = {}
    for c in classes:
        idxs = np.where(y == c)[0].astype(np.int64)
        perm = rng.permutation(idxs)
        pools[c] = perm.tolist()

    chosen: List[int] = []
    # Round-robin across classes guarantees balanced coverage (every class >= 1 when max_n >= n_classes)
    while len(chosen) < int(max_n):
        progressed = False
        for c in classes:
            if pools[c] and len(chosen) < int(max_n):
                chosen.append(pools[c].pop(0))
                progressed = True
        if not progressed:
            break
    chosen.sort()
    return np.asarray(chosen, dtype=np.int64)


def _check_fp32_expand_trigger(
    bf16_aud_m: Dict[str, float],
    fp32_aud_m: Dict[str, float],
    threshold: float = 0.02,
) -> Tuple[bool, List[str]]:
    """Fail-closed FP32 full-test expansion trigger across BOTH full & same-input arms (sign flip OR +delta cross)."""
    reasons: List[str] = []
    for short_tag, arm_key in (
        ("full", "learned_full_hv_all_anchors"),
        ("same", "learned_same_input_c_anchors"),
    ):
        if arm_key not in bf16_aud_m or arm_key not in fp32_aud_m:
            continue
        if "direct_val_best" not in bf16_aud_m or "direct_val_best" not in fp32_aud_m:
            continue
        d_b16 = float(bf16_aud_m[arm_key]) - float(bf16_aud_m["direct_val_best"])
        d_f32 = float(fp32_aud_m[arm_key]) - float(fp32_aud_m["direct_val_best"])
        if (d_b16 > 0.0 and d_f32 < 0.0) or (d_b16 < 0.0 and d_f32 > 0.0):
            reasons.append(f"sign_flip_{short_tag}_vs_direct")
        thr = float(threshold)
        if (d_b16 >= thr and d_f32 < thr) or (d_b16 < thr and d_f32 >= thr):
            reasons.append(f"threshold_{thr:.2f}_cross_{short_tag}_vs_direct")
    return (len(reasons) > 0), reasons


def _expected_arms_for_config(
    temp_grid: Sequence[float],
    include_cross_ablations: bool = False,
    include_direct_ce: bool = False,
) -> List[str]:
    arms = ["raw_probe", "direct_hard_anchor"]
    for t_val in temp_grid:
        name = f"direct_soft_t{float(t_val):.1f}"
        if name not in arms:
            arms.append(name)
    arms.extend([
        "direct_val_best",
        "learned_same_input_c_anchors",
        "learned_full_hv_all_anchors",
        "shared_const_6p0",
    ])
    if include_cross_ablations:
        arms.extend(["learned_post_all_anchors", "learned_hv_c_anchors"])
    if include_direct_ce:
        arms.append("direct_ce")
    return arms


def _inspect_existing_ledger_cells(ledger_path: str) -> Dict[Tuple[str, str, int, int], Dict[str, Any]]:
    """Parse existing JSONL ledger into per-cell raw arm records; fail closed on duplicate (cell, arm)."""
    cells: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
    if not os.path.isfile(ledger_path):
        return cells
    with open(ledger_path, "r", encoding="utf-8") as fh:
        for line_no, ln in enumerate(fh, start=1):
            ln = ln.strip()
            if not ln:
                continue
            rec = json.loads(ln)
            cfg = rec["config"]
            raw_sid = rec.get("split_id")
            raw_ts = cfg.get("train_seed")
            if type(raw_sid) is not int or type(raw_ts) is not int:
                raise RuntimeError(
                    f"Fail-closed resume guard: non-integer split_id/train_seed at line {line_no}: "
                    f"split_id={raw_sid!r}, train_seed={raw_ts!r}"
                )
            ckey = (str(cfg["model_tag"]), str(rec["dataset"]), raw_sid, raw_ts)
            arm = str(rec["arm"])
            entry = cells.setdefault(
                ckey,
                {
                    "arms": set(),
                    "rows": {},
                },
            )
            if arm in entry["arms"]:
                raise RuntimeError(f"Duplicate ledger entry for cell={ckey} arm={arm} at line {line_no}")
            entry["arms"].add(arm)
            entry["rows"][arm] = rec
    return cells


def _is_hex64(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(ch in "0123456789abcdefABCDEF" for ch in val)


def _check_cell_resume_state(
    cell_key: Tuple[str, str, int, int],
    expected_arms: Sequence[str],
    existing_cells: Dict[Tuple[str, str, int, int], Dict[str, Any]],
    npz_path: str,
    ckpt_path: str,
    expected_fp: Optional[str] = None,
    expected_pre_checks: Optional[Dict[str, Any]] = None,
) -> str:
    """Return 'skip' if cell is 100% complete & hash-verified across every arm row, 'run' if untouched, or raise RuntimeError."""
    exp_set = set(expected_arms)
    if cell_key not in existing_cells:
        if os.path.isfile(npz_path):
            raise RuntimeError(f"Fail-closed resume guard: orphaned .npz exists without ledger rows: {npz_path}")
        if os.path.isfile(ckpt_path):
            raise RuntimeError(f"Fail-closed resume guard: orphaned .pt checkpoint exists without ledger rows: {ckpt_path}")
        return "run"

    if expected_fp is None and expected_pre_checks is None:
        raise RuntimeError(
            f"Fail-closed resume guard: refusing to skip existing cell {cell_key} without expected_fp or expected_pre_checks"
        )

    info = existing_cells[cell_key]
    if info["arms"] != exp_set:
        missing = sorted(exp_set - info["arms"])
        extra = sorted(info["arms"] - exp_set)
        raise RuntimeError(
            f"Fail-closed resume guard: partial/mismatched arms for cell {cell_key} "
            f"(missing={missing}, extra={extra}). Never silently overwrite!"
        )

    rows_by_arm: Dict[str, Dict[str, Any]] = info.get("rows", {})
    if set(rows_by_arm.keys()) != exp_set:
        raise RuntimeError(f"Fail-closed resume guard: incomplete row map for cell {cell_key}")

    mtag_k, ds_k, sid_k, tseed_k = cell_key
    ref_fp: Optional[str] = None
    ref_npz_sha: Optional[str] = None
    ref_ckpt_sha: Optional[str] = None
    ref_test_cnt: Optional[int] = None
    ref_val_cnt: Optional[int] = None
    ref_test_ids_sha: Optional[str] = None
    ref_val_ids_sha: Optional[str] = None
    ref_expanded_full: Optional[bool] = None

    for arm_name in sorted(exp_set):
        rec = rows_by_arm[arm_name]
        cfg = rec.get("config")
        if not isinstance(cfg, dict):
            raise RuntimeError(f"Fail-closed resume guard: missing config dict for cell {cell_key} arm={arm_name}")

        # 0. Verify strict-int top-level seed and config.train_seed consistency with cell_key
        raw_top_seed = rec.get("seed")
        raw_cfg_ts = cfg.get("train_seed")
        if type(raw_top_seed) is not int or raw_top_seed != int(tseed_k):
            raise RuntimeError(
                f"Fail-closed resume guard: top-level seed mismatch or non-integer for cell {cell_key} arm={arm_name}: "
                f"seed={raw_top_seed!r} vs expected={tseed_k}"
            )
        if type(raw_cfg_ts) is not int or raw_cfg_ts != int(tseed_k):
            raise RuntimeError(
                f"Fail-closed resume guard: config.train_seed mismatch or non-integer for cell {cell_key} arm={arm_name}: "
                f"train_seed={raw_cfg_ts!r} vs expected={tseed_k}"
            )

        # 1. Require protocol_fingerprint on EVERY arm row (no missing arm or uniform wrong fingerprint)
        row_fp = cfg.get("protocol_fingerprint")
        if not isinstance(row_fp, str) or not row_fp.strip():
            raise RuntimeError(
                f"Fail-closed resume guard: missing protocol_fingerprint for cell {cell_key} arm={arm_name}"
            )
        if ref_fp is None:
            ref_fp = row_fp
        elif row_fp != ref_fp:
            raise RuntimeError(
                f"Fail-closed resume guard: inconsistent protocol_fingerprint across arms in cell {cell_key}: "
                f"{ref_fp} vs {row_fp}"
            )
        if expected_fp is not None and row_fp != expected_fp:
            raise RuntimeError(
                f"Fail-closed resume guard: protocol_fingerprint mismatch for cell {cell_key} arm={arm_name}: "
                f"ledger={row_fp} vs current={expected_fp}"
            )

        # 2. Require .npz and .pt SHA-256 on EVERY arm row (never allow omitted .pt hashes)
        row_npz_sha = cfg.get("node_scores_npz_sha256")
        if not _is_hex64(row_npz_sha):
            raise RuntimeError(
                f"Fail-closed resume guard: missing/invalid node_scores_npz_sha256 for cell {cell_key} arm={arm_name}"
            )
        if ref_npz_sha is None:
            ref_npz_sha = str(row_npz_sha).lower()
        elif str(row_npz_sha).lower() != ref_npz_sha:
            raise RuntimeError(f"Fail-closed resume guard: inconsistent .npz SHA across arms in cell {cell_key}")

        row_ckpt_sha = cfg.get("cell_checkpoint_pt_sha256")
        if not _is_hex64(row_ckpt_sha):
            raise RuntimeError(
                f"Fail-closed resume guard: missing/invalid cell_checkpoint_pt_sha256 for cell {cell_key} arm={arm_name}"
            )
        if ref_ckpt_sha is None:
            ref_ckpt_sha = str(row_ckpt_sha).lower()
        elif str(row_ckpt_sha).lower() != ref_ckpt_sha:
            raise RuntimeError(f"Fail-closed resume guard: inconsistent .pt SHA across arms in cell {cell_key}")

        # 3. Validate full pre-checks on EVERY arm row (model identity, embed head/full, key files, runtime params)
        if expected_pre_checks is not None:
            for req_key in (
                "mode",
                "scorer_version",
                "attn_implementation",
                "dtype",
                "model_identity_sha256",
                "embed_weight_head_4096_f32_sha256",
                "embed_weight_full_f32_sha256",
                "data_file_sha256",
                "split_mask_sha256",
                "posterior_in_norm",
            ):
                if req_key in expected_pre_checks:
                    got_v = cfg.get(req_key)
                    exp_v = expected_pre_checks[req_key]
                    if got_v != exp_v:
                        raise RuntimeError(
                            f"Fail-closed resume guard: {req_key} mismatch or missing for cell {cell_key} arm={arm_name}: "
                            f"ledger={got_v!r} vs current={exp_v!r}"
                        )
            if "key_file_sha256" in expected_pre_checks:
                got_kf = cfg.get("key_file_sha256")
                exp_kf = expected_pre_checks["key_file_sha256"]
                if not isinstance(got_kf, dict) or got_kf != exp_kf:
                    raise RuntimeError(
                        f"Fail-closed resume guard: key_file_sha256 mismatch or missing for cell {cell_key} arm={arm_name}"
                    )
            if "temp_grid" in expected_pre_checks:
                raw_tg = cfg.get("temp_grid")
                if not isinstance(raw_tg, (list, tuple)):
                    raise RuntimeError(
                        f"Fail-closed resume guard: temp_grid missing for cell {cell_key} arm={arm_name}"
                    )
                for _tv in raw_tg:
                    if isinstance(_tv, bool) or not isinstance(_tv, (int, float)) or not math.isfinite(float(_tv)):
                        raise RuntimeError(
                            f"Fail-closed resume guard: non-finite temp_grid entry for cell {cell_key} arm={arm_name}: {_tv!r}"
                        )
                got_tg = tuple(float(x) for x in raw_tg)
                exp_tg = tuple(float(x) for x in expected_pre_checks["temp_grid"])
                if got_tg != exp_tg:
                    raise RuntimeError(
                        f"Fail-closed resume guard: temp_grid mismatch for cell {cell_key} arm={arm_name}: "
                        f"ledger={got_tg} vs current={exp_tg}"
                    )
            for int_key in ("val_cap", "test_cap", "max_prompt_len", "eval_batch_size"):
                if int_key in expected_pre_checks:
                    got_iv = cfg.get(int_key)
                    if type(got_iv) is not int or got_iv != int(expected_pre_checks[int_key]):
                        raise RuntimeError(
                            f"Fail-closed resume guard: {int_key} mismatch, non-integer, or missing for cell {cell_key} arm={arm_name}: "
                            f"ledger={got_iv!r} vs current={expected_pre_checks[int_key]!r}"
                        )
            if "fp32_audit_n" in expected_pre_checks:
                exp_fn = int(expected_pre_checks["fp32_audit_n"])
                if "fp32_audit_n" in cfg:
                    raw_fn = cfg["fp32_audit_n"]
                    if type(raw_fn) is not int:
                        raise RuntimeError(
                            f"Fail-closed resume guard: non-integer fp32_audit_n for cell {cell_key} arm={arm_name}: {raw_fn!r}"
                        )
                    got_fn = raw_fn
                else:
                    fa = cfg.get("fp32_audit")
                    if isinstance(fa, dict) and "audit_n" in fa and type(fa["audit_n"]) is int:
                        got_fn = fa["audit_n"]
                    elif isinstance(fa, dict) and fa.get("enabled") is False:
                        got_fn = 0
                    else:
                        raise RuntimeError(
                            f"Fail-closed resume guard: fp32_audit_n missing for cell {cell_key} arm={arm_name}"
                        )
                if got_fn != exp_fn:
                    raise RuntimeError(
                        f"Fail-closed resume guard: fp32_audit_n mismatch for cell {cell_key} arm={arm_name}: "
                        f"ledger={got_fn} vs current={exp_fn}"
                    )
            if "fp32_threshold" in expected_pre_checks:
                raw_exp_thr = expected_pre_checks["fp32_threshold"]
                if isinstance(raw_exp_thr, bool) or not isinstance(raw_exp_thr, (int, float)) or not math.isfinite(float(raw_exp_thr)):
                    raise RuntimeError(
                        f"Fail-closed resume guard: non-finite expected fp32_threshold for cell {cell_key} arm={arm_name}: {raw_exp_thr!r}"
                    )
                exp_thr = float(raw_exp_thr)
                if "fp32_threshold" in cfg:
                    raw_thr = cfg["fp32_threshold"]
                    if isinstance(raw_thr, bool) or not isinstance(raw_thr, (int, float)) or not math.isfinite(float(raw_thr)):
                        raise RuntimeError(
                            f"Fail-closed resume guard: invalid/non-finite fp32_threshold for cell {cell_key} arm={arm_name}: {raw_thr!r}"
                        )
                    got_thr = float(raw_thr)
                else:
                    fa = cfg.get("fp32_audit")
                    if isinstance(fa, dict) and "decision_threshold" in fa:
                        raw_dt = fa["decision_threshold"]
                        if isinstance(raw_dt, bool) or not isinstance(raw_dt, (int, float)) or not math.isfinite(float(raw_dt)):
                            raise RuntimeError(
                                f"Fail-closed resume guard: invalid fp32_audit.decision_threshold for cell {cell_key} arm={arm_name}: {raw_dt!r}"
                            )
                        got_thr = float(raw_dt)
                    elif int(expected_pre_checks.get("fp32_audit_n", 0)) == 0:
                        got_thr = exp_thr
                    else:
                        raise RuntimeError(
                            f"Fail-closed resume guard: fp32_threshold missing for cell {cell_key} arm={arm_name}"
                        )
                if abs(got_thr - exp_thr) > 1e-12:
                    raise RuntimeError(
                        f"Fail-closed resume guard: fp32_threshold mismatch for cell {cell_key} arm={arm_name}: "
                        f"ledger={got_thr} vs current={exp_thr}"
                    )
                # Cross-check nested fp32_audit.decision_threshold when FP32 audit is active
                if int(expected_pre_checks.get("fp32_audit_n", 0)) > 0:
                    fa_dt = cfg.get("fp32_audit")
                    raw_nested_dt = fa_dt.get("decision_threshold") if isinstance(fa_dt, dict) else None
                    if (
                        isinstance(raw_nested_dt, bool)
                        or not isinstance(raw_nested_dt, (int, float))
                        or not math.isfinite(float(raw_nested_dt))
                        or abs(float(raw_nested_dt) - exp_thr) > 1e-12
                    ):
                        raise RuntimeError(
                            f"Fail-closed resume guard: fp32_audit.decision_threshold mismatch/invalid for cell {cell_key} arm={arm_name}: "
                            f"nested={raw_nested_dt!r} vs expected={exp_thr}"
                        )

            # 4. Recompute canonical protocol_fingerprint from immutable row hashes + current split/runtime params
            for h_req in ("basis_bank_sha256", "probe_post_sha256", "test_ids_sha256", "val_ids_sha256"):
                if not _is_hex64(cfg.get(h_req)):
                    raise RuntimeError(
                        f"Fail-closed resume guard: missing/invalid {h_req} for cell {cell_key} arm={arm_name}"
                    )
            recomp_fp = make_protocol_fingerprint({
                "mode": expected_pre_checks.get("mode", "v17_direct_vs_learned"),
                "scorer_version": expected_pre_checks.get("scorer_version", "v2_aligned_pos_ids"),
                "attn_implementation": expected_pre_checks["attn_implementation"],
                "model_tag": mtag_k,
                "dataset": ds_k,
                "split_id": int(sid_k),
                "train_seed": int(tseed_k),
                "data_file_sha256": expected_pre_checks["data_file_sha256"],
                "split_mask_sha256": expected_pre_checks["split_mask_sha256"],
                "basis_bank_sha256": str(cfg["basis_bank_sha256"]),
                "probe_post_sha256": str(cfg["probe_post_sha256"]),
                "test_ids_sha256": str(cfg["test_ids_sha256"]),
                "val_ids_sha256": str(cfg["val_ids_sha256"]),
                "temp_grid": list(expected_pre_checks["temp_grid"]),
                "posterior_in_norm": str(expected_pre_checks["posterior_in_norm"]),
            })
            if row_fp != recomp_fp:
                raise RuntimeError(
                    f"Fail-closed resume guard: protocol_fingerprint integrity mismatch for cell {cell_key} arm={arm_name}: "
                    f"ledger={row_fp} vs recomputed={recomp_fp}"
                )

        # Require strict positive integer test_node_count and val_node_count on EVERY arm row
        tc_raw = cfg.get("test_node_count")
        vc_raw = cfg.get("val_node_count")
        if type(tc_raw) is not int or tc_raw <= 0 or type(vc_raw) is not int or vc_raw <= 0:
            raise RuntimeError(
                f"Fail-closed resume guard: missing or non-integer test_node_count/val_node_count for cell {cell_key} arm={arm_name}: "
                f"test={tc_raw!r}, val={vc_raw!r}"
            )
        if ref_test_cnt is None:
            ref_test_cnt, ref_val_cnt = tc_raw, vc_raw
        elif tc_raw != ref_test_cnt or vc_raw != ref_val_cnt:
            raise RuntimeError(f"Fail-closed resume guard: inconsistent node counts across arms in cell {cell_key}")
        if expected_pre_checks is not None and "fp32_audit_n" in expected_pre_checks:
            exp_fn_chk = int(expected_pre_checks["fp32_audit_n"])
            fa_chk = cfg.get("fp32_audit")
            if exp_fn_chk > 0:
                if not isinstance(fa_chk, dict) or type(fa_chk.get("audit_n")) is not int:
                    raise RuntimeError(
                        f"Fail-closed resume guard: missing/invalid fp32_audit.audit_n for cell {cell_key} arm={arm_name}"
                    )
                exp_eff_n = min(exp_fn_chk, tc_raw)
                if fa_chk["audit_n"] != exp_eff_n:
                    raise RuntimeError(
                        f"Fail-closed resume guard: fp32_audit.audit_n mismatch for cell {cell_key} arm={arm_name}: "
                        f"ledger={fa_chk['audit_n']} vs expected={exp_eff_n}"
                    )
                exp_flag = fa_chk.get("expanded_to_full_test")
                if type(exp_flag) is not bool:
                    raise RuntimeError(
                        f"Fail-closed resume guard: missing/non-bool fp32_audit.expanded_to_full_test for cell {cell_key} arm={arm_name}: {exp_flag!r}"
                    )
                if ref_expanded_full is None:
                    ref_expanded_full = exp_flag
                elif exp_flag != ref_expanded_full:
                    raise RuntimeError(
                        f"Fail-closed resume guard: inconsistent fp32_audit.expanded_to_full_test across arms in cell {cell_key}: "
                        f"arm={arm_name} has {exp_flag} vs {ref_expanded_full}"
                    )
        if _is_hex64(cfg.get("test_ids_sha256")) and _is_hex64(cfg.get("val_ids_sha256")):
            ts_h, vs_h = str(cfg["test_ids_sha256"]).lower(), str(cfg["val_ids_sha256"]).lower()
            if ref_test_ids_sha is None:
                ref_test_ids_sha, ref_val_ids_sha = ts_h, vs_h
            elif ts_h != ref_test_ids_sha or vs_h != ref_val_ids_sha:
                raise RuntimeError(f"Fail-closed resume guard: inconsistent val/test_ids_sha256 across arms in cell {cell_key}")

    # 5. Verify on-disk .npz and .pt hashes AND inspect actual .npz arrays (counts, ID hashes, arm arrays)
    if not os.path.isfile(npz_path):
        raise RuntimeError(f"Fail-closed resume guard: missing .npz for completed cell {cell_key}: {npz_path}")
    actual_npz_sha = compute_sha256(npz_path)
    if actual_npz_sha.lower() != ref_npz_sha:
        raise RuntimeError(
            f"Fail-closed resume guard: .npz SHA-256 mismatch for cell {cell_key}: "
            f"disk={actual_npz_sha} vs ledger={ref_npz_sha}"
        )
    if not os.path.isfile(ckpt_path):
        raise RuntimeError(f"Fail-closed resume guard: missing .pt checkpoint for completed cell {cell_key}: {ckpt_path}")
    actual_ckpt_sha = compute_sha256(ckpt_path)
    if actual_ckpt_sha.lower() != ref_ckpt_sha:
        raise RuntimeError(
            f"Fail-closed resume guard: .pt SHA-256 mismatch for cell {cell_key}: "
            f"disk={actual_ckpt_sha} vs ledger={ref_ckpt_sha}"
        )
    with np.load(npz_path) as z_npz:
        for req_arr in ("test_node_ids", "y_test", "val_node_ids", "y_val"):
            if req_arr not in z_npz.files:
                raise RuntimeError(f"Fail-closed resume guard: .npz missing array {req_arr!r} for cell {cell_key}")
        te_ids = np.asarray(z_npz["test_node_ids"], dtype=np.int64)
        va_ids = np.asarray(z_npz["val_node_ids"], dtype=np.int64)
        y_te_arr = np.asarray(z_npz["y_test"], dtype=np.int64)
        y_va_arr = np.asarray(z_npz["y_val"], dtype=np.int64)
        if te_ids.ndim != 1 or y_te_arr.shape != te_ids.shape or va_ids.ndim != 1 or y_va_arr.shape != va_ids.shape:
            raise RuntimeError(f"Fail-closed resume guard: malformed ID/label shapes in .npz for cell {cell_key}")
        if ref_test_cnt is not None and int(te_ids.size) != ref_test_cnt:
            raise RuntimeError(
                f"Fail-closed resume guard: test_node_count mismatch for cell {cell_key}: "
                f"ledger={ref_test_cnt} vs npz={int(te_ids.size)}"
            )
        if ref_val_cnt is not None and int(va_ids.size) != ref_val_cnt:
            raise RuntimeError(
                f"Fail-closed resume guard: val_node_count mismatch for cell {cell_key}: "
                f"ledger={ref_val_cnt} vs npz={int(va_ids.size)}"
            )
        if ref_test_ids_sha is not None and hashlib.sha256(te_ids.tobytes()).hexdigest().lower() != ref_test_ids_sha:
            raise RuntimeError(f"Fail-closed resume guard: test_ids_sha256 mismatch vs .npz for cell {cell_key}")
        if ref_val_ids_sha is not None and hashlib.sha256(va_ids.tobytes()).hexdigest().lower() != ref_val_ids_sha:
            raise RuntimeError(f"Fail-closed resume guard: val_ids_sha256 mismatch vs .npz for cell {cell_key}")
        exp_num_classes = int(DATASET_REGISTRY[ds_k].num_classes) if ds_k in DATASET_REGISTRY else int(z_npz["scores__raw_probe"].shape[1])
        if exp_num_classes < 2:
            raise RuntimeError(f"Fail-closed resume guard: invalid class count {exp_num_classes} for cell {cell_key}")
        for arm_name in sorted(exp_set):
            sk, vsk = f"scores__{arm_name}", f"val_scores__{arm_name}"
            if sk not in z_npz.files or vsk not in z_npz.files:
                raise RuntimeError(f"Fail-closed resume guard: .npz missing score arrays for arm {arm_name} in cell {cell_key}")
            s_arr, vs_arr = np.asarray(z_npz[sk]), np.asarray(z_npz[vsk])
            if s_arr.ndim != 2 or int(s_arr.shape[0]) != int(te_ids.size) or vs_arr.ndim != 2 or int(vs_arr.shape[0]) != int(va_ids.size):
                raise RuntimeError(f"Fail-closed resume guard: .npz score row count mismatch for arm {arm_name} in cell {cell_key}")
            if int(s_arr.shape[1]) != exp_num_classes or int(vs_arr.shape[1]) != exp_num_classes:
                raise RuntimeError(
                    f"Fail-closed resume guard: .npz score shape mismatch for arm {arm_name} in cell {cell_key}: "
                    f"test={s_arr.shape}, val={vs_arr.shape}, expected_cols={exp_num_classes}"
                )
            if not np.all(np.isfinite(s_arr)) or not np.all(np.isfinite(vs_arr)):
                raise RuntimeError(
                    f"Fail-closed resume guard: .npz score arrays contain non-finite values for arm {arm_name} in cell {cell_key}"
                )
        if expected_pre_checks is not None and int(expected_pre_checks.get("fp32_audit_n", 0)) > 0:
            exp_eff_aud = min(int(expected_pre_checks["fp32_audit_n"]), int(te_ids.size))
            for req_aud_idx in ("fp32_audit_local_positions", "fp32_audit_node_ids"):
                if req_aud_idx not in z_npz.files:
                    raise RuntimeError(
                        f"Fail-closed resume guard: .npz missing FP32 audit index array {req_aud_idx!r} for cell {cell_key}"
                    )
            aud_pos = np.asarray(z_npz["fp32_audit_local_positions"], dtype=np.int64)
            aud_nids = np.asarray(z_npz["fp32_audit_node_ids"], dtype=np.int64)
            exp_aud_pos = _select_stratified_local_positions(y_te_arr, int(expected_pre_checks["fp32_audit_n"]), int(sid_k) + 313)
            if aud_pos.ndim != 1 or not np.array_equal(aud_pos, exp_aud_pos):
                raise RuntimeError(
                    f"Fail-closed resume guard: .npz fp32_audit_local_positions mismatch for cell {cell_key}"
                )
            if aud_nids.ndim != 1 or not np.array_equal(aud_nids, te_ids[aud_pos]):
                raise RuntimeError(
                    f"Fail-closed resume guard: .npz fp32_audit_node_ids mismatch for cell {cell_key}"
                )
            audit_arms_tuple = ("direct_val_best", "learned_same_input_c_anchors", "learned_full_hv_all_anchors")
            bf16_aud_recomp: Dict[str, float] = {}
            fp32_aud_recomp: Dict[str, float] = {}
            y_aud_recomp = y_te_arr[aud_pos]
            for a_aud in audit_arms_tuple:
                fk = f"fp32_aud_scores__{a_aud}"
                if fk not in z_npz.files:
                    raise RuntimeError(
                        f"Fail-closed resume guard: .npz missing FP32 audit score array {fk!r} for cell {cell_key}"
                    )
                f_arr = np.asarray(z_npz[fk])
                if f_arr.ndim != 2 or f_arr.shape != (exp_eff_aud, exp_num_classes):
                    raise RuntimeError(
                        f"Fail-closed resume guard: .npz FP32 audit shape mismatch on {fk!r} for cell {cell_key}: "
                        f"got={f_arr.shape} vs expected=({exp_eff_aud}, {exp_num_classes})"
                    )
                if not np.all(np.isfinite(f_arr)):
                    raise RuntimeError(
                        f"Fail-closed resume guard: .npz FP32 audit array {fk!r} contains non-finite values for cell {cell_key}"
                    )
                bf16_aud_recomp[a_aud] = float(compute_task_metrics(ds_k, np.asarray(z_npz[f"scores__{a_aud}"])[aud_pos], y_aud_recomp)["primary_metric"])
                fp32_aud_recomp[a_aud] = float(compute_task_metrics(ds_k, f_arr, y_aud_recomp)["primary_metric"])
            # Independently recompute FP32 full-test expansion trigger rather than trusting ledger flags alone
            exp_thr_val = float(expected_pre_checks.get("fp32_threshold", 0.02))
            recomp_trig, _ = _check_fp32_expand_trigger(bf16_aud_recomp, fp32_aud_recomp, threshold=exp_thr_val)
            expected_expanded = bool(recomp_trig and exp_eff_aud < int(te_ids.size))
            if ref_expanded_full != expected_expanded:
                raise RuntimeError(
                    f"Fail-closed resume guard: fp32_audit.expanded_to_full_test={ref_expanded_full} contradicts "
                    f"recomputed expansion trigger={expected_expanded} for cell {cell_key}"
                )
            if expected_expanded:
                for a_aud in audit_arms_tuple:
                    ffk = f"fp32_full_scores__{a_aud}"
                    if ffk not in z_npz.files:
                        raise RuntimeError(
                            f"Fail-closed resume guard: .npz missing expanded FP32 full score array {ffk!r} for cell {cell_key}"
                        )
                    ff_arr = np.asarray(z_npz[ffk])
                    if ff_arr.ndim != 2 or ff_arr.shape != (int(te_ids.size), exp_num_classes) or not np.all(np.isfinite(ff_arr)):
                        raise RuntimeError(
                            f"Fail-closed resume guard: invalid/non-finite expanded FP32 array {ffk!r} for cell {cell_key}"
                        )
    return "skip"


def _train_gspo_6p0_arm(
    *,
    ds: str,
    arm_name: str,
    agent: nn.Module,
    feats_all: torch.Tensor,
    bundle: GraphBundle,
    val_eval_idx: torch.Tensor,
    score_nodes_fn,
    split_id: int,
    train_seed: int,
    device: torch.device,
    epochs: int = 4,
    max_batches: int = 5,
    batch_size: int = 16,
    group_size: int = 6,
    inner_epochs: int = 4,
    lr: float = 2.8e-2,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train a 6+0 factual GSPO+NSR routing policy under exact 1,920-query budget."""
    y_val_np = bundle.y[val_eval_idx].cpu().numpy()
    grps = build_active_param_groups({"projector": agent.projector}, ["projector"], {"projector": float(lr)})
    params = [p for g in grps for p in g["params"]]
    opt = torch.optim.AdamW(grps, weight_decay=1e-4)
    crit = GSPONSRLoss(
        clip_eps=0.12,
        eta_cf=1.0,
        cf_baseline_mix=0.0,
        lambda_psr=1.0,
        lambda_nsr=1.1,
        lambda_cf_repel=0.0,
        wrong_nsr_floor=0.08,
        entropy_floor=0.25,
        entropy_coef=0.03,
        ratio_mode="gspo",
        ablation_mode="no_cf",
        verify_lock=False,
    )
    trk = BestValTracker(higher_is_better=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()

    # Epoch 0 validation
    agent.eval()
    with torch.no_grad():
        mu_v0 = agent.encode_params(feats_all[val_eval_idx])[0]
        sc_v0 = score_nodes_fn(val_eval_idx, agent.map_to_llm_embeds(mu_v0)).float().cpu().numpy()
    val0 = float(compute_task_metrics(ds, sc_v0, y_val_np)["primary_metric"])
    trk.update(0, val0, {"state_dict": copy.deepcopy(agent.state_dict()), "val_scores": sc_v0.astype(np.float32)})

    gen_arm = _make_generator(_cell_arm_seed(split_id, train_seed, arm_name, offset=11), device)
    # Seed torch RNG explicitly for sample_rollouts & torch.multinomial deterministically per arm
    torch.manual_seed(_cell_arm_seed(split_id, train_seed, arm_name, offset=23))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(_cell_arm_seed(split_id, train_seed, arm_name, offset=23))

    fwd_queries = 0
    val_queries = int(val_eval_idx.numel())
    for ep in range(1, int(epochs) + 1):
        agent.train()
        perm = torch.randperm(int(bundle.train_idx.numel()), generator=gen_arm, device=device)
        p_tr = bundle.train_idx[perm[: int(max_batches) * int(batch_size)]]
        for s in range(0, int(p_tr.numel()), int(batch_size)):
            nb = p_tr[s : s + int(batch_size)]
            cur_b = int(nb.numel())
            with torch.no_grad():
                mu_ob, std_ob, _ = agent.encode_params(feats_all[nb])
                z_tr = agent.projector.sample_rollouts(mu_ob, std_ob, num_samples=int(group_size))
                lp_old = agent.projector.coord_log_prob(z_tr, mu_ob, std_ob)
                yb_t = bundle.y[nb].unsqueeze(1).expand(cur_b, int(group_size))
                lg_rt = score_nodes_fn(nb, agent.map_to_llm_embeds(z_tr))
                fwd_queries += cur_b * int(group_size)
                pr_rt = F.softmax(lg_rt.float() / 0.25, dim=-1)
                pred_rt = torch.multinomial(pr_rt, num_samples=1).squeeze(-1).view(cur_b, int(group_size))
                r_true = (pred_rt == yb_t).float()

            for _ in range(int(inner_epochs)):
                mu_nb, std_nb, _ = agent.encode_params(feats_all[nb])
                lp_new = agent.projector.coord_log_prob(z_tr, mu_nb, std_nb)
                ent = agent.projector.analytic_entropy(std_nb, normalize_by_dim=True)
                loss, _ = crit(lp_new, lp_old, r_true, entropy_per_dim=ent)
                loss = loss + 0.02 * (mu_nb.mean(dim=0) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.5)
                opt.step()

        agent.eval()
        with torch.no_grad():
            mu_ve = agent.encode_params(feats_all[val_eval_idx])[0]
            sc_ve = score_nodes_fn(val_eval_idx, agent.map_to_llm_embeds(mu_ve)).float().cpu().numpy()
        val_queries += int(val_eval_idx.numel())
        val_e = float(compute_task_metrics(ds, sc_ve, y_val_np)["primary_metric"])
        trk.update(ep, val_e, {"state_dict": copy.deepcopy(agent.state_dict()), "val_scores": sc_ve.astype(np.float32)})

    best = trk.finalize()
    agent.load_state_dict(best.payload["state_dict"])
    agent.eval()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    else:
        peak_vram_mb = 0.0
    train_sec = float(time.perf_counter() - t_train0)

    return agent, {
        "selected_epoch": int(best.step),
        "val_primary_metric": float(best.val_score),
        "best_val_scores_np": best.payload["val_scores"],
        "train_fwd_queries": int(fwd_queries),
        "train_bwd_passes": 0,
        "val_fwd_queries": int(val_queries),
        "train_wall_sec": train_sec,
        "peak_vram_mb": peak_vram_mb,
        "trainable_params": int(sum(p.numel() for p in agent.projector.parameters() if p.requires_grad)),
    }


def _train_direct_ce_arm(
    *,
    ds: str,
    agent: LatentSoftTokenAgent,
    feats_all: torch.Tensor,
    bundle: GraphBundle,
    val_eval_idx: torch.Tensor,
    llm: nn.Module,
    embed_layer: nn.Module,
    scorer: CandidateLabelScorer,
    ptok: PreTokenizedPrompts,
    score_nodes_fn,
    split_id: int,
    train_seed: int,
    device: torch.device,
    model_tag: str,
    epochs: int = 4,
    max_batches: int = 5,
    batch_size: int = 16,
    lr: float = 6e-3,
) -> Tuple[LatentSoftTokenAgent, Dict[str, Any]]:
    """Scorer-aligned Direct CE baseline (320 Fwd / 320 Bwd, wd=1e-4) sharing identical nodes & basis bank."""
    y_val_np = bundle.y[val_eval_idx].cpu().numpy()
    grps = build_active_param_groups({"projector": agent.projector}, ["projector"], {"projector": float(lr)})
    params = [p for g in grps for p in g["params"]]
    opt = torch.optim.AdamW(grps, weight_decay=1e-4)
    trk = BestValTracker(higher_is_better=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()

    agent.eval()
    with torch.no_grad():
        sc_v0 = score_nodes_fn(val_eval_idx, agent.map_to_llm_embeds(agent.encode_params(feats_all[val_eval_idx])[0])).float().cpu().numpy()
    trk.update(
        0,
        float(compute_task_metrics(ds, sc_v0, y_val_np)["primary_metric"]),
        {"state_dict": copy.deepcopy(agent.state_dict()), "val_scores": sc_v0.astype(np.float32)},
    )

    gen_arm = _make_generator(_cell_arm_seed(split_id, train_seed, "direct_ce", offset=11), device)
    mb = 8 if "7b" in model_tag else 16
    kv_eff = 64 if "vicuna" in model_tag else 256
    fwd_cnt, bwd_cnt = 0, 0
    val_queries = int(val_eval_idx.numel())

    for ep in range(1, int(epochs) + 1):
        agent.train()
        perm = torch.randperm(int(bundle.train_idx.numel()), generator=gen_arm, device=device)
        p_tr = bundle.train_idx[perm[: int(max_batches) * int(batch_size)]]
        for s in range(0, int(p_tr.numel()), int(batch_size)):
            nb = p_tr[s : s + int(batch_size)]
            n_nb = int(nb.numel())
            opt.zero_grad()
            for ms in range(0, n_nb, mb):
                nb_m = nb[ms : ms + mb]
                yb_m = bundle.y[nb_m]
                mu_m = agent.encode_params(feats_all[nb_m])[0]
                soft_m = agent.map_to_llm_embeds(mu_m)
                emb_m, mask_m = ptok.build_left_padded_inputs(embed_layer, nb_m, soft_tokens=soft_m, device=device)
                sc_m, _ = scorer.score_batch(llm, emb_m, mask_m, kv_chunk_rows=kv_eff, need_hidden=False)
                loss_m = F.cross_entropy(sc_m.float(), yb_m) * (float(nb_m.numel()) / float(n_nb))
                loss_m.backward()
                fwd_cnt += int(nb_m.numel())
                bwd_cnt += int(nb_m.numel())
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.5)
            opt.step()

        agent.eval()
        with torch.no_grad():
            sc_ve = score_nodes_fn(val_eval_idx, agent.map_to_llm_embeds(agent.encode_params(feats_all[val_eval_idx])[0])).float().cpu().numpy()
        val_queries += int(val_eval_idx.numel())
        trk.update(
            ep,
            float(compute_task_metrics(ds, sc_ve, y_val_np)["primary_metric"]),
            {"state_dict": copy.deepcopy(agent.state_dict()), "val_scores": sc_ve.astype(np.float32)},
        )

    best = trk.finalize()
    agent.load_state_dict(best.payload["state_dict"])
    agent.eval()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    else:
        peak_vram_mb = 0.0
    train_sec = float(time.perf_counter() - t_train0)

    return agent, {
        "selected_epoch": int(best.step),
        "val_primary_metric": float(best.val_score),
        "best_val_scores_np": best.payload["val_scores"],
        "train_fwd_queries": int(fwd_cnt),
        "train_bwd_passes": int(bwd_cnt),
        "val_fwd_queries": int(val_queries),
        "train_wall_sec": train_sec,
        "peak_vram_mb": peak_vram_mb,
        "trainable_params": int(sum(p.numel() for p in agent.projector.parameters() if p.requires_grad)),
    }


def _build_per_split_basis_lowmem(
    llm: nn.Module,
    embed_layer: nn.Module,
    embed_rms: float,
    scorer: CandidateLabelScorer,
    ptok: PreTokenizedPrompts,
    train_idx: torch.Tensor,
    y_all: torch.Tensor,
    split_id: int,
    num_classes: int,
    llm_hidden: int,
    device: torch.device,
    *,
    micro_bs: int = 4,
    kv_chunk_rows: int = 32,
) -> torch.Tensor:
    """Exact RNG & gradient-accumulation equivalent of run_rlvr_rev_gpu._build_per_split_basis with 4x lower VRAM."""
    n_extra = max(4, 8 - num_classes)
    cal_seed = int(split_id) * 97 + 12345
    anchor_nodes = _stratified_sub(train_idx, y_all, 32, cal_seed)
    g_b = torch.Generator(device=device).manual_seed(cal_seed)
    p_proto = nn.Parameter(torch.randn(num_classes, 4, llm_hidden, generator=g_b, device=device) * 0.02)
    opt_pr = torch.optim.AdamW([p_proto], lr=2e-2)
    proto_bs = max(16, min(32, num_classes))
    for _ in range(16):
        nb_a = anchor_nodes[torch.randint(0, int(anchor_nodes.numel()), (proto_bs,), generator=g_b, device=device)]
        yc_all = torch.arange(nb_a.numel(), device=device) % num_classes
        opt_pr.zero_grad()
        for ms in range(0, int(nb_a.numel()), int(micro_bs)):
            nb_m = nb_a[ms : ms + int(micro_bs)]
            yc_m = yc_all[ms : ms + int(micro_bs)]
            st_m = F.layer_norm(p_proto[yc_m], (llm_hidden,)) * embed_rms
            e_m, m_m = ptok.build_left_padded_inputs(embed_layer, nb_m, soft_tokens=st_m, device=device)
            sc_m, _ = scorer.score_batch(llm, e_m, m_m, kv_chunk_rows=int(kv_chunk_rows), need_hidden=False)
            loss_m = F.cross_entropy(sc_m.float(), yc_m) * (float(nb_m.numel()) / float(nb_a.numel()))
            loss_m.backward()
        opt_pr.step()
    proto_bank = (F.layer_norm(p_proto.detach(), (llm_hidden,)) * embed_rms).detach()
    extra_b = F.normalize(torch.randn(n_extra, 4, llm_hidden, generator=g_b, device=device), dim=-1) * embed_rms * 0.35
    return torch.cat([proto_bank, extra_b], dim=0).detach()


def _select_best_static_arm(val_scores_by_arm: Dict[str, float]) -> str:
    """Deterministic tie-broken selection of strongest direct baseline on validation set."""
    best_arm = STATIC_TIE_BREAK_ORDER[0]
    best_val = -float("inf")
    for arm in STATIC_TIE_BREAK_ORDER:
        if arm not in val_scores_by_arm:
            continue
        v = float(val_scores_by_arm[arm])
        if v > best_val + 1e-12:
            best_val = v
            best_arm = arm
    return best_arm


def run_direct_vs_learned(args: argparse.Namespace) -> None:
    if isinstance(args.fp32_threshold, bool) or not math.isfinite(float(args.fp32_threshold)) or float(args.fp32_threshold) < 0.0:
        raise ValueError(f"Invalid --fp32-threshold={args.fp32_threshold!r}: must be a finite non-negative float")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError("--require-cuda requested but CUDA is unavailable")

    dtype_main = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok, llm, attn_impl = _load_llm(args.model_path, device, dtype_main)
    llm_hidden = int(llm.config.hidden_size)
    embed_layer = llm.get_input_embeddings()
    embed_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-3).item())
    model_prov = _collect_model_file_provenance(args.model_path, embed_layer)

    out_scores_dir = args.scores_dir or (os.path.splitext(args.ledger_path)[0] + "_node_scores")
    out_ckpts_dir = args.checkpoints_dir or (os.path.splitext(args.ledger_path)[0] + "_checkpoints")
    os.makedirs(out_scores_dir, exist_ok=True)
    os.makedirs(out_ckpts_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.ledger_path)), exist_ok=True)

    temp_grid = tuple(float(x) for x in args.temp_grid)
    expected_arms = _expected_arms_for_config(
        temp_grid,
        include_cross_ablations=bool(args.include_cross_ablations),
        include_direct_ce=bool(args.include_direct_ce),
    )
    existing_cells = _inspect_existing_ledger_cells(args.ledger_path)
    llm_fp32_cache: Optional[Tuple[nn.Module, nn.Module]] = None

    for ds in args.datasets:
        spec = DATASET_REGISTRY[ds]
        num_classes = int(spec.num_classes)
        scorer = CandidateLabelScorer(tok, spec.class_names, device=device)
        data_fp = os.path.join(args.data_dir, f"{ds}.npz")
        dsha = compute_data_file_sha256(data_fp, ds)
        split_hashes = inspect_split_mask_hashes(data_fp, ds, args.split_ids)

        for split_id in args.split_ids:
            # Pre-check cell-level resume state BEFORE running expensive split setup (with full model + runtime checks!)
            pre_checks_split = {
                "mode": "v17_direct_vs_learned",
                "scorer_version": "v2_aligned_pos_ids",
                "attn_implementation": attn_impl,
                "dtype": str(dtype_main),
                "model_identity_sha256": model_prov["model_identity_sha256"],
                "embed_weight_head_4096_f32_sha256": model_prov["embed_weight_head_4096_f32_sha256"],
                "embed_weight_full_f32_sha256": model_prov["embed_weight_full_f32_sha256"],
                "key_file_sha256": model_prov["key_file_sha256"],
                "data_file_sha256": dsha,
                "split_mask_sha256": split_hashes[int(split_id)],
                "temp_grid": list(temp_grid),
                "posterior_in_norm": str(args.posterior_in_norm),
                "val_cap": int(args.val_cap),
                "test_cap": int(args.test_cap),
                "max_prompt_len": int(args.max_prompt_len),
                "eval_batch_size": int(args.eval_batch_size),
                "fp32_audit_n": int(args.fp32_audit_n),
                "fp32_threshold": float(args.fp32_threshold),
            }
            split_states: Dict[int, str] = {}
            for ts_chk in args.train_seeds:
                ck_chk = (str(args.model_tag), str(ds), int(split_id), int(ts_chk))
                npz_chk = os.path.join(out_scores_dir, f"{args.model_tag}__{ds}__s{split_id}__ts{ts_chk}.npz")
                ckpt_chk = os.path.join(out_ckpts_dir, f"{args.model_tag}__{ds}__s{split_id}__ts{ts_chk}.pt")
                split_states[int(ts_chk)] = _check_cell_resume_state(
                    ck_chk,
                    expected_arms,
                    existing_cells,
                    npz_chk,
                    ckpt_chk,
                    expected_fp=None,
                    expected_pre_checks=pre_checks_split,
                )
            if all(st == "skip" for st in split_states.values()):
                print(f"[SKIP_SPLIT][{args.model_tag}][{ds} s={split_id}] all train_seeds={list(args.train_seeds)} verified intact.")
                continue

            # --- 1. Strictly split-level frozen setup (shared across all train_seeds and arms) ---
            split_seed = int(split_id)
            np.random.seed(split_seed)
            torch.manual_seed(split_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(split_seed)
            gen_split = _make_generator(split_seed + 100, device)

            bundle = load_local_npz(data_fp, ds, split_id=split_id, add_self_loops=False, device=device)
            ptok = PreTokenizedPrompts(tok, _build_node_prompts(ds, bundle, max_neighbors=3), max_length=int(args.max_prompt_len))

            val_eval_idx = (
                bundle.val_idx
                if int(args.val_cap) <= 0 or int(bundle.val_idx.numel()) <= int(args.val_cap)
                else _stratified_sub(bundle.val_idx, bundle.y, int(args.val_cap), split_seed + 17)
            )
            test_eval_idx = (
                bundle.test_idx
                if int(args.test_cap) <= 0 or int(bundle.test_idx.numel()) <= int(args.test_cap)
                else _stratified_sub(bundle.test_idx, bundle.y, int(args.test_cap), split_seed + 29)
            )
            test_cov = float(test_eval_idx.numel()) / float(max(1, int(bundle.test_idx.numel())))
            val_cov = float(val_eval_idx.numel()) / float(max(1, int(bundle.val_idx.numel())))
            y_val_np = bundle.y[val_eval_idx].cpu().numpy()
            y_test_np = bundle.y[test_eval_idx].cpu().numpy()
            test_ids_sha = hashlib.sha256(test_eval_idx.detach().cpu().numpy().astype(np.int64).tobytes()).hexdigest()
            val_ids_sha = hashlib.sha256(val_eval_idx.detach().cpu().numpy().astype(np.int64).tobytes()).hexdigest()

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            t_setup0 = time.perf_counter()
            basis_bank = _build_per_split_basis_lowmem(
                llm,
                embed_layer,
                embed_rms,
                scorer,
                ptok,
                bundle.train_idx,
                bundle.y,
                split_id,
                num_classes,
                llm_hidden,
                device,
                micro_bs=4,
                kv_chunk_rows=32,
            )
            enc = _train_frozen_encoder_and_probe(ds, bundle, test_eval_idx, gen_split, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                setup_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
            else:
                setup_vram_mb = 0.0
            setup_sec = float(time.perf_counter() - t_setup0)

            d_lat = int(basis_bank.shape[0])
            basis_sha = _tensor_sha256_f32(basis_bank)
            probe_sha = _tensor_sha256_f32(enc["probe_post_all"])
            h_fixed = enc["h_fixed"]
            probe_post = enc["probe_post_all"]
            h_train_mean = h_fixed[bundle.train_idx].mean(dim=0, keepdim=True).detach()
            _raw_score_nodes = _make_scorer_fn(llm, embed_layer, scorer, ptok, device, int(args.eval_batch_size), args.model_tag)
            score_nodes = lambda idx_t, st_t=None: _raw_score_nodes(idx_t, st_t, kv_chunk=64)

            # --- 2. Evaluate split-level static direct baselines ONCE (zero policy training) ---
            static_results: Dict[str, Dict[str, Any]] = {}
            static_soft_test: Dict[str, torch.Tensor] = {}

            # 2a. Raw GNN probe (zero LLM calls)
            with torch.no_grad():
                p_val_np = probe_post[val_eval_idx].float().cpu().numpy()
                p_test_np = probe_post[test_eval_idx].float().cpu().numpy()
            static_results["raw_probe"] = {
                "val_scores": p_val_np,
                "test_scores": p_test_np,
                "val_primary": float(compute_task_metrics(ds, p_val_np, y_val_np)["primary_metric"]),
                "test_metrics": compute_task_metrics(ds, p_test_np, y_test_np),
                "embed_disp": 0.0,
                "residual_weight_max": 0.0,
                "deploy": {
                    "deploy_single_node_ms": 0.0,
                    "deploy_route_only_single_node_ms": 0.0,
                    "deploy_e2e_single_node_ms": 0.0,
                    "deploy_batch_sec": 0.0,
                    "deploy_batch_nodes_per_sec": 0.0,
                },
            }

            # 2b. Hard & Soft temperature direct anchor routing on EXACT same basis_bank & scorer
            static_weight_specs: List[Tuple[str, torch.Tensor, torch.Tensor, Any]] = [
                (
                    "direct_hard_anchor",
                    build_hard_anchor_weights(probe_post[val_eval_idx], d_lat),
                    build_hard_anchor_weights(probe_post[test_eval_idx], d_lat),
                    lambda nb_1: map_weights_to_llm_embeds(build_hard_anchor_weights(probe_post[nb_1], d_lat), basis_bank, embed_rms),
                )
            ]
            for t_val in temp_grid:
                _t_cur = float(t_val)
                static_weight_specs.append((
                    f"direct_soft_t{_t_cur:.1f}",
                    build_soft_anchor_weights(probe_post[val_eval_idx], d_lat, temperature=_t_cur),
                    build_soft_anchor_weights(probe_post[test_eval_idx], d_lat, temperature=_t_cur),
                    lambda nb_1, _t=_t_cur: map_weights_to_llm_embeds(
                        build_soft_anchor_weights(probe_post[nb_1], d_lat, temperature=_t), basis_bank, embed_rms
                    ),
                ))

            val_static_map: Dict[str, float] = {}
            for s_arm, w_val, w_test, single_soft_fn in static_weight_specs:
                res_max = float(w_test[:, num_classes:].abs().max().item()) if d_lat > num_classes else 0.0
                if res_max != 0.0:
                    raise RuntimeError(f"Static arm {s_arm} had non-zero residual weight {res_max}")
                with torch.no_grad():
                    st_val = map_weights_to_llm_embeds(w_val, basis_bank, embed_rms)
                    st_test = map_weights_to_llm_embeds(w_test, basis_bank, embed_rms)
                    sc_val_np = score_nodes(val_eval_idx, st_val).float().cpu().numpy()
                sc_test_np, dep = _score_and_measure_deploy_cost(
                    score_nodes, test_eval_idx, st_test, device, make_single_soft_fn=single_soft_fn
                )
                vp = float(compute_task_metrics(ds, sc_val_np, y_val_np)["primary_metric"])
                tm_s = compute_task_metrics(ds, sc_test_np, y_test_np)
                disp_s = _compute_embed_dispersion(st_test)
                val_static_map[s_arm] = vp
                static_soft_test[s_arm] = st_test.detach().cpu()
                static_results[s_arm] = {
                    "val_scores": sc_val_np,
                    "test_scores": sc_test_np,
                    "val_primary": vp,
                    "test_metrics": tm_s,
                    "embed_disp": disp_s,
                    "residual_weight_max": res_max,
                    "deploy": dep,
                }
                print(
                    f"[STATIC][{args.model_tag}][{ds} s={split_id}][{s_arm}] "
                    f"val={vp:.4f} test={tm_s['primary_metric']:.4f} disp={disp_s:.3f} "
                    f"batch={dep['deploy_batch_sec']:.1f}s single={dep['deploy_single_node_ms']:.1f}ms "
                    f"e2e={dep['deploy_e2e_single_node_ms']:.1f}ms"
                )

            chosen_static_arm = _select_best_static_arm(val_static_map)
            print(
                f"[STATIC_BEST][{args.model_tag}][{ds} s={split_id}] RawProbe={static_results['raw_probe']['test_metrics']['primary_metric']:.4f} | "
                f"ValChosen={chosen_static_arm} (val={val_static_map[chosen_static_arm]:.4f}, test={static_results[chosen_static_arm]['test_metrics']['primary_metric']:.4f})"
            )
            static_results["direct_val_best"] = {
                **static_results[chosen_static_arm],
                "chosen_static_arm": chosen_static_arm,
            }
            static_soft_test["direct_val_best"] = static_soft_test[chosen_static_arm]

            # --- 3. Iterate over independent training seeds ---
            for train_seed in args.train_seeds:
                cell_key = (str(args.model_tag), str(ds), int(split_id), int(train_seed))
                npz_path = os.path.join(out_scores_dir, f"{args.model_tag}__{ds}__s{split_id}__ts{train_seed}.npz")
                ckpt_path = os.path.join(out_ckpts_dir, f"{args.model_tag}__{ds}__s{split_id}__ts{train_seed}.pt")

                fp_cell = make_protocol_fingerprint({
                    "mode": "v17_direct_vs_learned",
                    "scorer_version": "v2_aligned_pos_ids",
                    "attn_implementation": attn_impl,
                    "model_tag": args.model_tag,
                    "dataset": ds,
                    "split_id": int(split_id),
                    "train_seed": int(train_seed),
                    "data_file_sha256": dsha,
                    "split_mask_sha256": split_hashes[int(split_id)],
                    "basis_bank_sha256": basis_sha,
                    "probe_post_sha256": probe_sha,
                    "test_ids_sha256": test_ids_sha,
                    "val_ids_sha256": val_ids_sha,
                    "temp_grid": list(temp_grid),
                    "posterior_in_norm": str(args.posterior_in_norm),
                })

                # Fail-closed cell-level resume check (verifies arm completeness + fp_cell + model/runtime checks + .npz/.pt SHA-256)
                cell_state = _check_cell_resume_state(
                    cell_key,
                    expected_arms,
                    existing_cells,
                    npz_path,
                    ckpt_path,
                    expected_fp=fp_cell,
                    expected_pre_checks=pre_checks_split,
                )
                if cell_state == "skip":
                    print(f"[SKIP_CELL][{args.model_tag}][{ds} s={split_id} ts={train_seed}] verified intact.")
                    continue

                cell_scores_npz: Dict[str, np.ndarray] = {
                    "test_node_ids": test_eval_idx.detach().cpu().numpy().astype(np.int64),
                    "y_test": y_test_np.astype(np.int64),
                    "val_node_ids": val_eval_idx.detach().cpu().numpy().astype(np.int64),
                    "y_val": y_val_np.astype(np.int64),
                }
                cell_soft_test: Dict[str, torch.Tensor] = dict(static_soft_test)
                cell_test_primary: Dict[str, float] = {}
                cell_records: List[Dict[str, Any]] = []
                cell_projectors_sd: Dict[str, Dict[str, torch.Tensor]] = {}

                def _record_row(
                    arm_name: str,
                    val_prim: float,
                    test_metrics: Dict[str, float],
                    test_scores_np: np.ndarray,
                    val_scores_np: np.ndarray,
                    train_stats: Dict[str, Any],
                    deploy_stats: Dict[str, float],
                    embed_disp: float,
                    extra_cfg: Optional[Dict[str, Any]] = None,
                ) -> None:
                    cell_scores_npz[f"scores__{arm_name}"] = test_scores_np.astype(np.float32)
                    cell_scores_npz[f"val_scores__{arm_name}"] = val_scores_np.astype(np.float32)
                    cell_test_primary[arm_name] = float(test_metrics["primary_metric"])
                    clean_train_stats = {k: v for k, v in train_stats.items() if k != "best_val_scores_np"}
                    cfg_out: Dict[str, Any] = {
                        "mode": "v17_direct_vs_learned",
                        "scorer_version": "v2_aligned_pos_ids",
                        "attn_implementation": attn_impl,
                        "dtype": str(dtype_main),
                        "model_tag": str(args.model_tag),
                        "train_seed": int(train_seed),
                        "protocol_fingerprint": fp_cell,
                        "data_file_sha256": dsha,
                        "split_mask_sha256": split_hashes[int(split_id)],
                        "basis_bank_sha256": basis_sha,
                        "probe_post_sha256": probe_sha,
                        "test_ids_sha256": test_ids_sha,
                        "val_ids_sha256": val_ids_sha,
                        "test_node_count": int(test_eval_idx.numel()),
                        "val_node_count": int(val_eval_idx.numel()),
                        "val_cap": int(args.val_cap),
                        "test_cap": int(args.test_cap),
                        "max_prompt_len": int(args.max_prompt_len),
                        "eval_batch_size": int(args.eval_batch_size),
                        "fp32_audit_n": int(args.fp32_audit_n),
                        "fp32_threshold": float(args.fp32_threshold),
                        "temp_grid": list(temp_grid),
                        "posterior_in_norm": str(args.posterior_in_norm),
                        "test_coverage_frac": test_cov,
                        "val_coverage_frac": val_cov,
                        "d_lat": d_lat,
                        "num_classes": num_classes,
                        "embed_cosine_dispersion": float(embed_disp),
                        "shared_setup_wall_sec": setup_sec,
                        "shared_setup_peak_vram_mb": setup_vram_mb,
                        "all_test_metrics": {
                            k: (float(v) if isinstance(v, (int, float, np.number)) and not isinstance(v, bool) else str(v))
                            for k, v in test_metrics.items()
                        },
                        **clean_train_stats,
                        **deploy_stats,
                        **model_prov,
                    }
                    if extra_cfg:
                        cfg_out.update(extra_cfg)
                    cell_records.append({
                        "dataset": ds,
                        "arm": arm_name,
                        "seed": int(train_seed),
                        "split_id": int(split_id),
                        "metric_name": spec.primary_metric,
                        "primary_metric": float(test_metrics["primary_metric"]),
                        "val_primary_metric": float(val_prim),
                        "trainable_params": int(clean_train_stats.get("trainable_params", 0)),
                        "config": cfg_out,
                    })

                # Record static arms for this cell
                static_order = ["raw_probe", "direct_hard_anchor"] + [f"direct_soft_t{float(t):.1f}" for t in temp_grid] + ["direct_val_best"]
                for s_arm in static_order:
                    if s_arm not in static_results:
                        continue
                    sr = static_results[s_arm]
                    extra = {"residual_weight_max": float(sr["residual_weight_max"])}
                    if "chosen_static_arm" in sr:
                        extra["chosen_static_arm"] = sr["chosen_static_arm"]
                    _record_row(
                        s_arm,
                        sr["val_primary"],
                        sr["test_metrics"],
                        sr["test_scores"],
                        sr["val_scores"],
                        {
                            "selected_epoch": 0,
                            "train_fwd_queries": 0,
                            "train_bwd_passes": 0,
                            "val_fwd_queries": 0 if s_arm == "raw_probe" else int(val_eval_idx.numel()),
                            "train_wall_sec": 0.0,
                            "peak_vram_mb": 0.0,
                            "trainable_params": 0,
                        },
                        sr["deploy"],
                        sr["embed_disp"],
                        extra_cfg=extra,
                    )

                # Posterior input LayerNorm rule: bypass on binary (C==2) by default ("auto")
                use_post_in_norm = (
                    False
                    if args.posterior_in_norm == "none"
                    else (True if args.posterior_in_norm == "ln" else (num_classes > 2))
                )

                # Learned RLVR arms (all 6+0 factual, exact 1,920 queries, 0 LLM bwd)
                learned_specs: List[Tuple[str, str, str, bool]] = [
                    # (arm_name, feat_kind, anchor_scope, shared_const)
                    ("learned_same_input_c_anchors", "probe_post", "c_only", False),
                    ("learned_full_hv_all_anchors", "hv", "all", False),
                    ("shared_const_6p0", "hv", "all", True),
                ]
                if args.include_cross_ablations:
                    learned_specs.extend([
                        ("learned_post_all_anchors", "probe_post", "all", False),
                        ("learned_hv_c_anchors", "hv", "c_only", False),
                    ])

                for arm_name, feat_kind, anchor_scope, is_shared in learned_specs:
                    feats_in = probe_post if feat_kind == "probe_post" else h_fixed
                    in_dim = num_classes if feat_kind == "probe_post" else int(h_fixed.shape[1])
                    use_in_norm = use_post_in_norm if feat_kind == "probe_post" else True

                    torch.manual_seed(_cell_arm_seed(split_id, train_seed, arm_name, offset=7))
                    if anchor_scope == "c_only":
                        ag: nn.Module = RestrictedAnchorSoftTokenAgent(
                            basis_bank=basis_bank,
                            embed_rms=embed_rms,
                            in_dim=in_dim,
                            active_dim=num_classes,
                            use_in_norm=use_in_norm,
                        ).to(device)
                    else:
                        ag = LatentSoftTokenAgent(
                            basis_bank=basis_bank,
                            embed_rms=embed_rms,
                            in_dim=in_dim,
                        ).to(device)
                        if not use_in_norm:
                            ag.projector.in_norm = nn.Identity()
                        if is_shared:
                            ag.set_shared_const_h(h_train_mean)

                    ag, tr_stats = _train_gspo_6p0_arm(
                        ds=ds,
                        arm_name=arm_name,
                        agent=ag,
                        feats_all=feats_in,
                        bundle=bundle,
                        val_eval_idx=val_eval_idx,
                        score_nodes_fn=score_nodes,
                        split_id=split_id,
                        train_seed=train_seed,
                        device=device,
                    )
                    with torch.no_grad():
                        mu_te = ag.encode_params(feats_in[test_eval_idx])[0]
                        if anchor_scope == "c_only":
                            w_te = ag.weights_from_z(mu_te)
                            res_max = float(w_te[:, num_classes:].abs().max().item()) if d_lat > num_classes else 0.0
                            if res_max != 0.0:
                                raise RuntimeError(f"Restricted arm {arm_name} leaked residual weight {res_max}")
                        else:
                            res_max = float("nan")
                        st_te = ag.map_to_llm_embeds(mu_te)
                    sc_te_np, dep = _score_and_measure_deploy_cost(
                        score_nodes,
                        test_eval_idx,
                        st_te,
                        device,
                        make_single_soft_fn=lambda nb_1, _ag=ag, _f=feats_in: _ag.map_to_llm_embeds(_ag.encode_params(_f[nb_1])[0]),
                    )
                    tm = compute_task_metrics(ds, sc_te_np, y_test_np)
                    cell_soft_test[arm_name] = st_te.detach().cpu()
                    cell_projectors_sd[arm_name] = {k: v.detach().cpu() for k, v in ag.projector.state_dict().items()}
                    _record_row(
                        arm_name,
                        tr_stats["val_primary_metric"],
                        tm,
                        sc_te_np,
                        tr_stats["best_val_scores_np"],
                        tr_stats,
                        dep,
                        _compute_embed_dispersion(st_te),
                        extra_cfg={
                            "feat_kind": feat_kind,
                            "anchor_scope": anchor_scope,
                            "use_in_norm": bool(use_in_norm),
                            "action_dim": int(ag.token_dim),
                            "residual_weight_max": (0.0 if anchor_scope == "c_only" else None),
                        },
                    )
                    print(
                        f"[V17][{args.model_tag}][{ds} s={split_id} ts={train_seed}][{arm_name}] "
                        f"val={tr_stats['val_primary_metric']:.4f} test={tm['primary_metric']:.4f} "
                        f"fwd={tr_stats['train_fwd_queries']} t={tr_stats['train_wall_sec']:.1f}s "
                        f"vram={tr_stats['peak_vram_mb']:.0f}MB e2e={dep['deploy_e2e_single_node_ms']:.1f}ms"
                    )

                # Optional Direct CE backprop arm
                if args.include_direct_ce:
                    torch.manual_seed(_cell_arm_seed(split_id, train_seed, "direct_ce", offset=7))
                    ag_ce = LatentSoftTokenAgent(basis_bank=basis_bank, embed_rms=embed_rms, in_dim=int(h_fixed.shape[1])).to(device)
                    ag_ce, ce_stats = _train_direct_ce_arm(
                        ds=ds,
                        agent=ag_ce,
                        feats_all=h_fixed,
                        bundle=bundle,
                        val_eval_idx=val_eval_idx,
                        llm=llm,
                        embed_layer=embed_layer,
                        scorer=scorer,
                        ptok=ptok,
                        score_nodes_fn=score_nodes,
                        split_id=split_id,
                        train_seed=train_seed,
                        device=device,
                        model_tag=args.model_tag,
                    )
                    with torch.no_grad():
                        st_ce = ag_ce.map_to_llm_embeds(ag_ce.encode_params(h_fixed[test_eval_idx])[0])
                    sc_ce_np, dep_ce = _score_and_measure_deploy_cost(
                        score_nodes,
                        test_eval_idx,
                        st_ce,
                        device,
                        make_single_soft_fn=lambda nb_1, _ag=ag_ce, _f=h_fixed: _ag.map_to_llm_embeds(_ag.encode_params(_f[nb_1])[0]),
                    )
                    tm_ce = compute_task_metrics(ds, sc_ce_np, y_test_np)
                    cell_soft_test["direct_ce"] = st_ce.detach().cpu()
                    cell_projectors_sd["direct_ce"] = {k: v.detach().cpu() for k, v in ag_ce.projector.state_dict().items()}
                    _record_row(
                        "direct_ce",
                        ce_stats["val_primary_metric"],
                        tm_ce,
                        sc_ce_np,
                        ce_stats["best_val_scores_np"],
                        ce_stats,
                        dep_ce,
                        _compute_embed_dispersion(st_ce),
                        extra_cfg={"feat_kind": "hv", "anchor_scope": "all", "use_in_norm": True},
                    )

                # --- 4. Adaptive Class-Stratified FP32 Unpadded Reference Audit (Dual-Arm + +delta trigger) ---
                fp32_summary: Dict[str, Any] = {"enabled": bool(args.fp32_audit_n > 0)}
                if int(args.fp32_audit_n) > 0:
                    if device.type == "cuda":
                        llm.to("cpu")
                        torch.cuda.empty_cache()
                    if llm_fp32_cache is None:
                        _, llm_fp32, _ = _load_llm(args.model_path, device, torch.float32)
                        llm_fp32_cache = (llm_fp32, llm_fp32.get_input_embeddings())
                    else:
                        llm_fp32_cache[0].to(device)
                    llm_f32, emb_f32 = llm_fp32_cache
                    audit_arms = ["direct_val_best", "learned_same_input_c_anchors", "learned_full_hv_all_anchors"]
                    n_aud = min(int(args.fp32_audit_n), int(test_eval_idx.numel()))
                    aud_pos_np = _select_stratified_local_positions(y_test_np, n_aud, split_seed + 313)
                    aud_sub_pos = torch.from_numpy(aud_pos_np).long()
                    aud_node_ids_np = test_eval_idx[aud_sub_pos].detach().cpu().numpy().astype(np.int64)
                    cell_scores_npz["fp32_audit_local_positions"] = aud_pos_np
                    cell_scores_npz["fp32_audit_node_ids"] = aud_node_ids_np

                    bf16_aud_m: Dict[str, float] = {}
                    fp32_aud_m: Dict[str, float] = {}
                    flips_aud: Dict[str, int] = {}
                    for a_aud in audit_arms:
                        sc_f32 = _score_nodes_fp32_unpadded(
                            llm_f32, emb_f32, scorer, ptok, test_eval_idx[aud_sub_pos], cell_soft_test[a_aud][aud_sub_pos], device
                        ).numpy()
                        sc_b16 = cell_scores_npz[f"scores__{a_aud}"][aud_pos_np]
                        y_aud = y_test_np[aud_pos_np]
                        bf16_aud_m[a_aud] = float(compute_task_metrics(ds, sc_b16, y_aud)["primary_metric"])
                        fp32_aud_m[a_aud] = float(compute_task_metrics(ds, sc_f32, y_aud)["primary_metric"])
                        flips_aud[a_aud] = int((np.argmax(sc_b16, axis=1) != np.argmax(sc_f32, axis=1)).sum())
                        cell_scores_npz[f"fp32_aud_scores__{a_aud}"] = sc_f32.astype(np.float32)

                    should_expand, trigger_reasons = _check_fp32_expand_trigger(
                        bf16_aud_m, fp32_aud_m, threshold=float(args.fp32_threshold)
                    )
                    fp32_summary.update({
                        "audit_n": int(aud_pos_np.size),
                        "stratified": True,
                        "decision_threshold": float(args.fp32_threshold),
                        "audit_class_counts": np.bincount(y_test_np[aud_pos_np], minlength=num_classes).tolist(),
                        "bf16_audit_primary": bf16_aud_m,
                        "fp32_audit_primary": fp32_aud_m,
                        "top1_flips_bf16_vs_fp32": flips_aud,
                        "primary_order_flipped": any("sign_flip_" in r for r in trigger_reasons),
                        "expand_triggered": bool(should_expand),
                        "trigger_reasons": trigger_reasons,
                        "expanded_to_full_test": False,
                    })
                    if should_expand and int(aud_pos_np.size) < int(test_eval_idx.numel()):
                        # Expand FP32 audit to 100% of test set whenever sign flip OR +delta threshold crossing occurs
                        print(f"[FP32_EXPAND][{args.model_tag}][{ds} s={split_id} ts={train_seed}] reasons={trigger_reasons}")
                        full_fp32_m: Dict[str, float] = {}
                        for a_aud in audit_arms:
                            sc_f32_all = _score_nodes_fp32_unpadded(
                                llm_f32, emb_f32, scorer, ptok, test_eval_idx, cell_soft_test[a_aud], device
                            ).numpy()
                            full_fp32_m[a_aud] = float(compute_task_metrics(ds, sc_f32_all, y_test_np)["primary_metric"])
                            cell_scores_npz[f"fp32_full_scores__{a_aud}"] = sc_f32_all.astype(np.float32)
                        fp32_summary["expanded_to_full_test"] = True
                        fp32_summary["fp32_full_test_primary"] = full_fp32_m
                    if device.type == "cuda":
                        llm_f32.to("cpu")
                        torch.cuda.empty_cache()
                        llm.to(device)

                # Save per-node candidate scores archive AND full cell checkpoint (.pt) before ledger commit
                np.savez_compressed(npz_path, **cell_scores_npz)
                npz_sha = compute_sha256(npz_path)

                torch.save({
                    "dataset": ds,
                    "model_tag": str(args.model_tag),
                    "split_id": int(split_id),
                    "train_seed": int(train_seed),
                    "protocol_fingerprint": fp_cell,
                    "embed_rms": float(embed_rms),
                    "d_lat": int(d_lat),
                    "num_classes": int(num_classes),
                    "class_names": list(spec.class_names),
                    "chosen_static_arm": chosen_static_arm,
                    "basis_bank_f32": basis_bank.detach().float().cpu(),
                    "probe_post_all_f32": probe_post.detach().float().cpu(),
                    "h_train_mean_f32": h_train_mean.detach().float().cpu(),
                    "val_eval_idx": val_eval_idx.detach().cpu(),
                    "test_eval_idx": test_eval_idx.detach().cpu(),
                    "projectors": cell_projectors_sd,
                }, ckpt_path)
                ckpt_sha = compute_sha256(ckpt_path)

                # Append all cell records atomically and update in-memory existing_cells
                with open(args.ledger_path, "a", encoding="utf-8") as fh:
                    for rec in cell_records:
                        rec["config"]["node_scores_npz_sha256"] = npz_sha
                        rec["config"]["cell_checkpoint_pt_sha256"] = ckpt_sha
                        rec["config"]["fp32_audit"] = fp32_summary
                        fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                existing_cells[cell_key] = {
                    "arms": {rec["arm"] for rec in cell_records},
                    "rows": {rec["arm"]: rec for rec in cell_records},
                }

                # Print crisp cell decision summary
                d_full_vs_best = cell_test_primary["learned_full_hv_all_anchors"] - cell_test_primary["direct_val_best"]
                d_same_vs_best = cell_test_primary["learned_same_input_c_anchors"] - cell_test_primary["direct_val_best"]
                print(
                    f"[CELL_SUMMARY][{args.model_tag}][{ds} s={split_id} ts={train_seed}] "
                    f"RawProbe={cell_test_primary['raw_probe']:.4f} | "
                    f"DirectBest({chosen_static_arm})={cell_test_primary['direct_val_best']:.4f} | "
                    f"SameInput(C)={cell_test_primary['learned_same_input_c_anchors']:.4f} ({d_same_vs_best:+.4f}) | "
                    f"Full(64,all)={cell_test_primary['learned_full_hv_all_anchors']:.4f} ({d_full_vs_best:+.4f}) | "
                    f"Shared={cell_test_primary['shared_const_6p0']:.4f} | "
                    f"FP32flips={fp32_summary.get('top1_flips_bf16_vs_fp32', {})}"
                )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    # Two-pass parse: load --config-json as parser defaults FIRST so explicit CLI flags always take precedence
    pre_ap = argparse.ArgumentParser(add_help=False)
    pre_ap.add_argument("--config-json", default="")
    pre_args, _ = pre_ap.parse_known_args(argv)

    ap = argparse.ArgumentParser(description="v17 Direct-vs-Learned Anchor Routing Pilot & Confirmation Runner")
    ap.add_argument("--config-json", default="", help="Optional frozen JSON config file; explicit CLI flags override config defaults")
    ap.add_argument("--model-tag", default="qwen15")
    ap.add_argument("--model-path", default="")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--ledger-path", default="")
    ap.add_argument("--scores-dir", default="")
    ap.add_argument("--checkpoints-dir", default="")
    ap.add_argument("--datasets", nargs="+", default=["cora"])
    ap.add_argument("--split-ids", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--train-seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--temp-grid", nargs="+", type=float, default=list(TEMP_GRID_DEFAULT))
    ap.add_argument("--posterior-in-norm", choices=["auto", "none", "ln"], default="auto")
    ap.add_argument("--max-prompt-len", type=int, default=256)
    ap.add_argument("--val-cap", type=int, default=0, help="0 = full validation set; >0 = deterministic stratified cap")
    ap.add_argument("--test-cap", type=int, default=0, help="0 = full test set; >0 = deterministic stratified cap")
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--fp32-audit-n", type=int, default=64, help="0 disables FP32 audit; >0 audits N stratified nodes and auto-expands")
    ap.add_argument("--fp32-threshold", type=float, default=0.02, help="Delta threshold for FP32 auto-expansion trigger")
    ap.add_argument("--include-cross-ablations", action="store_true")
    ap.add_argument("--include-direct-ce", action="store_true")
    ap.add_argument("--require-cuda", action="store_true")

    if pre_args.config_json:
        with open(pre_args.config_json, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        valid_dests = {act.dest for act in ap._actions}
        cfg_defaults: Dict[str, Any] = {}
        for k, v in cfg.items():
            attr = "fp32_threshold" if k == "decision_threshold_delta" else k.replace("-", "_")
            if attr in valid_dests and attr != "config_json":
                cfg_defaults[attr] = v
        ap.set_defaults(**cfg_defaults)

    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if not args.model_path or not args.data_dir or not args.ledger_path:
        raise ValueError("--model-path, --data-dir, and --ledger-path are required")
    run_direct_vs_learned(args)


if __name__ == "__main__":
    main()
