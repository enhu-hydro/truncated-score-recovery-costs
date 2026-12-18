#!/usr/bin/env python3
"""Pre-Registered Blind 2x2 Trajectory, Multi-Seed & Second-Backbone Confirmation Runner (v18).

Implements the exact protocol in BLIND_CONFIRM_PROTOCOL_v18.json without modifying sealed paper3_rlvr_graph_r6:
  - Same-trajectory calibration checkpoints at cal_steps in {16, 64} with BIT-FOR-BIT identical step-16 basis_bank
    to v17 _build_per_split_basis_lowmem and strictly identical residual anchors extra_b, frozen probe, nodes, and scorer.
  - Evaluates four frozen readout rules strictly on validation-estimated parameters (ZERO test label or test probe leakage):
      1. orig_mean_lp         : default CandidateLabelScorer argmax(S)
      2. total_seq_lp         : length-restored argmax(S * L_c)
      3. minus_val_unp        : fixed-coefficient (1.0) subtraction of val unprompted class means argmax(S - mu_unp_val)
      4. val_nearest_centroid : diagnostic validation-calibrated nearest-centroid decoder on row-mean-centered score vectors
                                (reported strictly separately from zero-training rules)
  - Supports multi-seed learned routing (learned_same_input_c_anchors, optional learned_full_hv_all_anchors) under exact
    1,920-query GSPO 6+0 budget on the exact same split/probe/basis_16, evaluating all readout rules on learned scores too.
  - Supports optional C x C validation anchor-readout confusion matrix at step 16 vs step 64.
  - Supports both Qwen2.5-1.5B and Vicuna-7B-v1.5 (Llama-2 7B) with VRAM-safe micro-batching and KV chunking.
  - Fail-closed cell-level resume with SHA-256 verification of .npz score archives and .pt checkpoints.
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

from core.data_loader import inspect_split_mask_hashes, load_local_npz
from core.ledger import compute_data_file_sha256, compute_sha256, make_protocol_fingerprint, write_json_atomic
from core.llm_scoring import CandidateLabelScorer, PreTokenizedPrompts
from core.metrics import compute_task_metrics
from core.protocol import DATASET_REGISTRY
from run_rlvr_gpu import LatentSoftTokenAgent, _build_node_prompts
from run_rlvr_rev_gpu import _stratified_sub
from run_rlvr_v14_rebuttal_gpu import _load_llm, _make_scorer_fn, _train_frozen_encoder_and_probe
from run_rlvr_v15_micro_gpu import _collect_model_file_provenance

# Import compatibility shim & shared helpers from upgraded v17 pilot runner
from run_rlvr_v17_direct_vs_learned_gpu import (
    RestrictedAnchorSoftTokenAgent,
    _cell_arm_seed,
    _compute_embed_dispersion,
    _make_generator,
    _select_best_static_arm,
    _tensor_sha256_f32,
    _train_gspo_6p0_arm,
    build_hard_anchor_weights,
    build_soft_anchor_weights,
    map_weights_to_llm_embeds,
)


def _build_per_split_basis_trajectory(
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
    checkpoints: Sequence[int] = (16, 64),
    micro_bs: int = 4,
    kv_chunk_rows: int = 32,
) -> Dict[int, torch.Tensor]:
    """Run ONE AdamW anchor calibration trajectory saving exact basis_bank snapshots at each checkpoint.

    Guarantees:
      1. Step-16 basis_bank matches _build_per_split_basis_lowmem BIT-FOR-BIT (exact same g_b RNG order & extra_b).
      2. All checkpoints share the EXACT same residual anchors extra_b drawn right after step 16 (or min checkpoint).
      3. Steps 17..64 continue the exact same AdamW state and g_b stream without resetting optimizer moments.
    """
    ckpts_sorted = sorted(set(int(c) for c in checkpoints))
    if not ckpts_sorted or ckpts_sorted[0] <= 0:
        raise ValueError(f"Invalid calibration checkpoints: {checkpoints}")
    max_step = ckpts_sorted[-1]
    extra_step = 16 if 16 in ckpts_sorted else ckpts_sorted[0]

    n_extra = max(4, 8 - num_classes)
    cal_seed = int(split_id) * 97 + 12345
    anchor_nodes = _stratified_sub(train_idx, y_all, 32, cal_seed)
    g_b = torch.Generator(device=device).manual_seed(cal_seed)
    p_proto = nn.Parameter(torch.randn(num_classes, 4, llm_hidden, generator=g_b, device=device) * 0.02)
    opt_pr = torch.optim.AdamW([p_proto], lr=2e-2)
    proto_bs = max(16, min(32, num_classes))

    proto_snaps: Dict[int, torch.Tensor] = {}
    extra_b_shared: Optional[torch.Tensor] = None

    for step in range(1, max_step + 1):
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

        if step in ckpts_sorted:
            proto_snaps[step] = (F.layer_norm(p_proto.detach(), (llm_hidden,)) * embed_rms).detach().clone()
        if step == extra_step:
            # Draw extra_b at exact post-step-16 RNG state so step-16 basis_bank matches v17 bit-for-bit,
            # while cloning g_b state before drawing so steps 17..64 remain cleanly deterministic too.
            g_state_pre_extra = g_b.get_state()
            extra_b_shared = (
                F.normalize(torch.randn(n_extra, 4, llm_hidden, generator=g_b, device=device), dim=-1) * embed_rms * 0.35
            ).detach().clone()
            g_b.set_state(g_state_pre_extra)

    assert extra_b_shared is not None
    return {st: torch.cat([proto_snaps[st], extra_b_shared], dim=0).detach() for st in ckpts_sorted}


def fit_val_nearest_centroids(
    val_scores: np.ndarray,
    val_anchor_ids: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Fit row-mean-centered validation anchor centroids strictly on validation set (zero test access)."""
    v = np.asarray(val_scores, dtype=np.float64)
    a = np.asarray(val_anchor_ids, dtype=np.int64).reshape(-1)
    v_cent = v - v.mean(axis=1, keepdims=True)
    centroids = np.full((int(num_classes), int(v.shape[1])), np.nan, dtype=np.float64)
    for c in range(int(num_classes)):
        m = a == c
        if int(m.sum()) > 0:
            centroids[c] = v_cent[m].mean(axis=0)
    return centroids


def predict_val_nearest_centroid(scores: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Decode test/val candidate scores by minimum Euclidean distance to validation-fitted centroids."""
    s = np.asarray(scores, dtype=np.float64)
    s_cent = s - s.mean(axis=1, keepdims=True)
    num_classes = int(centroids.shape[0])
    dists = np.full((int(s.shape[0]), num_classes), np.inf, dtype=np.float64)
    for c in range(num_classes):
        if np.all(np.isfinite(centroids[c])):
            dists[:, c] = np.linalg.norm(s_cent - centroids[c][None, :], axis=1)
    return np.argmin(dists, axis=1).astype(np.int64)


def evaluate_frozen_readout_rules(
    *,
    ds: str,
    test_scores: np.ndarray,
    y_test: np.ndarray,
    probe_pred_test: np.ndarray,
    class_lengths: Sequence[int],
    val_unprompted_mean: np.ndarray,
    val_centroids: Optional[np.ndarray],
    class_names: Sequence[str],
) -> Dict[str, Any]:
    """Evaluate all frozen readout rules (zero test-label / zero test-probe fitting) + per-class breakdown."""
    sc = np.asarray(test_scores, dtype=np.float64)
    y = np.asarray(y_test, dtype=np.int64)
    p_pr = np.asarray(probe_pred_test, dtype=np.int64)
    L = np.asarray(class_lengths, dtype=np.float64)
    u_bias = np.asarray(val_unprompted_mean, dtype=np.float64)
    num_classes = int(len(class_names))

    preds_by_rule: Dict[str, np.ndarray] = {
        "orig_mean_lp": np.argmax(sc, axis=1).astype(np.int64),
        "total_seq_lp": np.argmax(sc * L[None, :], axis=1).astype(np.int64),
        "minus_val_unp": np.argmax(sc - u_bias[None, :], axis=1).astype(np.int64),
    }
    if val_centroids is not None:
        preds_by_rule["val_nearest_centroid"] = predict_val_nearest_centroid(sc, val_centroids)

    out: Dict[str, Any] = {}
    for rname, pred in preds_by_rule.items():
        # Convert hard predictions to one-hot score matrix for compute_task_metrics macro_f1 & accuracy
        oh = np.zeros((int(y.size), num_classes), dtype=np.float32)
        oh[np.arange(int(y.size)), pred] = 1.0
        tm = compute_task_metrics(ds, oh, y)
        per_class: List[Dict[str, Any]] = []
        for c in range(num_classes):
            m_probe = p_pr == c
            m_true = y == c
            n_pr = int(m_probe.sum())
            n_tr = int(m_true.sum())
            per_class.append({
                "class_id": c,
                "class_name": str(class_names[c]),
                "token_len": int(class_lengths[c]),
                "probe_assigned_n": n_pr,
                "probe_agree_n": int((pred[m_probe] == c).sum()) if n_pr > 0 else 0,
                "probe_agree_rate": (float((pred[m_probe] == c).mean()) if n_pr > 0 else None),
                "true_n": n_tr,
                "class_recall": (float((pred[m_true] == c).mean()) if n_tr > 0 else None),
            })
        out[rname] = {
            "rule_scope": ("diagnostic_val_calibrated" if rname == "val_nearest_centroid" else "zero_training_or_fixed_offset"),
            "correct": int((pred == y).sum()),
            "n_test": int(y.size),
            "accuracy": float((pred == y).mean()),
            "macro_f1": float(tm["macro_f1"]),
            "probe_agree_n": int((pred == p_pr).sum()),
            "probe_agree_rate": float((pred == p_pr).mean()),
            "per_class": per_class,
        }
    return out


def _run_cxc_val_anchor_diag(
    score_nodes_fn,
    basis_bank: torch.Tensor,
    embed_rms: float,
    val_diag_idx: torch.Tensor,
    num_classes: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Force-insert each class anchor c in {0..C-1} on identical val nodes and measure C x C readout matrix."""
    n_diag = int(val_diag_idx.numel())
    d_lat = int(basis_bank.shape[0])
    mat = np.zeros((num_classes, num_classes), dtype=np.int64)
    mean_scores = np.zeros((num_classes, num_classes), dtype=np.float64)
    margins = []
    for c in range(num_classes):
        w_oh = torch.zeros((n_diag, d_lat), dtype=torch.float32, device=device)
        w_oh[:, c] = 1.0
        with torch.no_grad():
            st = map_weights_to_llm_embeds(w_oh, basis_bank, embed_rms)
            sc = score_nodes_fn(val_diag_idx, st).float().cpu().numpy()
        preds = np.argmax(sc, axis=1)
        for p in preds.tolist():
            mat[c, int(p)] += 1
        mean_scores[c] = sc.mean(axis=0)
        other = np.ones(num_classes, dtype=bool)
        other[c] = False
        margins.append(float((sc[:, c] - sc[:, other].max(axis=1)).mean()))
    return {
        "n_val_diag": n_diag,
        "readout_matrix": mat.tolist(),
        "diag_nominal_rates": [float(mat[c, c]) / max(1, n_diag) for c in range(num_classes)],
        "mean_scores": [[round(float(v), 4) for v in row] for row in mean_scores],
        "mean_own_margins": [round(float(x), 4) for x in margins],
    }


def _load_completed_cells(ledger_path: str) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    done: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    if not os.path.isfile(ledger_path):
        return done
    with open(ledger_path, "r", encoding="utf-8") as fh:
        for ln_no, ln in enumerate(fh, start=1):
            ln = ln.strip()
            if not ln:
                continue
            rec = json.loads(ln)
            raw_sid = rec.get("split_id")
            if type(raw_sid) is not int:
                raise RuntimeError(f"Fail-closed resume guard: non-integer split_id at line {ln_no}: {raw_sid!r}")
            ck = (str(rec["model_tag"]), str(rec["dataset"]), raw_sid)
            if ck in done:
                raise RuntimeError(f"Duplicate blind-confirm cell {ck} at line {ln_no}")
            done[ck] = rec
    return done


def _is_hex64(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(ch in "0123456789abcdefABCDEF" for ch in val)


def _expected_static_arms_for_step(cal_step: int) -> Tuple[str, ...]:
    """Derive exact protocol-mandated static candidate arm set independently of untrusted ledger entries."""
    t_grid = (0.5, 1.0, 2.0) if int(cal_step) == 16 else (0.5, 1.0)
    return ("direct_hard_anchor",) + tuple(f"direct_soft_t{tv:.1f}" for tv in t_grid)


def _validate_readout_rules_dict(
    rr_obj: Any,
    req_rules: set,
    ctx: str,
    expected_n_test: Optional[int] = None,
    expected_num_classes: Optional[int] = None,
) -> None:
    if not isinstance(rr_obj, dict) or not req_rules.issubset(set(rr_obj.keys())):
        raise RuntimeError(f"Fail-closed resume guard: missing/malformed readout_rules for {ctx}")
    for r_k, r_ent in rr_obj.items():
        if not isinstance(r_ent, dict):
            raise RuntimeError(f"Fail-closed resume guard: malformed readout_rules[{r_k!r}] for {ctx}")
        for m_k in ("accuracy", "macro_f1", "probe_agree_rate"):
            if m_k not in r_ent:
                raise RuntimeError(f"Fail-closed resume guard: missing {m_k!r} in readout_rules[{r_k!r}] for {ctx}")
            mv = r_ent.get(m_k)
            if isinstance(mv, bool) or not isinstance(mv, (int, float)) or not math.isfinite(float(mv)) or not (0.0 <= float(mv) <= 1.0):
                raise RuntimeError(f"Fail-closed resume guard: out-of-range/invalid {m_k}={mv!r} in readout_rules[{r_k!r}] for {ctx}")
        for i_k in ("correct", "probe_agree_n", "n_test"):
            if i_k not in r_ent:
                raise RuntimeError(f"Fail-closed resume guard: missing {i_k!r} in readout_rules[{r_k!r}] for {ctx}")
            iv = r_ent.get(i_k)
            if type(iv) is not int or iv < 0:
                raise RuntimeError(f"Fail-closed resume guard: non-integer/negative {i_k}={iv!r} in readout_rules[{r_k!r}] for {ctx}")
        nt_v = r_ent["n_test"]
        if nt_v <= 0 or (expected_n_test is not None and nt_v != int(expected_n_test)):
            raise RuntimeError(
                f"Fail-closed resume guard: inconsistent n_test={nt_v!r} (expected {expected_n_test!r}) in readout_rules[{r_k!r}] for {ctx}"
            )
        if r_ent["correct"] > nt_v or r_ent["probe_agree_n"] > nt_v:
            raise RuntimeError(f"Fail-closed resume guard: count exceeds n_test={nt_v} in readout_rules[{r_k!r}] for {ctx}")
        if abs(float(r_ent["accuracy"]) - (float(r_ent["correct"]) / float(nt_v))) > 1e-6:
            raise RuntimeError(f"Fail-closed resume guard: accuracy/correct mismatch in readout_rules[{r_k!r}] for {ctx}")
        if abs(float(r_ent["probe_agree_rate"]) - (float(r_ent["probe_agree_n"]) / float(nt_v))) > 1e-6:
            raise RuntimeError(f"Fail-closed resume guard: probe_agree_rate/probe_agree_n mismatch in readout_rules[{r_k!r}] for {ctx}")
        if "per_class" in r_ent:
            pc = r_ent["per_class"]
            if not isinstance(pc, list) or (expected_num_classes is not None and len(pc) != int(expected_num_classes)):
                raise RuntimeError(f"Fail-closed resume guard: malformed per_class in readout_rules[{r_k!r}] for {ctx}")
            sum_pa = 0
            sum_ag = 0
            sum_tr = 0
            for ci_e, ce_pc in enumerate(pc):
                if not isinstance(ce_pc, dict) or type(ce_pc.get("class_id")) is not int or ce_pc["class_id"] != ci_e:
                    raise RuntimeError(f"Fail-closed resume guard: malformed per_class[{ci_e}] in readout_rules[{r_k!r}] for {ctx}")
                for pk in ("token_len", "probe_assigned_n", "probe_agree_n", "true_n"):
                    pv = ce_pc.get(pk)
                    if type(pv) is not int or pv < 0 or (pk == "token_len" and pv <= 0):
                        raise RuntimeError(f"Fail-closed resume guard: invalid per_class[{ci_e}][{pk!r}]={pv!r} in readout_rules[{r_k!r}] for {ctx}")
                if ce_pc["probe_agree_n"] > ce_pc["probe_assigned_n"]:
                    raise RuntimeError(f"Fail-closed resume guard: per_class[{ci_e}] probe_agree_n > probe_assigned_n in readout_rules[{r_k!r}] for {ctx}")
                for rpk in ("probe_agree_rate", "class_recall"):
                    rpv = ce_pc.get(rpk)
                    if rpv is not None and (isinstance(rpv, bool) or not isinstance(rpv, (int, float)) or not math.isfinite(float(rpv)) or not (0.0 <= float(rpv) <= 1.0)):
                        raise RuntimeError(f"Fail-closed resume guard: invalid per_class[{ci_e}][{rpk!r}]={rpv!r} in readout_rules[{r_k!r}] for {ctx}")
                sum_pa += ce_pc["probe_assigned_n"]
                sum_ag += ce_pc["probe_agree_n"]
                sum_tr += ce_pc["true_n"]
            if sum_pa != nt_v or sum_tr != nt_v or sum_ag != r_ent["probe_agree_n"]:
                raise RuntimeError(f"Fail-closed resume guard: per_class count sums inconsistent in readout_rules[{r_k!r}] for {ctx}")


def _check_blind_resume(
    ck: Tuple[str, str, int],
    done_cells: Dict[Tuple[str, str, int], Dict[str, Any]],
    npz_path: str,
    ckpt_path: str,
    expected_meta: Optional[Dict[str, Any]] = None,
) -> str:
    if ck not in done_cells:
        if os.path.isfile(npz_path) or os.path.isfile(ckpt_path):
            raise RuntimeError(f"Fail-closed resume guard: orphaned artifact for {ck}: {npz_path} / {ckpt_path}")
        return "run"
    if expected_meta is None:
        raise RuntimeError(f"Fail-closed resume guard: refusing to skip completed cell {ck} without expected_meta validation")
    rec = done_cells[ck]
    if type(rec.get("split_id")) is not int or rec["split_id"] != int(ck[2]):
        raise RuntimeError(f"Fail-closed resume guard: non-integer/mismatched split_id for {ck}: {rec.get('split_id')!r}")
    for k_req in (
        "protocol_sha256",
        "part",
        "role",
        "data_file_sha256",
        "split_mask_sha256",
        "attn_implementation",
        "dtype",
        "scorer_version",
        "val_ids_sha256",
        "test_ids_sha256",
    ):
        if k_req in expected_meta and rec.get(k_req) != expected_meta[k_req]:
            raise RuntimeError(
                f"Fail-closed resume guard: {k_req} mismatch or missing for {ck}: "
                f"ledger={rec.get(k_req)!r} vs current={expected_meta[k_req]!r}"
            )
    for k_id_h in ("val_ids_sha256", "test_ids_sha256"):
        if not _is_hex64(rec.get(k_id_h)):
            raise RuntimeError(f"Fail-closed resume guard: missing/invalid {k_id_h} for {ck}: {rec.get(k_id_h)!r}")
    for k_int in ("eval_batch_size", "cal_micro_bs", "cal_kv_chunk", "eval_kv_chunk", "max_prompt_len"):
        if k_int in expected_meta:
            got_iv = rec.get(k_int)
            if type(got_iv) is not int or got_iv != int(expected_meta[k_int]):
                raise RuntimeError(
                    f"Fail-closed resume guard: {k_int} mismatch, non-integer, or missing for {ck}: "
                    f"ledger={got_iv!r} vs current={expected_meta[k_int]!r}"
                )
    exp_cs: List[int] = []
    if "cal_steps" in expected_meta:
        got_cs = rec.get("cal_steps")
        exp_cs = [int(x) for x in expected_meta["cal_steps"]]
        if not isinstance(got_cs, list) or any(type(x) is not int for x in got_cs) or got_cs != exp_cs:
            raise RuntimeError(
                f"Fail-closed resume guard: cal_steps mismatch or missing for {ck}: ledger={got_cs!r} vs current={exp_cs!r}"
            )
    if "model_provenance" in expected_meta:
        exp_mp = expected_meta["model_provenance"]
        got_mp = rec.get("model_provenance")
        if not isinstance(got_mp, dict):
            raise RuntimeError(f"Fail-closed resume guard: missing model_provenance for {ck}")
        for mp_k in ("model_identity_sha256", "embed_weight_head_4096_f32_sha256", "embed_weight_full_f32_sha256", "key_file_sha256"):
            if mp_k in exp_mp and got_mp.get(mp_k) != exp_mp.get(mp_k):
                raise RuntimeError(
                    f"Fail-closed resume guard: model_provenance[{mp_k!r}] mismatch for {ck}: "
                    f"ledger={got_mp.get(mp_k)!r} vs current={exp_mp.get(mp_k)!r}"
                )
    # Require strict positive integer test_node_count and val_node_count unconditionally
    for cnt_k in ("val_node_count", "test_node_count"):
        got_cnt = rec.get(cnt_k)
        if type(got_cnt) is not int or got_cnt <= 0:
            raise RuntimeError(f"Fail-closed resume guard: missing or non-integer {cnt_k} for {ck}: {got_cnt!r}")
    for cap_k, cnt_k in (("val_cap", "val_node_count"), ("test_cap", "test_node_count")):
        if cap_k in expected_meta:
            cap_v = int(expected_meta[cap_k])
            got_cap = rec.get(cap_k)
            if type(got_cap) is not int or got_cap != cap_v:
                raise RuntimeError(
                    f"Fail-closed resume guard: {cap_k} mismatch, non-integer, or missing for {ck}: ledger={got_cap!r} vs current={cap_v}"
                )
            if cap_v > 0 and rec[cnt_k] > cap_v:
                raise RuntimeError(
                    f"Fail-closed resume guard: {cnt_k}={rec[cnt_k]} exceeds current {cap_k}={cap_v} for {ck}"
                )
    # Independently derive canonical class names & count from dataset registry
    ds_k = ck[1]
    if ds_k not in DATASET_REGISTRY:
        raise RuntimeError(f"Fail-closed resume guard: unknown dataset {ds_k!r} for {ck}")
    exp_class_names = list(DATASET_REGISTRY[ds_k].class_names)
    exp_num_classes = len(exp_class_names)
    cn_list = rec.get("class_names")
    if exp_num_classes < 2 or not isinstance(cn_list, list) or cn_list != exp_class_names:
        raise RuntimeError(
            f"Fail-closed resume guard: invalid/mismatched class_names for {ck}: "
            f"ledger={cn_list!r} vs expected={exp_class_names!r}"
        )
    # Require intact trajectory_2x2 with protocol-derived static arm sets, valid chosen arm, readout_rules, and non-empty summary
    traj = rec.get("trajectory_2x2")
    if not isinstance(traj, dict) or not traj:
        raise RuntimeError(f"Fail-closed resume guard: missing/malformed trajectory_2x2 for {ck}")
    check_steps = exp_cs if exp_cs else [int(x) for x in rec.get("cal_steps", [16, 64])]
    # Require cxc_val_diag dict present (and populated with valid C x C matrices whenever required or non-empty)
    if "cxc_val_diag" not in rec or not isinstance(rec.get("cxc_val_diag"), dict):
        raise RuntimeError(f"Fail-closed resume guard: missing/malformed cxc_val_diag for {ck}")
    cxc_obj = rec["cxc_val_diag"]
    if expected_meta.get("run_cxc_val_diag") is True or len(cxc_obj) > 0:
        for st_cxc in check_steps:
            tk_cxc = f"cal_{int(st_cxc)}"
            ce = cxc_obj.get(tk_cxc)
            if not isinstance(ce, dict):
                raise RuntimeError(f"Fail-closed resume guard: cxc_val_diag missing {tk_cxc!r} for {ck}")
            nvd = ce.get("n_val_diag")
            if type(nvd) is not int or nvd <= 0:
                raise RuntimeError(f"Fail-closed resume guard: missing/non-integer n_val_diag={nvd!r} in cxc_val_diag[{tk_cxc!r}] for {ck}")
            rmat = ce.get("readout_matrix")
            drates = ce.get("diag_nominal_rates")
            if (
                not isinstance(rmat, list)
                or len(rmat) != exp_num_classes
                or any(
                    not isinstance(row_m, list)
                    or len(row_m) != exp_num_classes
                    or any(type(cell_v) is not int or cell_v < 0 or cell_v > nvd for cell_v in row_m)
                    or sum(row_m) != nvd
                    for row_m in rmat
                )
                or not isinstance(drates, list)
                or len(drates) != exp_num_classes
                or any(
                    isinstance(v, bool)
                    or not isinstance(v, (int, float))
                    or not math.isfinite(float(v))
                    or not (0.0 <= float(v) <= 1.0)
                    or abs(float(v) - (float(rmat[idx_c][idx_c]) / float(nvd))) > 1e-6
                    for idx_c, v in enumerate(drates)
                )
            ):
                raise RuntimeError(f"Fail-closed resume guard: malformed cxc_val_diag[{tk_cxc!r}] for {ck}")
            if "mean_own_margins" in ce:
                mom = ce["mean_own_margins"]
                if not isinstance(mom, list) or len(mom) != exp_num_classes or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in mom):
                    raise RuntimeError(f"Fail-closed resume guard: malformed mean_own_margins in cxc_val_diag[{tk_cxc!r}] for {ck}")
            if "mean_scores" in ce:
                msc = ce["mean_scores"]
                if (
                    not isinstance(msc, list)
                    or len(msc) != exp_num_classes
                    or any(
                        not isinstance(row_s, list)
                        or len(row_s) != exp_num_classes
                        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in row_s)
                        for row_s in msc
                    )
                ):
                    raise RuntimeError(f"Fail-closed resume guard: malformed mean_scores in cxc_val_diag[{tk_cxc!r}] for {ck}")
    expected_static_npz_keys: List[Tuple[str, str]] = []
    for st_step in check_steps:
        tk = f"cal_{int(st_step)}"
        t_entry = traj.get(tk)
        if not isinstance(t_entry, dict):
            raise RuntimeError(f"Fail-closed resume guard: trajectory_2x2 missing {tk!r} for {ck}")
        if not _is_hex64(t_entry.get("basis_sha256")) or type(t_entry.get("cal_steps")) is not int or t_entry["cal_steps"] != int(st_step):
            raise RuntimeError(f"Fail-closed resume guard: malformed trajectory_2x2[{tk!r}] metadata for {ck}")
        exp_sa_tuple = _expected_static_arms_for_step(int(st_step))
        s_arms = t_entry.get("static_arms")
        if not isinstance(s_arms, dict) or set(s_arms.keys()) != set(exp_sa_tuple):
            missing_sa = sorted(set(exp_sa_tuple) - set(s_arms.keys())) if isinstance(s_arms, dict) else list(exp_sa_tuple)
            extra_sa = sorted(set(s_arms.keys()) - set(exp_sa_tuple)) if isinstance(s_arms, dict) else []
            raise RuntimeError(
                f"Fail-closed resume guard: trajectory_2x2[{tk!r}] missing/mismatched static_arms for {ck}: "
                f"missing={missing_sa}, extra={extra_sa}"
            )
        for sa_name in exp_sa_tuple:
            sa_obj = s_arms.get(sa_name)
            if not isinstance(sa_obj, dict):
                raise RuntimeError(f"Fail-closed resume guard: malformed static arm {sa_name!r} in {tk} for {ck}")
            vp_v = sa_obj.get("val_orig_primary")
            if isinstance(vp_v, bool) or not isinstance(vp_v, (int, float)) or not math.isfinite(float(vp_v)) or not (0.0 <= float(vp_v) <= 1.0):
                raise RuntimeError(f"Fail-closed resume guard: invalid val_orig_primary for {tk}/{sa_name} on {ck}")
            req_rules = {"orig_mean_lp", "total_seq_lp", "minus_val_unp"}
            if sa_name == "direct_hard_anchor":
                req_rules.add("val_nearest_centroid")
            _validate_readout_rules_dict(
                sa_obj.get("readout_rules"),
                req_rules,
                f"{tk}/{sa_name} on {ck}",
                expected_n_test=rec["test_node_count"],
                expected_num_classes=exp_num_classes,
            )
            expected_static_npz_keys.append((f"scores__{tk}__{sa_name}", f"val_scores__{tk}__{sa_name}"))
        chosen_arm = t_entry.get("chosen_static_arm_orig")
        if not isinstance(chosen_arm, str) or chosen_arm not in exp_sa_tuple:
            raise RuntimeError(
                f"Fail-closed resume guard: invalid chosen_static_arm_orig={chosen_arm!r} in {tk} for {ck} (expected one of {exp_sa_tuple})"
            )
        dvb_obj = t_entry.get("direct_val_best_orig")
        if not isinstance(dvb_obj, dict) or not dvb_obj or dvb_obj != s_arms[chosen_arm]:
            raise RuntimeError(
                f"Fail-closed resume guard: missing/empty/inconsistent direct_val_best_orig in {tk} for {ck}"
            )
    if "expected_learned_seeds" in expected_meta:
        la = rec.get("learned_arms")
        if not isinstance(la, dict):
            raise RuntimeError(f"Fail-closed resume guard: missing/malformed learned_arms for {ck}")
        for arm_k, exp_seeds in expected_meta["expected_learned_seeds"].items():
            arm_entries = la.get(arm_k)
            if not isinstance(arm_entries, list):
                raise RuntimeError(f"Fail-closed resume guard: missing/malformed learned_arms[{arm_k!r}] for {ck}")
            got_seeds: List[int] = []
            for x in arm_entries:
                if not isinstance(x, dict) or type(x.get("train_seed")) is not int:
                    raise RuntimeError(
                        f"Fail-closed resume guard: non-integer learned train_seed on {ck} {arm_k}: {x.get('train_seed') if isinstance(x, dict) else x!r}"
                    )
                _validate_readout_rules_dict(
                    x.get("readout_rules"),
                    {"orig_mean_lp", "total_seq_lp", "minus_val_unp", "val_nearest_centroid"},
                    f"learned/{arm_k}/ts{x['train_seed']} on {ck}",
                    expected_n_test=rec["test_node_count"],
                    expected_num_classes=exp_num_classes,
                )
                got_seeds.append(x["train_seed"])
            if got_seeds != [int(s) for s in exp_seeds]:
                raise RuntimeError(
                    f"Fail-closed resume guard: learned seeds mismatch on {ck} {arm_k}: "
                    f"ledger={got_seeds} vs current={exp_seeds}"
                )
    if not _is_hex64(rec.get("npz_sha256")) or not os.path.isfile(npz_path) or compute_sha256(npz_path).lower() != str(rec["npz_sha256"]).lower():
        raise RuntimeError(f"Fail-closed resume guard: .npz SHA mismatch for {ck}")
    if not _is_hex64(rec.get("ckpt_sha256")) or not os.path.isfile(ckpt_path) or compute_sha256(ckpt_path).lower() != str(rec["ckpt_sha256"]).lower():
        raise RuntimeError(f"Fail-closed resume guard: .pt SHA mismatch for {ck}")
    # Inspect actual on-disk .npz arrays: node counts, ID order hashes, 2D (N, C) shapes, and finiteness
    with np.load(npz_path) as z_npz:
        for req_arr in (
            "test_node_ids",
            "y_test",
            "val_node_ids",
            "y_val",
            "scores__raw_probe",
            "val_scores__raw_probe",
            "scores__unprompted",
            "val_scores__unprompted",
        ):
            if req_arr not in z_npz.files:
                raise RuntimeError(f"Fail-closed resume guard: .npz missing array {req_arr!r} for {ck}")
        te_ids = np.asarray(z_npz["test_node_ids"], dtype=np.int64)
        va_ids = np.asarray(z_npz["val_node_ids"], dtype=np.int64)
        y_te_arr = np.asarray(z_npz["y_test"], dtype=np.int64)
        y_va_arr = np.asarray(z_npz["y_val"], dtype=np.int64)
        if te_ids.ndim != 1 or y_te_arr.shape != te_ids.shape or va_ids.ndim != 1 or y_va_arr.shape != va_ids.shape:
            raise RuntimeError(f"Fail-closed resume guard: .npz ID/label length/shape mismatch for {ck}")
        n_te_npz = int(te_ids.size)
        n_va_npz = int(va_ids.size)
        if rec["test_node_count"] != n_te_npz:
            raise RuntimeError(
                f"Fail-closed resume guard: test_node_count mismatch for {ck}: "
                f"ledger={rec['test_node_count']} vs npz={n_te_npz}"
            )
        if rec["val_node_count"] != n_va_npz:
            raise RuntimeError(
                f"Fail-closed resume guard: val_node_count mismatch for {ck}: "
                f"ledger={rec['val_node_count']} vs npz={n_va_npz}"
            )
        if hashlib.sha256(te_ids.tobytes()).hexdigest().lower() != str(rec["test_ids_sha256"]).lower():
            raise RuntimeError(f"Fail-closed resume guard: test_ids_sha256 mismatch vs .npz for {ck}")
        if hashlib.sha256(va_ids.tobytes()).hexdigest().lower() != str(rec["val_ids_sha256"]).lower():
            raise RuntimeError(f"Fail-closed resume guard: val_ids_sha256 mismatch vs .npz for {ck}")

        def _check_score_pair(sk_name: str, vsk_name: str, kind: str) -> None:
            if sk_name not in z_npz.files or vsk_name not in z_npz.files:
                raise RuntimeError(f"Fail-closed resume guard: .npz missing {kind} score arrays {sk_name}/{vsk_name} for {ck}")
            s_a, vs_a = np.asarray(z_npz[sk_name]), np.asarray(z_npz[vsk_name])
            if s_a.ndim != 2 or int(s_a.shape[0]) != n_te_npz or vs_a.ndim != 2 or int(vs_a.shape[0]) != n_va_npz:
                raise RuntimeError(f"Fail-closed resume guard: .npz row count mismatch on {sk_name}/{vsk_name} for {ck}")
            if int(s_a.shape[1]) != exp_num_classes or int(vs_a.shape[1]) != exp_num_classes:
                raise RuntimeError(
                    f"Fail-closed resume guard: .npz shape mismatch on {sk_name}/{vsk_name} for {ck}: "
                    f"test={s_a.shape}, val={vs_a.shape}, expected_cols={exp_num_classes}"
                )
            if not np.all(np.isfinite(s_a)) or not np.all(np.isfinite(vs_a)):
                raise RuntimeError(f"Fail-closed resume guard: .npz non-finite score values on {sk_name}/{vsk_name} for {ck}")

        for sk, vsk in [
            ("scores__raw_probe", "val_scores__raw_probe"),
            ("scores__unprompted", "val_scores__unprompted"),
            *expected_static_npz_keys,
        ]:
            _check_score_pair(sk, vsk, "static/base")
        if "expected_learned_seeds" in expected_meta:
            for arm_k, exp_seeds in expected_meta["expected_learned_seeds"].items():
                for ts_s in exp_seeds:
                    _check_score_pair(f"scores__{arm_k}__ts{int(ts_s)}", f"val_scores__{arm_k}__ts{int(ts_s)}", "learned")
        # Recompute validation static-arm scores and deterministic winner directly from on-disk .npz arrays
        for st_step in check_steps:
            tk = f"cal_{int(st_step)}"
            exp_sa_tuple = _expected_static_arms_for_step(int(st_step))
            recomp_val_scores: Dict[str, float] = {}
            for sa_name in exp_sa_tuple:
                v_arr = np.asarray(z_npz[f"val_scores__{tk}__{sa_name}"])
                recomp_vp = float(compute_task_metrics(ds_k, v_arr, y_va_arr)["primary_metric"])
                ledger_vp = float(traj[tk]["static_arms"][sa_name]["val_orig_primary"])
                if abs(recomp_vp - ledger_vp) > 1e-9:
                    raise RuntimeError(
                        f"Fail-closed resume guard: val_orig_primary mismatch vs .npz for {tk}/{sa_name} on {ck}: "
                        f"ledger={ledger_vp} vs recomputed={recomp_vp}"
                    )
                recomp_val_scores[sa_name] = recomp_vp
            recomp_chosen = _select_best_static_arm(recomp_val_scores)
            if traj[tk]["chosen_static_arm_orig"] != recomp_chosen:
                raise RuntimeError(
                    f"Fail-closed resume guard: chosen_static_arm_orig={traj[tk]['chosen_static_arm_orig']!r} contradicts "
                    f"recomputed validation winner={recomp_chosen!r} in {tk} for {ck}"
                )
    return "skip"


def run_blind_confirm(args: argparse.Namespace) -> None:
    with open(args.protocol_json, "r", encoding="utf-8") as fh:
        proto = json.load(fh)
    proto_sha = compute_sha256(args.protocol_json)
    part_cfg = proto[args.part]

    model_tag = str(part_cfg["model_tag"])
    val_cap = int(part_cfg["val_cap"])
    test_cap = int(part_cfg["test_cap"])
    eval_bs = int(part_cfg["eval_batch_size"])
    cal_micro_bs = int(part_cfg["cal_micro_bs"])
    cal_kv_chunk = int(part_cfg["cal_kv_chunk"])
    eval_kv_chunk = int(part_cfg["eval_kv_chunk"])
    cal_ckpts = tuple(int(x) for x in proto["factorial_2x2"]["factor_a_calibration_steps_same_trajectory"])

    cells = list(part_cfg["cells_2x2"])
    if args.only_datasets:
        allow = set(args.only_datasets)
        cells = [c for c in cells if c["dataset"] in allow]
    if args.only_split_ids:
        allow_s = set(int(x) for x in args.only_split_ids)
        cells = [c for c in cells if int(c["split_id"]) in allow_s]

    os.makedirs(args.out_dir, exist_ok=True)
    scores_dir = os.path.join(args.out_dir, "node_scores")
    ckpts_dir = os.path.join(args.out_dir, "checkpoints")
    os.makedirs(scores_dir, exist_ok=True)
    os.makedirs(ckpts_dir, exist_ok=True)
    ledger_path = os.path.join(args.out_dir, f"blind_confirm_{model_tag}.jsonl")
    done_cells = _load_completed_cells(ledger_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError("--require-cuda requested but CUDA unavailable")

    dtype_main = torch.bfloat16 if device.type == "cuda" else torch.float32
    t_load0 = time.perf_counter()
    tok, llm, attn_impl = _load_llm(args.model_path, device, dtype_main)
    llm_hidden = int(llm.config.hidden_size)
    embed_layer = llm.get_input_embeddings()
    embed_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-3).item())
    model_prov = _collect_model_file_provenance(args.model_path, embed_layer)
    print(f"[MODEL_LOADED][{model_tag}] hidden={llm_hidden} dtype={dtype_main} attn={attn_impl} load_sec={time.perf_counter()-t_load0:.1f}s")

    for cell in cells:
        ds = str(cell["dataset"])
        split_id = int(cell["split_id"])
        role = str(cell["role"])
        ck = (model_tag, ds, split_id)
        npz_path = os.path.join(scores_dir, f"{model_tag}__{ds}__s{split_id}.npz")
        ckpt_path = os.path.join(ckpts_dir, f"{model_tag}__{ds}__s{split_id}.pt")
        data_fp = os.path.join(args.data_dir, f"{ds}.npz")
        dsha = compute_data_file_sha256(data_fp, ds)
        split_sha = inspect_split_mask_hashes(data_fp, ds, [split_id])[split_id]
        exp_learned_seeds: Dict[str, List[int]] = {}
        for arm_k, sl_k in (
            ("learned_same_input_c_anchors", "learned_same_seeds"),
            ("learned_full_hv_all_anchors", "learned_full_seeds"),
        ):
            if args.skip_learned:
                exp_learned_seeds[arm_k] = []
            else:
                s_lst = [int(x) for x in cell.get(sl_k, [])]
                if args.max_learned_seeds is not None:
                    s_lst = s_lst[: int(args.max_learned_seeds)]
                exp_learned_seeds[arm_k] = s_lst
        bundle = load_local_npz(data_fp, ds, split_id=split_id, add_self_loops=False, device=device)
        val_eval_idx = (
            bundle.val_idx
            if val_cap <= 0 or int(bundle.val_idx.numel()) <= val_cap
            else _stratified_sub(bundle.val_idx, bundle.y, val_cap, split_id + 17)
        )
        test_eval_idx = (
            bundle.test_idx
            if test_cap <= 0 or int(bundle.test_idx.numel()) <= test_cap
            else _stratified_sub(bundle.test_idx, bundle.y, test_cap, split_id + 29)
        )
        val_ids_sha = hashlib.sha256(val_eval_idx.detach().cpu().numpy().astype(np.int64).tobytes()).hexdigest()
        test_ids_sha = hashlib.sha256(test_eval_idx.detach().cpu().numpy().astype(np.int64).tobytes()).hexdigest()
        expected_meta = {
            "protocol_sha256": proto_sha,
            "part": args.part,
            "role": role,
            "data_file_sha256": dsha,
            "split_mask_sha256": split_sha,
            "attn_implementation": attn_impl,
            "dtype": str(dtype_main),
            "scorer_version": "v2_aligned_pos_ids",
            "val_ids_sha256": val_ids_sha,
            "test_ids_sha256": test_ids_sha,
            "val_cap": val_cap,
            "test_cap": test_cap,
            "eval_batch_size": int(eval_bs),
            "cal_micro_bs": int(cal_micro_bs),
            "cal_kv_chunk": int(cal_kv_chunk),
            "eval_kv_chunk": int(eval_kv_chunk),
            "max_prompt_len": 256,
            "cal_steps": list(cal_ckpts),
            "run_cxc_val_diag": bool(cell.get("run_cxc_val_diag", False)),
            "model_provenance": model_prov,
            "expected_learned_seeds": exp_learned_seeds,
        }
        if _check_blind_resume(ck, done_cells, npz_path, ckpt_path, expected_meta=expected_meta) == "skip":
            print(f"[SKIP_BLIND_CELL][{model_tag}][{ds} s={split_id}] verified intact.")
            continue

        t_cell0 = time.perf_counter()
        spec = DATASET_REGISTRY[ds]
        num_classes = int(spec.num_classes)
        scorer = CandidateLabelScorer(tok, spec.class_names, device=device)

        np.random.seed(split_id)
        torch.manual_seed(split_id)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(split_id)
        gen_split = _make_generator(split_id + 100, device)

        ptok = PreTokenizedPrompts(tok, _build_node_prompts(ds, bundle, max_neighbors=3), max_length=256)
        y_val_np = bundle.y[val_eval_idx].cpu().numpy()
        y_test_np = bundle.y[test_eval_idx].cpu().numpy()

        # 1. Exact same-trajectory 16-step & 64-step calibration + shared frozen probe
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        t_cal0 = time.perf_counter()
        basis_map = _build_per_split_basis_trajectory(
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
            checkpoints=cal_ckpts,
            micro_bs=cal_micro_bs,
            kv_chunk_rows=cal_kv_chunk,
        )
        enc = _train_frozen_encoder_and_probe(ds, bundle, test_eval_idx, gen_split, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            cal_peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
            torch.cuda.empty_cache()
        else:
            cal_peak_vram_mb = 0.0
        cal_wall_sec = float(time.perf_counter() - t_cal0)

        h_fixed = enc["h_fixed"]
        probe_post = enc["probe_post_all"]
        d_lat = int(basis_map[cal_ckpts[0]].shape[0])
        p_val_np = probe_post[val_eval_idx].float().cpu().numpy()
        p_test_np = probe_post[test_eval_idx].float().cpu().numpy()
        probe_pred_val = np.argmax(p_val_np, axis=1).astype(np.int64)
        probe_pred_test = np.argmax(p_test_np, axis=1).astype(np.int64)
        raw_probe_tm = compute_task_metrics(ds, p_test_np, y_test_np)

        _raw_sc = _make_scorer_fn(llm, embed_layer, scorer, ptok, device, eval_bs, model_tag)
        score_nodes = lambda idx_t, st_t=None: _raw_sc(idx_t, st_t, kv_chunk=eval_kv_chunk)

        # 2. Unprompted baseline on val (for minus_val_unp fixed bias) & test
        with torch.no_grad():
            sc_unp_val = score_nodes(val_eval_idx, None).float().cpu().numpy()
            sc_unp_test = score_nodes(test_eval_idx, None).float().cpu().numpy()
        val_unp_mean = sc_unp_val.mean(axis=0).astype(np.float64)

        npz_payload: Dict[str, np.ndarray] = {
            "val_node_ids": val_eval_idx.detach().cpu().numpy().astype(np.int64),
            "test_node_ids": test_eval_idx.detach().cpu().numpy().astype(np.int64),
            "y_val": y_val_np.astype(np.int64),
            "y_test": y_test_np.astype(np.int64),
            "val_scores__raw_probe": p_val_np.astype(np.float32),
            "scores__raw_probe": p_test_np.astype(np.float32),
            "val_scores__unprompted": sc_unp_val.astype(np.float32),
            "scores__unprompted": sc_unp_test.astype(np.float32),
        }

        # 3. Evaluate 2x2 factorial across cal_steps in {16, 64}
        traj_results: Dict[str, Any] = {}
        cxc_diag: Dict[str, Any] = {}
        for c_step in cal_ckpts:
            bb = basis_map[c_step]
            step_key = f"cal_{c_step}"
            step_out: Dict[str, Any] = {
                "cal_steps": int(c_step),
                "basis_sha256": _tensor_sha256_f32(bb),
                "static_arms": {},
            }

            # Static weight candidates: Hard + Soft(0.5, 1.0, 2.0) at step 16; Hard + Soft(0.5, 1.0) at step 64
            t_grid_step = (0.5, 1.0, 2.0) if c_step == 16 else (0.5, 1.0)
            w_specs = [
                (
                    "direct_hard_anchor",
                    build_hard_anchor_weights(probe_post[val_eval_idx], d_lat),
                    build_hard_anchor_weights(probe_post[test_eval_idx], d_lat),
                )
            ]
            for tv in t_grid_step:
                w_specs.append((
                    f"direct_soft_t{tv:.1f}",
                    build_soft_anchor_weights(probe_post[val_eval_idx], d_lat, temperature=tv),
                    build_soft_anchor_weights(probe_post[test_eval_idx], d_lat, temperature=tv),
                ))

            val_static_orig: Dict[str, float] = {}
            val_centroids_hard: Optional[np.ndarray] = None
            for s_arm, wv, wt in w_specs:
                with torch.no_grad():
                    stv = map_weights_to_llm_embeds(wv, bb, embed_rms)
                    stt = map_weights_to_llm_embeds(wt, bb, embed_rms)
                    scv = score_nodes(val_eval_idx, stv).float().cpu().numpy()
                    sct = score_nodes(test_eval_idx, stt).float().cpu().numpy()
                npz_payload[f"val_scores__{step_key}__{s_arm}"] = scv.astype(np.float32)
                npz_payload[f"scores__{step_key}__{s_arm}"] = sct.astype(np.float32)
                vp_orig = float(compute_task_metrics(ds, scv, y_val_np)["primary_metric"])
                val_static_orig[s_arm] = vp_orig
                if s_arm == "direct_hard_anchor":
                    val_centroids_hard = fit_val_nearest_centroids(scv, probe_pred_val, num_classes)
                rules_eval = evaluate_frozen_readout_rules(
                    ds=ds,
                    test_scores=sct,
                    y_test=y_test_np,
                    probe_pred_test=probe_pred_test,
                    class_lengths=scorer.class_lengths,
                    val_unprompted_mean=val_unp_mean,
                    val_centroids=(val_centroids_hard if s_arm == "direct_hard_anchor" else None),
                    class_names=spec.class_names,
                )
                step_out["static_arms"][s_arm] = {
                    "val_orig_primary": vp_orig,
                    "embed_disp": _compute_embed_dispersion(stt),
                    "readout_rules": rules_eval,
                }

            chosen = _select_best_static_arm(val_static_orig)
            step_out["chosen_static_arm_orig"] = chosen
            step_out["direct_val_best_orig"] = step_out["static_arms"][chosen]
            traj_results[step_key] = step_out

            hd = step_out["static_arms"]["direct_hard_anchor"]["readout_rules"]
            print(
                f"[2x2][{model_tag}][{ds} s={split_id}][{step_key}] "
                f"probe={raw_probe_tm['primary_metric']:.4f} | "
                f"hard_orig={hd['orig_mean_lp']['accuracy']:.4f} (agr={hd['orig_mean_lp']['probe_agree_rate']*100:.1f}%) | "
                f"total={hd['total_seq_lp']['accuracy']:.4f} (agr={hd['total_seq_lp']['probe_agree_rate']*100:.1f}%) | "
                f"unp={hd['minus_val_unp']['accuracy']:.4f} (agr={hd['minus_val_unp']['probe_agree_rate']*100:.1f}%) | "
                f"nc={hd['val_nearest_centroid']['accuracy']:.4f} (agr={hd['val_nearest_centroid']['probe_agree_rate']*100:.1f}%)"
            )

            if bool(cell.get("run_cxc_val_diag", False)):
                n_cxc = min(63, int(val_eval_idx.numel()))
                v_cxc_idx = (
                    val_eval_idx
                    if int(val_eval_idx.numel()) <= n_cxc
                    else _stratified_sub(val_eval_idx, bundle.y, n_cxc, split_id + 707)
                )
                cxc_diag[step_key] = _run_cxc_val_anchor_diag(score_nodes, bb, embed_rms, v_cxc_idx, num_classes, device)
                print(f"  [CxC_DIAG][{step_key}] diag_nominal_rates={[round(x, 3) for x in cxc_diag[step_key]['diag_nominal_rates']]}")

        # 4. Multi-seed Learned Arms on step-16 basis_bank (and step-64? Keep exact same step-16 basis_bank for apples-to-apples!)
        basis_16 = basis_map[16]
        val_centroids_16 = fit_val_nearest_centroids(
            npz_payload["val_scores__cal_16__direct_hard_anchor"], probe_pred_val, num_classes
        )
        learned_results: Dict[str, List[Dict[str, Any]]] = {
            "learned_same_input_c_anchors": [],
            "learned_full_hv_all_anchors": [],
        }
        projectors_sd: Dict[str, Dict[str, torch.Tensor]] = {}

        if not args.skip_learned:
            for arm_key, seed_list_key, feat_kind, anchor_scope in (
                ("learned_same_input_c_anchors", "learned_same_seeds", "probe_post", "c_only"),
                ("learned_full_hv_all_anchors", "learned_full_seeds", "hv", "all"),
            ):
                seeds = [int(x) for x in cell.get(seed_list_key, [])]
                if args.max_learned_seeds is not None:
                    seeds = seeds[: int(args.max_learned_seeds)]
                for ts in seeds:
                    feats_in = probe_post if feat_kind == "probe_post" else h_fixed
                    in_dim = num_classes if feat_kind == "probe_post" else int(h_fixed.shape[1])
                    use_in_norm = (num_classes > 2) if feat_kind == "probe_post" else True
                    torch.manual_seed(_cell_arm_seed(split_id, ts, arm_key, offset=7))
                    if anchor_scope == "c_only":
                        ag: nn.Module = RestrictedAnchorSoftTokenAgent(
                            basis_bank=basis_16,
                            embed_rms=embed_rms,
                            in_dim=in_dim,
                            active_dim=num_classes,
                            use_in_norm=use_in_norm,
                        ).to(device)
                    else:
                        ag = LatentSoftTokenAgent(
                            basis_bank=basis_16,
                            embed_rms=embed_rms,
                            in_dim=in_dim,
                        ).to(device)
                    ag, tr_stats = _train_gspo_6p0_arm(
                        ds=ds,
                        arm_name=arm_key,
                        agent=ag,
                        feats_all=feats_in,
                        bundle=bundle,
                        val_eval_idx=val_eval_idx,
                        score_nodes_fn=score_nodes,
                        split_id=split_id,
                        train_seed=ts,
                        device=device,
                    )
                    with torch.no_grad():
                        mu_te = ag.encode_params(feats_in[test_eval_idx])[0]
                        st_te = ag.map_to_llm_embeds(mu_te)
                        sc_te = score_nodes(test_eval_idx, st_te).float().cpu().numpy()
                    npz_payload[f"scores__{arm_key}__ts{ts}"] = sc_te.astype(np.float32)
                    npz_payload[f"val_scores__{arm_key}__ts{ts}"] = tr_stats["best_val_scores_np"].astype(np.float32)
                    projectors_sd[f"{arm_key}__ts{ts}"] = {k: v.detach().cpu() for k, v in ag.projector.state_dict().items()}
                    rules_l = evaluate_frozen_readout_rules(
                        ds=ds,
                        test_scores=sc_te,
                        y_test=y_test_np,
                        probe_pred_test=probe_pred_test,
                        class_lengths=scorer.class_lengths,
                        val_unprompted_mean=val_unp_mean,
                        val_centroids=val_centroids_16,
                        class_names=spec.class_names,
                    )
                    clean_tr = {k: v for k, v in tr_stats.items() if k != "best_val_scores_np"}
                    learned_results[arm_key].append({
                        "train_seed": ts,
                        "train_stats": clean_tr,
                        "embed_disp": _compute_embed_dispersion(st_te),
                        "readout_rules": rules_l,
                    })
                    print(
                        f"  [LEARNED][{model_tag}][{ds} s={split_id} ts={ts}][{arm_key}] "
                        f"orig={rules_l['orig_mean_lp']['accuracy']:.4f} total={rules_l['total_seq_lp']['accuracy']:.4f} "
                        f"unp={rules_l['minus_val_unp']['accuracy']:.4f} t={clean_tr['train_wall_sec']:.1f}s "
                        f"vram={clean_tr['peak_vram_mb']:.0f}MB"
                    )

        # Save .npz & .pt atomically before appending JSONL record
        np.savez_compressed(npz_path, **npz_payload)
        npz_sha = compute_sha256(npz_path)
        torch.save({
            "model_tag": model_tag,
            "dataset": ds,
            "split_id": split_id,
            "embed_rms": embed_rms,
            "class_names": list(spec.class_names),
            "class_lengths": list(scorer.class_lengths),
            "basis_16_f32": basis_map[16].detach().float().cpu(),
            "basis_64_f32": basis_map[64].detach().float().cpu(),
            "probe_post_all_f32": probe_post.detach().float().cpu(),
            "val_eval_idx": val_eval_idx.detach().cpu(),
            "test_eval_idx": test_eval_idx.detach().cpu(),
            "projectors": projectors_sd,
        }, ckpt_path)
        ckpt_sha = compute_sha256(ckpt_path)

        rec = {
            "protocol_name": proto["protocol_name"],
            "protocol_sha256": proto_sha,
            "part": args.part,
            "model_tag": model_tag,
            "dataset": ds,
            "split_id": split_id,
            "role": role,
            "data_file_sha256": dsha,
            "split_mask_sha256": split_sha,
            "attn_implementation": attn_impl,
            "dtype": str(dtype_main),
            "scorer_version": "v2_aligned_pos_ids",
            "val_cap": int(val_cap),
            "test_cap": int(test_cap),
            "eval_batch_size": int(eval_bs),
            "cal_micro_bs": int(cal_micro_bs),
            "cal_kv_chunk": int(cal_kv_chunk),
            "eval_kv_chunk": int(eval_kv_chunk),
            "max_prompt_len": 256,
            "cal_steps": list(cal_ckpts),
            "val_ids_sha256": val_ids_sha,
            "test_ids_sha256": test_ids_sha,
            "val_node_count": int(val_eval_idx.numel()),
            "test_node_count": int(test_eval_idx.numel()),
            "class_names": list(spec.class_names),
            "class_token_lengths": list(scorer.class_lengths),
            "class_token_seqs": scorer.class_seqs,
            "val_unprompted_mean_scores": [round(float(x), 5) for x in val_unp_mean.tolist()],
            "raw_probe_test": {
                "accuracy": float(raw_probe_tm["primary_metric"]),
                "macro_f1": float(raw_probe_tm["macro_f1"]),
            },
            "cal_wall_sec": cal_wall_sec,
            "cal_peak_vram_mb": cal_peak_vram_mb,
            "cell_total_wall_sec": float(time.perf_counter() - t_cell0),
            "trajectory_2x2": traj_results,
            "cxc_val_diag": cxc_diag,
            "learned_arms": learned_results,
            "npz_sha256": npz_sha,
            "ckpt_sha256": ckpt_sha,
            "model_provenance": model_prov,
        }
        with open(ledger_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
        done_cells[ck] = rec
        print(f"[BLIND_CELL_DONE][{model_tag}][{ds} s={split_id}] wall={rec['cell_total_wall_sec']:.1f}s cal_vram={cal_peak_vram_mb:.0f}MB")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="v18 Pre-Registered Blind 2x2, Multi-Seed & Second-Backbone Confirmation Runner")
    ap.add_argument("--protocol-json", required=True)
    ap.add_argument("--part", choices=["part1_qwen15", "part2_vicuna7b"], required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only-datasets", nargs="*", default=None)
    ap.add_argument("--only-split-ids", nargs="*", type=int, default=None)
    ap.add_argument("--skip-learned", action="store_true")
    ap.add_argument("--max-learned-seeds", type=int, default=None)
    ap.add_argument("--require-cuda", action="store_true")
    args = ap.parse_args(argv)
    run_blind_confirm(args)


if __name__ == "__main__":
    main()
