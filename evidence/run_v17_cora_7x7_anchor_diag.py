#!/usr/bin/env python3
"""Surgical 7x7 Anchor-Readout Diagnostic on Cora Split 0 (Qwen2.5-1.5B).

Directly tests whether calibrated class anchors E_bank[0..6] carry their nominal classes
under CandidateLabelScorer (v2_aligned_pos_ids) by intervening on the SAME validation nodes:
  1. Rebuilds Cora split-0 basis_bank & frozen EgoSepGCN probe, checking SHA-256 parity
     against the prior pilot cell (d3a21266... / f44a6d73...) and saving exact tensors (.pt).
  2. Evaluates a fixed class-stratified validation set (n=63, 9/class across all 7 classes)
     under:
       - Unprompted baseline (soft_tokens=None)
       - Pre-calibration (random init) vs Post-calibration (16-step) one-hot Anchor c in {0..6}
  3. Builds the exact 7x7 [Assigned Anchor c x Predicted Class] readout matrix and per-class
     score margins (specifically testing Anchor 6 Theory vs Class 3 Probabilistic_Methods).
  4. Runs unpadded FP32 bs=1 verification on Anchor 6 & Anchor 3 across validation nodes to
     confirm whether the 6 -> 3 collapse is BF16-induced or an intrinsic length-normalization
     continuation prior bias (1-token Theory vs 5-token Probabilistic_Methods).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", message=".*past_key_values.*")
warnings.filterwarnings("ignore", message=".*torch_dtype.*")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SIBLING_PKG = os.path.join(os.path.dirname(_THIS_DIR), "paper3_rlvr_graph_r6")
PKG_ROOT = _THIS_DIR if os.path.isdir(os.path.join(_THIS_DIR, "core")) else _SIBLING_PKG
for _p in (_THIS_DIR, PKG_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.data_loader import inspect_split_mask_hashes, load_local_npz
from core.ledger import compute_data_file_sha256, write_json_atomic
from core.llm_scoring import CandidateLabelScorer, PreTokenizedPrompts
from core.protocol import DATASET_REGISTRY
from run_rlvr_gpu import _build_node_prompts
from run_rlvr_rev_gpu import _stratified_sub
from run_rlvr_v14_rebuttal_gpu import _load_llm, _make_scorer_fn, _train_frozen_encoder_and_probe
from run_rlvr_v17_direct_vs_learned_gpu import (
    _build_per_split_basis_lowmem,
    _make_generator,
    _score_nodes_fp32_unpadded,
    _tensor_sha256_f32,
    map_weights_to_llm_embeds,
)

PRIOR_BASIS_SHA = "d3a212665155bb85bfe55a32380c34f7a2f3c8d84aee7b634756aed98db2299a"
PRIOR_PROBE_SHA = "f44a6d73c4b8fc73515f4d19984e454be429baed376977878b8270f3d87352e0"


def _build_precal_init_anchors(
    split_id: int, num_classes: int, llm_hidden: int, embed_rms: float, device: torch.device
) -> torch.Tensor:
    """Reproduce exact pre-calibration random initial anchors (step 0 before 16 AdamW steps)."""
    n_extra = max(4, 8 - num_classes)
    cal_seed = int(split_id) * 97 + 12345
    g_b = torch.Generator(device=device).manual_seed(cal_seed)
    p_proto = torch.randn(num_classes, 4, llm_hidden, generator=g_b, device=device) * 0.02
    proto_init = (F.layer_norm(p_proto, (llm_hidden,)) * embed_rms).detach()
    extra_init = torch.zeros((n_extra, 4, llm_hidden), device=device, dtype=proto_init.dtype)
    return torch.cat([proto_init, extra_init], dim=0).detach()


def main() -> None:
    ap = argparse.ArgumentParser(description="Cora split-0 7x7 Anchor-Readout Diagnostic")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split-id", type=int, default=0)
    ap.add_argument("--n-val-diag", type=int, default=63, help="Stratified val nodes (9 per class on Cora)")
    ap.add_argument("--eval-batch-size", type=int, default=32)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = "cora"
    spec = DATASET_REGISTRY[ds]
    num_classes = int(spec.num_classes)
    split_id = int(args.split_id)

    t0 = time.perf_counter()
    tok, llm, attn_impl = _load_llm(args.model_path, device, torch.bfloat16)
    llm_hidden = int(llm.config.hidden_size)
    embed_layer = llm.get_input_embeddings()
    embed_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-3).item())
    scorer = CandidateLabelScorer(tok, spec.class_names, device=device)

    data_fp = os.path.join(args.data_dir, f"{ds}.npz")
    dsha = compute_data_file_sha256(data_fp, ds)
    split_sha = inspect_split_mask_hashes(data_fp, ds, [split_id])[split_id]

    np.random.seed(split_id)
    torch.manual_seed(split_id)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(split_id)
    gen_split = _make_generator(split_id + 100, device)

    bundle = load_local_npz(data_fp, ds, split_id=split_id, add_self_loops=False, device=device)
    ptok = PreTokenizedPrompts(tok, _build_node_prompts(ds, bundle, max_neighbors=3), max_length=256)

    basis_precal = _build_precal_init_anchors(split_id, num_classes, llm_hidden, embed_rms, device)
    basis_bank = _build_per_split_basis_lowmem(
        llm, embed_layer, embed_rms, scorer, ptok, bundle.train_idx, bundle.y,
        split_id, num_classes, llm_hidden, device, micro_bs=4, kv_chunk_rows=32,
    )
    enc = _train_frozen_encoder_and_probe(ds, bundle, bundle.test_idx, gen_split, device)
    basis_sha = _tensor_sha256_f32(basis_bank)
    probe_sha = _tensor_sha256_f32(enc["probe_post_all"])
    basis_matches_prior = (basis_sha == PRIOR_BASIS_SHA)
    probe_matches_prior = (probe_sha == PRIOR_PROBE_SHA)
    print(f"[HASH_CHECK] basis_sha={basis_sha} (matches_prior={basis_matches_prior})")
    print(f"[HASH_CHECK] probe_sha={probe_sha} (matches_prior={probe_matches_prior})")

    # Deterministic class-stratified validation subset (exactly balanced where possible)
    val_diag_idx = _stratified_sub(bundle.val_idx, bundle.y, int(args.n_val_diag), split_id + 707)
    n_diag = int(val_diag_idx.numel())
    d_lat = int(basis_bank.shape[0])

    # Save exact tensors & validation node IDs for full provenance
    ckpt_path = os.path.join(args.out_dir, f"cora_s{split_id}_basis_and_probe.pt")
    torch.save({
        "dataset": ds,
        "split_id": split_id,
        "class_names": list(spec.class_names),
        "class_token_seqs": scorer.class_seqs,
        "class_token_lengths": scorer.class_lengths,
        "basis_bank_f32": basis_bank.detach().float().cpu(),
        "basis_precal_f32": basis_precal.detach().float().cpu(),
        "probe_post_all_f32": enc["probe_post_all"].detach().float().cpu(),
        "val_diag_idx": val_diag_idx.detach().cpu(),
        "y_val_diag": bundle.y[val_diag_idx].detach().cpu(),
        "embed_rms": embed_rms,
        "basis_sha": basis_sha,
        "probe_sha": probe_sha,
        "basis_matches_prior": basis_matches_prior,
        "probe_matches_prior": probe_matches_prior,
    }, ckpt_path)

    _raw_sc = _make_scorer_fn(llm, embed_layer, scorer, ptok, device, int(args.eval_batch_size), "qwen15")
    score_nodes = lambda idx_t, st_t=None: _raw_sc(idx_t, st_t, kv_chunk=64)

    with torch.no_grad():
        sc_unprompted = score_nodes(val_diag_idx, None).float().cpu().numpy()  # [N, 7]

    # 7x7 readout matrix under post-calibration anchors (BF16) and pre-calibration anchors (BF16)
    readout_mat_post = np.zeros((num_classes, num_classes), dtype=np.int64)
    mean_scores_post = np.zeros((num_classes, num_classes), dtype=np.float64)
    mean_delta_vs_unp = np.zeros((num_classes, num_classes), dtype=np.float64)
    margin_post_stats: Dict[str, Any] = {}
    post_scores_by_anchor: Dict[int, np.ndarray] = {}
    precal_scores_by_anchor: Dict[int, np.ndarray] = {}
    soft_embeds_by_anchor: Dict[int, torch.Tensor] = {}

    for c in range(num_classes):
        w_oh = torch.zeros((n_diag, d_lat), dtype=torch.float32, device=device)
        w_oh[:, c] = 1.0
        with torch.no_grad():
            st_post = map_weights_to_llm_embeds(w_oh, basis_bank, embed_rms)
            st_pre = map_weights_to_llm_embeds(w_oh, basis_precal, embed_rms)
            sc_post = score_nodes(val_diag_idx, st_post).float().cpu().numpy()
            sc_pre = score_nodes(val_diag_idx, st_pre).float().cpu().numpy()
        soft_embeds_by_anchor[c] = st_post.detach().cpu()
        post_scores_by_anchor[c] = sc_post
        precal_scores_by_anchor[c] = sc_pre
        preds_c = np.argmax(sc_post, axis=1)
        for p_cls in preds_c.tolist():
            readout_mat_post[c, int(p_cls)] += 1
        mean_scores_post[c] = sc_post.mean(axis=0)
        mean_delta_vs_unp[c] = (sc_post - sc_unprompted).mean(axis=0)

        # Own score minus best other score
        other_mask = np.ones(num_classes, dtype=bool)
        other_mask[c] = False
        best_other = sc_post[:, other_mask].max(axis=1)
        own_margin = sc_post[:, c] - best_other
        margin_post_stats[f"anchor_{c}_{spec.class_names[c]}"] = {
            "token_len": int(scorer.class_lengths[c]),
            "nominal_readout_rate": float((preds_c == c).mean()),
            "nominal_readout_count": int((preds_c == c).sum()),
            "n_nodes": n_diag,
            "unprompted_mean_own_score": float(sc_unprompted[:, c].mean()),
            "precal_mean_own_score": float(sc_pre[:, c].mean()),
            "postcal_mean_own_score": float(sc_post[:, c].mean()),
            "cal_gain_own_nats": float((sc_post[:, c] - sc_pre[:, c]).mean()),
            "margin_own_minus_best_other_mean": float(own_margin.mean()),
            "margin_own_minus_best_other_min": float(own_margin.min()),
            "margin_own_minus_best_other_max": float(own_margin.max()),
            "top_predicted_class": int(np.argmax(readout_mat_post[c])),
            "top_predicted_count": int(readout_mat_post[c].max()),
        }

    # Unpadded FP32 bs=1 verification on Anchor 6 (Theory) & Anchor 3 (Probabilistic_Methods) + Unprompted
    if device.type == "cuda":
        llm.to("cpu")
        torch.cuda.empty_cache()
    _, llm_fp32, _ = _load_llm(args.model_path, device, torch.float32)
    emb_fp32 = llm_fp32.get_input_embeddings()

    fp32_diag: Dict[str, Any] = {}
    for c_chk in (3, 6):
        sc_f32 = _score_nodes_fp32_unpadded(
            llm_fp32, emb_fp32, scorer, ptok, val_diag_idx, soft_embeds_by_anchor[c_chk], device
        ).numpy()
        preds_f32 = np.argmax(sc_f32, axis=1)
        preds_bf16 = np.argmax(post_scores_by_anchor[c_chk], axis=1)
        diff_3_vs_6 = sc_f32[:, 3] - sc_f32[:, 6]
        fp32_diag[f"anchor_{c_chk}_{spec.class_names[c_chk]}"] = {
            "n_nodes": n_diag,
            "fp32_pred_counts": np.bincount(preds_f32, minlength=num_classes).tolist(),
            "bf16_pred_counts": np.bincount(preds_bf16, minlength=num_classes).tolist(),
            "bf16_vs_fp32_top1_flips": int((preds_f32 != preds_bf16).sum()),
            "fp32_mean_scores": [round(float(x), 4) for x in sc_f32.mean(axis=0)],
            "fp32_cls3_minus_cls6_mean": float(diff_3_vs_6.mean()),
            "fp32_cls3_minus_cls6_min": float(diff_3_vs_6.min()),
            "fp32_cls3_minus_cls6_max": float(diff_3_vs_6.max()),
        }
    del llm_fp32
    if device.type == "cuda":
        torch.cuda.empty_cache()

    report = {
        "dataset": ds,
        "split_id": split_id,
        "data_file_sha256": dsha,
        "split_mask_sha256": split_sha,
        "basis_sha256": basis_sha,
        "probe_sha256": probe_sha,
        "basis_matches_prior_s0_ts0": basis_matches_prior,
        "probe_matches_prior_s0_ts0": probe_matches_prior,
        "n_val_diag": n_diag,
        "val_diag_node_ids": val_diag_idx.detach().cpu().numpy().astype(int).tolist(),
        "class_names": list(spec.class_names),
        "class_token_lengths": list(scorer.class_lengths),
        "class_token_seqs": scorer.class_seqs,
        "unprompted_mean_scores": [round(float(x), 4) for x in sc_unprompted.mean(axis=0)],
        "unprompted_pred_counts": np.bincount(np.argmax(sc_unprompted, axis=1), minlength=num_classes).tolist(),
        "readout_matrix_7x7_bf16": readout_mat_post.tolist(),
        "mean_scores_7x7_bf16": [[round(float(v), 4) for v in row] for row in mean_scores_post],
        "mean_delta_vs_unprompted_7x7_bf16": [[round(float(v), 4) for v in row] for row in mean_delta_vs_unp],
        "per_anchor_summary": margin_post_stats,
        "fp32_unpadded_verification": fp32_diag,
        "wall_sec": float(time.perf_counter() - t0),
    }
    out_json = os.path.join(args.out_dir, f"cora_s{split_id}_7x7_anchor_diag.json")
    write_json_atomic(out_json, report)

    print("\n=== CORA 7x7 ANCHOR-READOUT CONFUSION MATRIX (Rows=Assigned Anchor c, Cols=Predicted Class) ===")
    print("Unprompted mean scores:", report["unprompted_mean_scores"], "preds:", report["unprompted_pred_counts"])
    for c in range(num_classes):
        s_info = margin_post_stats[f"anchor_{c}_{spec.class_names[c]}"]
        print(
            f"  Anchor {c} ({spec.class_names[c]:22s}, L={scorer.class_lengths[c]}): "
            f"row={readout_mat_post[c].tolist()} | pre={s_info['precal_mean_own_score']:+.2f} -> post={s_info['postcal_mean_own_score']:+.2f} "
            f"(gain={s_info['cal_gain_own_nats']:+.2f}) | margin={s_info['margin_own_minus_best_other_mean']:+.3f}"
        )
    print("\n=== FP32 UNPADDED bs=1 VERIFICATION (Anchors 3 & 6) ===")
    print(json.dumps(fp32_diag, indent=2))
    print(f"[CORA_7X7_DIAG_OK] saved={out_json} wall={report['wall_sec']:.1f}s")


if __name__ == "__main__":
    main()
