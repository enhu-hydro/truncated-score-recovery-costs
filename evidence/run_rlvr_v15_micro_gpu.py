#!/usr/bin/env python3
"""Surgical v15 GPU micro-experiment suite for IEEE TNNLS (Paper 3: RLVR-Graph).

Three controlled micro-experiments reusing exact frozen R6 modules (CandidateLabelScorer
v2_aligned_pos_ids, PreTokenizedPrompts, EgoSepGCN, LatentSoftTokenAgent,
ManifoldSoftTokenAgent, GSPONSRLoss, verify_rationale_and_answer):
  1. tolokers_logodds    (C1): Isolates the LayerNorm(2) step-function confounder on Tolokers
                               binary [p, 1-p] posteriors via no-LayerNorm [p, 1-p] and
                               train-standardized scalar log-odds inputs under 1,920Q budget.
  2. xml_probe_baseline  (C2): Adds deployable plain-text frozen-probe XML baselines
                               (probe_text_hard_xml, probe_text_post_xml) alongside
                               frozen_base_xml, gspo_nocf_xml, gspo_cf_xml on identical 64-node
                               XML cohorts, reporting greedy single-shot and pre-specified
                               label-free Vote@8 metrics, compliance, and wall time.
  3. ratio_kl_multisplit (C3): Multi-dataset (Cora D=11,256; PubMed D=8,256) x 3-split (0,1,2)
                               x 3-ratio-mode x 3-LR matched-loss sweep logging exact Lemma-1
                               Eq. (3) analytic conditional variance, M2=inf divergence rate,
                               independent fresh-sample (K=32) MC conditional variance, and
                               analytic joint/per-dim KL with validation-selected LR per split.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import os
import re
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

PKG_ROOT = os.path.dirname(os.path.abspath(__file__))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from core.data_loader import GraphBundle, load_local_npz
from core.encoders import build_active_param_groups
from core.ledger import (
    append_locked_record,
    compute_data_file_sha256,
    compute_model_identity_sha256,
    compute_sha256,
)
from core.llm_scoring import CandidateLabelScorer, PreTokenizedPrompts
from core.metrics import BestValTracker, compute_task_metrics
from core.protocol import DATASET_REGISTRY
from generative_eval import compute_pass_at_k_curve
from gspo_nsr_loss import GSPONSRLoss, compute_importance_ratios
from run_rlvr_gpu import LatentSoftTokenAgent, _build_node_prompts, _derange_perm
from run_rlvr_rev_gpu import _build_per_split_basis, _stratified_sub
from run_rlvr_supp_gpu import (
    ManifoldSoftTokenAgent,
    _binary_logits_from_parsed,
    _build_vocab_manifold_basis_bank,
    _build_xml_prompts_from_base,
    _generate_and_verify_batch,
    _stratified_subsample,
    _train_rl_freetext_arm,
)
from run_rlvr_v14_rebuttal_gpu import (
    _eval_full_metrics,
    _load_llm,
    _make_scorer_fn,
    _seed_arm,
    _train_frozen_encoder_and_probe,
)
from stochastic_projector import ensure_core_lock


def _collect_model_file_provenance(model_path: str, embed_layer: nn.Module) -> Dict[str, Any]:
    """Record exact key config/tokenizer file hashes plus head and full loaded embedding checksums."""
    files: Dict[str, Optional[str]] = {}
    for fname in ("config.json", "tokenizer_config.json", "tokenizer.json", "generation_config.json"):
        fp = os.path.join(model_path, fname)
        files[fname] = compute_sha256(fp) if os.path.isfile(fp) else None
    with torch.no_grad():
        w = embed_layer.weight.detach()
        head_f32 = w.reshape(-1)[:4096].float().cpu().contiguous().numpy()
        embed_head_sha = hashlib.sha256(head_f32.tobytes()).hexdigest()
        h_full = hashlib.sha256()
        flat_w = w.reshape(-1)
        chunk = 1 << 20
        for start in range(0, int(flat_w.numel()), chunk):
            part = flat_w[start : start + chunk].float().cpu().contiguous().numpy()
            h_full.update(part.tobytes())
        embed_full_sha = h_full.hexdigest()
    return {
        "model_identity_sha256": compute_model_identity_sha256(model_path),
        "key_file_sha256": files,
        "embed_weight_head_4096_f32_sha256": embed_head_sha,
        "embed_weight_full_f32_sha256": embed_full_sha,
    }


def _norm_label(s: str) -> str:
    return re.sub(r"\s+", "_", s.strip()).lower()


def _match_class_index(parsed: Optional[str], class_names: Sequence[str]) -> Optional[int]:
    if parsed is None:
        return None
    pn = _norm_label(parsed)
    for idx, cname in enumerate(class_names):
        if pn == _norm_label(cname):
            return idx
    if len(class_names) == 2:
        if pn in ("yes", "true", "1", "connected", _norm_label(class_names[1])):
            return 1
        if pn in ("no", "false", "0", "not_connected", _norm_label(class_names[0])):
            return 0
    return None


def _compute_logodds_features(
    probe_post_all: torch.Tensor,
    probe_post_nei_perm: torch.Tensor,
    probe_post_nei_zero: torch.Tensor,
    train_idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Leakage-free train-standardized scalar log-odds [N, 1] for binary classification."""
    eps = 1e-4

    def _to_logit(p_mat: torch.Tensor) -> torch.Tensor:
        p1 = p_mat[:, 1].clamp(min=eps, max=1.0 - eps)
        return torch.log(p1 / (1.0 - p1)).unsqueeze(-1)

    lo_all = _to_logit(probe_post_all)
    lo_np = _to_logit(probe_post_nei_perm)
    lo_nz = _to_logit(probe_post_nei_zero)
    tr_lo = lo_all[train_idx]
    mu_tr = float(tr_lo.mean().item())
    sd_tr = float(tr_lo.std(unbiased=False).clamp_min(1e-4).item())
    return (
        ((lo_all - mu_tr) / sd_tr).detach(),
        ((lo_np - mu_tr) / sd_tr).detach(),
        ((lo_nz - mu_tr) / sd_tr).detach(),
        mu_tr,
        sd_tr,
    )


def _analytic_lemma1_ratio_variance(
    mu_old: torch.Tensor,
    std_old: torch.Tensor,
    mu_new: torch.Tensor,
    std_new: torch.Tensor,
    ratio_mode: str,
) -> Dict[str, float]:
    """Exact Lemma 1 Eq. (3) conditional variance and divergence fraction over a minibatch [B, D]."""
    mu0 = mu_old.detach().double()
    s0 = std_old.detach().double().clamp_min(1e-12)
    mu1 = mu_new.detach().double()
    s1 = std_new.detach().double().clamp_min(1e-12)
    bsz, d_lat = mu0.shape

    kappa = (s0 / s1).pow(2)  # [B, D]
    delta = mu1 - mu0
    var1 = s1.pow(2)

    if ratio_mode == "unnormalized_ppo":
        c2 = 1.0 + 2.0 * (kappa - 1.0)  # [B, D]
        node_conv = (c2 > 0.0).all(dim=-1)  # [B]
        c2_safe = c2.clamp_min(1e-15)
        log_m2_j = torch.log(kappa) - 0.5 * torch.log(c2_safe) + (delta.pow(2) / (var1 * c2_safe))
        sum_log_m2 = log_m2_j.sum(dim=-1)  # [B]
        overflow = sum_log_m2 > 700.0
        finite_mask = node_conv & (~overflow)
        n_fin = int(finite_mask.sum().item())
        div_frac = float((~node_conv).double().mean().item())
        ovf_frac = float((node_conv & overflow).double().mean().item())
        if n_fin > 0:
            vars_fin = torch.expm1(sum_log_m2[finite_mask]).clamp_min(0.0)
            mean_fin = float(vars_fin.mean().item())
            med_fin = float(vars_fin.median().item())
        else:
            mean_fin = float("nan")
            med_fin = float("nan")
        return {
            "analytic_cond_var_finite_mean": mean_fin,
            "analytic_cond_var_finite_median": med_fin,
            "analytic_m2_diverged_frac": div_frac,
            "analytic_m2_overflow_frac": ovf_frac,
            "analytic_finite_node_count": float(n_fin),
            "analytic_total_node_count": float(bsz),
        }

    if ratio_mode == "coord_ppo":
        c2 = 1.0 + 2.0 * (kappa - 1.0)  # [B, D]
        coord_conv = c2 > 0.0
        c2_safe = c2.clamp_min(1e-15)
        log_m2_j = torch.log(kappa) - 0.5 * torch.log(c2_safe) + (delta.pow(2) / (var1 * c2_safe))
        overflow = log_m2_j > 700.0
        finite_mask = coord_conv & (~overflow)
        n_fin = int(finite_mask.sum().item())
        div_frac = float((~coord_conv).double().mean().item())
        ovf_frac = float((coord_conv & overflow).double().mean().item())
        if n_fin > 0:
            vars_fin = torch.expm1(log_m2_j[finite_mask]).clamp_min(0.0)
            mean_fin = float(vars_fin.mean().item())
            med_fin = float(vars_fin.median().item())
        else:
            mean_fin = float("nan")
            med_fin = float("nan")
        return {
            "analytic_cond_var_finite_mean": mean_fin,
            "analytic_cond_var_finite_median": med_fin,
            "analytic_m2_diverged_frac": div_frac,
            "analytic_m2_overflow_frac": ovf_frac,
            "analytic_finite_node_count": float(n_fin),
            "analytic_total_node_count": float(bsz * d_lat),
        }

    # Block-normalized GSPO: alpha1 = 1/D, alpha2 = 2/D
    a1 = 1.0 / float(d_lat)
    a2 = 2.0 / float(d_lat)
    c1 = 1.0 + a1 * (kappa - 1.0)
    c2 = 1.0 + a2 * (kappa - 1.0)
    node_conv = ((c1 > 0.0) & (c2 > 0.0)).all(dim=-1)
    c1_s = c1.clamp_min(1e-15)
    c2_s = c2.clamp_min(1e-15)
    log_m1_j = 0.5 * a1 * torch.log(kappa) - 0.5 * torch.log(c1_s) + (a1 * (a1 - 1.0) * delta.pow(2)) / (2.0 * var1 * c1_s)
    log_m2_j = 0.5 * a2 * torch.log(kappa) - 0.5 * torch.log(c2_s) + (a2 * (a2 - 1.0) * delta.pow(2)) / (2.0 * var1 * c2_s)
    sum_l1 = log_m1_j.sum(dim=-1)
    sum_l2 = log_m2_j.sum(dim=-1)
    overflow = (sum_l1 > 700.0) | (sum_l2 > 700.0)
    finite_mask = node_conv & (~overflow)
    n_fin = int(finite_mask.sum().item())
    div_frac = float((~node_conv).double().mean().item())
    ovf_frac = float((node_conv & overflow).double().mean().item())
    if n_fin > 0:
        e1 = torch.exp(sum_l1[finite_mask])
        e2 = torch.exp(sum_l2[finite_mask])
        vars_fin = (e2 - e1.pow(2)).clamp_min(0.0)
        mean_fin = float(vars_fin.mean().item())
        med_fin = float(vars_fin.median().item())
    else:
        mean_fin = float("nan")
        med_fin = float("nan")
    return {
        "analytic_cond_var_finite_mean": mean_fin,
        "analytic_cond_var_finite_median": med_fin,
        "analytic_m2_diverged_frac": div_frac,
        "analytic_m2_overflow_frac": ovf_frac,
        "analytic_finite_node_count": float(n_fin),
        "analytic_total_node_count": float(bsz),
    }


@torch.no_grad()
def _fresh_mc_conditional_ratio_variance(
    projector: nn.Module,
    mu_old: torch.Tensor,
    std_old: torch.Tensor,
    mu_new: torch.Tensor,
    std_new: torch.Tensor,
    ratio_mode: str,
    gen_diag: torch.Generator,
    k_mc: int = 32,
) -> float:
    """Independent fresh-sample MC node-conditional ratio variance under Z_eval ~ pi_old (detached from training rollouts)."""
    eps = torch.randn(
        (mu_old.shape[0], k_mc, mu_old.shape[1], mu_old.shape[2]),
        generator=gen_diag,
        device=mu_old.device,
        dtype=mu_old.dtype,
    )
    z_eval = (mu_old.unsqueeze(1) + std_old.unsqueeze(1) * eps).detach()
    lp_o = projector.coord_log_prob(z_eval, mu_old, std_old)
    lp_n = projector.coord_log_prob(z_eval, mu_new, std_new)
    r_eval = compute_importance_ratios(lp_n, lp_o, mode=ratio_mode).double()
    # Variance across the independent K_mc axis (dim=1), averaged over nodes (and coords for coord_ppo)
    return float(r_eval.var(dim=1, unbiased=True).mean().item())


# =============================================================================
# C1: Tolokers LayerNorm(2) vs No-LayerNorm & Standardized Log-Odds Ablation
# =============================================================================
def run_tolokers_logodds(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    tok, llm, attn_impl = _load_llm(args.model_path, device, torch.bfloat16)
    llm_hidden = int(llm.config.hidden_size)
    embed_layer = llm.get_input_embeddings()
    embed_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-3).item())
    model_prov = _collect_model_file_provenance(args.model_path, embed_layer)

    ds = "tolokers"
    spec = DATASET_REGISTRY[ds]
    scorer = CandidateLabelScorer(tok, spec.class_names, device=device)
    data_fp = os.path.join(args.data_dir, f"{ds}.npz")
    dsha = compute_data_file_sha256(data_fp, ds)

    for split_id in args.split_ids:
        seed = int(split_id)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        gen = torch.Generator(device=device).manual_seed(seed + 100)
        bundle = load_local_npz(data_fp, ds, split_id=split_id, add_self_loops=False, device=device)
        ptok = PreTokenizedPrompts(tok, _build_node_prompts(ds, bundle, max_neighbors=3), max_length=256)
        basis_bank = _build_per_split_basis(
            llm, embed_layer, embed_rms, scorer, ptok, bundle.train_idx, bundle.y, split_id, spec.num_classes, llm_hidden, device
        )
        val_sub_idx = _stratified_sub(bundle.val_idx, bundle.y, 96, seed + 17)
        test_eval_idx = bundle.test_idx if int(bundle.test_idx.numel()) <= 320 else _stratified_sub(bundle.test_idx, bundle.y, 320, seed + 29)
        y_val_sub_np = bundle.y[val_sub_idx].cpu().numpy()
        enc = _train_frozen_encoder_and_probe(ds, bundle, test_eval_idx, gen, device)
        score_nodes = _make_scorer_fn(llm, embed_layer, scorer, ptok, device, args.eval_batch_size, args.model_tag)

        lo_all, lo_np, lo_nz, lo_mu, lo_sd = _compute_logodds_features(
            enc["probe_post_all"], enc["probe_post_nei_perm"], enc["probe_post_nei_zero"], bundle.train_idx
        )
        h_train_mean = enc["h_fixed"][bundle.train_idx].mean(dim=0, keepdim=True).detach()

        # Pre-generate deterministic initial states per (in_dim, use_in_norm)
        def _make_agent(in_dim: int, use_in_norm: bool) -> LatentSoftTokenAgent:
            torch.manual_seed(seed + 77)
            ag = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms, in_dim=in_dim).to(device)
            if not use_in_norm:
                ag.projector.in_norm = nn.Identity()
            return ag

        # 6 strictly 1,920-query matched arms
        arm_specs = [
            # (arm_name, feat_mode, use_in_norm, rew_mode, use_shared)
            ("full_hv_binary_6p0", "hv", True, "binary", False),
            ("probe_post_ln2_6p0", "probe_post", True, "binary", False),
            ("probe_post_no_ln_6p0", "probe_post", False, "binary", False),
            ("probe_logodds_no_ln_6p0", "probe_logodds", False, "binary", False),
            ("probe_logodds_expprob_6p0", "probe_logodds", False, "expected_prob", False),
            ("shared_const_6p0", "hv", True, "binary", True),
        ]

        for arm_name, feat_mode, use_in_norm, rew_mode, use_shared in arm_specs:
            t0 = time.perf_counter()
            if feat_mode == "probe_post":
                f_main, f_np, f_nz = enc["probe_post_all"], enc["probe_post_nei_perm"], enc["probe_post_nei_zero"]
                in_dim = spec.num_classes
            elif feat_mode == "probe_logodds":
                f_main, f_np, f_nz = lo_all, lo_np, lo_nz
                in_dim = 1
            else:
                f_main, f_np, f_nz = enc["h_fixed"], enc["h_nei_perm"], enc["h_nei_zero"]
                in_dim = 64

            ag = _make_agent(in_dim, use_in_norm)
            if use_shared:
                ag.set_shared_const_h(h_train_mean)

            grps = build_active_param_groups({"projector": ag.projector}, ["projector"], {"projector": 2.8e-2})
            params = [p for g in grps for p in g["params"]]
            opt = torch.optim.AdamW(grps, weight_decay=1e-4)
            crit = GSPONSRLoss(
                clip_eps=0.12, eta_cf=1.0, cf_baseline_mix=0.0, lambda_psr=1.0, lambda_nsr=1.1,
                lambda_cf_repel=0.0, wrong_nsr_floor=0.08, entropy_floor=0.25, entropy_coef=0.03,
                ratio_mode="gspo", ablation_mode="no_cf", verify_lock=True,
            )
            trk = BestValTracker(higher_is_better=True)
            with torch.no_grad():
                v0 = score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(f_main[val_sub_idx])[0])).cpu().numpy()
            trk.update(0, compute_task_metrics(ds, v0, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))

            gen_arm = _seed_arm(seed, device)
            fwd_cnt = 0
            for ep in range(1, 5):
                ag.train()
                p_tr = bundle.train_idx[torch.randperm(bundle.train_idx.numel(), generator=gen_arm, device=device)][: 5 * 16]
                for s in range(0, int(p_tr.numel()), 16):
                    nb = p_tr[s : s + 16]
                    cur_b = int(nb.numel())
                    with torch.no_grad():
                        mu_ob, std_ob, _ = ag.encode_params(f_main[nb])
                        z_tr = ag.projector.sample_rollouts(mu_ob, std_ob, num_samples=6)
                        lp_old = ag.projector.coord_log_prob(z_tr, mu_ob, std_ob)
                        yb_t = bundle.y[nb].unsqueeze(1).expand(cur_b, 6)
                        lg_rt = score_nodes(nb, ag.map_to_llm_embeds(z_tr))
                        fwd_cnt += cur_b * 6
                        pr_rt = F.softmax(lg_rt / 0.25, dim=-1)
                        if rew_mode == "expected_prob":
                            r_true = pr_rt.gather(1, yb_t.reshape(-1, 1)).view(cur_b, 6).float()
                        else:
                            pred_rt = torch.multinomial(pr_rt, num_samples=1).squeeze(-1).view(cur_b, 6)
                            r_true = (pred_rt == yb_t).float()

                    for _ in range(4):
                        mu_nb, std_nb, _ = ag.encode_params(f_main[nb])
                        lp_new = ag.projector.coord_log_prob(z_tr, mu_nb, std_nb)
                        ent = ag.projector.analytic_entropy(std_nb, normalize_by_dim=True)
                        loss, _ = crit(lp_new, lp_old, r_true, entropy_per_dim=ent)
                        loss = loss + 0.02 * (mu_nb.mean(dim=0) ** 2).mean()
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, max_norm=1.5)
                        opt.step()

                ag.eval()
                with torch.no_grad():
                    vl = score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(f_main[val_sub_idx])[0])).cpu().numpy()
                trk.update(ep, compute_task_metrics(ds, vl, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))

            best = trk.finalize()
            ag.load_state_dict(best.payload)
            ev = _eval_full_metrics(
                ds, ag, f_main, f_np, f_nz, bundle, val_sub_idx, test_eval_idx, score_nodes, seed, device,
                deterministic_z=False, eval_batch_size=args.eval_batch_size,
            )
            rec = {
                "dataset": ds,
                "arm": arm_name,
                "seed": seed,
                "split_id": split_id,
                "metric_name": ev["metric_name"],
                "primary_metric": ev["primary_metric"],
                "val_primary_metric": ev["val_primary_metric"],
                "trainable_params": sum(p.numel() for p in ag.projector.parameters()),
                "config": {
                    "mode": "rev_v15_tolokers_logodds",
                    "model_tag": args.model_tag,
                    "scorer_version": "v2_aligned_pos_ids",
                    "attn_implementation": attn_impl,
                    "dtype": "bfloat16",
                    "feat_mode": feat_mode,
                    "use_in_norm": bool(use_in_norm),
                    "reward_mode": rew_mode,
                    "in_dim": int(in_dim),
                    "logodds_train_mean": lo_mu,
                    "logodds_train_std": lo_sd,
                    "llm_fwd_nodes": fwd_cnt,
                    "llm_bwd_nodes": 0,
                    "selected_epoch": int(best.step),
                    "egosep_probe_test_prim": enc["egosep_probe_test_prim"],
                    "truncation_stats": ptok.truncation_stats(),
                    "split_mask_sha256": bundle.split_mask_sha256,
                    "model_identity_sha256": model_prov["model_identity_sha256"],
                    "model_provenance": model_prov,
                    "data_file_sha256": dsha,
                    "wall_time_sec": float(time.perf_counter() - t0),
                },
                "generative_eval": ev,
            }
            append_locked_record(args.ledger_path, rec)
            print(
                f"[C1][{ds} s={split_id}][{arm_name:26s}] prim={ev['primary_metric']:.4f} "
                f"val={ev['val_primary_metric']:.4f} dispE={ev['embed_cosine_dispersion']:.3f} "
                f"g_nei={ev['interventions']['gap_ego_fixed_nei_perm']:+.3f} probe={enc['egosep_probe_test_prim']:.4f}"
            )
            del ag, opt, crit


# =============================================================================
# C2: Deployable XML Evaluation (Single-Shot + Label-Free Vote@8) & Probe-Text Baseline
# =============================================================================
def _build_probe_text_xml_prompts(
    base_prompts: Sequence[str],
    class_names: Sequence[str],
    probe_probs_np: np.ndarray,
    mode: str,
) -> List[str]:
    """Build plain-text XML prompts prepending frozen EgoSepGCN probe top-1 or posterior."""
    out: List[str] = []
    n_cls = max(1, len(class_names))
    for idx, bp in enumerate(base_prompts):
        stem = bp.rsplit("Answer:", 1)[0].rstrip()
        ex_lbl = class_names[idx % n_cls]
        probs = probe_probs_np[idx]
        top_i = int(np.argmax(probs))
        top_lbl = class_names[top_i]
        top_p = float(probs[top_i])
        if mode == "hard":
            hint = (
                f"Graph Encoder Reference: A frozen 2-layer EgoSepGCN classifier trained on the "
                f"training split predicts {top_lbl} (confidence {top_p:.2f})."
            )
        else:
            p_str = ", ".join(f"{cn}={float(probs[ci]):.2f}" for ci, cn in enumerate(class_names))
            hint = (
                f"Graph Encoder Reference: A frozen 2-layer EgoSepGCN classifier trained on the "
                f"training split outputs class probabilities [{p_str}] (top-1: {top_lbl})."
            )
        xml_p = (
            f"{stem}\n"
            f"{hint}\n\n"
            "Format Example:\n"
            f"<answer>{ex_lbl}</answer>\n"
            "<rationale>Node attributes and local graph links support this label.</rationale>\n\n"
            "Output exactly one label from Candidate Labels inside <answer>...</answer> "
            "followed by one concise sentence inside <rationale>...</rationale>. "
            "Always include both <answer> and <rationale> tags.\n"
            "Output:"
        )
        out.append(xml_p)
    return out


def _compute_deployable_xml_metrics(
    ds: str,
    class_names: Sequence[str],
    y_true_np: np.ndarray,
    single_parsed: List[Optional[str]],
    single_rat: List[bool],
    single_rewards: torch.Tensor,
    k_parsed_mat: List[List[Optional[str]]],
    k_rat_mat: List[List[bool]],
    k_rewards: torch.Tensor,
) -> Dict[str, Any]:
    """Compute strictly deployable label-free single-shot & Vote@8 metrics alongside oracle pass@k."""
    spec = DATASET_REGISTRY[ds]
    n = len(y_true_np)
    k_eval = len(k_parsed_mat[0]) if n > 0 else 1

    # 1. Greedy single-shot deployable metrics
    ss_parsed_ok = sum(1 for p in single_parsed if p is not None) / float(max(1, n))
    ss_rat_ok = sum(1 for r in single_rat if r) / float(max(1, n))
    ss_strict_ok = sum(1 for p, r in zip(single_parsed, single_rat) if (p is not None and r)) / float(max(1, n))
    ss_strict_acc = float(single_rewards.float().mean().item())
    ss_parsed_correct = 0
    ss_preds_for_f1: List[int] = []
    for yi, p in zip(y_true_np.tolist(), single_parsed):
        ci = _match_class_index(p, class_names)
        if ci is not None and ci == int(yi):
            ss_parsed_correct += 1
        ss_preds_for_f1.append(ci if ci is not None else -1)
    ss_parsed_acc = ss_parsed_correct / float(max(1, n))
    ss_macro_f1 = float(f1_score(y_true_np, np.asarray(ss_preds_for_f1, dtype=np.int64), labels=list(range(len(class_names))), average="macro", zero_division=0))

    # 2. Label-free Majority Vote@K with deterministic earliest-index tie-breaking
    vote_preds: List[int] = []
    vote_strict_hits = 0
    vote_parsed_hits = 0
    vote_valid_nodes = 0
    vote_strict_valid_nodes = 0
    pos_vote_fracs: List[float] = []

    for i in range(n):
        row_p = k_parsed_mat[i]
        row_r = k_rat_mat[i]
        yi = int(y_true_np[i])

        # All parsed rollouts
        valid_cis = [(idx_k, _match_class_index(p, class_names)) for idx_k, p in enumerate(row_p)]
        valid_cis = [(idx_k, ci) for idx_k, ci in valid_cis if ci is not None]
        if valid_cis:
            vote_valid_nodes += 1
            counts = Counter(ci for _, ci in valid_cis)
            max_cnt = max(counts.values())
            # Deterministic earliest-rollout tie-breaker (zero ground-truth access)
            winner = next(ci for _, ci in valid_cis if counts[ci] == max_cnt)
            vote_preds.append(winner)
            if winner == yi:
                vote_parsed_hits += 1
            pos_vote_fracs.append(sum(1 for _, ci in valid_cis if ci == 1) / float(len(valid_cis)))
        else:
            vote_preds.append(-1)
            pos_vote_fracs.append(0.5)

        # Strict XML compliant rollouts (both parsed label AND rationale >= 8 chars)
        strict_cis = [
            (idx_k, _match_class_index(p, class_names))
            for idx_k, (p, has_r) in enumerate(zip(row_p, row_r))
            if has_r
        ]
        strict_cis = [(idx_k, ci) for idx_k, ci in strict_cis if ci is not None]
        if strict_cis:
            vote_strict_valid_nodes += 1
            scounts = Counter(ci for _, ci in strict_cis)
            smax = max(scounts.values())
            swinner = next(ci for _, ci in strict_cis if scounts[ci] == smax)
            if swinner == yi:
                vote_strict_hits += 1

    vote_parsed_acc = vote_parsed_hits / float(max(1, n))
    vote_strict_acc = vote_strict_hits / float(max(1, n))
    vote_macro_f1 = float(f1_score(y_true_np, np.asarray(vote_preds, dtype=np.int64), labels=list(range(len(class_names))), average="macro", zero_division=0))
    vote_roc_auc: Optional[float] = None
    if spec.primary_metric == "roc_auc":
        if len(np.unique(y_true_np)) >= 2:
            vote_roc_auc = float(roc_auc_score(y_true_np, np.asarray(pos_vote_fracs, dtype=np.float64)))
        else:
            vote_roc_auc = vote_parsed_acc

    # 3. Oracle pass@k & compliance across K rollouts
    flat_p = [p for row in k_parsed_mat for p in row]
    flat_r = [r for row in k_rat_mat for r in row]
    gen_parse_rate = sum(1 for p in flat_p if p is not None) / float(max(1, len(flat_p)))
    gen_rationale_rate = sum(1 for r in flat_r if r) / float(max(1, len(flat_r)))
    strict_xml_rate = sum(1 for p, r in zip(flat_p, flat_r) if (p is not None and r)) / float(max(1, len(flat_p)))
    pk_curve = compute_pass_at_k_curve(k_rewards.cpu(), ks=tuple(k for k in (1, 2, 4, 8) if k <= k_eval))

    deployable_primary = vote_roc_auc if spec.primary_metric == "roc_auc" else vote_strict_acc
    return {
        "metric_name": spec.primary_metric,
        "deployable_primary_metric": float(deployable_primary),
        "single_shot_strict_acc": float(ss_strict_acc),
        "single_shot_parsed_acc": float(ss_parsed_acc),
        "single_shot_macro_f1": float(ss_macro_f1),
        "single_shot_parse_rate": float(ss_parsed_ok),
        "single_shot_rationale_rate": float(ss_rat_ok),
        "single_shot_strict_xml_rate": float(ss_strict_ok),
        "vote8_strict_acc": float(vote_strict_acc),
        "vote8_parsed_acc": float(vote_parsed_acc),
        "vote8_macro_f1": float(vote_macro_f1),
        "vote8_roc_auc": vote_roc_auc,
        "vote8_valid_node_rate": float(vote_valid_nodes / float(max(1, n))),
        "vote8_strict_valid_node_rate": float(vote_strict_valid_nodes / float(max(1, n))),
        "pass_at_k": pk_curve,
        "gen_parse_rate": float(gen_parse_rate),
        "gen_rationale_rate": float(gen_rationale_rate),
        "strict_xml_rate": float(strict_xml_rate),
    }


def run_xml_probe_baseline(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    tok, llm, attn_impl = _load_llm(args.model_path, device, torch.bfloat16)
    llm_hidden = int(llm.config.hidden_size)
    embed_layer = llm.get_input_embeddings()
    embed_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-3).item())
    model_prov = _collect_model_file_provenance(args.model_path, embed_layer)

    gen_chunk = 32 if "7b" in args.model_tag else 64
    k_eval = 8
    max_new_tokens = 80
    gen_temp = 0.6

    for ds in args.datasets:
        spec = DATASET_REGISTRY[ds]
        data_fp = os.path.join(args.data_dir, f"{ds}.npz")
        dsha = compute_data_file_sha256(data_fp, ds)
        pos_lbl = spec.class_names[1] if spec.primary_metric == "roc_auc" else None
        d_lat = spec.num_classes + max(4, 8 - spec.num_classes)
        basis_bank = _build_vocab_manifold_basis_bank(
            tokenizer=tok,
            embed_layer=embed_layer,
            class_names=spec.class_names,
            d_lat=d_lat,
            device=device,
            phrase_tokens=8,
            is_pair_task=False,
        )

        for split_id in args.split_ids:
            seed = int(split_id)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            gen = torch.Generator(device=device).manual_seed(seed + 100)
            bundle = load_local_npz(data_fp, ds, split_id=split_id, add_self_loops=False, device=device)
            base_prompts = _build_node_prompts(ds, bundle, max_neighbors=3)
            xml_prompts = _build_xml_prompts_from_base(base_prompts, spec.class_names)

            # Train exact frozen 2-layer EgoSepGCN probe (strictly train_idx + val_idx selection)
            t_enc0 = time.perf_counter()
            enc = _train_frozen_encoder_and_probe(ds, bundle, bundle.test_idx, gen, device)
            enc_wall_sec = float(time.perf_counter() - t_enc0)
            h_fixed = enc["h_fixed"]
            probe_val_prim = float(enc["egosep_probe_val_prim"])
            probe_test_prim_full = float(enc["egosep_probe_test_prim"])
            probe_probs_np = enc["probe_post_all"].detach().cpu().numpy()
            probe_logp_np = np.log(np.clip(probe_probs_np, 1e-8, 1.0))

            val_sub = _stratified_subsample(bundle.val_idx, bundle.y, min(48, int(bundle.val_idx.numel())), seed + 11)
            test_sub = _stratified_subsample(bundle.test_idx, bundle.y, 64, seed + 22)
            test_sub_np = test_sub.cpu().numpy()
            y_test_sub_np = bundle.y[test_sub].cpu().numpy()
            y_test_sub_list = bundle.y[test_sub].tolist()
            probe_test_sub_prim = float(
                compute_task_metrics(ds, probe_logp_np[test_sub_np], y_test_sub_np)["primary_metric"]
            )
            probe_test_sub_acc = float(accuracy_score(y_test_sub_np, probe_probs_np[test_sub_np].argmax(axis=-1)))

            xml_hard_prompts = _build_probe_text_xml_prompts(base_prompts, spec.class_names, probe_probs_np, mode="hard")
            xml_post_prompts = _build_probe_text_xml_prompts(base_prompts, spec.class_names, probe_probs_np, mode="post")

            ptok_xml = PreTokenizedPrompts(tok, xml_prompts, max_length=256 + 112)
            ptok_hard = PreTokenizedPrompts(tok, xml_hard_prompts, max_length=256 + 160)
            ptok_post = PreTokenizedPrompts(tok, xml_post_prompts, max_length=256 + 224)

            torch.manual_seed(seed + 77)
            proto_ag = ManifoldSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
            init_proj_sd = copy.deepcopy(proto_ag.projector.state_dict())
            del proto_ag

            def _eval_and_log_arm(
                arm_name: str,
                ptok_use: PreTokenizedPrompts,
                agent: Optional[ManifoldSoftTokenAgent],
                train_wall_sec: float,
                extra_cfg: Dict[str, Any],
            ) -> None:
                m_pk = int(test_sub.numel())
                torch.manual_seed(seed + 400)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed + 400)

                # 1. Greedy single-shot (K=1, do_sample=False)
                t_ss0 = time.perf_counter()
                with torch.no_grad():
                    if agent is not None:
                        agent.eval()
                        mu_pk, std_pk, _ = agent.encode_params(h_fixed[test_sub])
                        st_ss = agent.map_to_llm_embeds(mu_pk)
                    else:
                        mu_pk = std_pk = st_ss = None
                    r_ss, p_ss, rat_ss, tx_ss = _generate_and_verify_batch(
                        llm, tok, embed_layer, ptok_use, test_sub, st_ss, y_test_sub_list,
                        "node_classification", ds, True, max_new_tokens, False, gen_temp, gen_chunk, device,
                    )
                ss_wall = float(time.perf_counter() - t_ss0)

                # 2. K=8 sampled rollouts for Vote@8 and oracle pass@k
                t_k0 = time.perf_counter()
                with torch.no_grad():
                    if agent is not None:
                        z_k = agent.projector.sample_rollouts(mu_pk, std_pk, num_samples=k_eval)
                        st_k = agent.map_to_llm_embeds(z_k)
                        r_kf, p_kf, rat_kf, tx_kf = _generate_and_verify_batch(
                            llm, tok, embed_layer, ptok_use, test_sub, st_k, y_test_sub_list,
                            "node_classification", ds, True, max_new_tokens, True, gen_temp, gen_chunk, device,
                        )
                    else:
                        rep_idx = test_sub.repeat_interleave(k_eval)
                        r_kf, p_kf, rat_kf, tx_kf = _generate_and_verify_batch(
                            llm, tok, embed_layer, ptok_use, rep_idx, None,
                            [y for y in y_test_sub_list for _ in range(k_eval)],
                            "node_classification", ds, True, max_new_tokens, True, gen_temp, gen_chunk, device,
                        )
                k_wall = float(time.perf_counter() - t_k0)

                p_mat = [p_kf[i * k_eval : (i + 1) * k_eval] for i in range(m_pk)]
                rat_mat = [rat_kf[i * k_eval : (i + 1) * k_eval] for i in range(m_pk)]
                r_k_mat = r_kf.view(m_pk, k_eval).cpu()
                metrics = _compute_deployable_xml_metrics(
                    ds, spec.class_names, y_test_sub_np, p_ss, rat_ss, r_ss.cpu(), p_mat, rat_mat, r_k_mat
                )

                samples = []
                for i in range(min(3, m_pk)):
                    samples.append(
                        {
                            "item_idx": int(test_sub[i].item()),
                            "true_label": spec.class_names[int(y_test_sub_list[i])],
                            "single_shot_parsed": p_ss[i],
                            "single_shot_rationale": bool(rat_ss[i]),
                            "single_shot_text": tx_ss[i][:240],
                        }
                    )

                rec = {
                    "dataset": ds,
                    "arm": arm_name,
                    "seed": seed,
                    "split_id": split_id,
                    "metric_name": metrics["metric_name"],
                    "primary_metric": metrics["deployable_primary_metric"],
                    "val_primary_metric": float(extra_cfg.get("val_primary", probe_val_prim)),
                    "trainable_params": int(sum(p.numel() for p in agent.projector.parameters())) if agent is not None else 0,
                    "config": {
                        "mode": "rev_v15_xml_probe_baseline",
                        "model_tag": args.model_tag,
                        "attn_implementation": attn_impl,
                        "dtype": "bfloat16",
                        "gen_eval_cap": m_pk,
                        "gen_samples": k_eval,
                        "gen_max_new_tokens": max_new_tokens,
                        "gen_temp": gen_temp,
                        "vote_tie_break": "deterministic_earliest_rollout_index",
                        "egosep_probe_val_prim": float(probe_val_prim),
                        "egosep_probe_test_full_prim": float(probe_test_prim_full),
                        "egosep_probe_test_sub64_prim": probe_test_sub_prim,
                        "egosep_probe_test_sub64_acc": probe_test_sub_acc,
                        "enc_wall_time_sec": enc_wall_sec,
                        "train_wall_time_sec": train_wall_sec,
                        "eval_single_wall_time_sec": ss_wall,
                        "eval_vote8_wall_time_sec": k_wall,
                        "total_wall_time_sec": enc_wall_sec + train_wall_sec + ss_wall + k_wall,
                        "truncation_stats": ptok_use.truncation_stats(),
                        "split_mask_sha256": bundle.split_mask_sha256,
                        "model_identity_sha256": model_prov["model_identity_sha256"],
                        "model_provenance": model_prov,
                        "data_file_sha256": dsha,
                        **extra_cfg,
                    },
                    "xml_eval": metrics,
                    "sample_generations": samples,
                }
                append_locked_record(args.ledger_path, rec)
                print(
                    f"[C2][{args.model_tag}][{ds} s={split_id}][{arm_name:20s}] "
                    f"ss_acc={metrics['single_shot_strict_acc']:.3f} vote8_prim={metrics['deployable_primary_metric']:.3f} "
                    f"p@1={metrics['pass_at_k']['pass@1']:.3f} p@8={metrics['pass_at_k']['pass@8']:.3f} "
                    f"xml={metrics['strict_xml_rate']:.3f} t_tot={rec['config']['total_wall_time_sec']:.1f}s "
                    f"(probe64={probe_test_sub_prim:.3f})"
                )

            # 3 training-free frozen-LLM arms
            _eval_and_log_arm("frozen_base_xml", ptok_xml, None, 0.0, {"prompt_type": "base_xml"})
            _eval_and_log_arm("probe_text_hard_xml", ptok_hard, None, 0.0, {"prompt_type": "probe_text_hard"})
            _eval_and_log_arm("probe_text_post_xml", ptok_post, None, 0.0, {"prompt_type": "probe_text_post"})

            # 2 RLVR soft-token XML arms (exact supp_gen_freetext hyperparameters)
            rl_specs = {
                "gspo_nocf_xml": {
                    "ratio_mode": "gspo",
                    "ablation_mode": "no_cf",
                    "lr": 2.8e-2,
                    "clip_eps": 0.12,
                    "lambda_psr": 1.0,
                    "lambda_nsr": 1.1,
                    "lambda_cf_repel": 0.0,
                    "wrong_nsr_floor": 0.0,
                },
                "gspo_cf_xml": {
                    "ratio_mode": "gspo",
                    "ablation_mode": "full",
                    "lr": 2.8e-2,
                    "clip_eps": 0.12,
                    "lambda_psr": 1.0,
                    "lambda_nsr": 1.1,
                    "lambda_cf_repel": 0.45,
                    "wrong_nsr_floor": 0.08,
                },
            }
            for arm_name, scfg in rl_specs.items():
                t_tr0 = time.perf_counter()
                gen_arm = _seed_arm(seed + (11 if arm_name == "gspo_nocf_xml" else 23), device)
                ag_rl, _, rl_stats = _train_rl_freetext_arm(
                    llm=llm,
                    tokenizer=tok,
                    embed_layer=embed_layer,
                    embed_rms=embed_rms,
                    ptok_xml=ptok_xml,
                    h_fixed=h_fixed,
                    train_idx=bundle.train_idx,
                    val_sub_idx=val_sub,
                    y_all=bundle.y,
                    task_type="node_classification",
                    dataset_name_for_verify=ds,
                    class_names=spec.class_names,
                    positive_label=pos_lbl,
                    basis_bank=basis_bank,
                    init_proj_sd=init_proj_sd,
                    spec_cfg=scfg,
                    rl_epochs=4,
                    rl_batch_size=8,
                    group_size=4,
                    cf_group_size=2,
                    max_batches=10,
                    inner_epochs=4,
                    gen_max_new_tokens=max_new_tokens,
                    gen_temp=gen_temp,
                    gen_chunk_size=gen_chunk,
                    gen=gen_arm,
                    device=device,
                    agent_cls=ManifoldSoftTokenAgent,
                )
                tr_wall = float(time.perf_counter() - t_tr0)
                _eval_and_log_arm(arm_name, ptok_xml, ag_rl, tr_wall, {"prompt_type": "soft_token_xml", **rl_stats})
                del ag_rl
                torch.cuda.empty_cache()


# =============================================================================
# C3: Multi-Dataset Multi-Split Validation-Selected Ratio / KL / Analytic Eq. (3) Sweep
# =============================================================================
def run_ratio_kl_multisplit(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    tok, llm, attn_impl = _load_llm(args.model_path, device, torch.bfloat16)
    llm_hidden = int(llm.config.hidden_size)
    embed_layer = llm.get_input_embeddings()
    embed_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-3).item())
    model_prov = _collect_model_file_provenance(args.model_path, embed_layer)

    for ds in args.datasets:
        spec = DATASET_REGISTRY[ds]
        scorer = CandidateLabelScorer(tok, spec.class_names, device=device)
        data_fp = os.path.join(args.data_dir, f"{ds}.npz")
        dsha = compute_data_file_sha256(data_fp, ds)

        for split_id in args.split_ids:
            seed = int(split_id)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            gen = torch.Generator(device=device).manual_seed(seed + 100)
            bundle = load_local_npz(data_fp, ds, split_id=split_id, add_self_loops=False, device=device)
            ptok = PreTokenizedPrompts(tok, _build_node_prompts(ds, bundle, max_neighbors=3), max_length=256)
            base_bank = _build_per_split_basis(
                llm, embed_layer, embed_rms, scorer, ptok, bundle.train_idx, bundle.y, split_id, spec.num_classes, llm_hidden, device
            )
            d_native = int(base_bank.shape[0])
            val_sub_idx = _stratified_sub(bundle.val_idx, bundle.y, 96, seed + 17)
            test_eval_idx = bundle.test_idx if int(bundle.test_idx.numel()) <= 320 else _stratified_sub(bundle.test_idx, bundle.y, 320, seed + 29)
            y_val_sub_np = bundle.y[val_sub_idx].cpu().numpy()
            enc = _train_frozen_encoder_and_probe(ds, bundle, test_eval_idx, gen, device)
            h_fixed = enc["h_fixed"]
            score_nodes = _make_scorer_fn(llm, embed_layer, scorer, ptok, device, args.eval_batch_size, args.model_tag)

            for d_target in (d_native, 256):
                if d_target == d_native:
                    bank_d = base_bank
                else:
                    g_ext = torch.Generator(device=device).manual_seed(seed + 900 + d_target)
                    extra = F.normalize(
                        torch.randn(d_target - d_native, 4, llm_hidden, generator=g_ext, device=device), dim=-1
                    ) * embed_rms * 0.35
                    bank_d = torch.cat([base_bank, extra], dim=0).detach()

                torch.manual_seed(seed + 77)
                init_sd = copy.deepcopy(LatentSoftTokenAgent(bank_d, embed_rms=embed_rms).to(device).projector.state_dict())

                for r_mode in ("unnormalized_ppo", "coord_ppo", "gspo"):
                    for lr_val in (3e-3, 1.0e-2, 2.8e-2):
                        arm_name = f"{r_mode}_d{d_target}_lr{lr_val:.0e}".replace("+", "").replace("-0", "-")
                        t0 = time.perf_counter()
                        ag = LatentSoftTokenAgent(bank_d, embed_rms=embed_rms).to(device)
                        ag.projector.load_state_dict(init_sd)
                        grps = build_active_param_groups({"projector": ag.projector}, ["projector"], {"projector": lr_val})
                        params = [p for g in grps for p in g["params"]]
                        opt = torch.optim.AdamW(grps, weight_decay=1e-4)
                        crit = GSPONSRLoss(
                            clip_eps=0.12, eta_cf=1.0, cf_baseline_mix=0.0, lambda_psr=1.0, lambda_nsr=1.1,
                            lambda_cf_repel=0.0, wrong_nsr_floor=0.08, entropy_floor=0.25, entropy_coef=0.03,
                            ratio_mode=r_mode, ablation_mode="no_cf", verify_lock=True,
                        )
                        trk = BestValTracker(higher_is_better=True)
                        with torch.no_grad():
                            v0 = score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(h_fixed[val_sub_idx])[0])).cpu().numpy()
                        trk.update(0, compute_task_metrics(ds, v0, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))

                        gen_arm = _seed_arm(seed, device)
                        gen_diag = torch.Generator(device=device).manual_seed(seed + 7777)

                        joint_kls: List[float] = []
                        per_dim_kls: List[float] = []
                        fresh_mc_cvars: List[float] = []
                        analytic_fin_means: List[float] = []
                        analytic_fin_meds: List[float] = []
                        analytic_div_fracs: List[float] = []
                        analytic_ovf_fracs: List[float] = []
                        clip_fracs: List[float] = []
                        step_norms: List[float] = []
                        fwd_cnt = 0

                        for ep in range(1, 5):
                            ag.train()
                            p_tr = bundle.train_idx[torch.randperm(bundle.train_idx.numel(), generator=gen_arm, device=device)][: 5 * 16]
                            for s in range(0, int(p_tr.numel()), 16):
                                nb = p_tr[s : s + 16]
                                cur_b = int(nb.numel())
                                with torch.no_grad():
                                    mu_ob, std_ob, _ = ag.encode_params(h_fixed[nb])
                                    z_tr = ag.projector.sample_rollouts(mu_ob, std_ob, num_samples=6)
                                    lp_old = ag.projector.coord_log_prob(z_tr, mu_ob, std_ob)
                                    yb_t = bundle.y[nb].unsqueeze(1).expand(cur_b, 6)
                                    lg_rt = score_nodes(nb, ag.map_to_llm_embeds(z_tr))
                                    fwd_cnt += cur_b * 6
                                    pred_rt = torch.multinomial(F.softmax(lg_rt / 0.25, dim=-1), num_samples=1).squeeze(-1).view(cur_b, 6)
                                    r_true = (pred_rt == yb_t).float()

                                for inner_i in range(4):
                                    prev_vec = torch.cat([p.detach().float().reshape(-1) for p in params])
                                    mu_nb, std_nb, _ = ag.encode_params(h_fixed[nb])
                                    lp_new = ag.projector.coord_log_prob(z_tr, mu_nb, std_nb)
                                    ent = ag.projector.analytic_entropy(std_nb, normalize_by_dim=True)
                                    loss, diag = crit(lp_new, lp_old, r_true, entropy_per_dim=ent)
                                    loss = loss + 0.02 * (mu_nb.mean(dim=0) ** 2).mean()
                                    opt.zero_grad()
                                    loss.backward()
                                    torch.nn.utils.clip_grad_norm_(params, max_norm=1.5)
                                    opt.step()

                                    with torch.no_grad():
                                        if inner_i > 0:  # inner_i==0 is exact on-policy KL=0
                                            mu_a = mu_ob.float().reshape(cur_b, d_target)
                                            sd_a = std_ob.float().reshape(cur_b, d_target)
                                            mu_b = mu_nb.detach().float().reshape(cur_b, d_target)
                                            sd_b = std_nb.detach().float().reshape(cur_b, d_target)
                                            kl_coord = (
                                                torch.log(sd_b / sd_a)
                                                + (sd_a.pow(2) + (mu_a - mu_b).pow(2)) / (2.0 * sd_b.pow(2))
                                                - 0.5
                                            )
                                            kl_joint_mean = float(kl_coord.sum(dim=-1).mean().item())
                                            joint_kls.append(kl_joint_mean)
                                            per_dim_kls.append(kl_joint_mean / float(d_target))
                                            clip_fracs.append(float(diag["clip_frac"]))

                                            # 1) Exact Lemma-1 Eq. (3) analytic conditional variance
                                            an = _analytic_lemma1_ratio_variance(mu_a, sd_a, mu_b, sd_b, r_mode)
                                            analytic_div_fracs.append(an["analytic_m2_diverged_frac"])
                                            analytic_ovf_fracs.append(an["analytic_m2_overflow_frac"])
                                            if math.isfinite(an["analytic_cond_var_finite_mean"]):
                                                analytic_fin_means.append(an["analytic_cond_var_finite_mean"])
                                            if math.isfinite(an["analytic_cond_var_finite_median"]):
                                                analytic_fin_meds.append(an["analytic_cond_var_finite_median"])

                                            # 2) Independent fresh-sample (K=32) MC conditional variance
                                            f_mc = _fresh_mc_conditional_ratio_variance(
                                                ag.projector, mu_ob, std_ob, mu_nb.detach(), std_nb.detach(),
                                                r_mode, gen_diag, k_mc=32,
                                            )
                                            fresh_mc_cvars.append(f_mc)

                                        cur_vec = torch.cat([p.detach().float().reshape(-1) for p in params])
                                        step_norms.append(float((cur_vec - prev_vec).norm().item()))

                            ag.eval()
                            with torch.no_grad():
                                vl = score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(h_fixed[val_sub_idx])[0])).cpu().numpy()
                            trk.update(ep, compute_task_metrics(ds, vl, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))

                        best = trk.finalize()
                        ag.load_state_dict(best.payload)
                        ev = _eval_full_metrics(
                            ds, ag, h_fixed, enc["h_nei_perm"], enc["h_nei_zero"],
                            bundle, val_sub_idx, test_eval_idx, score_nodes, seed, device,
                            deterministic_z=False, eval_batch_size=args.eval_batch_size, skip_passk=True,
                        )
                        rec = {
                            "dataset": ds,
                            "arm": arm_name,
                            "seed": seed,
                            "split_id": split_id,
                            "metric_name": ev["metric_name"],
                            "primary_metric": ev["primary_metric"],
                            "val_primary_metric": ev["val_primary_metric"],
                            "trainable_params": sum(p.numel() for p in ag.projector.parameters()),
                            "config": {
                                "mode": "rev_v15_ratio_kl_multisplit",
                                "model_tag": args.model_tag,
                                "scorer_version": "v2_aligned_pos_ids",
                                "attn_implementation": attn_impl,
                                "dtype": "bfloat16",
                                "ratio_mode": r_mode,
                                "d_lat": int(d_target),
                                "d_native": int(d_native),
                                "lr": float(lr_val),
                                "clip_eps": 0.12,
                                "ablation_mode": "no_cf",
                                "llm_fwd_nodes": fwd_cnt,
                                "selected_epoch": int(best.step),
                                "mean_joint_kl": float(np.mean(joint_kls)),
                                "max_joint_kl": float(np.max(joint_kls)),
                                "mean_per_dim_kl": float(np.mean(per_dim_kls)),
                                "max_per_dim_kl": float(np.max(per_dim_kls)),
                                "mean_fresh_mc_cond_var": float(np.mean(fresh_mc_cvars)),
                                "median_fresh_mc_cond_var": float(np.median(fresh_mc_cvars)),
                                "analytic_cond_var_finite_mean": float(np.mean(analytic_fin_means)) if analytic_fin_means else None,
                                "analytic_cond_var_finite_median": float(np.median(analytic_fin_meds)) if analytic_fin_meds else None,
                                "analytic_m2_diverged_frac": float(np.mean(analytic_div_fracs)),
                                "analytic_m2_overflow_frac": float(np.mean(analytic_ovf_fracs)),
                                "mean_clip_frac": float(np.mean(clip_fracs)),
                                "mean_param_step_norm": float(np.mean(step_norms)),
                                "truncation_stats": ptok.truncation_stats(),
                                "split_mask_sha256": bundle.split_mask_sha256,
                                "model_identity_sha256": model_prov["model_identity_sha256"],
                                "model_provenance": model_prov,
                                "data_file_sha256": dsha,
                                "wall_time_sec": float(time.perf_counter() - t0),
                            },
                            "generative_eval": ev,
                        }
                        append_locked_record(args.ledger_path, rec)
                        an_s = (
                            f"{rec['config']['analytic_cond_var_finite_median']:.2e}"
                            if rec["config"]["analytic_cond_var_finite_median"] is not None
                            else "INF"
                        )
                        print(
                            f"[C3][{ds:6s} s={split_id} D={d_target:3d} {r_mode:16s} lr={lr_val:.0e}] "
                            f"val={ev['val_primary_metric']:.3f} test={ev['primary_metric']:.3f} "
                            f"KL={rec['config']['mean_joint_kl']:.2f} dKL={rec['config']['mean_per_dim_kl']:.4f} "
                            f"anMed={an_s} div={rec['config']['analytic_m2_diverged_frac']:.2f} "
                            f"mcVar={rec['config']['mean_fresh_mc_cond_var']:.2e} clip={rec['config']['mean_clip_frac']:.2f}"
                        )
                        del ag, opt, crit


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Surgical v15 GPU micro-experiment suite for RLVR-Graph")
    ap.add_argument("--mode", required=True, choices=["tolokers_logodds", "xml_probe_baseline", "ratio_kl_multisplit"])
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--datasets", nargs="+", default=["cora"])
    ap.add_argument("--split-ids", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--ledger-path", required=True)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for run_rlvr_v15_micro_gpu.py")
    ensure_core_lock()
    if args.mode == "tolokers_logodds":
        run_tolokers_logodds(args)
    elif args.mode == "xml_probe_baseline":
        run_xml_probe_baseline(args)
    elif args.mode == "ratio_kl_multisplit":
        run_ratio_kl_multisplit(args)


if __name__ == "__main__":
    main()
