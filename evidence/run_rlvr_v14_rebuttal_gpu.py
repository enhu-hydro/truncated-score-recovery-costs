#!/usr/bin/env python3
"""Surgical v14 rebuttal GPU verification suite for IEEE TNNLS (Paper 3: RLVR-Graph).

Four controlled audit modes reusing exact frozen R6 modules (CandidateLabelScorer v2_aligned_pos_ids,
PreTokenizedPrompts, EgoSepGCN, LatentSoftTokenAgent, GSPONSRLoss):
  1. ce_factorial        : 2x2x2 orthogonal CE attribution (scaffold x target x wd) + constant-readout cross-moment.
  2. probe_posterior     : Probe-posterior-only (C-dim) & continuous expected-probability reward controls (1,920Q).
  3. ratio_kl_controlled : Matched-loss / equal-lr-sweep comparison of Unnorm-PPO vs Coord-PPO vs Block-GSPO with exact KL.
  4. bf16_rescore        : Trained-checkpoint rescoring under BF16-batched vs BF16-unpadded vs FP32-unpadded reference.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PKG_ROOT = os.path.dirname(os.path.abspath(__file__))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from core.data_loader import GraphBundle, load_local_npz
from core.encoders import EgoSepGCN, build_active_param_groups
from core.ledger import (
    append_locked_record,
    compute_data_file_sha256,
    compute_model_identity_sha256,
    write_json_atomic,
)
from core.llm_scoring import CandidateLabelScorer, PreTokenizedPrompts
from core.metrics import BestValTracker, compute_task_metrics
from core.protocol import DATASET_REGISTRY
from generative_eval import compute_pass_at_k_curve
from gspo_nsr_loss import GSPONSRLoss, compute_importance_ratios
from run_rlvr_gpu import LatentSoftTokenAgent, _build_node_prompts, _derange_perm
from run_rlvr_rev_gpu import _build_per_split_basis, _permute_adj_rows, _same_and_diff_class_perms, _stratified_sub
from stochastic_projector import compute_token_diagnostics, ensure_core_lock


def _seed_arm(seed: int, device: torch.device) -> torch.Generator:
    gen_arm = torch.Generator(device=device).manual_seed(seed + 100)
    np.random.seed((seed + 200) % (2**32 - 1))
    torch.manual_seed(seed + 200)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 200)
    return gen_arm


def _load_llm(model_path: str, device: torch.device, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=dtype, attn_implementation="eager"
    ).to(device)
    for p in llm.parameters():
        p.requires_grad_(False)
    llm.eval()
    attn_impl = str(getattr(llm.config, "_attn_implementation", "eager"))
    if attn_impl != "eager":
        raise RuntimeError(f"Expected eager attention, got {attn_impl!r}")
    return tok, llm, attn_impl


def _train_frozen_encoder_and_probe(
    ds: str, bundle: GraphBundle, test_eval_idx: torch.Tensor, gen: torch.Generator, device: torch.device
) -> Dict[str, Any]:
    spec = DATASET_REGISTRY[ds]
    y_val_full_np = bundle.y[bundle.val_idx].cpu().numpy()
    enc_gnn = EgoSepGCN(int(bundle.x.shape[1]), hidden_dim=64, num_layers=2, dropout=0.1).to(device)
    probe_cls = nn.Linear(64, spec.num_classes).to(device)
    opt_enc = torch.optim.AdamW(list(enc_gnn.parameters()) + list(probe_cls.parameters()), lr=1e-2, weight_decay=5e-4)
    tr_enc = BestValTracker(higher_is_better=True)
    for st_e in range(1, 46):
        enc_gnn.train()
        probe_cls.train()
        plg = probe_cls(enc_gnn(bundle.x, bundle.adj_norm))
        loss_e = F.cross_entropy(plg[bundle.train_idx], bundle.y[bundle.train_idx])
        opt_enc.zero_grad()
        loss_e.backward()
        opt_enc.step()
        if st_e % 15 == 0:
            enc_gnn.eval()
            probe_cls.eval()
            with torch.no_grad():
                pv = probe_cls(enc_gnn(bundle.x, bundle.adj_norm))[bundle.val_idx].cpu().numpy()
            tr_enc.update(
                st_e,
                compute_task_metrics(ds, pv, y_val_full_np)["primary_metric"],
                (copy.deepcopy(enc_gnn.state_dict()), copy.deepcopy(probe_cls.state_dict())),
            )
    best_enc = tr_enc.finalize()
    enc_gnn.load_state_dict(best_enc.payload[0])
    probe_cls.load_state_dict(best_enc.payload[1])
    enc_gnn.eval()
    probe_cls.eval()
    for p in enc_gnn.parameters():
        p.requires_grad_(False)
    for p in probe_cls.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        h_fixed = enc_gnn(bundle.x, bundle.adj_norm).detach()
        probe_lg_all = probe_cls(h_fixed).detach()
        probe_post_all = F.softmax(probe_lg_all, dim=-1).detach()
        adj_nei_perm, adj_nei_zero = _permute_adj_rows(bundle, gen)
        h_nei_perm = enc_gnn(bundle.x, adj_nei_perm).detach()
        h_nei_zero = enc_gnn(bundle.x, adj_nei_zero).detach()
        probe_post_nei_perm = F.softmax(probe_cls(h_nei_perm), dim=-1).detach()
        probe_post_nei_zero = F.softmax(probe_cls(h_nei_zero), dim=-1).detach()
        probe_te_prim = float(
            compute_task_metrics(ds, probe_lg_all[test_eval_idx].cpu().numpy(), bundle.y[test_eval_idx].cpu().numpy())["primary_metric"]
        )
    return {
        "h_fixed": h_fixed,
        "h_nei_perm": h_nei_perm,
        "h_nei_zero": h_nei_zero,
        "probe_post_all": probe_post_all,
        "probe_post_nei_perm": probe_post_nei_perm,
        "probe_post_nei_zero": probe_post_nei_zero,
        "egosep_probe_val_prim": float(best_enc.val_score),
        "egosep_probe_test_prim": probe_te_prim,
    }


def _make_scorer_fn(llm, embed_layer, scorer, ptok, device, eval_batch_size: int, model_tag: str):
    def _score_nodes(node_idx: torch.Tensor, soft_tokens: Optional[torch.Tensor] = None, kv_chunk: int = 512) -> torch.Tensor:
        max_rows = max(8, int(eval_batch_size))
        kv_eff = 64 if "vicuna" in model_tag else max(int(kv_chunk), max_rows)
        if soft_tokens is None:
            parts = []
            for s_i in range(0, int(node_idx.numel()), max_rows):
                nb_i = node_idx[s_i : s_i + max_rows]
                emb, mask = ptok.build_left_padded_inputs(embed_layer, nb_i, soft_tokens=None, device=device)
                sc, _ = scorer.score_batch(llm, emb, mask, kv_chunk_rows=kv_eff, need_hidden=False)
                parts.append(sc)
            return torch.cat(parts, dim=0)
        n_soft = int(soft_tokens.shape[0])
        n_ids = int(node_idx.numel())
        exp_ids = node_idx if n_soft == n_ids else node_idx.repeat_interleave(n_soft // n_ids)
        parts = []
        for s_i in range(0, n_soft, max_rows):
            ed_i = min(n_soft, s_i + max_rows)
            emb, mask = ptok.build_left_padded_inputs(
                embed_layer, exp_ids[s_i:ed_i], soft_tokens=soft_tokens[s_i:ed_i], device=device
            )
            sc, _ = scorer.score_batch(llm, emb, mask, kv_chunk_rows=kv_eff, need_hidden=False)
            parts.append(sc)
        return torch.cat(parts, dim=0)

    return _score_nodes


@torch.no_grad()
def _eval_full_metrics(
    ds: str,
    agent: Optional[LatentSoftTokenAgent],
    feats_main: torch.Tensor,
    feats_nei_perm: torch.Tensor,
    feats_nei_zero: torch.Tensor,
    bundle: GraphBundle,
    val_sub_idx: torch.Tensor,
    test_eval_idx: torch.Tensor,
    score_nodes_fn,
    seed: int,
    device: torch.device,
    deterministic_z: bool,
    passk_eval_cap: int = 192,
    eval_samples: int = 16,
    eval_batch_size: int = 128,
    skip_passk: bool = False,
) -> Dict[str, Any]:
    spec = DATASET_REGISTRY[ds]
    np.random.seed((seed + 300) % (2**32 - 1))
    eval_gen = torch.Generator(device=device).manual_seed(seed + 300)
    torch.manual_seed(seed + 300)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 300)

    def _eval_split(idx_t: torch.Tensor):
        y_np = bundle.y[idx_t].cpu().numpy()
        if agent is None:
            lg_np = score_nodes_fn(idx_t, None).cpu().numpy()
            return lg_np, None, float(compute_task_metrics(ds, lg_np, y_np)["primary_metric"])
        agent.eval()
        mu_s = agent.encode_params(feats_main[idx_t])[0]
        lg_np = score_nodes_fn(idx_t, agent.map_to_llm_embeds(mu_s)).cpu().numpy()
        return lg_np, mu_s.detach(), float(compute_task_metrics(ds, lg_np, y_np)["primary_metric"])

    val_eval_idx = bundle.val_idx if int(bundle.val_idx.numel()) <= 512 else val_sub_idx
    _, _, val_prim = _eval_split(val_eval_idx)
    _, mu_te_full, test_prim = _eval_split(test_eval_idx)

    if agent is not None and mu_te_full is not None:
        mu_diag = compute_token_diagnostics(mu_te_full)
        emb_inj = agent.map_to_llm_embeds(mu_te_full).detach().reshape(int(mu_te_full.shape[0]), 1, -1)
        emb_diag = compute_token_diagnostics(emb_inj)
    else:
        mu_diag = {"erank_raw": 1.0, "erank_centered": 0.0, "cosine_dispersion": 0.0}
        emb_diag = {"erank_raw": 1.0, "erank_centered": 0.0, "cosine_dispersion": 0.0}

    if skip_passk:
        return {
            "val_primary_metric": val_prim,
            "primary_metric": test_prim,
            "metric_name": spec.primary_metric,
            "vote8_metric": None,
            "pass_at_k": {},
            "cosine_dispersion": float(mu_diag["cosine_dispersion"]),
            "embed_cosine_dispersion": float(emb_diag["cosine_dispersion"]),
            "erank_centered": float(mu_diag["erank_centered"]),
            "embed_erank_centered": float(emb_diag["erank_centered"]),
            "interventions": {},
        }

    n_te = int(test_eval_idx.numel())
    if n_te <= passk_eval_cap:
        pk_idx = test_eval_idx
    else:
        stride = torch.linspace(0, n_te - 1, steps=passk_eval_cap, device=device).long()
        pk_idx = test_eval_idx[stride]
    m_pk = int(pk_idx.numel())
    y_pk = bundle.y[pk_idx]
    y_pk_np = y_pk.cpu().numpy()

    r_true_rows, vote8_probs = [], []
    if agent is None:
        for s in range(0, m_pk, eval_batch_size):
            nb = pk_idx[s : s + eval_batch_size]
            pr = F.softmax(score_nodes_fn(nb, None) / 0.25, dim=-1)
            preds = torch.multinomial(pr, num_samples=eval_samples, replacement=True)
            r_true_rows.append((preds == bundle.y[nb].unsqueeze(1).expand(-1, eval_samples)).float().cpu())
            vote8_probs.append(pr.detach().cpu())
    else:
        mu_pk, std_pk, _ = agent.encode_params(feats_main[pk_idx])
        if deterministic_z:
            for s in range(0, m_pk, eval_batch_size):
                ed = min(m_pk, s + eval_batch_size)
                nb = pk_idx[s:ed]
                pr = F.softmax(score_nodes_fn(nb, agent.map_to_llm_embeds(mu_pk[s:ed])) / 0.25, dim=-1)
                preds = torch.multinomial(pr, num_samples=eval_samples, replacement=True)
                r_true_rows.append((preds == bundle.y[nb].unsqueeze(1).expand(-1, eval_samples)).float().cpu())
                vote8_probs.append(pr.detach().cpu())
        else:
            z_tr = agent.projector.sample_rollouts(mu_pk, std_pk, num_samples=eval_samples)
            step_n = max(1, eval_batch_size // eval_samples)
            for s in range(0, m_pk, step_n):
                ed = min(m_pk, s + step_n)
                nb = pk_idx[s:ed]
                cur_b = ed - s
                pr = F.softmax(score_nodes_fn(nb, agent.map_to_llm_embeds(z_tr[s:ed])) / 0.25, dim=-1)
                preds = torch.multinomial(pr, num_samples=1).squeeze(-1).view(cur_b, eval_samples)
                r_true_rows.append((preds == bundle.y[nb].unsqueeze(1).expand(cur_b, eval_samples)).float().cpu())
                pr8 = pr.view(cur_b, eval_samples, spec.num_classes)[:, :8, :].mean(dim=1)
                vote8_probs.append(torch.log(pr8.clamp_min(1e-8)).detach().cpu())

    r_true_pk = torch.cat(r_true_rows, dim=0)
    vote8_metric = float(compute_task_metrics(ds, torch.cat(vote8_probs, dim=0).numpy(), y_pk_np)["primary_metric"])
    pk_curve = compute_pass_at_k_curve(r_true_pk, ks=(1, 2, 4, 8, 16))

    interventions = {
        "gap_swap_all": 0.0,
        "gap_swap_same_cls": 0.0,
        "gap_swap_diff_cls": 0.0,
        "gap_ego_fixed_nei_perm": 0.0,
        "gap_ego_fixed_nei_zero": 0.0,
    }
    if agent is not None:
        mu_pk = agent.encode_params(feats_main[pk_idx])[0]
        perm_all = _derange_perm(m_pk, eval_gen, device=device)
        perm_same, perm_diff, _, _ = _same_and_diff_class_perms(y_pk, eval_gen)

        def _det_prob(mu_t: torch.Tensor) -> float:
            pr = F.softmax(score_nodes_fn(pk_idx, agent.map_to_llm_embeds(mu_t)) / 0.25, dim=-1)
            return float(pr.gather(1, y_pk.unsqueeze(1)).mean().item())

        r_true_p = _det_prob(mu_pk)
        interventions = {
            "R_true_prob": r_true_p,
            "gap_swap_all": r_true_p - _det_prob(mu_pk[perm_all]),
            "gap_swap_same_cls": r_true_p - _det_prob(mu_pk[perm_same]),
            "gap_swap_diff_cls": r_true_p - _det_prob(mu_pk[perm_diff]),
            "gap_ego_fixed_nei_perm": r_true_p - _det_prob(agent.encode_params(feats_nei_perm[pk_idx])[0]),
            "gap_ego_fixed_nei_zero": r_true_p - _det_prob(agent.encode_params(feats_nei_zero[pk_idx])[0]),
        }

    return {
        "val_primary_metric": val_prim,
        "primary_metric": test_prim,
        "metric_name": spec.primary_metric,
        "vote8_metric": vote8_metric,
        "pass_at_k": pk_curve,
        "cosine_dispersion": float(mu_diag["cosine_dispersion"]),
        "embed_cosine_dispersion": float(emb_diag["cosine_dispersion"]),
        "erank_centered": float(mu_diag["erank_centered"]),
        "embed_erank_centered": float(emb_diag["erank_centered"]),
        "interventions": interventions,
    }


def _ce_step_loss(
    llm,
    embed_layer,
    ptok: PreTokenizedPrompts,
    nb_m: torch.Tensor,
    yb_m: torch.Tensor,
    soft_b: torch.Tensor,
    use_scaffold: bool,
    target_mode: str,
    scaffold_ids: torch.Tensor,
    scaf_emb: torch.Tensor,
    cls_pad: torch.Tensor,
    cls_tgt: torch.Tensor,
    cls_msk: torch.Tensor,
    ans_first_per_class: torch.Tensor,
    llm_hidden: int,
    device: torch.device,
) -> torch.Tensor:
    emb_p, mask_p = ptok.build_left_padded_inputs(embed_layer, nb_m, soft_tokens=soft_b, device=device)
    bsz = int(nb_m.numel())
    tp = int(emb_p.shape[1])
    l_scaf = int(scaffold_ids.numel())
    bm = getattr(llm, "model", None)

    if use_scaffold:
        scaf_e = scaf_emb.unsqueeze(0).expand(bsz, l_scaf, llm_hidden)
        scaf_m = torch.ones((bsz, l_scaf), dtype=mask_p.dtype, device=device)
        scaf_t = scaffold_ids.unsqueeze(0).expand(bsz, l_scaf)
        if target_mode == "first":
            ans_f = ans_first_per_class[yb_m]
            seq_emb = torch.cat([emb_p, scaf_e, embed_layer(ans_f).unsqueeze(1)], dim=1)
            seq_mask = torch.cat([mask_p, scaf_m, torch.ones((bsz, 1), dtype=mask_p.dtype, device=device)], dim=1)
            tgt = torch.cat([scaf_t, ans_f.unsqueeze(1)], dim=1)
            n_pred = l_scaf + 1
        else:
            ans_in = embed_layer(cls_pad[yb_m])
            seq_emb = torch.cat([emb_p, scaf_e, ans_in], dim=1)
            seq_mask = torch.cat([mask_p, scaf_m, cls_msk[yb_m].to(mask_p.dtype)], dim=1)
            tgt = torch.cat([scaf_t, cls_tgt[yb_m]], dim=1)
            n_pred = l_scaf + int(cls_pad.shape[1])
    else:
        if target_mode == "first":
            ans_f = ans_first_per_class[yb_m]
            seq_emb = torch.cat([emb_p, embed_layer(ans_f).unsqueeze(1)], dim=1)
            seq_mask = torch.cat([mask_p, torch.ones((bsz, 1), dtype=mask_p.dtype, device=device)], dim=1)
            tgt = ans_f.unsqueeze(1)
            n_pred = 1
        else:
            ans_in = embed_layer(cls_pad[yb_m])
            seq_emb = torch.cat([emb_p, ans_in], dim=1)
            seq_mask = torch.cat([mask_p, cls_msk[yb_m].to(mask_p.dtype)], dim=1)
            tgt = cls_tgt[yb_m]
            n_pred = int(cls_pad.shape[1])

    pos_seq = (seq_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
    if bm is not None:
        hs = bm(inputs_embeds=seq_emb, attention_mask=seq_mask, position_ids=pos_seq, use_cache=False).last_hidden_state
        logits = llm.lm_head(hs[:, tp - 1 : tp - 1 + n_pred, :]).float()
    else:
        logits = llm(inputs_embeds=seq_emb, attention_mask=seq_mask, position_ids=pos_seq, use_cache=False).logits[:, tp - 1 : tp - 1 + n_pred, :].float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)


def _measure_constant_readout_cross_moment(
    llm,
    embed_layer,
    agent_template: LatentSoftTokenAgent,
    ptok: PreTokenizedPrompts,
    h_fixed: torch.Tensor,
    bundle: GraphBundle,
    node_idx: torch.Tensor,
    use_scaffold: bool,
    target_mode: str,
    scaffold_ids: torch.Tensor,
    scaf_emb: torch.Tensor,
    cls_pad: torch.Tensor,
    cls_tgt: torch.Tensor,
    cls_msk: torch.Tensor,
    ans_first_per_class: torch.Tensor,
    llm_hidden: int,
    device: torch.device,
) -> Dict[str, float]:
    """Measure ||E_v[J_v(b0) phi_tilde(h_v)^T]||_F at constant readout mu_v == b0 (Theorem 1 diagnostic)."""
    with torch.no_grad():
        mu0 = agent_template.encode_params(h_fixed[node_idx])[0].mean(dim=0, keepdim=True).detach()  # [1, 1, D]
    grads = []
    for i in range(int(node_idx.numel())):
        nb_1 = node_idx[i : i + 1]
        yb_1 = bundle.y[nb_1]
        mu_var = mu0.clone().detach().requires_grad_(True)
        soft_1 = agent_template.map_to_llm_embeds(mu_var)
        loss_1 = _ce_step_loss(
            llm, embed_layer, ptok, nb_1, yb_1, soft_1,
            use_scaffold, target_mode, scaffold_ids, scaf_emb,
            cls_pad, cls_tgt, cls_msk, ans_first_per_class, llm_hidden, device,
        )
        g_1 = torch.autograd.grad(loss_1, mu_var)[0].detach().reshape(-1).float()
        grads.append(g_1)
    J = torch.stack(grads, dim=0)  # [N, D]
    phi = h_fixed[node_idx].detach().float()
    phi_c = phi - phi.mean(dim=0, keepdim=True)
    phi_norm = phi_c / phi_c.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cross_m = (J.T @ phi_norm) / float(J.shape[0])  # [D, d_h]
    y_np = bundle.y[node_idx].cpu().numpy()
    j_mean = J.mean(dim=0)
    cls_means = []
    for c in np.unique(y_np):
        mask_c = torch.tensor(y_np == c, device=device)
        if int(mask_c.sum().item()) > 0:
            cls_means.append(J[mask_c].mean(dim=0) - j_mean)
    between_cls = float(torch.stack(cls_means, dim=0).pow(2).sum(dim=-1).mean().sqrt().item()) if cls_means else 0.0
    return {
        "cross_moment_frob": float(cross_m.norm().item()),
        "grad_norm_mean": float(J.norm(dim=-1).mean().item()),
        "grad_between_class_norm": between_cls,
        "n_nodes_diag": int(node_idx.numel()),
    }


def run_ce_factorial(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    tok, llm, attn_impl = _load_llm(args.model_path, device, torch.bfloat16)
    model_id = compute_model_identity_sha256(args.model_path)
    llm_hidden = int(llm.config.hidden_size)
    embed_layer = llm.get_input_embeddings()
    embed_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-3).item())
    scaffold_text = " <rationale>Analyzing node features and citation context.</rationale><answer>"
    scaffold_ids = torch.tensor(tok.encode(scaffold_text, add_special_tokens=False), dtype=torch.long, device=device)
    scaf_emb = embed_layer(scaffold_ids)
    pad_tok_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)

    for ds in args.datasets:
        spec = DATASET_REGISTRY[ds]
        scorer = CandidateLabelScorer(tok, spec.class_names, device=device)
        l_max = max(len(s) for s in scorer.class_seqs)
        cls_pad = torch.full((spec.num_classes, l_max), pad_tok_id, dtype=torch.long, device=device)
        cls_tgt = torch.full((spec.num_classes, l_max), -100, dtype=torch.long, device=device)
        cls_msk = torch.zeros((spec.num_classes, l_max), dtype=torch.long, device=device)
        ans_first = torch.tensor([int(s[0]) for s in scorer.class_seqs], dtype=torch.long, device=device)
        for ci, seq in enumerate(scorer.class_seqs):
            cls_pad[ci, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            cls_tgt[ci, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            cls_msk[ci, : len(seq)] = 1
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
            h_fixed = enc["h_fixed"]
            score_nodes = _make_scorer_fn(llm, embed_layer, scorer, ptok, device, args.eval_batch_size, args.model_tag)

            torch.manual_seed(seed + 77)
            proto_init = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
            init_proj_sd = copy.deepcopy(proto_init.projector.state_dict())

            # Constant-readout cross-moment diagnostics for all 4 (scaffold, target) regimes
            diag_idx = _stratified_sub(bundle.train_idx, bundle.y, 48, seed + 55)
            cm_cache = {}
            for scaf_b in (True, False):
                for tgt_m in ("first", "full"):
                    cm_cache[(scaf_b, tgt_m)] = _measure_constant_readout_cross_moment(
                        llm, embed_layer, proto_init, ptok, h_fixed, bundle, diag_idx,
                        scaf_b, tgt_m, scaffold_ids, scaf_emb, cls_pad, cls_tgt, cls_msk, ans_first, llm_hidden, device,
                    )
                    print(
                        f"[CE_CM][{ds} s={split_id} scaf={int(scaf_b)} tgt={tgt_m}] "
                        f"cross_mom={cm_cache[(scaf_b, tgt_m)]['cross_moment_frob']:.4f} "
                        f"between_cls={cm_cache[(scaf_b, tgt_m)]['grad_between_class_norm']:.4f}"
                    )
            del proto_init

            for scaf_b in (True, False):
                for tgt_m in ("first", "full"):
                    for wd in (0.25, 1e-4):
                        arm_name = f"ce_{'scaf' if scaf_b else 'noscaf'}_{tgt_m}_{'wd25' if wd > 0.01 else 'wd1e4'}"
                        t0 = time.perf_counter()
                        ag = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
                        ag.projector.load_state_dict(init_proj_sd)
                        grps = build_active_param_groups({"projector": ag.projector}, ["projector"], {"projector": 6e-3})
                        params = [p for g in grps for p in g["params"]]
                        opt = torch.optim.AdamW(grps, weight_decay=wd)
                        trk = BestValTracker(higher_is_better=True)
                        # IDENTICAL validation selection {0,1,2,3,4} across ALL 8 factorial cells!
                        with torch.no_grad():
                            v0 = score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(h_fixed[val_sub_idx])[0])).cpu().numpy()
                        trk.update(0, compute_task_metrics(ds, v0, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))
                        gen_arm = _seed_arm(seed, device)
                        fwd_cnt, bwd_cnt = 0, 0
                        mb = 12 if "15" in args.model_tag else 8
                        for ep in range(1, 5):
                            ag.train()
                            p_tr = bundle.train_idx[torch.randperm(bundle.train_idx.numel(), generator=gen_arm, device=device)][: 5 * 24]
                            for s in range(0, int(p_tr.numel()), 24):
                                nb = p_tr[s : s + 24]
                                n_nb = int(nb.numel())
                                opt.zero_grad()
                                for ms in range(0, n_nb, mb):
                                    nb_m = nb[ms : ms + mb]
                                    mu_b = ag.encode_params(h_fixed[nb_m])[0]
                                    soft_b = ag.map_to_llm_embeds(mu_b)
                                    loss = _ce_step_loss(
                                        llm, embed_layer, ptok, nb_m, bundle.y[nb_m], soft_b,
                                        scaf_b, tgt_m, scaffold_ids, scaf_emb, cls_pad, cls_tgt, cls_msk, ans_first, llm_hidden, device,
                                    ) * (float(nb_m.numel()) / float(n_nb))
                                    loss.backward()
                                    fwd_cnt += int(nb_m.numel())
                                    bwd_cnt += int(nb_m.numel())
                                torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
                                opt.step()
                            ag.eval()
                            with torch.no_grad():
                                vl = score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(h_fixed[val_sub_idx])[0])).cpu().numpy()
                            trk.update(ep, compute_task_metrics(ds, vl, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))
                        best = trk.finalize()
                        ag.load_state_dict(best.payload)
                        w_frob = float(math.sqrt(sum(float(p.detach().float().pow(2).sum().item()) for p in ag.projector.parameters())))
                        ev = _eval_full_metrics(
                            ds, ag, h_fixed, enc["h_nei_perm"], enc["h_nei_zero"],
                            bundle, val_sub_idx, test_eval_idx, score_nodes, seed, device, deterministic_z=True,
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
                                "mode": "rev_v14_ce_factorial",
                                "model_tag": args.model_tag,
                                "scorer_version": "v2_aligned_pos_ids",
                                "attn_implementation": attn_impl,
                                "dtype": "bfloat16",
                                "scaffold": bool(scaf_b),
                                "target_mode": tgt_m,
                                "wd": float(wd),
                                "epochs": 4,
                                "val_epochs_evaluated": [0, 1, 2, 3, 4],
                                "selected_epoch": int(best.step),
                                "llm_fwd_nodes": fwd_cnt,
                                "llm_bwd_nodes": bwd_cnt,
                                "final_proj_weight_frob": w_frob,
                                "constant_readout_diag": cm_cache[(scaf_b, tgt_m)],
                                "egosep_probe_test_prim": enc["egosep_probe_test_prim"],
                                "truncation_stats": ptok.truncation_stats(),
                                "split_mask_sha256": bundle.split_mask_sha256,
                                "model_identity_sha256": model_id,
                                "data_file_sha256": dsha,
                                "wall_time_sec": float(time.perf_counter() - t0),
                            },
                            "generative_eval": ev,
                        }
                        append_locked_record(args.ledger_path, rec)
                        print(
                            f"[B1][{ds} s={split_id}][{arm_name}] prim={ev['primary_metric']:.3f} "
                            f"dispE={ev['embed_cosine_dispersion']:.3f} g_nei={ev['interventions']['gap_ego_fixed_nei_perm']:+.3f} "
                            f"ep={best.step}"
                        )
                        del ag, opt


def run_probe_posterior(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    tok, llm, attn_impl = _load_llm(args.model_path, device, torch.bfloat16)
    model_id = compute_model_identity_sha256(args.model_path)
    llm_hidden = int(llm.config.hidden_size)
    embed_layer = llm.get_input_embeddings()
    embed_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-3).item())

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
            basis_bank = _build_per_split_basis(
                llm, embed_layer, embed_rms, scorer, ptok, bundle.train_idx, bundle.y, split_id, spec.num_classes, llm_hidden, device
            )
            val_sub_idx = _stratified_sub(bundle.val_idx, bundle.y, 96, seed + 17)
            test_eval_idx = bundle.test_idx if int(bundle.test_idx.numel()) <= 320 else _stratified_sub(bundle.test_idx, bundle.y, 320, seed + 29)
            y_val_sub_np = bundle.y[val_sub_idx].cpu().numpy()
            enc = _train_frozen_encoder_and_probe(ds, bundle, test_eval_idx, gen, device)
            score_nodes = _make_scorer_fn(llm, embed_layer, scorer, ptok, device, args.eval_batch_size, args.model_tag)

            torch.manual_seed(seed + 77)
            init_hv_sd = copy.deepcopy(LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms, in_dim=64).to(device).projector.state_dict())
            torch.manual_seed(seed + 77)
            init_post_sd = copy.deepcopy(LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms, in_dim=spec.num_classes).to(device).projector.state_dict())
            h_train_mean = enc["h_fixed"][bundle.train_idx].mean(dim=0, keepdim=True).detach()

            # 5 strictly 1,920-query matched arms
            arm_specs = [
                # (arm_name, feat_mode, reward_mode, abl_mode, cf_mix, l_cf, n_true, n_cf, use_shared)
                ("full_hv_binary_6p0", "hv", "binary", "no_cf", 0.0, 0.0, 6, 0, False),
                ("probe_post_binary_6p0", "probe_post", "binary", "no_cf", 0.0, 0.0, 6, 0, False),
                ("probe_post_cf_4p2", "probe_post", "binary", "full", 0.65, 0.45, 4, 2, False),
                ("full_hv_expprob_6p0", "hv", "expected_prob", "no_cf", 0.0, 0.0, 6, 0, False),
                ("shared_const_6p0", "hv", "binary", "no_cf", 0.0, 0.0, 6, 0, True),
            ]
            for arm_name, feat_mode, rew_mode, abl_mode, cf_mix, l_cf, n_true, n_cf, use_shared in arm_specs:
                t0 = time.perf_counter()
                if feat_mode == "probe_post":
                    f_main, f_np, f_nz = enc["probe_post_all"], enc["probe_post_nei_perm"], enc["probe_post_nei_zero"]
                    in_dim = spec.num_classes
                    init_sd = init_post_sd
                else:
                    f_main, f_np, f_nz = enc["h_fixed"], enc["h_nei_perm"], enc["h_nei_zero"]
                    in_dim = 64
                    init_sd = init_hv_sd

                ag = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms, in_dim=in_dim).to(device)
                ag.projector.load_state_dict(init_sd)
                if use_shared:
                    ag.set_shared_const_h(h_train_mean)
                grps = build_active_param_groups({"projector": ag.projector}, ["projector"], {"projector": 2.8e-2})
                params = [p for g in grps for p in g["params"]]
                opt = torch.optim.AdamW(grps, weight_decay=1e-4)
                crit = GSPONSRLoss(
                    clip_eps=0.12, eta_cf=1.0, cf_baseline_mix=cf_mix, lambda_psr=1.0, lambda_nsr=1.1,
                    lambda_cf_repel=l_cf, wrong_nsr_floor=0.08, entropy_floor=0.25, entropy_coef=0.03,
                    ratio_mode="gspo", ablation_mode=abl_mode, verify_lock=True,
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
                        perm_b = _derange_perm(cur_b, gen_arm, device=device)
                        with torch.no_grad():
                            mu_ob, std_ob, _ = ag.encode_params(f_main[nb])
                            z_tr = ag.projector.sample_rollouts(mu_ob, std_ob, num_samples=n_true)
                            lp_old = ag.projector.coord_log_prob(z_tr, mu_ob, std_ob)
                            yb_t = bundle.y[nb].unsqueeze(1).expand(cur_b, n_true)
                            lg_rt = score_nodes(nb, ag.map_to_llm_embeds(z_tr))
                            fwd_cnt += cur_b * n_true
                            pr_rt = F.softmax(lg_rt / 0.25, dim=-1)
                            if rew_mode == "expected_prob":
                                r_true = pr_rt.gather(1, yb_t.reshape(-1, 1)).view(cur_b, n_true).float()
                            else:
                                pred_rt = torch.multinomial(pr_rt, num_samples=1).squeeze(-1).view(cur_b, n_true)
                                r_true = (pred_rt == yb_t).float()

                            if abl_mode == "full" and n_cf > 0:
                                z_cf = ag.projector.sample_rollouts(mu_ob[perm_b], std_ob[perm_b], num_samples=n_cf)
                                cf_lp_old = ag.projector.coord_log_prob(z_cf, mu_ob[perm_b], std_ob[perm_b])
                                yb_c = bundle.y[nb].unsqueeze(1).expand(cur_b, n_cf)
                                lg_rc = score_nodes(nb, ag.map_to_llm_embeds(z_cf))
                                fwd_cnt += cur_b * n_cf
                                pr_rc = F.softmax(lg_rc / 0.25, dim=-1)
                                pred_rc = torch.multinomial(pr_rc, num_samples=1).squeeze(-1).view(cur_b, n_cf)
                                diff_cls = (bundle.y[nb[perm_b]] != bundle.y[nb]).unsqueeze(1).float()
                                r_cf = (pred_rc == yb_c).float() * diff_cls
                            else:
                                z_cf = cf_lp_old = r_cf = None

                        for _ in range(4):
                            mu_nb, std_nb, _ = ag.encode_params(f_main[nb])
                            lp_new = ag.projector.coord_log_prob(z_tr, mu_nb, std_nb)
                            cf_lp_new = ag.projector.coord_log_prob(z_cf, mu_nb[perm_b], std_nb[perm_b]) if (abl_mode == "full" and n_cf > 0) else None
                            ent = ag.projector.analytic_entropy(std_nb, normalize_by_dim=True)
                            loss, _ = crit(lp_new, lp_old, r_true, rewards_cf=r_cf, cf_log_prob_new=cf_lp_new, cf_log_prob_old=cf_lp_old, entropy_per_dim=ent)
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
                        "mode": "rev_v14_probe_posterior",
                        "model_tag": args.model_tag,
                        "scorer_version": "v2_aligned_pos_ids",
                        "attn_implementation": attn_impl,
                        "dtype": "bfloat16",
                        "feat_mode": feat_mode,
                        "reward_mode": rew_mode,
                        "in_dim": int(in_dim),
                        "llm_fwd_nodes": fwd_cnt,
                        "llm_bwd_nodes": 0,
                        "selected_epoch": int(best.step),
                        "egosep_probe_test_prim": enc["egosep_probe_test_prim"],
                        "truncation_stats": ptok.truncation_stats(),
                        "split_mask_sha256": bundle.split_mask_sha256,
                        "model_identity_sha256": model_id,
                        "data_file_sha256": dsha,
                        "wall_time_sec": float(time.perf_counter() - t0),
                    },
                    "generative_eval": ev,
                }
                append_locked_record(args.ledger_path, rec)
                print(
                    f"[B3][{ds} s={split_id}][{arm_name}] prim={ev['primary_metric']:.3f} "
                    f"p@8={ev['pass_at_k']['pass@8']:.3f} g_nei={ev['interventions']['gap_ego_fixed_nei_perm']:+.3f} "
                    f"probe={enc['egosep_probe_test_prim']:.3f}"
                )
                del ag, opt, crit


def run_ratio_kl_controlled(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    tok, llm, attn_impl = _load_llm(args.model_path, device, torch.bfloat16)
    model_id = compute_model_identity_sha256(args.model_path)
    llm_hidden = int(llm.config.hidden_size)
    embed_layer = llm.get_input_embeddings()
    embed_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-3).item())
    ds = "cora"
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
        val_sub_idx = _stratified_sub(bundle.val_idx, bundle.y, 96, seed + 17)
        test_eval_idx = bundle.test_idx if int(bundle.test_idx.numel()) <= 320 else _stratified_sub(bundle.test_idx, bundle.y, 320, seed + 29)
        y_val_sub_np = bundle.y[val_sub_idx].cpu().numpy()
        enc = _train_frozen_encoder_and_probe(ds, bundle, test_eval_idx, gen, device)
        h_fixed = enc["h_fixed"]
        score_nodes = _make_scorer_fn(llm, embed_layer, scorer, ptok, device, args.eval_batch_size, args.model_tag)

        for d_target in (11, 256):
            if d_target == int(base_bank.shape[0]):
                bank_d = base_bank
            else:
                g_ext = torch.Generator(device=device).manual_seed(seed + 900 + d_target)
                extra = F.normalize(torch.randn(d_target - int(base_bank.shape[0]), 4, llm_hidden, generator=g_ext, device=device), dim=-1) * embed_rms * 0.35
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
                    # STRICTLY IDENTICAL loss/clip/rewards across ALL 3 ratio modes!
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
                    joint_kls, per_dim_kls, cond_rvars, batch_rvars, clip_fracs, step_norms = [], [], [], [], [], []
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
                                    # Analytic diagonal Gaussian KL(pi_old || pi_new) summed over D
                                    mu_a, sd_a = mu_ob.float().reshape(cur_b, d_target), std_ob.float().reshape(cur_b, d_target)
                                    mu_b, sd_b = mu_nb.detach().float().reshape(cur_b, d_target), std_nb.detach().float().reshape(cur_b, d_target)
                                    kl_coord = torch.log(sd_b / sd_a) + (sd_a.pow(2) + (mu_a - mu_b).pow(2)) / (2.0 * sd_b.pow(2)) - 0.5
                                    kl_joint_mean = float(kl_coord.sum(dim=-1).mean().item())
                                    if inner_i > 0:  # inner_i==0 is exact on-policy KL=0
                                        joint_kls.append(kl_joint_mean)
                                        per_dim_kls.append(kl_joint_mean / float(d_target))
                                        r_t = compute_importance_ratios(lp_new.detach(), lp_old.detach(), mode=r_mode).float()
                                        cond_rvars.append(float(r_t.var(dim=1, unbiased=False).mean().item()))
                                        batch_rvars.append(float(r_t.var(unbiased=False).item()))
                                        clip_fracs.append(float(diag["clip_frac"]))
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
                        deterministic_z=False, eval_batch_size=args.eval_batch_size, skip_passk=args.skip_passk_eval,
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
                            "mode": "rev_v14_ratio_kl_controlled",
                            "model_tag": args.model_tag,
                            "ratio_mode": r_mode,
                            "d_lat": int(d_target),
                            "lr": float(lr_val),
                            "clip_eps": 0.12,
                            "ablation_mode": "no_cf",
                            "llm_fwd_nodes": fwd_cnt,
                            "selected_epoch": int(best.step),
                            "mean_joint_kl": float(np.mean(joint_kls)),
                            "max_joint_kl": float(np.max(joint_kls)),
                            "mean_per_dim_kl": float(np.mean(per_dim_kls)),
                            "max_per_dim_kl": float(np.max(per_dim_kls)),
                            "mean_cond_ratio_var": float(np.mean(cond_rvars)),
                            "mean_batch_ratio_var": float(np.mean(batch_rvars)),
                            "max_batch_ratio_var": float(np.max(batch_rvars)),
                            "mean_clip_frac": float(np.mean(clip_fracs)),
                            "mean_param_step_norm": float(np.mean(step_norms)),
                            "split_mask_sha256": bundle.split_mask_sha256,
                            "model_identity_sha256": model_id,
                            "data_file_sha256": dsha,
                            "wall_time_sec": float(time.perf_counter() - t0),
                        },
                        "generative_eval": ev,
                    }
                    append_locked_record(args.ledger_path, rec)
                    print(
                        f"[B4][s={split_id} D={d_target:3d} {r_mode:16s} lr={lr_val:.0e}] "
                        f"val={ev['val_primary_metric']:.3f} test={ev['primary_metric']:.3f} "
                        f"KL={rec['config']['mean_joint_kl']:.2f} (dKL={rec['config']['mean_per_dim_kl']:.4f}) "
                        f"cVar={rec['config']['mean_cond_ratio_var']:.2e} bVar={rec['config']['mean_batch_ratio_var']:.2e} "
                        f"clip={rec['config']['mean_clip_frac']:.3f}"
                    )
                    del ag, opt, crit


def run_bf16_rescore(args: argparse.Namespace) -> None:
    """Train 6 core arms on split 0, then rescore EXACT SAME checkpoints on EXACT SAME test nodes under BF16-batch, BF16-unpad, FP32-unpad."""
    from scipy.stats import kendalltau, spearmanr

    device = torch.device("cuda")
    tok, llm, attn_impl = _load_llm(args.model_path, device, torch.bfloat16)
    model_id = compute_model_identity_sha256(args.model_path)
    llm_hidden = int(llm.config.hidden_size)
    embed_layer = llm.get_input_embeddings()
    embed_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-3).item())
    scaffold_text = " <rationale>Analyzing node features and citation context.</rationale><answer>"
    scaffold_ids = torch.tensor(tok.encode(scaffold_text, add_special_tokens=False), dtype=torch.long, device=device)
    scaf_emb = embed_layer(scaffold_ids)
    pad_tok_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)

    out_report: Dict[str, Any] = {
        "model_tag": args.model_tag,
        "model_identity_sha256": model_id,
        "attn_implementation": attn_impl,
        "n_bf16_eval": int(args.n_bf16_eval),
        "n_fp32_eval": int(args.n_fp32_eval),
        "datasets": {},
    }

    # Phase A: Train all 6 arms per dataset in BF16 and cache deterministic soft_te + bf16_batch + bf16_unpad logits
    cached_for_fp32 = {}
    for ds in args.datasets:
        spec = DATASET_REGISTRY[ds]
        scorer = CandidateLabelScorer(tok, spec.class_names, device=device)
        l_max = max(len(s) for s in scorer.class_seqs)
        cls_pad = torch.full((spec.num_classes, l_max), pad_tok_id, dtype=torch.long, device=device)
        cls_tgt = torch.full((spec.num_classes, l_max), -100, dtype=torch.long, device=device)
        cls_msk = torch.zeros((spec.num_classes, l_max), dtype=torch.long, device=device)
        ans_first = torch.tensor([int(s[0]) for s in scorer.class_seqs], dtype=torch.long, device=device)
        for ci, seq in enumerate(scorer.class_seqs):
            cls_pad[ci, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            cls_tgt[ci, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            cls_msk[ci, : len(seq)] = 1

        split_id = 0
        seed = 0
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        gen = torch.Generator(device=device).manual_seed(seed + 100)
        data_fp = os.path.join(args.data_dir, f"{ds}.npz")
        dsha = compute_data_file_sha256(data_fp, ds)
        bundle = load_local_npz(data_fp, ds, split_id=split_id, add_self_loops=False, device=device)
        ptok = PreTokenizedPrompts(tok, _build_node_prompts(ds, bundle, max_neighbors=3), max_length=256)
        basis_bank = _build_per_split_basis(
            llm, embed_layer, embed_rms, scorer, ptok, bundle.train_idx, bundle.y, split_id, spec.num_classes, llm_hidden, device
        )
        val_sub_idx = _stratified_sub(bundle.val_idx, bundle.y, 96, seed + 17)
        test_eval_idx = bundle.test_idx if int(bundle.test_idx.numel()) <= 320 else _stratified_sub(bundle.test_idx, bundle.y, 320, seed + 29)
        y_val_sub_np = bundle.y[val_sub_idx].cpu().numpy()
        enc = _train_frozen_encoder_and_probe(ds, bundle, test_eval_idx, gen, device)
        h_fixed = enc["h_fixed"]
        h_train_mean = h_fixed[bundle.train_idx].mean(dim=0, keepdim=True).detach()
        score_nodes = _make_scorer_fn(llm, embed_layer, scorer, ptok, device, args.eval_batch_size, args.model_tag)

        torch.manual_seed(seed + 77)
        init_proj_sd = copy.deepcopy(LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device).projector.state_dict())

        eval_idx_128 = _stratified_sub(test_eval_idx, bundle.y, min(int(args.n_bf16_eval), int(test_eval_idx.numel())), seed + 501)
        eval_idx_64 = eval_idx_128[: min(int(args.n_fp32_eval), int(eval_idx_128.numel()))]

        trained_soft_cpu: Dict[str, Optional[torch.Tensor]] = {"frozen_base": None}

        # Train ce_scaf_first
        ag = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
        ag.projector.load_state_dict(init_proj_sd)
        grps = build_active_param_groups({"projector": ag.projector}, ["projector"], {"projector": 6e-3})
        params = [p for g in grps for p in g["params"]]
        opt = torch.optim.AdamW(grps, weight_decay=0.25)
        trk = BestValTracker(higher_is_better=True)
        gen_arm = _seed_arm(seed, device)
        mb = 12 if "15" in args.model_tag else 8
        for ep in range(1, 5):
            ag.train()
            p_tr = bundle.train_idx[torch.randperm(bundle.train_idx.numel(), generator=gen_arm, device=device)][: 5 * 24]
            for s in range(0, int(p_tr.numel()), 24):
                nb = p_tr[s : s + 24]
                n_nb = int(nb.numel())
                opt.zero_grad()
                for ms in range(0, n_nb, mb):
                    nb_m = nb[ms : ms + mb]
                    loss = _ce_step_loss(
                        llm, embed_layer, ptok, nb_m, bundle.y[nb_m], ag.map_to_llm_embeds(ag.encode_params(h_fixed[nb_m])[0]),
                        True, "first", scaffold_ids, scaf_emb, cls_pad, cls_tgt, cls_msk, ans_first, llm_hidden, device,
                    ) * (float(nb_m.numel()) / float(n_nb))
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
                opt.step()
            if ep in (2, 4):
                ag.eval()
                with torch.no_grad():
                    vl = score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(h_fixed[val_sub_idx])[0])).cpu().numpy()
                trk.update(ep, compute_task_metrics(ds, vl, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))
        ag.load_state_dict(trk.finalize().payload)
        with torch.no_grad():
            trained_soft_cpu["ce_scaf_first"] = ag.map_to_llm_embeds(ag.encode_params(h_fixed[eval_idx_128])[0]).detach().cpu()
        del ag, opt

        # Train ce_cand_direct
        ag = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
        ag.projector.load_state_dict(init_proj_sd)
        grps = build_active_param_groups({"projector": ag.projector}, ["projector"], {"projector": 6e-3})
        params = [p for g in grps for p in g["params"]]
        opt = torch.optim.AdamW(grps, weight_decay=1e-4)
        trk = BestValTracker(higher_is_better=True)
        with torch.no_grad():
            v0 = score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(h_fixed[val_sub_idx])[0])).cpu().numpy()
        trk.update(0, compute_task_metrics(ds, v0, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))
        gen_arm = _seed_arm(seed, device)
        mb_c = max(2, min(16 if "15" in args.model_tag else 8, 48 // max(1, spec.num_classes)))
        for ep in range(1, 5):
            ag.train()
            p_tr = bundle.train_idx[torch.randperm(bundle.train_idx.numel(), generator=gen_arm, device=device)][: 5 * 16]
            for s in range(0, int(p_tr.numel()), 16):
                nb = p_tr[s : s + 16]
                n_nb = int(nb.numel())
                opt.zero_grad()
                for ms in range(0, n_nb, mb_c):
                    nb_m = nb[ms : ms + mb_c]
                    emb_p, mask_p = ptok.build_left_padded_inputs(embed_layer, nb_m, soft_tokens=ag.map_to_llm_embeds(ag.encode_params(h_fixed[nb_m])[0]), device=device)
                    sc_b, _ = scorer.score_batch(llm, emb_p, mask_p, kv_chunk_rows=128, need_hidden=False)
                    loss = F.cross_entropy(sc_b / 0.25, bundle.y[nb_m]) * (float(nb_m.numel()) / float(n_nb))
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
                opt.step()
            ag.eval()
            with torch.no_grad():
                vl = score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(h_fixed[val_sub_idx])[0])).cpu().numpy()
            trk.update(ep, compute_task_metrics(ds, vl, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))
        ag.load_state_dict(trk.finalize().payload)
        with torch.no_grad():
            trained_soft_cpu["ce_cand_direct"] = ag.map_to_llm_embeds(ag.encode_params(h_fixed[eval_idx_128])[0]).detach().cpu()
        del ag, opt

        # Train 3 RLVR arms (shared_const, nocf_qmatched, cf_full)
        for arm_name, abl_mode, cf_mix, l_cf, n_tr, n_cf, use_sh in (
            ("gspo_shared_const", "full", 0.65, 0.45, 4, 2, True),
            ("gspo_nocf_qmatched", "no_cf", 0.0, 0.0, 6, 0, False),
            ("gspo_cf_full", "full", 0.65, 0.45, 4, 2, False),
        ):
            ag = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
            ag.projector.load_state_dict(init_proj_sd)
            if use_sh:
                ag.set_shared_const_h(h_train_mean)
            grps = build_active_param_groups({"projector": ag.projector}, ["projector"], {"projector": 2.8e-2})
            params = [p for g in grps for p in g["params"]]
            opt = torch.optim.AdamW(grps, weight_decay=1e-4)
            crit = GSPONSRLoss(
                clip_eps=0.12, eta_cf=1.0, cf_baseline_mix=cf_mix, lambda_psr=1.0, lambda_nsr=1.1,
                lambda_cf_repel=l_cf, wrong_nsr_floor=0.08, entropy_floor=0.25, entropy_coef=0.03,
                ratio_mode="gspo", ablation_mode=abl_mode, verify_lock=True,
            )
            trk = BestValTracker(higher_is_better=True)
            with torch.no_grad():
                v0 = score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(h_fixed[val_sub_idx])[0])).cpu().numpy()
            trk.update(0, compute_task_metrics(ds, v0, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))
            gen_arm = _seed_arm(seed, device)
            for ep in range(1, 5):
                ag.train()
                p_tr = bundle.train_idx[torch.randperm(bundle.train_idx.numel(), generator=gen_arm, device=device)][: 5 * 16]
                for s in range(0, int(p_tr.numel()), 16):
                    nb = p_tr[s : s + 16]
                    cur_b = int(nb.numel())
                    perm_b = _derange_perm(cur_b, gen_arm, device=device)
                    with torch.no_grad():
                        mu_ob, std_ob, _ = ag.encode_params(h_fixed[nb])
                        z_tr = ag.projector.sample_rollouts(mu_ob, std_ob, num_samples=n_tr)
                        lp_old = ag.projector.coord_log_prob(z_tr, mu_ob, std_ob)
                        lg_rt = score_nodes(nb, ag.map_to_llm_embeds(z_tr))
                        pred_rt = torch.multinomial(F.softmax(lg_rt / 0.25, dim=-1), num_samples=1).squeeze(-1).view(cur_b, n_tr)
                        r_true = (pred_rt == bundle.y[nb].unsqueeze(1).expand(cur_b, n_tr)).float()
                        if abl_mode == "full" and n_cf > 0:
                            z_cf = ag.projector.sample_rollouts(mu_ob[perm_b], std_ob[perm_b], num_samples=n_cf)
                            cf_lp_old = ag.projector.coord_log_prob(z_cf, mu_ob[perm_b], std_ob[perm_b])
                            lg_rc = score_nodes(nb, ag.map_to_llm_embeds(z_cf))
                            pred_rc = torch.multinomial(F.softmax(lg_rc / 0.25, dim=-1), num_samples=1).squeeze(-1).view(cur_b, n_cf)
                            r_cf = (pred_rc == bundle.y[nb].unsqueeze(1).expand(cur_b, n_cf)).float() * (bundle.y[nb[perm_b]] != bundle.y[nb]).unsqueeze(1).float()
                        else:
                            z_cf = cf_lp_old = r_cf = None
                    for _ in range(4):
                        mu_nb, std_nb, _ = ag.encode_params(h_fixed[nb])
                        lp_new = ag.projector.coord_log_prob(z_tr, mu_nb, std_nb)
                        cf_lp_new = ag.projector.coord_log_prob(z_cf, mu_nb[perm_b], std_nb[perm_b]) if (abl_mode == "full" and n_cf > 0) else None
                        loss, _ = crit(lp_new, lp_old, r_true, rewards_cf=r_cf, cf_log_prob_new=cf_lp_new, cf_log_prob_old=cf_lp_old, entropy_per_dim=ag.projector.analytic_entropy(std_nb, normalize_by_dim=True))
                        loss = loss + 0.02 * (mu_nb.mean(dim=0) ** 2).mean()
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, max_norm=1.5)
                        opt.step()
                ag.eval()
                with torch.no_grad():
                    vl = score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(h_fixed[val_sub_idx])[0])).cpu().numpy()
                trk.update(ep, compute_task_metrics(ds, vl, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))
            ag.load_state_dict(trk.finalize().payload)
            with torch.no_grad():
                trained_soft_cpu[arm_name] = ag.map_to_llm_embeds(ag.encode_params(h_fixed[eval_idx_128])[0]).detach().cpu()
            del ag, opt, crit

        # Score all 6 arms in BF16-batched vs BF16-unpadded (bs=1) on n=128
        bf16_batch_scores, bf16_unpad_scores = {}, {}
        with torch.no_grad():
            for arm_name, st_cpu in trained_soft_cpu.items():
                st_dev = st_cpu.to(device) if st_cpu is not None else None
                sc_b = score_nodes(eval_idx_128, st_dev)
                u_parts = []
                for i in range(int(eval_idx_128.numel())):
                    e1, m1 = ptok.build_left_padded_inputs(embed_layer, eval_idx_128[i : i + 1], soft_tokens=(st_dev[i : i + 1] if st_dev is not None else None), device=device)
                    s1, _ = scorer.score_batch(llm, e1, m1, kv_chunk_rows=64, need_hidden=False)
                    u_parts.append(s1)
                sc_u = torch.cat(u_parts, dim=0)
                bf16_batch_scores[arm_name] = sc_b.float().cpu()
                bf16_unpad_scores[arm_name] = sc_u.float().cpu()

        cached_for_fp32[ds] = {
            "dsha": dsha,
            "split_mask_sha256": bundle.split_mask_sha256,
            "ptok": ptok,
            "scorer": scorer,
            "eval_idx_128": eval_idx_128.cpu(),
            "eval_idx_64": eval_idx_64.cpu(),
            "y_128": bundle.y[eval_idx_128].cpu().numpy(),
            "y_64": bundle.y[eval_idx_64].cpu().numpy(),
            "trained_soft_cpu": trained_soft_cpu,
            "bf16_batch": bf16_batch_scores,
            "bf16_unpad": bf16_unpad_scores,
        }
        torch.cuda.empty_cache()

    # Phase B: Cast LLM to FP32 once and score all trained checkpoints on n=64 unpadded bs=1
    print(f"[B2][{args.model_tag}] Casting LLM to FP32 for exact unpadded reference rescoring...")
    llm = llm.float().eval()
    embed_fp32 = llm.get_input_embeddings()
    torch.cuda.empty_cache()

    arm_order = ("frozen_base", "ce_scaf_first", "ce_cand_direct", "gspo_shared_const", "gspo_nocf_qmatched", "gspo_cf_full")
    for ds in args.datasets:
        cd = cached_for_fp32[ds]
        eval_idx_64 = cd["eval_idx_64"].to(device)
        n64 = int(eval_idx_64.numel())
        n128 = int(cd["eval_idx_128"].numel())
        arms_rep = {}
        vec_b128, vec_u128, vec_b64, vec_u64, vec_f64 = [], [], [], [], []
        with torch.no_grad():
            for arm_name in arm_order:
                st_cpu = cd["trained_soft_cpu"][arm_name]
                st64 = st_cpu[:n64].to(device=device, dtype=torch.float32) if st_cpu is not None else None
                fp_parts = []
                for i in range(n64):
                    e1, m1 = cd["ptok"].build_left_padded_inputs(embed_fp32, eval_idx_64[i : i + 1], soft_tokens=(st64[i : i + 1] if st64 is not None else None), device=device)
                    s1, _ = cd["scorer"].score_batch(llm, e1, m1, kv_chunk_rows=64, need_hidden=False)
                    fp_parts.append(s1.float().cpu())
                sc_f64 = torch.cat(fp_parts, dim=0)
                sc_b128 = cd["bf16_batch"][arm_name]
                sc_u128 = cd["bf16_unpad"][arm_name]
                sc_b64 = sc_b128[:n64]
                sc_u64 = sc_u128[:n64]

                m_b128 = float(compute_task_metrics(ds, sc_b128.numpy(), cd["y_128"])["primary_metric"])
                m_u128 = float(compute_task_metrics(ds, sc_u128.numpy(), cd["y_128"])["primary_metric"])
                m_b64 = float(compute_task_metrics(ds, sc_b64.numpy(), cd["y_64"])["primary_metric"])
                m_u64 = float(compute_task_metrics(ds, sc_u64.numpy(), cd["y_64"])["primary_metric"])
                m_f64 = float(compute_task_metrics(ds, sc_f64.numpy(), cd["y_64"])["primary_metric"])
                vec_b128.append(m_b128); vec_u128.append(m_u128)
                vec_b64.append(m_b64); vec_u64.append(m_u64); vec_f64.append(m_f64)

                fl_bu128 = int((sc_b128.argmax(-1) != sc_u128.argmax(-1)).sum().item())
                fl_bf64 = int((sc_b64.argmax(-1) != sc_f64.argmax(-1)).sum().item())
                fl_uf64 = int((sc_u64.argmax(-1) != sc_f64.argmax(-1)).sum().item())
                d_bu = (sc_b128 - sc_u128).abs()
                d_bf = (sc_b64 - sc_f64).abs()
                arms_rep[arm_name] = {
                    "bf16_batch_128": m_b128,
                    "bf16_unpad_128": m_u128,
                    "delta_bf16_b_minus_u_128": m_b128 - m_u128,
                    "flips_bf16_b_vs_u_128": fl_bu128,
                    "flip_rate_bf16_b_vs_u_128": fl_bu128 / float(n128),
                    "max_abs_bf16_b_vs_u_128": float(d_bu.max().item()),
                    "med_abs_bf16_b_vs_u_128": float(d_bu.median().item()),
                    "bf16_batch_64": m_b64,
                    "bf16_unpad_64": m_u64,
                    "fp32_unpad_64": m_f64,
                    "delta_bf16_b_minus_fp32_64": m_b64 - m_f64,
                    "flips_bf16_b_vs_fp32_64": fl_bf64,
                    "flip_rate_bf16_b_vs_fp32_64": fl_bf64 / float(n64),
                    "flips_bf16_u_vs_fp32_64": fl_uf64,
                    "max_abs_bf16_b_vs_fp32_64": float(d_bf.max().item()),
                    "med_abs_bf16_b_vs_fp32_64": float(d_bf.median().item()),
                }
                print(
                    f"[B2][{args.model_tag}][{ds}][{arm_name:18s}] "
                    f"b128={m_b128:.4f} u128={m_u128:.4f} (fl={fl_bu128}/{n128}) | "
                    f"b64={m_b64:.4f} fp32={m_f64:.4f} (fl={fl_bf64}/{n64})"
                )

        sp_128 = float(spearmanr(vec_b128, vec_u128)[0])
        kt_128 = float(kendalltau(vec_b128, vec_u128)[0])
        sp_64 = float(spearmanr(vec_b64, vec_f64)[0])
        kt_64 = float(kendalltau(vec_b64, vec_f64)[0])
        out_report["datasets"][ds] = {
            "data_file_sha256": cd["dsha"],
            "split_mask_sha256": cd["split_mask_sha256"],
            "n_128": n128,
            "n_64": n64,
            "spearman_bf16_b_vs_u_128": sp_128,
            "kendall_bf16_b_vs_u_128": kt_128,
            "spearman_bf16_b_vs_fp32_64": sp_64,
            "kendall_bf16_b_vs_fp32_64": kt_64,
            "max_abs_metric_shift_bf16_b_vs_u_128": float(max(abs(a - b) for a, b in zip(vec_b128, vec_u128))),
            "max_abs_metric_shift_bf16_b_vs_fp32_64": float(max(abs(a - b) for a, b in zip(vec_b64, vec_f64))),
            "arms": arms_rep,
        }
        print(
            f"[B2_RANK][{args.model_tag}][{ds}] "
            f"128(b vs u): rho={sp_128:.4f} tau={kt_128:.4f} max_d={out_report['datasets'][ds]['max_abs_metric_shift_bf16_b_vs_u_128']:.4f} | "
            f"64(b vs fp32): rho={sp_64:.4f} tau={kt_64:.4f} max_d={out_report['datasets'][ds]['max_abs_metric_shift_bf16_b_vs_fp32_64']:.4f}"
        )

    write_json_atomic(args.out_json, out_report)
    print(f"[B2_DONE] Wrote {args.out_json}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ce_factorial", "probe_posterior", "ratio_kl_controlled", "bf16_rescore"])
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--datasets", nargs="+", default=["pubmed", "cora"])
    ap.add_argument("--split-ids", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--ledger-path", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--n-bf16-eval", type=int, default=128)
    ap.add_argument("--n-fp32-eval", type=int, default=64)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--skip-passk-eval", action="store_true")
    args = ap.parse_args()

    if args.mode == "ce_factorial":
        run_ce_factorial(args)
    elif args.mode == "probe_posterior":
        run_probe_posterior(args)
    elif args.mode == "ratio_kl_controlled":
        run_ratio_kl_controlled(args)
    elif args.mode == "bf16_rescore":
        run_bf16_rescore(args)


if __name__ == "__main__":
    main()
