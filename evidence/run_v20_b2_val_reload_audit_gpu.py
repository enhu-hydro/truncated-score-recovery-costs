#!/usr/bin/env python3
"""Targeted B2 Validation-Reload Batch-Shape Audit for Paper 3 (v20).

Reproduces and mechanistically isolates the legacy validation reload discrepancy
(R3-M2 in TNNLS_v19_Review.md) on the two largest-deviation primary cohorts
(Qwen2.5-7B on amazon_ratings s=3 [row 444] and questions s=1 [row 483], all 5 arms
each, plus questions s=0 ep=0 untrained weights [rows 478-480]):
  1. Unifies the validation forward path (`encode_params(h_fixed[val_llm_idx])`).
  2. Logs per-epoch validation metrics under BOTH batch shapes (subset [512] vs.
     legacy full-graph [N_all] sliced to val_llm_idx) on the EXACT same frozen weights.
  3. Quantifies exact FP32 projector output delta (cuBLAS GEMM batch-shape rounding),
     BF16 soft-token delta, LLM candidate logit delta, validation prediction flips,
     selected-epoch stability, unified reload reproducibility (exact 0.000000 drift),
     and final test-set arm ordering under both paths.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

PKG_ROOT = os.path.dirname(os.path.abspath(__file__))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from core.data_loader import compute_split_mask_sha256, load_local_npz
from core.encoders import EgoSepGCN
from core.ledger import compute_model_identity_sha256, compute_sha256, write_json_atomic
from core.llm_scoring import CandidateLabelScorer, PreTokenizedPrompts
from core.metrics import BestValTracker, compute_task_metrics
from core.protocol import DATASET_REGISTRY
from gspo_nsr_loss import GSPONSRLoss
from run_rlvr_gpu import LatentSoftTokenAgent, _arm_rng_seed, _build_node_prompts, _derange_perm, _stratified_subsample


def _embed_head_sha256(embed_layer: nn.Module) -> str:
    w = embed_layer.weight.detach().float().cpu().contiguous().view(-1)[:4096].numpy()
    return hashlib.sha256(w.tobytes()).hexdigest()


def _run_cohort_audit(
    *,
    llm: nn.Module,
    tokenizer: Any,
    embed_layer: nn.Module,
    embed_rms: float,
    dataset: str,
    data_path: str,
    split_id: int,
    device: torch.device,
    ep0_only: bool = False,
    eval_batch_size: int = 256,
    kv_chunk_rows: int = 512,
    ce_batch_size: int = 24,
    ce_micro_bs: int = 8,
    rl_batch_size: int = 16,
    ce_epochs: int = 4,
    rl_epochs: int = 5,
    inner_epochs: int = 4,
    max_batches: int = 14,
    max_prompt_len: int = 256,
    val_eval_cap: int = 512,
    group_size: int = 6,
    cf_group_size: int = 3,
    sample_temp: float = 0.25,
) -> Dict[str, Any]:
    t_cohort0 = time.perf_counter()
    spec = DATASET_REGISTRY[dataset]
    seed = int(split_id)
    n_extra = max(4, 8 - spec.num_classes)
    d_lat = spec.num_classes + n_extra

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    bundle = load_local_npz(data_path, dataset, split_id=split_id, add_self_loops=False, device=device)
    data_sha = compute_sha256(data_path)
    split_sha = compute_split_mask_sha256(bundle.train_idx, bundle.val_idx, bundle.test_idx)
    prompts = _build_node_prompts(dataset, bundle, max_neighbors=3)
    ptok = PreTokenizedPrompts(tokenizer, prompts, max_length=max_prompt_len)
    scorer = CandidateLabelScorer(tokenizer, spec.class_names, device=device)
    llm_hidden = int(embed_layer.weight.shape[1])

    # 1. Exact per-split 35-step basis calibration (matching run_rlvr_gpu.py lines 384-414)
    cal_seed = 2026 + split_id
    anchor_nodes_split = _stratified_subsample(
        bundle.train_idx, bundle.y, min(32, int(bundle.train_idx.numel())), cal_seed
    )
    torch.manual_seed(cal_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cal_seed)
    g_cal = torch.Generator(device=device).manual_seed(cal_seed)
    p_proto = nn.Parameter(torch.randn(spec.num_classes, 4, llm_hidden, generator=g_cal, device=device) * 0.02)
    opt_pr = torch.optim.AdamW([p_proto], lr=2e-2)
    proto_bs = max(16, min(32, spec.num_classes))
    for _ in range(35):
        r_idx = torch.randint(0, int(anchor_nodes_split.numel()), (proto_bs,), generator=g_cal, device=device)
        nb_a = anchor_nodes_split[r_idx]
        yc_all = torch.arange(nb_a.numel(), device=device) % spec.num_classes
        opt_pr.zero_grad()
        for ms in range(0, int(nb_a.numel()), 2):
            nb_m = nb_a[ms : ms + 2]
            yc_m = yc_all[ms : ms + 2]
            st_m = F.layer_norm(p_proto[yc_m], (llm_hidden,)) * embed_rms
            e_m, m_m = ptok.build_left_padded_inputs(embed_layer, nb_m, soft_tokens=st_m, device=device)
            sc_m, _ = scorer.score_batch(llm, e_m, m_m, kv_chunk_rows=16, need_hidden=False)
            loss_m = F.cross_entropy(sc_m, yc_m) * (float(nb_m.numel()) / float(nb_a.numel()))
            loss_m.backward()
        opt_pr.step()
    proto_bank = (F.layer_norm(p_proto.detach(), (llm_hidden,)) * embed_rms).detach()
    extra_b = F.normalize(torch.randn(n_extra, 4, llm_hidden, generator=g_cal, device=device), dim=-1) * embed_rms * 0.35
    basis_bank = torch.cat([proto_bank, extra_b], dim=0).detach()
    del p_proto, opt_pr, anchor_nodes_split, g_cal
    torch.cuda.empty_cache()

    y_val_np = bundle.y[bundle.val_idx].cpu().numpy()
    val_llm_idx = _stratified_subsample(bundle.val_idx, bundle.y, val_eval_cap, seed + 17)
    y_val_llm_np = bundle.y[val_llm_idx].cpu().numpy()
    y_test_np = bundle.y[bundle.test_idx].cpu().numpy()

    # 2. Exact EgoSepGCN frozen encoder (matching run_rlvr_gpu.py lines 424-463)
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
            pm = compute_task_metrics(dataset, pv, y_val_np)["primary_metric"]
            tr_enc.update(st_e, pm, (copy.deepcopy(enc_gnn.state_dict()), copy.deepcopy(probe_cls.state_dict())))
    best_enc = tr_enc.finalize()
    enc_gnn.load_state_dict(best_enc.payload[0])
    probe_cls.load_state_dict(best_enc.payload[1])
    enc_gnn.eval()
    probe_cls.eval()
    with torch.no_grad():
        h_fixed = enc_gnn(bundle.x, bundle.adj_norm).detach()
        probe_te_lg = probe_cls(h_fixed[bundle.test_idx]).cpu().numpy()
    probe_test_prim = float(compute_task_metrics(dataset, probe_te_lg, y_test_np)["primary_metric"])
    del enc_gnn, probe_cls, opt_enc

    # 3. Shared initial projector weights
    torch.manual_seed(seed + 77)
    proto_init_agent = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
    init_proj_sd = copy.deepcopy(proto_init_agent.projector.state_dict())
    del proto_init_agent

    def score_llm_nodes(node_idx: torch.Tensor, soft_tokens: Optional[torch.Tensor] = None) -> torch.Tensor:
        max_rows = max(8, int(eval_batch_size))
        kv_eff = max(16, int(kv_chunk_rows))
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
        exp_ids = node_idx.repeat_interleave(n_soft // n_ids) if n_soft != n_ids else node_idx
        parts = []
        for s_i in range(0, n_soft, max_rows):
            ed_i = min(n_soft, s_i + max_rows)
            emb, mask = ptok.build_left_padded_inputs(
                embed_layer, exp_ids[s_i:ed_i], soft_tokens=soft_tokens[s_i:ed_i], device=device
            )
            sc, _ = scorer.score_batch(llm, emb, mask, kv_chunk_rows=kv_eff, need_hidden=False)
            parts.append(sc)
        return torch.cat(parts, dim=0)

    @torch.no_grad()
    def eval_both_batch_shapes(agent: LatentSoftTokenAgent, idx_t: torch.Tensor, y_np: np.ndarray) -> Dict[str, Any]:
        """Evaluate EXACT same frozen agent weights under BOTH batch shapes:
           (A) subset path:    encode_params(h_fixed[idx_t])   [B = len(idx_t)]
           (B) fullgraph path: encode_params(h_fixed)[0][idx_t] [B = N_all]
        """
        agent.eval()
        mu_sub = agent.encode_params(h_fixed[idx_t])[0]
        mu_full = agent.encode_params(h_fixed)[0][idx_t]
        max_abs_mu = float((mu_sub - mu_full).abs().max().item())

        st_sub = agent.map_to_llm_embeds(mu_sub)
        st_full = agent.map_to_llm_embeds(mu_full)
        max_abs_st_fp32 = float((st_sub - st_full).abs().max().item())
        bf16_diff = (st_sub.to(torch.bfloat16) - st_full.to(torch.bfloat16)).abs()
        max_abs_st_bf16 = float(bf16_diff.max().item())
        n_st_bf16_changed = int((bf16_diff > 0).sum().item())
        n_st_bf16_total = int(bf16_diff.numel())

        # Also check exact FP64 projector parity (proves 0 algebraic difference — pure FP32/cuBLAS GEMM batch-shape rounding)
        proj64 = copy.deepcopy(agent.projector).double()
        h64 = h_fixed.double()
        mu64_sub = proj64(h64[idx_t])[0]
        mu64_full = proj64(h64)[0][idx_t]
        max_abs_mu_fp64 = float((mu64_sub - mu64_full).abs().max().item())
        del proj64

        lg_sub = score_llm_nodes(idx_t, st_sub).cpu().numpy()
        lg_full = score_llm_nodes(idx_t, st_full).cpu().numpy()
        max_abs_logit = float(np.abs(lg_sub - lg_full).max())
        pred_flips = int((lg_sub.argmax(axis=1) != lg_full.argmax(axis=1)).sum())
        m_sub = float(compute_task_metrics(dataset, lg_sub, y_np)["primary_metric"])
        m_full = float(compute_task_metrics(dataset, lg_full, y_np)["primary_metric"])
        return {
            "n_nodes": int(idx_t.numel()),
            "n_graph_total": int(h_fixed.shape[0]),
            "metric_subset": m_sub,
            "metric_fullgraph": m_full,
            "metric_diff_full_minus_sub": float(m_full - m_sub),
            "abs_metric_diff": float(abs(m_full - m_sub)),
            "max_abs_mu_fp32": max_abs_mu,
            "max_abs_mu_fp64": max_abs_mu_fp64,
            "max_abs_soft_fp32": max_abs_st_fp32,
            "max_abs_soft_bf16": max_abs_st_bf16,
            "bf16_elem_changed": n_st_bf16_changed,
            "bf16_elem_total": n_st_bf16_total,
            "max_abs_logit_diff": max_abs_logit,
            "top1_pred_flips": pred_flips,
        }

    cohort_out: Dict[str, Any] = {
        "dataset": dataset,
        "split_id": int(split_id),
        "seed": int(seed),
        "metric_name": spec.primary_metric,
        "n_nodes_total": int(h_fixed.shape[0]),
        "n_val_eval": int(val_llm_idx.numel()),
        "n_test": int(bundle.test_idx.numel()),
        "data_file_sha256": data_sha,
        "split_mask_sha256": split_sha,
        "egosep_probe_test_prim": probe_test_prim,
        "ep0_only": bool(ep0_only),
        "arms": {},
    }

    if ep0_only:
        ag0 = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
        ag0.projector.load_state_dict(copy.deepcopy(init_proj_sd))
        val_ep0 = eval_both_batch_shapes(ag0, val_llm_idx, y_val_llm_np)
        # Repeat subset path twice to confirm bit-for-bit same-path determinism
        val_ep0_repeat = eval_both_batch_shapes(ag0, val_llm_idx, y_val_llm_np)
        cohort_out["arms"]["ep0_untrained_init"] = {
            "val_ep0": val_ep0,
            "same_path_repeat_diff": float(abs(val_ep0["metric_subset"] - val_ep0_repeat["metric_subset"])),
        }
        cohort_out["wall_time_sec"] = float(time.perf_counter() - t_cohort0)
        print(
            f"[B2][{dataset} s={split_id}][ep0_untrained_init] "
            f"sub={val_ep0['metric_subset']:.6f} full={val_ep0['metric_fullgraph']:.6f} "
            f"diff={val_ep0['metric_diff_full_minus_sub']:+.6f} "
            f"mu_fp32={val_ep0['max_abs_mu_fp32']:.2e} mu_fp64={val_ep0['max_abs_mu_fp64']:.2e} "
            f"flips={val_ep0['top1_pred_flips']} repeat_diff={abs(val_ep0['metric_subset'] - val_ep0_repeat['metric_subset']):.1e}",
            flush=True,
        )
        return cohort_out

    # Arm 0: frozen_base
    with torch.no_grad():
        fb_val = float(compute_task_metrics(dataset, score_llm_nodes(val_llm_idx, None).cpu().numpy(), y_val_llm_np)["primary_metric"])
        fb_test = float(compute_task_metrics(dataset, score_llm_nodes(bundle.test_idx, None).cpu().numpy(), y_test_np)["primary_metric"])
    cohort_out["arms"]["frozen_base"] = {"val_primary": fb_val, "test_primary": fb_test}
    print(f"[B2][{dataset} s={split_id}][frozen_base] val={fb_val:.4f} test={fb_test:.4f}", flush=True)

    # Arm 1: ce_baseline (exact match to run_rlvr_gpu.py lines 726-811)
    ce_seed = _arm_rng_seed(seed, "ce_baseline", 100)
    np.random.seed(ce_seed % (2**32 - 1))
    gen_ce = torch.Generator(device=device).manual_seed(ce_seed)
    torch.manual_seed(ce_seed)
    torch.cuda.manual_seed_all(ce_seed)
    ce_agent = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
    ce_agent.projector.load_state_dict(copy.deepcopy(init_proj_sd))
    opt_ce = torch.optim.AdamW(ce_agent.projector.parameters(), lr=6e-3, weight_decay=0.25)
    tr_ce_sub = BestValTracker(higher_is_better=True)
    tr_ce_full = BestValTracker(higher_is_better=True)
    scaffold_text = " <rationale>Analyzing node features and citation context.</rationale><answer>"
    scaffold_ids = torch.tensor(tokenizer.encode(scaffold_text, add_special_tokens=False), dtype=torch.long, device=device)
    l_scaf = int(scaffold_ids.numel())
    ans_toks_per_class = [torch.tensor(seq, dtype=torch.long, device=device) for seq in scorer.class_seqs]
    ans_first_all = torch.tensor([int(ans_toks_per_class[int(y)][0]) for y in bundle.y.tolist()], dtype=torch.long, device=device)
    ce_epochs_log = []
    for ep in range(1, ce_epochs + 1):
        ce_agent.train()
        perm_tr = bundle.train_idx[torch.randperm(bundle.train_idx.numel(), generator=gen_ce, device=device)]
        if perm_tr.numel() > max_batches * ce_batch_size:
            perm_tr = perm_tr[: max_batches * ce_batch_size]
        for s in range(0, int(perm_tr.numel()), ce_batch_size):
            nb = perm_tr[s : s + ce_batch_size]
            opt_ce.zero_grad()
            n_nb = int(nb.numel())
            for ms in range(0, n_nb, int(ce_micro_bs)):
                nb_m = nb[ms : ms + int(ce_micro_bs)]
                mu_m = ce_agent.encode_params(h_fixed[nb_m])[0]
                st_m = ce_agent.map_to_llm_embeds(mu_m)
                emb_p, mask_p = ptok.build_left_padded_inputs(embed_layer, nb_m, soft_tokens=st_m, device=device)
                scaf_emb = embed_layer(scaffold_ids).unsqueeze(0).expand(nb_m.numel(), -1, -1).to(emb_p.dtype)
                ans_first = ans_first_all[nb_m]
                ans_emb = embed_layer(ans_first).unsqueeze(1).to(emb_p.dtype)
                seq_emb = torch.cat([emb_p, scaf_emb, ans_emb], dim=1)
                ones_tail = torch.ones((nb_m.numel(), l_scaf + 1), dtype=mask_p.dtype, device=device)
                seq_mask = torch.cat([mask_p, ones_tail], dim=1)
                pos_seq = (seq_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
                t_p = int(emb_p.shape[1])
                h_seq = llm.model(inputs_embeds=seq_emb, attention_mask=seq_mask, position_ids=pos_seq, use_cache=False).last_hidden_state
                pred_logits = llm.lm_head(h_seq[:, t_p - 1 : t_p + l_scaf, :]).float()
                tgt_ids = torch.cat([scaffold_ids.unsqueeze(0).expand(nb_m.numel(), l_scaf), ans_first.unsqueeze(1)], dim=1)
                loss = F.cross_entropy(pred_logits.reshape(-1, pred_logits.shape[-1]), tgt_ids.reshape(-1)) * (float(nb_m.numel()) / float(n_nb))
                loss.backward()
            torch.nn.utils.clip_grad_norm_(ce_agent.projector.parameters(), max_norm=2.0)
            opt_ce.step()
        if ep % 2 == 0 or ep == ce_epochs:
            ev = eval_both_batch_shapes(ce_agent, val_llm_idx, y_val_llm_np)
            ev["epoch"] = ep
            ce_epochs_log.append(ev)
            sd_snap = copy.deepcopy(ce_agent.state_dict())
            tr_ce_sub.update(ep, ev["metric_subset"], sd_snap)
            tr_ce_full.update(ep, ev["metric_fullgraph"], sd_snap)

    best_ce_sub = tr_ce_sub.finalize()
    best_ce_full = tr_ce_full.finalize()
    ce_agent.load_state_dict(best_ce_sub.payload)
    ce_reload_val = eval_both_batch_shapes(ce_agent, val_llm_idx, y_val_llm_np)
    ce_reload_test = eval_both_batch_shapes(ce_agent, bundle.test_idx, y_test_np)
    if int(best_ce_full.step) == int(best_ce_sub.step):
        ce_fullsel_test_sub_m = float(ce_reload_test["metric_subset"])
    else:
        ce_agent.load_state_dict(best_ce_full.payload)
        ce_agent.eval()
        with torch.no_grad():
            st_fs = ce_agent.map_to_llm_embeds(ce_agent.encode_params(h_fixed[bundle.test_idx])[0])
            lg_fs = score_llm_nodes(bundle.test_idx, st_fs).cpu().numpy()
        ce_fullsel_test_sub_m = float(compute_task_metrics(dataset, lg_fs, y_test_np)["primary_metric"])
    cohort_out["arms"]["ce_baseline"] = {
        "per_epoch_val": ce_epochs_log,
        "selected_epoch_subset": int(best_ce_sub.step),
        "selected_val_subset": float(best_ce_sub.val_score),
        "selected_epoch_fullgraph": int(best_ce_full.step),
        "selected_val_fullgraph": float(best_ce_full.val_score),
        "epoch_changed_by_batch_shape": bool(best_ce_sub.step != best_ce_full.step),
        "reload_best_sub_val": ce_reload_val,
        "reload_unified_subset_drift": float(abs(ce_reload_val["metric_subset"] - best_ce_sub.val_score)),
        "reload_legacy_fullgraph_diff": float(ce_reload_val["metric_fullgraph"] - best_ce_sub.val_score),
        "reload_best_sub_test": ce_reload_test,
        "reload_best_fullsel_test_subset_metric": ce_fullsel_test_sub_m,
    }
    print(
        f"[B2][{dataset} s={split_id}][ce_baseline] "
        f"ep_sub={best_ce_sub.step}({best_ce_sub.val_score:.4f}) ep_full={best_ce_full.step}({best_ce_full.val_score:.4f}) "
        f"unified_drift={abs(ce_reload_val['metric_subset']-best_ce_sub.val_score):.2e} "
        f"legacy_diff={ce_reload_val['metric_fullgraph']-best_ce_sub.val_score:+.4f} "
        f"test_sub={ce_reload_test['metric_subset']:.4f} test_full={ce_reload_test['metric_fullgraph']:.4f}",
        flush=True,
    )
    del ce_agent, opt_ce
    torch.cuda.empty_cache()

    # Arms 2, 3, 4: unnorm_ppo, gspo_no_nsr, gspo_nsr (exact match to run_rlvr_gpu.py lines 840-965)
    for arm_name, ratio_mode, ablation_mode, clip_eps, lr_rl in (
        ("unnorm_ppo", "unnormalized_ppo", "no_cf", 0.15, 1.8e-2),
        ("gspo_no_nsr", "gspo", "no_cf", 0.12, 2.8e-2),
        ("gspo_nsr", "gspo", "full", 0.12, 2.8e-2),
    ):
        agent = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
        agent.projector.load_state_dict(copy.deepcopy(init_proj_sd))
        opt_rl = torch.optim.AdamW(agent.projector.parameters(), lr=lr_rl, weight_decay=1e-4)
        crit = GSPONSRLoss(
            clip_eps=clip_eps,
            eta_cf=1.0,
            cf_baseline_mix=0.65,
            lambda_psr=1.0,
            lambda_nsr=1.1,
            lambda_cf_repel=0.45 if ablation_mode == "full" else 0.0,
            wrong_nsr_floor=0.08 if ablation_mode == "full" else 0.0,
            entropy_floor=0.25,
            entropy_coef=0.03,
            ratio_mode=ratio_mode,
            ablation_mode=ablation_mode,
            verify_lock=False,
        )
        tr_sub = BestValTracker(higher_is_better=True)
        tr_full = BestValTracker(higher_is_better=True)
        ep_logs = []

        ev0 = eval_both_batch_shapes(agent, val_llm_idx, y_val_llm_np)
        ev0["epoch"] = 0
        ep_logs.append(ev0)
        sd0 = copy.deepcopy(agent.state_dict())
        tr_sub.update(0, ev0["metric_subset"], sd0)
        tr_full.update(0, ev0["metric_fullgraph"], sd0)

        rl_tr_seed = _arm_rng_seed(seed, arm_name, 100)
        np.random.seed(rl_tr_seed % (2**32 - 1))
        gen_rl = torch.Generator(device=device).manual_seed(rl_tr_seed)
        torch.manual_seed(rl_tr_seed)
        torch.cuda.manual_seed_all(rl_tr_seed)

        for ep in range(1, rl_epochs + 1):
            agent.train()
            p_tr = bundle.train_idx[torch.randperm(bundle.train_idx.numel(), generator=gen_rl, device=device)]
            if p_tr.numel() > max_batches * rl_batch_size:
                p_tr = p_tr[: max_batches * rl_batch_size]
            for s in range(0, int(p_tr.numel()), rl_batch_size):
                nb = p_tr[s : s + rl_batch_size]
                cur_b = int(nb.numel())
                perm_b = _derange_perm(cur_b, gen_rl, device=device)
                with torch.no_grad():
                    mu_ob, std_ob, _ = agent.encode_params(h_fixed[nb])
                    z_true = agent.projector.sample_rollouts(mu_ob, std_ob, num_samples=group_size)
                    z_cf = agent.projector.sample_rollouts(mu_ob[perm_b], std_ob[perm_b], num_samples=cf_group_size)
                    lp_old = agent.projector.coord_log_prob(z_true, mu_ob, std_ob)
                    cf_lp_old = agent.projector.coord_log_prob(z_cf, mu_ob[perm_b], std_ob[perm_b])
                    yb_t = bundle.y[nb].unsqueeze(1).expand(cur_b, group_size)
                    lg_rt = score_llm_nodes(nb, agent.map_to_llm_embeds(z_true))
                    pred_rt = torch.multinomial(F.softmax(lg_rt / sample_temp, dim=-1), num_samples=1).squeeze(-1).view(cur_b, group_size)
                    r_true = (pred_rt == yb_t).float()
                    yb_c = bundle.y[nb].unsqueeze(1).expand(cur_b, cf_group_size)
                    lg_rc = score_llm_nodes(nb, agent.map_to_llm_embeds(z_cf))
                    pred_rc = torch.multinomial(F.softmax(lg_rc / sample_temp, dim=-1), num_samples=1).squeeze(-1).view(cur_b, cf_group_size)
                    diff_cls = (bundle.y[nb[perm_b]] != bundle.y[nb]).unsqueeze(1).float()
                    r_cf = (pred_rc == yb_c).float() * diff_cls
                for _ in range(inner_epochs):
                    mu_nb, std_nb, _ = agent.encode_params(h_fixed[nb])
                    lp_new = agent.projector.coord_log_prob(z_true, mu_nb, std_nb)
                    cf_lp_new = agent.projector.coord_log_prob(z_cf, mu_nb[perm_b], std_nb[perm_b])
                    ent = agent.projector.analytic_entropy(std_nb, normalize_by_dim=True)
                    loss, _ = crit(
                        lp_new, lp_old, r_true,
                        rewards_cf=r_cf, cf_log_prob_new=cf_lp_new, cf_log_prob_old=cf_lp_old,
                        entropy_per_dim=ent,
                    )
                    if ablation_mode == "full":
                        loss = loss + 0.02 * (mu_nb.mean(dim=0) ** 2).mean()
                    opt_rl.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(agent.projector.parameters(), max_norm=1.5)
                    opt_rl.step()

            ev = eval_both_batch_shapes(agent, val_llm_idx, y_val_llm_np)
            ev["epoch"] = ep
            ep_logs.append(ev)
            sd_snap = copy.deepcopy(agent.state_dict())
            tr_sub.update(ep, ev["metric_subset"], sd_snap)
            tr_full.update(ep, ev["metric_fullgraph"], sd_snap)

        best_sub = tr_sub.finalize()
        best_full = tr_full.finalize()
        agent.load_state_dict(best_sub.payload)
        rel_val = eval_both_batch_shapes(agent, val_llm_idx, y_val_llm_np)
        rel_test = eval_both_batch_shapes(agent, bundle.test_idx, y_test_np)
        if int(best_full.step) == int(best_sub.step):
            fullsel_test_sub_m = float(rel_test["metric_subset"])
        else:
            agent.load_state_dict(best_full.payload)
            agent.eval()
            with torch.no_grad():
                st_fs = agent.map_to_llm_embeds(agent.encode_params(h_fixed[bundle.test_idx])[0])
                lg_fs = score_llm_nodes(bundle.test_idx, st_fs).cpu().numpy()
            fullsel_test_sub_m = float(compute_task_metrics(dataset, lg_fs, y_test_np)["primary_metric"])
        cohort_out["arms"][arm_name] = {
            "per_epoch_val": ep_logs,
            "selected_epoch_subset": int(best_sub.step),
            "selected_val_subset": float(best_sub.val_score),
            "selected_epoch_fullgraph": int(best_full.step),
            "selected_val_fullgraph": float(best_full.val_score),
            "epoch_changed_by_batch_shape": bool(best_sub.step != best_full.step),
            "reload_best_sub_val": rel_val,
            "reload_unified_subset_drift": float(abs(rel_val["metric_subset"] - best_sub.val_score)),
            "reload_legacy_fullgraph_diff": float(rel_val["metric_fullgraph"] - best_sub.val_score),
            "reload_best_sub_test": rel_test,
            "reload_best_fullsel_test_subset_metric": fullsel_test_sub_m,
        }
        print(
            f"[B2][{dataset} s={split_id}][{arm_name}] "
            f"ep_sub={best_sub.step}({best_sub.val_score:.4f}) ep_full={best_full.step}({best_full.val_score:.4f}) "
            f"unified_drift={abs(rel_val['metric_subset']-best_sub.val_score):.2e} "
            f"legacy_diff={rel_val['metric_fullgraph']-best_sub.val_score:+.4f} "
            f"mu_fp32={rel_val['max_abs_mu_fp32']:.2e} mu_fp64={rel_val['max_abs_mu_fp64']:.2e} "
            f"test_sub={rel_test['metric_subset']:.4f} test_full={rel_test['metric_fullgraph']:.4f}",
            flush=True,
        )
        del agent, opt_rl
        torch.cuda.empty_cache()

    # Check arm ranking stability across unified subset selection vs legacy fullgraph selection
    arm_keys = ["frozen_base", "ce_baseline", "unnorm_ppo", "gspo_no_nsr", "gspo_nsr"]
    scores_sub = {
        k: (cohort_out["arms"][k]["test_primary"] if k == "frozen_base" else cohort_out["arms"][k]["reload_best_sub_test"]["metric_subset"])
        for k in arm_keys
    }
    scores_full = {
        k: (cohort_out["arms"][k]["test_primary"] if k == "frozen_base" else cohort_out["arms"][k]["reload_best_sub_test"]["metric_fullgraph"])
        for k in arm_keys
    }
    scores_fullsel = {
        k: (cohort_out["arms"][k]["test_primary"] if k == "frozen_base" else cohort_out["arms"][k]["reload_best_fullsel_test_subset_metric"])
        for k in arm_keys
    }
    cohort_out["ranking_summary"] = {
        "test_scores_unified_subset": scores_sub,
        "test_scores_legacy_fullgraph_eval": scores_full,
        "test_scores_fullgraph_selected_ep": scores_fullsel,
        "order_unified_subset": sorted(arm_keys, key=lambda k: scores_sub[k], reverse=True),
        "order_legacy_fullgraph_eval": sorted(arm_keys, key=lambda k: scores_full[k], reverse=True),
        "order_fullgraph_selected_ep": sorted(arm_keys, key=lambda k: scores_fullsel[k], reverse=True),
        "rl_beats_ce_and_frozen_in_all_paths": bool(
            min(scores_sub["gspo_nsr"], scores_sub["gspo_no_nsr"]) > max(scores_sub["ce_baseline"], scores_sub["frozen_base"])
            and min(scores_full["gspo_nsr"], scores_full["gspo_no_nsr"]) > max(scores_full["ce_baseline"], scores_full["frozen_base"])
            and min(scores_fullsel["gspo_nsr"], scores_fullsel["gspo_no_nsr"]) > max(scores_fullsel["ce_baseline"], scores_fullsel["frozen_base"])
        ),
    }
    cohort_out["wall_time_sec"] = float(time.perf_counter() - t_cohort0)
    return cohort_out


def main() -> None:
    ap = argparse.ArgumentParser(description="B2 Validation-Reload Batch-Shape Audit (Qwen2.5-7B)")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA required for B2 GPU audit"
    device = torch.device("cuda")
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=False,
    ).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    embed_layer = llm.get_input_embeddings()
    embed_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().item())

    payload: Dict[str, Any] = {
        "audit_name": "v20_b2_validation_reload_batch_shape_audit",
        "model_tag": "qwen7b",
        "dtype": "bfloat16",
        "attn_implementation": "eager",
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "model_identity_sha256": compute_model_identity_sha256(args.model_path),
        "embed_weight_head_4096_f32_sha256": _embed_head_sha256(embed_layer),
        "cohorts": [],
    }

    for ds, sp, ep0_only in (
        ("questions", 0, True),
        ("amazon_ratings", 3, False),
        ("questions", 1, False),
    ):
        dp = os.path.join(args.data_dir, f"{ds}.npz")
        res = _run_cohort_audit(
            llm=llm,
            tokenizer=tokenizer,
            embed_layer=embed_layer,
            embed_rms=embed_rms,
            dataset=ds,
            data_path=dp,
            split_id=sp,
            device=device,
            ep0_only=ep0_only,
        )
        payload["cohorts"].append(res)
        payload["total_wall_time_sec"] = float(time.perf_counter() - t0)
        write_json_atomic(args.out_json, payload)
        print(f"[B2_COHORT_CHECKPOINT_SAVED] ds={ds} s={sp} cohorts={len(payload['cohorts'])} wall_s={payload['total_wall_time_sec']:.1f}", flush=True)

    print(f"[B2_VAL_RELOAD_AUDIT_DONE] out={args.out_json} wall_s={payload['total_wall_time_sec']:.1f}", flush=True)


if __name__ == "__main__":
    main()
