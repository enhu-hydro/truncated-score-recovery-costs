#!/usr/bin/env python3
"""Targeted A800 GPU revision suite addressing Paper 3 cold-review blockers A1-A4 & exact BFS."""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import os
import sys
import time
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

PAPER3_DIR = os.path.dirname(os.path.abspath(__file__))
if PAPER3_DIR not in sys.path:
    sys.path.insert(0, PAPER3_DIR)

from core.data_loader import (  # noqa: E402
    GraphBundle,
    inspect_all_split_mask_hashes,
    inspect_split_mask_hashes,
    load_local_npz,
    symmetric_norm_adj,
)
from core.encoders import EgoSepGCN, build_active_param_groups  # noqa: E402
from core.ledger import (  # noqa: E402
    append_locked_record,
    compute_data_file_sha256,
    compute_model_identity_sha256,
    float_exact_key,
    get_core_lock_sha256,
    load_completed_keys_checked,
    load_jsonl_records,
    make_protocol_fingerprint,
    sanitize_jsonl_partial_tail,
    write_json_atomic,
)
from core.llm_scoring import CandidateLabelScorer, PreTokenizedPrompts  # noqa: E402
from core.metrics import BestValTracker, compute_task_metrics  # noqa: E402
from core.protocol import DATASET_REGISTRY, build_tag_prompt  # noqa: E402

from generative_eval import (  # noqa: E402
    compute_pass_at_k_curve,
    extract_tagged_answer,
    verify_rationale_and_answer,
)
from gspo_nsr_loss import GSPONSRLoss  # noqa: E402
from run_rlvr_gpu import LatentSoftTokenAgent, _build_node_prompts, _derange_perm  # noqa: E402
from run_rlvr_supp_gpu import (  # noqa: E402
    ManifoldSoftTokenAgent,
    NoLeadingSpaceLabelScorer,
    _binary_logits_from_parsed,
    _build_pair_task_data,
    _build_vocab_manifold_basis_bank,
    _generate_and_verify_batch,
    _norm_str,
    _reset_supp_arm_rng,
    _train_rl_freetext_arm,
)
from stochastic_projector import compute_token_diagnostics, ensure_core_lock  # noqa: E402

ensure_core_lock()

MATCHED_DATASETS = ("pubmed", "actor", "cora", "tolokers")
MATCHED_ARMS = (
    "frozen_cal_base",
    "ce_scaf_first",
    "ce_full_seq",
    "ce_cand_direct",
    "gspo_nocf_bare",
    "gspo_nocf_matched",
    "gspo_nocf_qmatched",
    "gspo_shared_const",
    "gspo_shared_nocf",
    "gspo_cf_full",
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_matched_fp(
    args: argparse.Namespace,
    attn_impl: str = "eager",
    model_identity_sha256: str = "",
    data_file_sha256: str = "",
    device_type: str = "cuda",
    dtype_name: str = "bfloat16",
) -> str:
    return make_protocol_fingerprint(
        {
            "mode": "rev_matched_suite",
            "scorer_version": "v2_aligned_pos_ids",
            "attn_implementation": str(attn_impl),
            "device_type": str(device_type),
            "dtype": str(dtype_name),
            "max_prompt_len": int(args.max_prompt_len),
            "ce_batch_size": int(args.ce_batch_size),
            "eval_batch_size": int(args.eval_batch_size),
            "eval_samples": int(args.eval_samples),
            "max_batches": int(args.max_batches),
            "val_cap": int(args.val_cap),
            "test_cap": int(args.test_cap),
            "passk_eval_cap": int(args.passk_eval_cap),
            "epochs": 4,
            "basis_split_isolated": True,
            "model_identity_sha256": str(model_identity_sha256),
            "data_file_sha256": str(data_file_sha256),
        }
    )


def _build_bfs_fp(
    args: argparse.Namespace,
    attn_impl: str = "eager",
    model_identity_sha256: str = "",
    data_file_sha256: str = "",
    task_name: str = "",
    device_type: str = "cuda",
    dtype_name: str = "bfloat16",
) -> str:
    return make_protocol_fingerprint(
        {
            "mode": "rev_exact_bfs",
            "task_name": str(task_name),
            "attn_implementation": str(attn_impl),
            "device_type": str(device_type),
            "dtype": str(dtype_name),
            "max_prompt_len": int(args.max_prompt_len),
            "bfs_train_size": int(args.bfs_train_size),
            "bfs_val_size": int(args.bfs_val_size),
            "bfs_test_size": int(args.bfs_test_size),
            "bfs_rl_epochs": int(args.bfs_rl_epochs),
            "bfs_rl_batch_size": int(args.bfs_rl_batch_size),
            "bfs_group_size": int(args.bfs_group_size),
            "bfs_cf_group_size": int(args.bfs_cf_group_size),
            "bfs_max_batches": int(args.bfs_max_batches),
            "bfs_inner_epochs": int(args.bfs_inner_epochs),
            "bfs_gen_max_new_tokens": int(args.bfs_gen_max_new_tokens),
            "bfs_gen_temp": float_exact_key(args.bfs_gen_temp),
            "bfs_gen_chunk_size": int(args.bfs_gen_chunk_size),
            "bfs_k_eval": int(args.bfs_k_eval),
            "model_identity_sha256": str(model_identity_sha256),
            "data_file_sha256": str(data_file_sha256),
        }
    )


def _load_done(
    path: str,
    expected_fp: Optional[str] = None,
    *,
    target_cohorts: Optional[set] = None,
    expected_model_sha: str = "",
    expected_data_sha: str = "",
    expected_split_hashes: Optional[Dict[int, str]] = None,
    expected_dataset: Optional[str] = None,
    default_mode: str = "rev_matched_suite",
    all_split_hashes: Optional[Dict[int, str]] = None,
) -> set:
    if target_cohorts is not None and expected_fp is not None:
        return load_completed_keys_checked(
            ledger_path=path,
            target_cohorts=target_cohorts,
            expected_fp=expected_fp,
            expected_model_sha=expected_model_sha,
            expected_data_sha=expected_data_sha,
            expected_split_hashes=expected_split_hashes or {},
            expected_dataset=expected_dataset,
            default_mode=default_mode,
            all_split_hashes=all_split_hashes,
        )
    raise ValueError("target_cohorts and expected_fp are required for resume safety")


def _stratified_sub(idx: torch.Tensor, y: torch.Tensor, cap: int, seed: int) -> torch.Tensor:
    if cap <= 0 or int(idx.numel()) <= cap:
        return idx
    rng = np.random.default_rng(seed)
    idx_np = idx.detach().cpu().numpy()
    y_np = y[idx].detach().cpu().numpy()
    picked = []
    classes = np.unique(y_np)
    for c in classes:
        c_idx = idx_np[y_np == c]
        k = max(1, int(round(cap * len(c_idx) / float(len(idx_np)))))
        chosen = rng.choice(c_idx, size=min(k, len(c_idx)), replace=False)
        picked.extend(chosen.tolist())
    rng.shuffle(picked)
    if len(picked) > cap:
        picked = picked[:cap]
    return torch.tensor(picked, dtype=torch.long, device=idx.device)


def _same_and_diff_class_perms(y_vec: torch.Tensor, gen: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Build deterministic deranged same-class and diff-class cross-node swap indices."""
    n = int(y_vec.numel())
    y_np = y_vec.detach().cpu().numpy()
    same_perm = np.arange(n, dtype=np.int64)
    diff_perm = np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(int(torch.randint(0, 100000, (1,), device=gen.device, generator=gen).item()))

    by_cls: Dict[int, List[int]] = {}
    for i, c in enumerate(y_np.tolist()):
        by_cls.setdefault(c, []).append(i)

    same_valid = 0
    for c, idxs in by_cls.items():
        if len(idxs) >= 2:
            arr = np.asarray(idxs, dtype=np.int64)
            shuf = np.roll(arr, 1)
            for a, b in zip(arr.tolist(), shuf.tolist()):
                same_perm[a] = b
                same_valid += 1
        else:
            # fallback derangement if singleton
            i = idxs[0]
            same_perm[i] = (i + 1) % n

    diff_valid = 0
    for i in range(n):
        cands = [j for j in range(n) if y_np[j] != y_np[i]]
        if cands:
            diff_perm[i] = int(cands[int(rng.integers(0, len(cands)))])
            diff_valid += 1
        else:
            diff_perm[i] = (i + 1) % n

    return (
        torch.tensor(same_perm, dtype=torch.long, device=y_vec.device),
        torch.tensor(diff_perm, dtype=torch.long, device=y_vec.device),
        same_valid,
        diff_valid,
    )


def _permute_adj_rows(bundle: GraphBundle, gen: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create neighbor-permuted and neighbor-zeroed sparse adjacencies preserving node identity."""
    n = int(bundle.y.shape[0])
    dev = bundle.x.device
    zero_adj = torch.sparse_coo_tensor(
        torch.empty((2, 0), dtype=torch.long, device=dev),
        torch.empty((0,), dtype=torch.float32, device=dev),
        (n, n),
        device=dev,
    ).coalesce()
    if bundle.edge_index.numel() == 0:
        return zero_adj, zero_adj

    e_np = bundle.edge_index.detach().cpu().numpy()
    perm_nodes = torch.randperm(n, generator=gen, device=dev)
    src = torch.tensor(e_np[0], dtype=torch.long, device=dev)
    dst_perm = perm_nodes[torch.tensor(e_np[1], dtype=torch.long, device=dev)]
    # Remove accidental self loops after rewiring
    keep = src != dst_perm
    src = src[keep]
    dst_perm = dst_perm[keep]
    deg = torch.zeros(n, dtype=torch.float32, device=dev)
    deg.index_add_(0, src, torch.ones_like(src, dtype=torch.float32))
    deg_inv = deg.clamp_min(1.0).pow(-0.5)
    vals = deg_inv[src] * deg_inv[dst_perm]
    perm_adj = torch.sparse_coo_tensor(
        torch.stack([src, dst_perm], dim=0), vals, (n, n), device=dev
    ).coalesce()
    return perm_adj, zero_adj


def run_tokenizer_audit(args: argparse.Namespace) -> None:
    if not args.ledger_path:
        raise ValueError("--ledger-path is required for mode tokenizer_audit")
    from transformers import AutoTokenizer

    models = [("qwen15", args.qwen15_path), ("qwen7b", args.qwen7b_path), ("vicuna7b", args.vicuna7b_path)]
    ds_list = sorted(DATASET_REGISTRY.keys())
    scaffold_text = " <rationale>Analyzing node features and citation context.</rationale><answer>"

    report: Dict[str, Any] = {"models": {}}
    for mtag, mpath in models:
        if not os.path.exists(mpath):
            continue
        tok = AutoTokenizer.from_pretrained(mpath, use_fast=True)
        tok_files = {}
        for fn in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
            fp = os.path.join(mpath, fn)
            if os.path.exists(fp):
                tok_files[fn] = _sha256_file(fp)
        scaf_ids = tok.encode(scaffold_text, add_special_tokens=False)
        ds_info = {}
        for ds in ds_list:
            spec = DATASET_REGISTRY[ds]
            seqs = []
            for cn in spec.class_names:
                s = tok.encode(" " + cn, add_special_tokens=False) or tok.encode(cn, add_special_tokens=False)
                seqs.append([int(x) for x in s])
            first_ids = [s[0] for s in seqs]
            ds_info[ds] = {
                "num_classes": int(spec.num_classes),
                "class_names": list(spec.class_names),
                "token_seqs": seqs,
                "first_token_ids": first_ids,
                "distinct_first_tokens": len(set(first_ids)),
                "full_collision": len(set(first_ids)) == 1,
                "partial_collision": 1 < len(set(first_ids)) < len(first_ids),
            }
        report["models"][mtag] = {
            "tokenizer_hashes": tok_files,
            "scaffold_token_len": len(scaf_ids),
            "datasets": ds_info,
        }

    out_dir = os.path.dirname(args.ledger_path)
    out_path = os.path.join(out_dir, "rev_tokenizer_audit.json") if out_dir else "rev_tokenizer_audit.json"
    write_json_atomic(out_path, report)
    print(f"[REV_TOK_AUDIT_OK] Wrote {out_path}")


def _build_per_split_basis(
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
) -> torch.Tensor:
    """Calibrate prototype basis bank strictly inside current split's train_idx (zero cross-split leak)."""
    n_extra = max(4, 8 - num_classes)
    cal_seed = 2026 + int(split_id)
    anchor_nodes = _stratified_sub(train_idx, y_all, min(32, int(train_idx.numel())), cal_seed)
    torch.manual_seed(cal_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cal_seed)
    g_b = torch.Generator(device=device).manual_seed(cal_seed)
    p_proto = nn.Parameter(torch.randn(num_classes, 4, llm_hidden, generator=g_b, device=device) * 0.02)
    opt_pr = torch.optim.AdamW([p_proto], lr=2e-2)
    proto_bs = max(16, min(32, num_classes))
    for _ in range(16):
        nb_a = anchor_nodes[torch.randint(0, int(anchor_nodes.numel()), (proto_bs,), generator=g_b, device=device)]
        yc_all = torch.arange(nb_a.numel(), device=device) % num_classes
        opt_pr.zero_grad()
        for ms in range(0, int(nb_a.numel()), 16):
            nb_m = nb_a[ms : ms + 16]
            yc_m = yc_all[ms : ms + 16]
            st_m = F.layer_norm(p_proto[yc_m], (llm_hidden,)) * embed_rms
            e_m, m_m = ptok.build_left_padded_inputs(embed_layer, nb_m, soft_tokens=st_m, device=device)
            sc_m, _ = scorer.score_batch(llm, e_m, m_m, kv_chunk_rows=256, need_hidden=False)
            loss_m = F.cross_entropy(sc_m, yc_m) * (float(nb_m.numel()) / float(nb_a.numel()))
            loss_m.backward()
        opt_pr.step()
    proto_bank = (F.layer_norm(p_proto.detach(), (llm_hidden,)) * embed_rms).detach()
    extra_b = F.normalize(torch.randn(n_extra, 4, llm_hidden, generator=g_b, device=device), dim=-1) * embed_rms * 0.35
    return torch.cat([proto_bank, extra_b], dim=0).detach()


def run_matched_suite(args: argparse.Namespace) -> None:
    if not args.ledger_path:
        raise ValueError("--ledger-path is required for mode matched_suite")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if getattr(args, "require_cuda", False) and device.type != "cuda":
        raise RuntimeError("--require-cuda specified but CUDA is unavailable")
    device_type = device.type
    dtype_name = "bfloat16" if device.type == "cuda" else "float32"
    model_id = compute_model_identity_sha256(args.model_path)
    sanitize_jsonl_partial_tail(args.ledger_path)

    allowed_arms = tuple(args.arms) if args.arms else MATCHED_ARMS
    ds_data_sha: Dict[str, str] = {}
    ds_split_hashes: Dict[str, Dict[int, str]] = {}
    ds_fp: Dict[str, str] = {}
    done = set()
    pending_pairs = []

    for ds in args.datasets:
        data_fp = os.path.join(args.data_dir, f"{ds}.npz")
        dsha = compute_data_file_sha256(data_fp, ds)
        shs = inspect_split_mask_hashes(data_fp, ds, args.split_ids)
        all_shs = inspect_all_split_mask_hashes(data_fp, ds, args.split_ids)
        fp_ds = _build_matched_fp(
            args,
            attn_impl="eager",
            model_identity_sha256=model_id,
            data_file_sha256=dsha,
            device_type=device_type,
            dtype_name=dtype_name,
        )
        ds_data_sha[ds] = dsha
        ds_split_hashes[ds] = shs
        ds_fp[ds] = fp_ds
        target_cohorts_ds = {("rev_matched_suite", args.model_tag, ds, int(sid)) for sid in args.split_ids}
        done_ds = _load_done(
            args.ledger_path,
            expected_fp=fp_ds,
            target_cohorts=target_cohorts_ds,
            expected_model_sha=model_id,
            expected_data_sha=dsha,
            expected_split_hashes=shs,
            expected_dataset=ds,
            default_mode="rev_matched_suite",
            all_split_hashes=all_shs,
        )
        done |= done_ds
        for sid in args.split_ids:
            if not all(("rev_matched_suite", args.model_tag, ds, int(sid), arm) in done_ds for arm in allowed_arms):
                pending_pairs.append((ds, int(sid)))

    if not pending_pairs:
        print(f"[SKIP] rev_matched_suite {args.model_tag} all requested cells done.")
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[REV_SUITE] Loading {args.model_tag} ({args.model_path}) for {len(pending_pairs)} (dataset, split) cohorts")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32, attn_implementation="eager"
    ).to(device)
    for p in llm.parameters():
        p.requires_grad_(False)
    llm.eval()
    attn_impl = str(getattr(llm.config, "_attn_implementation", "eager"))
    if attn_impl != "eager":
        raise RuntimeError(f"Expected eager backend, got {attn_impl!r}")
    llm_hidden = int(llm.config.hidden_size)
    embed_layer = llm.get_input_embeddings()
    embed_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-3).item())

    scaffold_text = " <rationale>Analyzing node features and citation context.</rationale><answer>"
    scaffold_ids = torch.tensor(tokenizer.encode(scaffold_text, add_special_tokens=False), dtype=torch.long, device=device)

    for ds, split_id in pending_pairs:
        spec = DATASET_REGISTRY[ds]
        scorer = CandidateLabelScorer(tokenizer, spec.class_names, device=device)
        ans_toks_per_class = [torch.tensor(seq, dtype=torch.long, device=device) for seq in scorer.class_seqs]
        seed = int(split_id)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        gen = torch.Generator(device=device).manual_seed(seed + 100)

        data_fp = os.path.join(args.data_dir, f"{ds}.npz")
        bundle = load_local_npz(data_fp, ds, split_id=split_id, add_self_loops=False, device=device)
        prompts = _build_node_prompts(ds, bundle, max_neighbors=3)
        ptok = PreTokenizedPrompts(tokenizer, prompts, max_length=args.max_prompt_len)

        # Strictly per-split basis calibration (zero cross-split leak)
        t_precal0 = time.perf_counter()
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        basis_bank = _build_per_split_basis(
            llm, embed_layer, embed_rms, scorer, ptok, bundle.train_idx, bundle.y, split_id, spec.num_classes, llm_hidden, device
        )
        d_lat = int(basis_bank.shape[0])

        # Stage-1 frozen EgoSepGCN encoder (train loss strictly on train_idx, ckpt on val_idx)
        val_sub_idx = _stratified_sub(bundle.val_idx, bundle.y, args.val_cap, seed + 17)
        test_eval_idx = (
            bundle.test_idx
            if int(bundle.test_idx.numel()) <= int(args.test_cap)
            else _stratified_sub(bundle.test_idx, bundle.y, int(args.test_cap), seed + 29)
        )
        y_val_sub_np = bundle.y[val_sub_idx].cpu().numpy()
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
        best_enc_sd, best_probe_sd = best_enc.payload
        enc_gnn.load_state_dict(best_enc_sd)
        probe_cls.load_state_dict(best_probe_sd)
        enc_gnn.eval()
        probe_cls.eval()
        for p in enc_gnn.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            h_fixed = enc_gnn(bundle.x, bundle.adj_norm).detach()
            probe_te_lg = probe_cls(h_fixed[test_eval_idx]).cpu().numpy()
            adj_nei_perm, adj_nei_zero = _permute_adj_rows(bundle, gen)
            h_nei_perm = enc_gnn(bundle.x, adj_nei_perm).detach()
            h_nei_zero = enc_gnn(bundle.x, adj_nei_zero).detach()
        egosep_probe_val_prim = float(best_enc.val_score)
        egosep_probe_test_prim = float(
            compute_task_metrics(ds, probe_te_lg, bundle.y[test_eval_idx].cpu().numpy())["primary_metric"]
        )
        precal_wall_time_sec = float(time.perf_counter() - t_precal0)
        precal_peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            if (torch.cuda.is_available() and device.type == "cuda")
            else 0.0
        )
        del enc_gnn, probe_cls, opt_enc

        torch.manual_seed(seed + 77)
        proto_init = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
        init_proj_sd = copy.deepcopy(proto_init.projector.state_dict())
        del proto_init

        def _score_nodes(
            node_idx: torch.Tensor,
            soft_tokens: Optional[torch.Tensor] = None,
            kv_chunk: int = 512,
        ) -> torch.Tensor:
            max_rows = max(8, int(args.eval_batch_size))
            kv_eff = 64 if "vicuna" in args.model_tag else max(int(kv_chunk), max_rows)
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

        @torch.no_grad()
        def _eval_arm(
            arm_name: str,
            agent: Optional[LatentSoftTokenAgent],
            deterministic_z: bool,
            calibrate_ce_sigma: bool = False,
        ) -> Tuple[Dict[str, Any], float, float, int]:
            # Compute deterministic validation (stratified val_sub_idx for large graphs) & FULL test logits using mu
            np.random.seed((seed + 300) % (2**32 - 1))
            eval_gen = torch.Generator(device=device).manual_seed(seed + 300)
            torch.manual_seed(seed + 300)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + 300)

            def _eval_split(idx_t: torch.Tensor) -> Tuple[np.ndarray, Optional[torch.Tensor], float]:
                y_np = bundle.y[idx_t].cpu().numpy()
                if agent is None:
                    lg_np = _score_nodes(idx_t, None).cpu().numpy()
                    return lg_np, None, compute_task_metrics(ds, lg_np, y_np)["primary_metric"]
                agent.eval()
                mu_s = agent.encode_params(h_fixed[idx_t])[0]
                sm_s = agent.map_to_llm_embeds(mu_s)
                lg_np = _score_nodes(idx_t, sm_s).cpu().numpy()
                return lg_np, mu_s.detach(), compute_task_metrics(ds, lg_np, y_np)["primary_metric"]

            val_eval_idx = bundle.val_idx if int(bundle.val_idx.numel()) <= 512 else val_sub_idx
            val_lg_np, _, val_prim = _eval_split(val_eval_idx)
            test_lg_np, mu_te_full, test_prim = _eval_split(test_eval_idx)

            n_te = int(test_eval_idx.numel())
            if n_te <= args.passk_eval_cap:
                pk_idx = test_eval_idx
            else:
                stride = torch.linspace(0, n_te - 1, steps=args.passk_eval_cap, device=device).long()
                pk_idx = test_eval_idx[stride]
            m_pk = int(pk_idx.numel())
            y_pk = bundle.y[pk_idx]
            y_pk_np = y_pk.cpu().numpy()

            # Calibrate temperature on val_eval_idx for frozen_cal_base
            cal_temp = 0.25
            cal_temp_val_p4 = None
            if arm_name == "frozen_cal_base":
                best_t_score = -1.0
                val_lg_t = torch.tensor(val_lg_np, device=device)
                yv_t = bundle.y[val_eval_idx]
                for cand_t in (0.10, 0.25, 0.50, 1.00):
                    pr_v = F.softmax(val_lg_t / cand_t, dim=-1)
                    # expected pass@4 per node analytically: 1 - (1 - p_true)^4
                    p_true = pr_v.gather(1, yv_t.unsqueeze(1)).squeeze(1)
                    ep4 = float((1.0 - (1.0 - p_true).pow(4)).mean().item())
                    if ep4 > best_t_score:
                        best_t_score = ep4
                        cal_temp = cand_t
                        cal_temp_val_p4 = ep4

            # Calibrate stochastic scale sigma on val_sub_idx[:96] for CE arms if requested
            cal_sigma = 0.0
            if calibrate_ce_sigma and agent is not None:
                best_s_score = -1.0
                vs_cal = val_sub_idx[: min(96, int(val_sub_idx.numel()))]
                mu_vs = agent.encode_params(h_fixed[vs_cal])[0]
                for cand_s in (0.0, 0.20, 0.45):
                    if cand_s == 0.0:
                        lg_v = _score_nodes(vs_cal, agent.map_to_llm_embeds(mu_vs))
                        pr_v = F.softmax(lg_v / 0.25, dim=-1)
                        p_tr = pr_v.gather(1, bundle.y[vs_cal].unsqueeze(1)).squeeze(1)
                        ep4 = float((1.0 - (1.0 - p_tr).pow(4)).mean().item())
                    else:
                        std_vs = torch.full_like(mu_vs, cand_s)
                        z_vs = agent.projector.sample_rollouts(mu_vs, std_vs, num_samples=4)
                        lg_v = _score_nodes(vs_cal, agent.map_to_llm_embeds(z_vs))
                        pr_v = F.softmax(lg_v / 0.25, dim=-1)
                        preds = torch.multinomial(pr_v, num_samples=1).squeeze(-1).view(int(vs_cal.numel()), 4)
                        yb = bundle.y[vs_cal].unsqueeze(1).expand_as(preds)
                        hits = (preds == yb).any(dim=1).float().mean().item()
                        ep4 = float(hits)
                    if ep4 > best_s_score:
                        best_s_score = ep4
                        cal_sigma = cand_s

            # Rollout pass@k (G=16) and verifier-free vote@8 mean probability metric
            r_true_rows: List[torch.Tensor] = []
            vote8_probs: List[torch.Tensor] = []
            temp_eval = cal_temp if arm_name == "frozen_cal_base" else 0.25

            if agent is None:
                for s in range(0, m_pk, args.eval_batch_size):
                    nb = pk_idx[s : s + args.eval_batch_size]
                    lg = _score_nodes(nb, None)
                    pr = F.softmax(lg / temp_eval, dim=-1)
                    preds = torch.multinomial(pr, num_samples=args.eval_samples, replacement=True)
                    yb = bundle.y[nb].unsqueeze(1).expand(-1, args.eval_samples)
                    r_true_rows.append((preds == yb).float().cpu())
                    vote8_probs.append(pr.detach().cpu())
            else:
                mu_pk, std_pk, _ = agent.encode_params(h_fixed[pk_idx])
                if deterministic_z:
                    for s in range(0, m_pk, args.eval_batch_size):
                        ed = min(m_pk, s + args.eval_batch_size)
                        nb = pk_idx[s:ed]
                        lg = _score_nodes(nb, agent.map_to_llm_embeds(mu_pk[s:ed]))
                        pr = F.softmax(lg / 0.25, dim=-1)
                        preds = torch.multinomial(pr, num_samples=args.eval_samples, replacement=True)
                        yb = bundle.y[nb].unsqueeze(1).expand(-1, args.eval_samples)
                        r_true_rows.append((preds == yb).float().cpu())
                        vote8_probs.append(pr.detach().cpu())
                else:
                    z_tr = agent.projector.sample_rollouts(mu_pk, std_pk, num_samples=args.eval_samples)
                    step_n = max(1, args.eval_batch_size // args.eval_samples)
                    for s in range(0, m_pk, step_n):
                        ed = min(m_pk, s + step_n)
                        nb = pk_idx[s:ed]
                        cur_b = ed - s
                        lg = _score_nodes(nb, agent.map_to_llm_embeds(z_tr[s:ed]))
                        pr = F.softmax(lg / 0.25, dim=-1)
                        preds = torch.multinomial(pr, num_samples=1).squeeze(-1).view(cur_b, args.eval_samples)
                        yb = bundle.y[nb].unsqueeze(1).expand(cur_b, args.eval_samples)
                        r_true_rows.append((preds == yb).float().cpu())
                        # Mean softmax over first 8 rollouts as verifier-free Vote@8 logit proxy
                        pr8 = pr.view(cur_b, args.eval_samples, spec.num_classes)[:, :8, :].mean(dim=1)
                        vote8_probs.append(torch.log(pr8.clamp_min(1e-8)).detach().cpu())

            r_true_pk = torch.cat(r_true_rows, dim=0)
            vote8_lg_np = torch.cat(vote8_probs, dim=0).numpy()
            vote8_metric = compute_task_metrics(ds, vote8_lg_np, y_pk_np)["primary_metric"]
            ks_eval = tuple(k for k in (1, 2, 4, 8, 16) if k <= int(args.eval_samples))
            pk_curve = compute_pass_at_k_curve(r_true_pk, ks=ks_eval)
            uniform_pk = {f"pass@{k}": 1.0 - (1.0 - 1.0 / float(spec.num_classes)) ** k for k in ks_eval}

            # Extra calibrated stochastic pass@k for CE arms
            cal_stoch_summary: Dict[str, Any] = {"cal_sigma": cal_sigma}
            if calibrate_ce_sigma and agent is not None:
                if cal_sigma == 0.0:
                    cal_stoch_summary["cal_stoch_pass8"] = pk_curve.get("pass@8", pk_curve[f"pass@{ks_eval[-1]}"])
                    cal_stoch_summary["cal_stoch_vote8"] = vote8_metric
                else:
                    mu_pk, _, _ = agent.encode_params(h_fixed[pk_idx])
                    std_cal = torch.full_like(mu_pk, cal_sigma)
                    z_cal = agent.projector.sample_rollouts(mu_pk, std_cal, num_samples=args.eval_samples)
                    rcal_rows, vcal_probs = [], []
                    step_n = max(1, args.eval_batch_size // args.eval_samples)
                    for s in range(0, m_pk, step_n):
                        ed = min(m_pk, s + step_n)
                        nb = pk_idx[s:ed]
                        cur_b = ed - s
                        lg = _score_nodes(nb, agent.map_to_llm_embeds(z_cal[s:ed]))
                        pr = F.softmax(lg / 0.25, dim=-1)
                        preds = torch.multinomial(pr, num_samples=1).squeeze(-1).view(cur_b, args.eval_samples)
                        yb = bundle.y[nb].unsqueeze(1).expand(cur_b, args.eval_samples)
                        rcal_rows.append((preds == yb).float().cpu())
                        pr8 = pr.view(cur_b, args.eval_samples, spec.num_classes)[:, :8, :].mean(dim=1)
                        vcal_probs.append(torch.log(pr8.clamp_min(1e-8)).detach().cpu())
                    rcal_t = torch.cat(rcal_rows, dim=0)
                    cal_pk = compute_pass_at_k_curve(rcal_t, ks=ks_eval)
                    cal_stoch_summary["cal_stoch_pass1"] = cal_pk["pass@1"]
                    cal_stoch_summary["cal_stoch_pass8"] = cal_pk.get("pass@8", cal_pk[f"pass@{ks_eval[-1]}"])
                    cal_stoch_summary["cal_stoch_vote8"] = compute_task_metrics(
                        ds, torch.cat(vcal_probs, dim=0).numpy(), y_pk_np
                    )["primary_metric"]

            # Injected LLM embedding geometry E(mu_v) and raw mu_v geometry
            if agent is not None and mu_te_full is not None:
                mu_diag = compute_token_diagnostics(mu_te_full)
                emb_inj = agent.map_to_llm_embeds(mu_te_full).detach().reshape(int(mu_te_full.shape[0]), 1, -1)
                emb_diag = compute_token_diagnostics(emb_inj)
            else:
                mu_diag = {"erank_raw": 1.0, "erank_centered": 0.0, "cosine_dispersion": 0.0}
                emb_diag = {"erank_raw": 1.0, "erank_centered": 0.0, "cosine_dispersion": 0.0}

            # Controlled structural & cross-node swap gaps (1-sample per node via deterministic mu or soft_mean)
            interventions: Dict[str, Any] = {
                "R_true_mean": float(r_true_pk[:, 0].mean().item()),
                "gap_swap_all": 0.0,
                "gap_swap_same_cls": 0.0,
                "gap_swap_diff_cls": 0.0,
                "gap_ego_fixed_nei_perm": 0.0,
                "gap_ego_fixed_nei_zero": 0.0,
            }
            if agent is not None:
                mu_pk = agent.encode_params(h_fixed[pk_idx])[0]
                perm_all = _derange_perm(m_pk, eval_gen, device=device)
                perm_same, perm_diff, n_same, n_diff = _same_and_diff_class_perms(y_pk, eval_gen)

                def _det_acc_for_feats(mu_tensor: torch.Tensor) -> float:
                    lg = _score_nodes(pk_idx, agent.map_to_llm_embeds(mu_tensor))
                    pr = F.softmax(lg / 0.25, dim=-1)
                    # expected single-shot stochastic reward = p_y(v) (zero MC noise!)
                    return float(pr.gather(1, y_pk.unsqueeze(1)).mean().item())

                r_true_prob = _det_acc_for_feats(mu_pk)
                r_sw_all = _det_acc_for_feats(mu_pk[perm_all])
                r_sw_same = _det_acc_for_feats(mu_pk[perm_same])
                r_sw_diff = _det_acc_for_feats(mu_pk[perm_diff])
                r_nei_perm = _det_acc_for_feats(agent.encode_params(h_nei_perm[pk_idx])[0])
                r_nei_zero = _det_acc_for_feats(agent.encode_params(h_nei_zero[pk_idx])[0])

                interventions = {
                    "R_true_prob": r_true_prob,
                    "R_swap_all": r_sw_all,
                    "R_swap_same_cls": r_sw_same,
                    "R_swap_diff_cls": r_sw_diff,
                    "R_ego_fixed_nei_perm": r_nei_perm,
                    "R_ego_fixed_nei_zero": r_nei_zero,
                    "gap_swap_all": r_true_prob - r_sw_all,
                    "gap_swap_same_cls": r_true_prob - r_sw_same,
                    "gap_swap_diff_cls": r_true_prob - r_sw_diff,
                    "gap_ego_fixed_nei_perm": r_true_prob - r_nei_perm,
                    "gap_ego_fixed_nei_zero": r_true_prob - r_nei_zero,
                    "same_cls_pairs": n_same,
                    "diff_cls_pairs": n_diff,
                }

            summary = {
                "primary_metric": test_prim,
                "metric_name": DATASET_REGISTRY[ds].primary_metric,
                "vote8_metric": vote8_metric,
                "pass_at_k": pk_curve,
                "uniform_pass_at_k": uniform_pk,
                "erank_raw": mu_diag["erank_raw"],
                "erank_centered": mu_diag["erank_centered"],
                "cosine_dispersion": mu_diag["cosine_dispersion"],
                "embed_erank_raw": emb_diag["erank_raw"],
                "embed_erank_centered": emb_diag["erank_centered"],
                "embed_cosine_dispersion": emb_diag["cosine_dispersion"],
                "spurious_reward_gap": interventions["gap_swap_all"],
                "interventions": interventions,
                "cal_temp_eval": temp_eval,
                "cal_temp_val_p4": cal_temp_val_p4,
                **cal_stoch_summary,
            }
            tparams = sum(p.numel() for p in agent.projector.parameters()) if agent is not None else 0
            return summary, val_prim, test_prim, tparams

        def _record_arm(arm_name: str, summary: Dict[str, Any], val_prim: float, tparams: int, extra_cfg: Dict[str, Any]) -> None:
            import transformers as _tf, tokenizers as _tk
            rec = {
                "dataset": ds,
                "arm": arm_name,
                "seed": seed,
                "split_id": split_id,
                "metric_name": summary["metric_name"],
                "primary_metric": float(summary["primary_metric"]),
                "val_primary_metric": float(val_prim),
                "trainable_params": int(tparams),
                "config": {
                    "mode": "rev_matched_suite",
                    "run_id": f"rev_matched_suite:{args.model_tag}:{ds}:s{split_id}",
                    "core_lock_sha256": get_core_lock_sha256(),
                    "model_tag": args.model_tag,
                    "scorer_version": "v2_aligned_pos_ids",
                    "attn_implementation": attn_impl,
                    "device_type": device_type,
                    "dtype": dtype_name,
                    "protocol_fingerprint": ds_fp[ds],
                    "torch_version": str(torch.__version__),
                    "cuda_version": str(torch.version.cuda or "none"),
                    "transformers_version": getattr(_tf, "__version__", "unknown"),
                    "tokenizers_version": getattr(_tk, "__version__", "unknown"),
                    "truncation_stats": ptok.truncation_stats(),
                    "egosep_probe_val_prim": egosep_probe_val_prim,
                    "egosep_probe_test_prim": egosep_probe_test_prim,
                    "precal_wall_time_sec": precal_wall_time_sec,
                    "precal_peak_vram_mb": precal_peak_vram_mb,
                    "d_lat": d_lat,
                    "test_size": int(test_eval_idx.numel()),
                    "passk_eval_cap": int(args.passk_eval_cap),
                    "basis_split_isolated": True,
                    "split_mask_sha256": bundle.split_mask_sha256,
                    "model_identity_sha256": model_id,
                    "data_file_sha256": ds_data_sha[ds],
                    **extra_cfg,
                },
                "generative_eval": summary,
            }
            append_locked_record(args.ledger_path, rec)
            done.add(("rev_matched_suite", args.model_tag, ds, split_id, arm_name))
            print(
                f"[REV][{args.model_tag}][{ds} s={split_id}][{arm_name}] "
                f"prim={rec['primary_metric']:.3f} vote8={summary['vote8_metric']:.3f} "
                f"p@8={summary['pass_at_k']['pass@8']:.3f} emb_disp={summary['embed_cosine_dispersion']:.3f} "
                f"g_nei={summary['interventions']['gap_ego_fixed_nei_perm']:+.3f} "
                f"g_same={summary['interventions']['gap_swap_same_cls']:+.3f}"
            )

        allowed_arms = set(args.arms) if args.arms else set(MATCHED_ARMS)

        # 1) frozen_cal_base
        if "frozen_cal_base" in allowed_arms and ("rev_matched_suite", args.model_tag, ds, split_id, "frozen_cal_base") not in done:
            t0 = time.perf_counter()
            if torch.cuda.is_available() and device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            s_fb, vp_fb, _, tp_fb = _eval_arm("frozen_cal_base", None, deterministic_z=True)
            vram_fb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if (torch.cuda.is_available() and device.type == "cuda") else 0.0
            _record_arm("frozen_cal_base", s_fb, vp_fb, tp_fb, {"wall_time_sec": time.perf_counter() - t0, "peak_vram_mb": vram_fb, "llm_fwd_nodes": 0, "llm_bwd_nodes": 0, "selected_epoch": None})

        # 2) ce_scaf_first (legacy pathology anchor)
        if "ce_scaf_first" in allowed_arms and ("rev_matched_suite", args.model_tag, ds, split_id, "ce_scaf_first") not in done:
            t0 = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)
            ag = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
            ag.projector.load_state_dict(init_proj_sd)
            grps = build_active_param_groups({"projector": ag.projector}, ["projector"], {"projector": 6e-3})
            params = [p for g in grps for p in g["params"]]
            opt = torch.optim.AdamW(grps, weight_decay=0.25)
            trk = BestValTracker(higher_is_better=True)
            scaf_emb = embed_layer(scaffold_ids)
            l_scaf = int(scaffold_ids.numel())
            fwd_cnt, bwd_cnt = 0, 0
            mb_scaf = 8 if "15" not in args.model_tag else 12
            gen_arm = torch.Generator(device=device).manual_seed(seed + 100)
            np.random.seed((seed + 200) % (2**32 - 1))
            torch.manual_seed(seed + 200)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + 200)
            for ep in range(1, 5):
                ag.train()
                p_tr = bundle.train_idx[torch.randperm(bundle.train_idx.numel(), generator=gen_arm, device=device)]
                p_tr = p_tr[: args.max_batches * args.ce_batch_size]
                for s in range(0, int(p_tr.numel()), args.ce_batch_size):
                    nb = p_tr[s : s + args.ce_batch_size]
                    n_nb = int(nb.numel())
                    opt.zero_grad()
                    for ms in range(0, n_nb, mb_scaf):
                        nb_m = nb[ms : ms + mb_scaf]
                        mu_b = ag.encode_params(h_fixed[nb_m])[0]
                        soft_b = ag.map_to_llm_embeds(mu_b)
                        emb_p, mask_p = ptok.build_left_padded_inputs(embed_layer, nb_m, soft_tokens=soft_b, device=device)
                        ans_first = torch.tensor([int(ans_toks_per_class[int(yv)][0].item()) for yv in bundle.y[nb_m].tolist()], dtype=torch.long, device=device)
                        seq_emb = torch.cat([emb_p, scaf_emb.unsqueeze(0).expand(nb_m.numel(), l_scaf, llm_hidden), embed_layer(ans_first).unsqueeze(1)], dim=1)
                        seq_mask = torch.cat([mask_p, torch.ones((nb_m.numel(), l_scaf + 1), dtype=mask_p.dtype, device=device)], dim=1)
                        pos_seq = (seq_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
                        tp = int(emb_p.shape[1])
                        bm = getattr(llm, "model", None)
                        if bm is not None:
                            hs = bm(inputs_embeds=seq_emb, attention_mask=seq_mask, position_ids=pos_seq, use_cache=False).last_hidden_state
                            logits = llm.lm_head(hs[:, tp - 1 : tp + l_scaf, :]).float()
                        else:
                            logits = llm(inputs_embeds=seq_emb, attention_mask=seq_mask, position_ids=pos_seq, use_cache=False).logits[:, tp - 1 : tp + l_scaf, :].float()
                        tgt = torch.cat([scaffold_ids.unsqueeze(0).expand(nb_m.numel(), l_scaf), ans_first.unsqueeze(1)], dim=1)
                        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1)) * (float(nb_m.numel()) / float(n_nb))
                        loss.backward()
                        fwd_cnt += int(nb_m.numel())
                        bwd_cnt += int(nb_m.numel())
                    torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
                    opt.step()
                if ep % 2 == 0 or ep == 4:
                    ag.eval()
                    with torch.no_grad():
                        vl = _score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(h_fixed[val_sub_idx])[0])).cpu().numpy()
                    trk.update(ep, compute_task_metrics(ds, vl, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))
            best_scaf = trk.finalize()
            ag.load_state_dict(best_scaf.payload)
            s_ce, vp_ce, _, tp_ce = _eval_arm("ce_scaf_first", ag, deterministic_z=True)
            vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if torch.cuda.is_available() else 0.0
            _record_arm("ce_scaf_first", s_ce, vp_ce, tp_ce, {"wall_time_sec": time.perf_counter() - t0, "llm_fwd_nodes": fwd_cnt, "llm_bwd_nodes": bwd_cnt, "peak_vram_mb": vram, "wd": 0.25, "epochs": 4, "selected_epoch": int(best_scaf.step)})
            del ag, opt

        # 3) ce_full_seq (strong full multi-token class name CE without scaffold dilution)
        if "ce_full_seq" in allowed_arms and ("rev_matched_suite", args.model_tag, ds, split_id, "ce_full_seq") not in done:
            t0 = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)
            ag = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
            ag.projector.load_state_dict(init_proj_sd)
            grps = build_active_param_groups({"projector": ag.projector}, ["projector"], {"projector": 6e-3})
            params = [p for g in grps for p in g["params"]]
            opt = torch.optim.AdamW(grps, weight_decay=1e-4)
            trk = BestValTracker(higher_is_better=True)
            pad_tok_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
            l_max = max(len(s) for s in scorer.class_seqs)
            cls_pad = torch.full((spec.num_classes, l_max), pad_tok_id, dtype=torch.long, device=device)
            cls_tgt = torch.full((spec.num_classes, l_max), -100, dtype=torch.long, device=device)
            cls_msk = torch.zeros((spec.num_classes, l_max), dtype=torch.long, device=device)
            for ci, seq in enumerate(scorer.class_seqs):
                cls_pad[ci, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                cls_tgt[ci, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                cls_msk[ci, : len(seq)] = 1

            with torch.no_grad():
                v0 = _score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(h_fixed[val_sub_idx])[0])).cpu().numpy()
            trk.update(0, compute_task_metrics(ds, v0, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))

            fwd_cnt, bwd_cnt = 0, 0
            mb_ce = 8 if "15" not in args.model_tag else 12
            gen_arm = torch.Generator(device=device).manual_seed(seed + 100)
            np.random.seed((seed + 200) % (2**32 - 1))
            torch.manual_seed(seed + 200)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + 200)
            for ep in range(1, 5):
                ag.train()
                p_tr = bundle.train_idx[torch.randperm(bundle.train_idx.numel(), generator=gen_arm, device=device)]
                p_tr = p_tr[: args.max_batches * args.ce_batch_size]
                for s in range(0, int(p_tr.numel()), args.ce_batch_size):
                    nb = p_tr[s : s + args.ce_batch_size]
                    n_nb = int(nb.numel())
                    opt.zero_grad()
                    for ms in range(0, n_nb, mb_ce):
                        nb_m = nb[ms : ms + mb_ce]
                        yb_m = bundle.y[nb_m]
                        mu_b = ag.encode_params(h_fixed[nb_m])[0]
                        soft_b = ag.map_to_llm_embeds(mu_b)
                        emb_p, mask_p = ptok.build_left_padded_inputs(embed_layer, nb_m, soft_tokens=soft_b, device=device)
                        ans_in = embed_layer(cls_pad[yb_m])  # [mb, L_max, H]
                        seq_emb = torch.cat([emb_p, ans_in], dim=1)
                        seq_mask = torch.cat([mask_p, cls_msk[yb_m].to(mask_p.dtype)], dim=1)
                        pos_seq = (seq_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
                        tp = int(emb_p.shape[1])
                        bm = getattr(llm, "model", None)
                        if bm is not None:
                            hs = bm(inputs_embeds=seq_emb, attention_mask=seq_mask, position_ids=pos_seq, use_cache=False).last_hidden_state
                            logits = llm.lm_head(hs[:, tp - 1 : tp + l_max - 1, :]).float()
                        else:
                            logits = llm(inputs_embeds=seq_emb, attention_mask=seq_mask, position_ids=pos_seq, use_cache=False).logits[:, tp - 1 : tp + l_max - 1, :].float()
                        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), cls_tgt[yb_m].reshape(-1), ignore_index=-100) * (
                            float(nb_m.numel()) / float(n_nb)
                        )
                        loss.backward()
                        fwd_cnt += int(nb_m.numel())
                        bwd_cnt += int(nb_m.numel())
                    torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
                    opt.step()
                ag.eval()
                with torch.no_grad():
                    vl = _score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(h_fixed[val_sub_idx])[0])).cpu().numpy()
                trk.update(ep, compute_task_metrics(ds, vl, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))
            best_fs = trk.finalize()
            ag.load_state_dict(best_fs.payload)
            s_fs, vp_fs, _, tp_fs = _eval_arm("ce_full_seq", ag, deterministic_z=True, calibrate_ce_sigma=True)
            vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if torch.cuda.is_available() else 0.0
            _record_arm("ce_full_seq", s_fs, vp_fs, tp_fs, {"wall_time_sec": time.perf_counter() - t0, "llm_fwd_nodes": fwd_cnt, "llm_bwd_nodes": bwd_cnt, "peak_vram_mb": vram, "wd": 1e-4, "epochs": 4, "selected_epoch": int(best_fs.step)})
            del ag, opt

        # 4) ce_cand_direct (strong white-box supervised CE directly on CandidateLabelScorer logits)
        if "ce_cand_direct" in allowed_arms and ("rev_matched_suite", args.model_tag, ds, split_id, "ce_cand_direct") not in done:
            t0 = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)
            ag = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
            ag.projector.load_state_dict(init_proj_sd)
            grps = build_active_param_groups({"projector": ag.projector}, ["projector"], {"projector": 6e-3})
            params = [p for g in grps for p in g["params"]]
            opt = torch.optim.AdamW(grps, weight_decay=1e-4)
            trk = BestValTracker(higher_is_better=True)

            with torch.no_grad():
                v0 = _score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(h_fixed[val_sub_idx])[0])).cpu().numpy()
            trk.update(0, compute_task_metrics(ds, v0, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))

            fwd_cnt, bwd_cnt = 0, 0
            mb_cand = 8 if "15" not in args.model_tag else 16
            gen_arm = torch.Generator(device=device).manual_seed(seed + 100)
            np.random.seed((seed + 200) % (2**32 - 1))
            torch.manual_seed(seed + 200)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + 200)
            for ep in range(1, 5):
                ag.train()
                p_tr = bundle.train_idx[torch.randperm(bundle.train_idx.numel(), generator=gen_arm, device=device)]
                p_tr = p_tr[: args.max_batches * 16]
                for s in range(0, int(p_tr.numel()), 16):
                    nb = p_tr[s : s + 16]
                    n_nb = int(nb.numel())
                    opt.zero_grad()
                    for ms in range(0, n_nb, mb_cand):
                        nb_m = nb[ms : ms + mb_cand]
                        mu_b = ag.encode_params(h_fixed[nb_m])[0]
                        soft_b = ag.map_to_llm_embeds(mu_b)
                        emb_p, mask_p = ptok.build_left_padded_inputs(embed_layer, nb_m, soft_tokens=soft_b, device=device)
                        sc_b, _ = scorer.score_batch(llm, emb_p, mask_p, kv_chunk_rows=(64 if "vicuna" in args.model_tag else 128), need_hidden=False)
                        loss = F.cross_entropy(sc_b / 0.25, bundle.y[nb_m]) * (float(nb_m.numel()) / float(n_nb))
                        loss.backward()
                        fwd_cnt += int(nb_m.numel())
                        bwd_cnt += int(nb_m.numel())
                    torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
                    opt.step()
                ag.eval()
                with torch.no_grad():
                    vl = _score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(h_fixed[val_sub_idx])[0])).cpu().numpy()
                trk.update(ep, compute_task_metrics(ds, vl, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))
            best_cd = trk.finalize()
            ag.load_state_dict(best_cd.payload)
            s_cd, vp_cd, _, tp_cd = _eval_arm("ce_cand_direct", ag, deterministic_z=True, calibrate_ce_sigma=True)
            vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if torch.cuda.is_available() else 0.0
            _record_arm("ce_cand_direct", s_cd, vp_cd, tp_cd, {"wall_time_sec": time.perf_counter() - t0, "llm_fwd_nodes": fwd_cnt, "llm_bwd_nodes": bwd_cnt, "peak_vram_mb": vram, "wd": 1e-4, "epochs": 4, "selected_epoch": int(best_cd.step)})
            del ag, opt

        # 5..10) Matched RLVR arms: gspo_nocf_bare, gspo_nocf_matched, gspo_nocf_qmatched (6+0=1920), gspo_shared_const (4+2=1920, constant h_bar_train), gspo_shared_nocf (6+0=1920, constant h_bar_train), gspo_cf_full (4+2=1920)
        h_train_mean = h_fixed[bundle.train_idx].mean(dim=0, keepdim=True).detach()
        rl_specs = [
            # (arm_name, abl_mode, cf_mix, l_cf_repel, w_floor, c_reg, n_true_rollouts, n_cf_rollouts, use_shared_const)
            ("gspo_nocf_bare", "no_cf", 0.0, 0.0, 0.0, 0.0, 4, 0, False),
            ("gspo_nocf_matched", "no_cf", 0.0, 0.0, 0.08, 0.02, 4, 0, False),
            ("gspo_nocf_qmatched", "no_cf", 0.0, 0.0, 0.08, 0.02, 6, 0, False),
            ("gspo_shared_const", "full", 0.65, 0.45, 0.08, 0.02, 4, 2, True),
            ("gspo_shared_nocf", "no_cf", 0.0, 0.0, 0.08, 0.02, 6, 0, True),
            ("gspo_cf_full", "full", 0.65, 0.45, 0.08, 0.02, 4, 2, False),
        ]
        for arm_name, abl_mode, cf_mix, l_cf_repel, w_floor, c_reg, n_true_r, n_cf_r, use_shared in rl_specs:
            if arm_name not in allowed_arms or ("rev_matched_suite", args.model_tag, ds, split_id, arm_name) in done:
                continue
            t0 = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)
            ag = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
            ag.projector.load_state_dict(init_proj_sd)
            if use_shared:
                ag.set_shared_const_h(h_train_mean)
            grps = build_active_param_groups({"projector": ag.projector}, ["projector"], {"projector": 2.8e-2})
            params = [p for g in grps for p in g["params"]]
            opt = torch.optim.AdamW(grps, weight_decay=1e-4)
            crit = GSPONSRLoss(
                clip_eps=0.12,
                eta_cf=1.0,
                cf_baseline_mix=cf_mix,
                lambda_psr=1.0,
                lambda_nsr=1.1,
                lambda_cf_repel=l_cf_repel,
                wrong_nsr_floor=w_floor,
                entropy_floor=0.25,
                entropy_coef=0.03,
                ratio_mode="gspo",
                ablation_mode=abl_mode,
                verify_lock=False,
            )
            trk = BestValTracker(higher_is_better=True)
            with torch.no_grad():
                v0 = _score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(h_fixed[val_sub_idx])[0])).cpu().numpy()
            trk.update(0, compute_task_metrics(ds, v0, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))

            fwd_cnt = 0
            ratio_vars = []
            gen_arm = torch.Generator(device=device).manual_seed(seed + 100)
            np.random.seed((seed + 200) % (2**32 - 1))
            torch.manual_seed(seed + 200)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + 200)
            for ep in range(1, 5):
                ag.train()
                p_tr = bundle.train_idx[torch.randperm(bundle.train_idx.numel(), generator=gen_arm, device=device)]
                p_tr = p_tr[: args.max_batches * 16]
                for s in range(0, int(p_tr.numel()), 16):
                    nb = p_tr[s : s + 16]
                    cur_b = int(nb.numel())
                    perm_b = _derange_perm(cur_b, gen_arm, device=device)
                    with torch.no_grad():
                        mu_ob, std_ob, _ = ag.encode_params(h_fixed[nb])
                        z_tr = ag.projector.sample_rollouts(mu_ob, std_ob, num_samples=n_true_r)
                        lp_old = ag.projector.coord_log_prob(z_tr, mu_ob, std_ob)
                        yb_t = bundle.y[nb].unsqueeze(1).expand(cur_b, n_true_r)
                        lg_rt = _score_nodes(nb, ag.map_to_llm_embeds(z_tr))
                        fwd_cnt += cur_b * n_true_r
                        pr_rt = F.softmax(lg_rt / 0.25, dim=-1)
                        pred_rt = torch.multinomial(pr_rt, num_samples=1).squeeze(-1).view(cur_b, n_true_r)
                        r_true = (pred_rt == yb_t).float()

                        if abl_mode == "full" and n_cf_r > 0:
                            z_cf = ag.projector.sample_rollouts(mu_ob[perm_b], std_ob[perm_b], num_samples=n_cf_r)
                            cf_lp_old = ag.projector.coord_log_prob(z_cf, mu_ob[perm_b], std_ob[perm_b])
                            yb_c = bundle.y[nb].unsqueeze(1).expand(cur_b, n_cf_r)
                            lg_rc = _score_nodes(nb, ag.map_to_llm_embeds(z_cf))
                            fwd_cnt += cur_b * n_cf_r
                            pr_rc = F.softmax(lg_rc / 0.25, dim=-1)
                            pred_rc = torch.multinomial(pr_rc, num_samples=1).squeeze(-1).view(cur_b, n_cf_r)
                            diff_cls = (bundle.y[nb[perm_b]] != bundle.y[nb]).unsqueeze(1).float()
                            r_cf = (pred_rc == yb_c).float() * diff_cls
                        else:
                            z_cf = None
                            cf_lp_old = None
                            r_cf = None

                    for _ in range(4):
                        mu_nb, std_nb, _ = ag.encode_params(h_fixed[nb])
                        lp_new = ag.projector.coord_log_prob(z_tr, mu_nb, std_nb)
                        cf_lp_new = ag.projector.coord_log_prob(z_cf, mu_nb[perm_b], std_nb[perm_b]) if (abl_mode == "full" and n_cf_r > 0) else None
                        ent = ag.projector.analytic_entropy(std_nb, normalize_by_dim=True)
                        loss, diag = crit(
                            lp_new, lp_old, r_true,
                            rewards_cf=r_cf, cf_log_prob_new=cf_lp_new, cf_log_prob_old=cf_lp_old, entropy_per_dim=ent,
                        )
                        if c_reg > 0.0:
                            loss = loss + c_reg * (mu_nb.mean(dim=0) ** 2).mean()
                        ratio_vars.append(float(diag["ratio_var"]))
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, max_norm=1.5)
                        opt.step()

                ag.eval()
                with torch.no_grad():
                    vl = _score_nodes(val_sub_idx, ag.map_to_llm_embeds(ag.encode_params(h_fixed[val_sub_idx])[0])).cpu().numpy()
                trk.update(ep, compute_task_metrics(ds, vl, y_val_sub_np)["primary_metric"], copy.deepcopy(ag.state_dict()))

            best_rl = trk.finalize()
            ag.load_state_dict(best_rl.payload)
            s_rl, vp_rl, _, tp_rl = _eval_arm(arm_name, ag, deterministic_z=False)
            vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if torch.cuda.is_available() else 0.0
            _record_arm(arm_name, s_rl, vp_rl, tp_rl, {
                "wall_time_sec": time.perf_counter() - t0,
                "llm_fwd_nodes": fwd_cnt,
                "llm_bwd_nodes": 0,
                "peak_vram_mb": vram,
                "mean_ratio_var": float(np.mean(ratio_vars)) if ratio_vars else 0.0,
                "cf_mix": cf_mix,
                "lambda_cf_repel": l_cf_repel,
                "wrong_nsr_floor": w_floor,
                "center_reg": c_reg,
                "n_true_rollouts": n_true_r,
                "n_cf_rollouts": n_cf_r,
                "shared_const_prompt": use_shared,
                "selected_epoch": int(best_rl.step),
            })
            del ag, opt, crit
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _exact_bfs_distances_for_source(adj_list: List[List[int]], src: int, max_dist: int = 4) -> np.ndarray:
    n = len(adj_list)
    dist = np.full(n, 99, dtype=np.int32)
    dist[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        du = dist[u]
        if du >= max_dist:
            continue
        for v in adj_list[u]:
            if dist[v] == 99:
                dist[v] = du + 1
                q.append(v)
    return dist


def _build_exact_bfs_pairs(
    bundle: GraphBundle,
    split_id: int,
    train_size: int,
    val_size: int,
    test_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    n_nodes = int(bundle.y.shape[0])
    e_np = bundle.edge_index.detach().cpu().numpy()
    keep = e_np[0] < e_np[1]
    edge_set = {(int(a), int(b)) for a, b in zip(e_np[0][keep].tolist(), e_np[1][keep].tolist())}
    adj_list: List[List[int]] = [[] for _ in range(n_nodes)]
    for a, b in edge_set:
        adj_list[a].append(b)
        adj_list[b].append(a)

    rng = np.random.default_rng(2000 + int(split_id))
    seeds = rng.permutation(n_nodes).tolist()
    need_each = (train_size + val_size + test_size) // 2 + 8
    pos_2hop: set = set()
    far_neg: set = set()

    for u in seeds:
        dist = _exact_bfs_distances_for_source(adj_list, u, max_dist=3)
        d2 = np.where(dist == 2)[0]
        dfar = np.where(dist >= 4)[0]
        if len(d2) > 0 and len(pos_2hop) < need_each:
            rng.shuffle(d2)
            for v in d2[:4].tolist():
                pair = (min(u, v), max(u, v))
                if pair in edge_set:
                    raise ValueError(f"2-hop candidate pair {pair} unexpectedly in edge_set")
                pos_2hop.add(pair)
        if len(dfar) > 0 and len(far_neg) < need_each:
            rng.shuffle(dfar)
            for v in dfar[:4].tolist():
                pair = (min(u, v), max(u, v))
                far_neg.add(pair)
        if len(pos_2hop) >= need_each and len(far_neg) >= need_each:
            break

    # Exhaustively verify zero distance <= 3 leakage in far_neg using exact BFS
    dist_cache: Dict[int, np.ndarray] = {}
    verified_far = []
    for a, b in sorted(far_neg):
        if a not in dist_cache:
            dist_cache[a] = _exact_bfs_distances_for_source(adj_list, a, max_dist=4)
        if not (dist_cache[a][b] >= 4):
            raise ValueError(f"Unexpected distance < 4 pair {(a,b)} dist={dist_cache[a][b]}")
        verified_far.append((a, b, int(dist_cache[a][b])))

    verified_pos = []
    for a, b in sorted(pos_2hop):
        if a not in dist_cache:
            dist_cache[a] = _exact_bfs_distances_for_source(adj_list, a, max_dist=3)
        if not (dist_cache[a][b] == 2):
            raise ValueError(f"Unexpected distance != 2 pos pair {(a,b)}")
        verified_pos.append((a, b, 2))

    rng.shuffle(verified_pos)
    rng.shuffle(verified_far)
    m_av = min(len(verified_pos), len(verified_far))
    n_tr = min(train_size // 2, int(m_av * 0.55))
    n_va = min(val_size // 2, int((m_av - n_tr) * 0.4))
    n_te = min(test_size // 2, m_av - n_tr - n_va)

    def _pack(ps: List[Tuple[int, int, int]], ns: List[Tuple[int, int, int]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pairs = np.asarray([(a, b) for a, b, _ in ps] + [(a, b) for a, b, _ in ns], dtype=np.int64)
        dists = np.asarray([d for _, _, d in ps] + [d for _, _, d in ns], dtype=np.int32)
        lbls = np.asarray([1] * len(ps) + [0] * len(ns), dtype=np.int64)
        perm = rng.permutation(len(pairs))
        return pairs[perm], lbls[perm], dists[perm]

    tr_p, tr_y, tr_d = _pack(verified_pos[:n_tr], verified_far[:n_tr])
    va_p, va_y, va_d = _pack(verified_pos[n_tr : n_tr + n_va], verified_far[n_tr : n_tr + n_va])
    te_p, te_y, te_d = _pack(verified_pos[n_tr + n_va : n_tr + n_va + n_te], verified_far[n_tr + n_va : n_tr + n_va + n_te])

    all_pairs = np.concatenate([tr_p, va_p, te_p], axis=0)
    all_y = np.concatenate([tr_y, va_y, te_y], axis=0)
    all_d = np.concatenate([tr_d, va_d, te_d], axis=0)
    pair_sha = hashlib.sha256(np.concatenate([all_pairs, all_y[:, None], all_d[:, None]], axis=1).tobytes()).hexdigest()

    x_cpu = bundle.x.detach().cpu()
    degs = [len(nbrs) for nbrs in adj_list]
    prompts = []
    for idx, (a, b) in enumerate(all_pairs.tolist()):
        def _nsum(nid: int, tag: str) -> str:
            feat = x_cpu[nid]
            kt = min(4, int(feat.numel()))
            _, dims = torch.topk(feat.abs(), k=kt)
            sig = ", ".join(f"f{int(d)}={float(feat[d]):.2f}" for d in dims)
            mnd = float(np.mean([degs[w] for w in adj_list[nid]])) if adj_list[nid] else 0.0
            return f"{tag} (node_{nid}): deg={degs[nid]}, mean_nbr_deg={mnd:.1f}, top_feats=[{sig}]"
        ex = "yes" if idx % 2 == 1 else "no"
        prompts.append(
            f"Task: Determine whether Node A and Node B are connected via a 2-hop relational bridge.\n\n"
            f"{_nsum(a, 'Node A')}\n{_nsum(b, 'Node B')}\n\n"
            "Candidate Labels: no, yes\n\nFormat Example:\n"
            f"<answer>{ex}</answer>\n"
            "<rationale>Structural graph tokens indicate compatible multi-hop connectivity between endpoints.</rationale>\n\n"
            "Output strictly `yes` or `no` inside <answer>...</answer> followed by one concise sentence inside <rationale>...</rationale>. "
            "Always include both <answer> and <rationale> tags.\nOutput:"
        )
    ntr, nva, nte = len(tr_p), len(va_p), len(te_p)
    return {
        "adj_norm": bundle.adj_norm,
        "all_pairs": torch.tensor(all_pairs, dtype=torch.long, device=device),
        "all_y": torch.tensor(all_y, dtype=torch.long, device=device),
        "train_idx": torch.arange(0, ntr, dtype=torch.long, device=device),
        "val_idx": torch.arange(ntr, ntr + nva, dtype=torch.long, device=device),
        "test_idx": torch.arange(ntr + nva, ntr + nva + nte, dtype=torch.long, device=device),
        "prompts": prompts,
        "pair_sha256": pair_sha,
        "dist3_leak_count": int(np.sum((all_y == 0) & (all_d <= 3))),
    }


def _train_egosep_pair_encoder(
    x: torch.Tensor,
    adj_norm: torch.Tensor,
    all_pairs: torch.Tensor,
    all_y: torch.Tensor,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    test_idx: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, int, np.ndarray]:
    """Train EgoSepGCN pair probe strictly on train_idx and return fixed pair features + test logits."""
    enc_gnn = EgoSepGCN(int(x.shape[1]), hidden_dim=64, num_layers=2, dropout=0.1).to(device)
    pair_head = nn.Linear(128, 2).to(device)
    opt_p = torch.optim.AdamW(
        list(enc_gnn.parameters()) + list(pair_head.parameters()),
        lr=1e-2,
        weight_decay=5e-4,
    )
    tr_p = BestValTracker(higher_is_better=True)
    y_va_np = all_y[val_idx].detach().cpu().numpy()

    def _pair_feats(h_nodes: torch.Tensor, pairs_t: torch.Tensor) -> torch.Tensor:
        hu = h_nodes[pairs_t[:, 0]]
        hv = h_nodes[pairs_t[:, 1]]
        return torch.cat([hu + hv, (hu - hv).abs()], dim=-1)

    for st_e in range(1, 51):
        enc_gnn.train()
        pair_head.train()
        hn = enc_gnn(x, adj_norm)
        lg = pair_head(_pair_feats(hn, all_pairs[train_idx]))
        loss_e = F.cross_entropy(lg, all_y[train_idx])
        opt_p.zero_grad()
        loss_e.backward()
        opt_p.step()
        if st_e % 10 == 0:
            enc_gnn.eval()
            pair_head.eval()
            with torch.no_grad():
                hn_v = enc_gnn(x, adj_norm)
                lg_v = pair_head(_pair_feats(hn_v, all_pairs[val_idx])).cpu().numpy()
                auc_v = (
                    float(roc_auc_score(y_va_np, lg_v[:, 1] - lg_v[:, 0]))
                    if len(np.unique(y_va_np)) >= 2
                    else float((lg_v.argmax(1) == y_va_np).mean())
                )
                tr_p.update(
                    st_e,
                    auc_v,
                    (copy.deepcopy(enc_gnn.state_dict()), copy.deepcopy(pair_head.state_dict())),
                )
    enc_sd, head_sd = tr_p.finalize().payload
    enc_gnn.load_state_dict(enc_sd)
    pair_head.load_state_dict(head_sd)
    enc_gnn.eval()
    pair_head.eval()
    with torch.no_grad():
        pf_all = _pair_feats(enc_gnn(x, adj_norm), all_pairs).detach()
        test_lg = pair_head(pf_all[test_idx]).detach().cpu().numpy()
    probe_scores = test_lg[:, 1] - test_lg[:, 0]
    tparams = sum(p.numel() for p in enc_gnn.parameters()) + sum(p.numel() for p in pair_head.parameters())
    del enc_gnn, pair_head, opt_p
    return pf_all, int(tparams), probe_scores


def _classical_pair_baselines(
    adj_list: List[List[int]],
    pairs_np: np.ndarray,
    y_np: np.ndarray,
    probe_scores: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Evaluate Common Neighbors, Adamic-Adar, Jaccard, Preferential Attachment, and EgoSep probe AUC."""
    nbr_sets = [set(nbrs) for nbrs in adj_list]
    cn_scores: List[float] = []
    aa_scores: List[float] = []
    jc_scores: List[float] = []
    pa_scores: List[float] = []
    for u, v in pairs_np.tolist():
        nu, nv = nbr_sets[int(u)], nbr_sets[int(v)]
        common = nu & nv
        cn_scores.append(float(len(common)))
        aa_scores.append(float(sum(1.0 / math.log(max(2, len(nbr_sets[w]))) for w in common)))
        union_n = len(nu | nv)
        jc_scores.append(float(len(common)) / float(union_n) if union_n > 0 else 0.0)
        pa_scores.append(float(len(nu) * len(nv)))

    def _safe_auc(sc: Sequence[float]) -> float:
        if len(np.unique(y_np)) < 2:
            return 0.5
        return float(roc_auc_score(y_np, np.asarray(sc, dtype=np.float64)))

    out = {
        "common_neighbors_auc": _safe_auc(cn_scores),
        "adamic_adar_auc": _safe_auc(aa_scores),
        "jaccard_auc": _safe_auc(jc_scores),
        "pref_attach_auc": _safe_auc(pa_scores),
        "n_test_pairs": int(len(y_np)),
        "pos_rate": float(np.mean(y_np)),
    }
    if probe_scores is not None:
        out["egosep_pair_probe_auc"] = _safe_auc(probe_scores)
    return out


def _edge_index_to_adj_list(n_nodes: int, edge_index: torch.Tensor) -> List[List[int]]:
    e_np = edge_index.detach().cpu().numpy()
    keep = e_np[0] < e_np[1]
    adj_list: List[List[int]] = [[] for _ in range(n_nodes)]
    for a, b in zip(e_np[0][keep].tolist(), e_np[1][keep].tolist()):
        ia, ib = int(a), int(b)
        adj_list[ia].append(ib)
        adj_list[ib].append(ia)
    return adj_list


def _edge_index_to_adj_list_from_norm(n_nodes: int, adj_norm: torch.Tensor) -> List[List[int]]:
    idx_np = adj_norm.coalesce().indices().detach().cpu().numpy() if adj_norm.is_sparse else adj_norm.nonzero(as_tuple=False).t().detach().cpu().numpy()
    adj_list: List[List[int]] = [[] for _ in range(n_nodes)]
    for a, b in zip(idx_np[0].tolist(), idx_np[1].tolist()):
        ia, ib = int(a), int(b)
        if ia < ib:
            adj_list[ia].append(ib)
            adj_list[ib].append(ia)
    return adj_list


def run_exact_bfs_classical(args: argparse.Namespace) -> None:
    """Compute and atomically publish the 9-row classical graph baseline sidecar."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if getattr(args, "require_cuda", False) and device.type != "cuda":
        raise RuntimeError("--require-cuda specified but CUDA is unavailable")
    if not args.classical_out_json:
        raise ValueError("--classical-out-json is required for mode exact_bfs_classical")

    classical_rows: List[Dict[str, Any]] = []
    for base_ds, ttype, rec_ds in (
        ("cora", "exact_2hop", "cora_exact_2hop"),
        ("cora", "edge_explanation", "cora_edge_explanation"),
        ("tolokers", "edge_explanation", "tolokers_edge_explanation"),
    ):
        npz_p = os.path.join(args.data_dir, f"{base_ds}.npz")
        dsha = compute_data_file_sha256(npz_p, base_ds)
        sh_map = inspect_all_split_mask_hashes(npz_p, base_ds, [0, 1, 2])
        if len(set(sh_map.values())) != len(sh_map):
            raise RuntimeError(f"Duplicate/aliased split_mask_sha256 in {npz_p}: {sh_map}")
        for sid in (0, 1, 2):
            np.random.seed(sid)
            torch.manual_seed(sid)
            bundle = load_local_npz(npz_p, base_ds, split_id=sid, add_self_loops=False, device=device)
            if ttype == "exact_2hop":
                pdata_c = _build_exact_bfs_pairs(
                    bundle,
                    sid,
                    train_size=args.bfs_train_size,
                    val_size=args.bfs_val_size,
                    test_size=args.bfs_test_size,
                    device=device,
                )
                adj_l = _edge_index_to_adj_list(int(bundle.y.shape[0]), bundle.edge_index)
                dist3_lk = int(pdata_c["dist3_leak_count"])
                if dist3_lk != 0:
                    raise ValueError(f"Exact BFS dist<=3 leak count non-zero: {dist3_lk}")
                psha = str(pdata_c["pair_sha256"])
            else:
                pdata_c = _build_pair_task_data(
                    bundle, "edge_explanation", sid, args.bfs_train_size, args.bfs_val_size, args.bfs_test_size, device
                )
                adj_l = _edge_index_to_adj_list_from_norm(int(bundle.y.shape[0]), pdata_c["adj_norm"])
                dist3_lk = 0
                psha = hashlib.sha256(pdata_c["all_pairs"].detach().cpu().numpy().tobytes()).hexdigest()
            te_idx_c = pdata_c["test_idx"]
            _, _, p_sc = _train_egosep_pair_encoder(
                bundle.x,
                pdata_c["adj_norm"],
                pdata_c["all_pairs"],
                pdata_c["all_y"],
                pdata_c["train_idx"],
                pdata_c["val_idx"],
                te_idx_c,
                device,
            )
            te_pairs_np = pdata_c["all_pairs"][te_idx_c].detach().cpu().numpy()
            te_y_np = pdata_c["all_y"][te_idx_c].detach().cpu().numpy()
            cl_metrics = _classical_pair_baselines(adj_l, te_pairs_np, te_y_np, probe_scores=p_sc)
            classical_rows.append(
                {
                    "dataset": rec_ds,
                    "base_dataset": base_ds,
                    "task_type": ttype,
                    "split_id": sid,
                    "data_file_sha256": dsha,
                    "split_mask_sha256": bundle.split_mask_sha256,
                    "pair_sha256": psha,
                    "dist3_leak_count": dist3_lk,
                    **cl_metrics,
                }
            )
    write_json_atomic(
        args.classical_out_json,
        {"report_schema_version": "r6_v6", "classical_baselines": classical_rows},
    )
    print(f"[REV_BFS_CLASSICAL_OK] Wrote {len(classical_rows)} rows atomically to {args.classical_out_json}")


def run_exact_bfs_multihop(args: argparse.Namespace) -> None:
    if not args.ledger_path:
        raise ValueError("--ledger-path is required for mode exact_bfs_multihop")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if getattr(args, "require_cuda", False) and device.type != "cuda":
        raise RuntimeError("--require-cuda specified but CUDA is unavailable")
    device_type = device.type
    dtype_name = "bfloat16" if device.type == "cuda" else "float32"
    model_id = compute_model_identity_sha256(args.model_path)
    sanitize_jsonl_partial_tail(args.ledger_path)

    default_bfs_arms = ("frozen_base", "gspo_nocf", "gspo_cf_full")
    arms = tuple(args.arms) if getattr(args, "arms", None) else default_bfs_arms
    unknown_bfs_arms = set(arms) - set(default_bfs_arms)
    if unknown_bfs_arms:
        raise ValueError(f"Unknown exact_bfs_multihop arms: {sorted(unknown_bfs_arms)}; expected subset of {default_bfs_arms}")
    tasks_for_model: List[Tuple[str, str, str]] = [
        ("cora", "exact_2hop", "cora_exact_2hop"),
    ]
    if args.model_tag == "qwen7b":
        tasks_for_model.append(("cora", "edge_explanation", "cora_edge_explanation"))
    if args.bfs_tasks:
        allow_bfs = set(args.bfs_tasks)
        tasks_for_model = [
            t for t in [("cora", "exact_2hop", "cora_exact_2hop"), ("cora", "edge_explanation", "cora_edge_explanation")]
            if t[2] in allow_bfs
        ]

    bfs_sids = [int(s) for s in args.bfs_split_ids]
    task_data_sha: Dict[str, str] = {}
    task_fp: Dict[str, str] = {}
    done = set()
    pending_tasks = []
    for base_ds, ttype, rec_ds in tasks_for_model:
        data_fp = os.path.join(args.data_dir, f"{base_ds}.npz")
        dsha = compute_data_file_sha256(data_fp, base_ds)
        shs = inspect_split_mask_hashes(data_fp, base_ds, bfs_sids)
        all_shs = inspect_all_split_mask_hashes(data_fp, base_ds, bfs_sids)
        fp_t = _build_bfs_fp(
            args,
            attn_impl="eager",
            model_identity_sha256=model_id,
            data_file_sha256=dsha,
            task_name=rec_ds,
            device_type=device_type,
            dtype_name=dtype_name,
        )
        task_data_sha[rec_ds] = dsha
        task_fp[rec_ds] = fp_t
        target_cohorts_t = {("rev_exact_bfs", args.model_tag, rec_ds, int(sid)) for sid in bfs_sids}
        done_t = _load_done(
            args.ledger_path,
            expected_fp=fp_t,
            target_cohorts=target_cohorts_t,
            expected_model_sha=model_id,
            expected_data_sha=dsha,
            expected_split_hashes=shs,
            expected_dataset=rec_ds,
            default_mode="rev_exact_bfs",
            all_split_hashes=all_shs,
        )
        done |= done_t
        sids = [sid for sid in bfs_sids if not all(("rev_exact_bfs", args.model_tag, rec_ds, sid, a) in done_t for a in arms)]
        if sids:
            pending_tasks.append((base_ds, ttype, rec_ds, sids))
    if not pending_tasks:
        print(f"[SKIP] rev_exact_bfs {args.model_tag} done.")
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    llm = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32, attn_implementation="eager").to(device)
    for p in llm.parameters():
        p.requires_grad_(False)
    llm.eval()
    attn_impl = str(getattr(llm.config, "_attn_implementation", "eager"))
    if attn_impl != "eager":
        raise RuntimeError(f"Expected eager backend, got {attn_impl!r}")
    embed_layer = llm.get_input_embeddings()
    embed_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-3).item())
    basis_bank = _build_vocab_manifold_basis_bank(
        tokenizer=tokenizer,
        embed_layer=embed_layer,
        class_names=["no", "yes"],
        d_lat=8,
        device=device,
        phrase_tokens=8,
        is_pair_task=True,
    )

    rl_cfgs = {
        "gspo_nocf": {"lr": 2.8e-2, "clip_eps": 0.12, "lambda_psr": 1.0, "lambda_nsr": 1.1, "lambda_cf_repel": 0.0, "wrong_nsr_floor": 0.08, "ratio_mode": "gspo", "ablation_mode": "no_cf"},
        "gspo_cf_full": {"lr": 2.8e-2, "clip_eps": 0.12, "lambda_psr": 1.0, "lambda_nsr": 1.1, "lambda_cf_repel": 0.45, "wrong_nsr_floor": 0.08, "ratio_mode": "gspo", "ablation_mode": "full"},
    }

    for base_ds, ttype, rec_ds, pending_sids in pending_tasks:
        ver_type = "multi_hop" if ttype == "exact_2hop" else "edge_explanation"
        bfs_fp_rec = task_fp[rec_ds]
        dsha_rec = task_data_sha[rec_ds]
        for sid in pending_sids:
            np.random.seed(sid)
            torch.manual_seed(sid)
            gen = torch.Generator(device=device).manual_seed(sid + 100)
            bundle = load_local_npz(os.path.join(args.data_dir, f"{base_ds}.npz"), base_ds, split_id=sid, add_self_loops=False, device=device)
            if ttype == "exact_2hop":
                pdata = _build_exact_bfs_pairs(bundle, sid, train_size=args.bfs_train_size, val_size=args.bfs_val_size, test_size=args.bfs_test_size, device=device)
                if pdata["dist3_leak_count"] != 0:
                    raise ValueError(f"Exact BFS dist<=3 leak count non-zero: {pdata['dist3_leak_count']}")
                pair_sha = str(pdata["pair_sha256"])
                dist3_lk = 0
            else:
                pdata = _build_pair_task_data(bundle, "edge_explanation", sid, args.bfs_train_size, args.bfs_val_size, args.bfs_test_size, device)
                pair_sha = hashlib.sha256(pdata["all_pairs"].detach().cpu().numpy().tobytes()).hexdigest()
                dist3_lk = 0

            h_fixed, pair_tparams, probe_sc = _train_egosep_pair_encoder(
                bundle.x, pdata["adj_norm"], pdata["all_pairs"], pdata["all_y"],
                pdata["train_idx"], pdata["val_idx"], pdata["test_idx"], device,
            )
            ptok_xml = PreTokenizedPrompts(tokenizer, pdata["prompts"], max_length=args.max_prompt_len)
            torch.manual_seed(sid + 77)
            pa = ManifoldSoftTokenAgent(basis_bank, embed_rms=embed_rms, in_dim=int(h_fixed.shape[1])).to(device)
            init_sd = copy.deepcopy(pa.projector.state_dict())
            del pa

            for arm in arms:
                if ("rev_exact_bfs", args.model_tag, rec_ds, sid, arm) in done:
                    continue
                t0 = time.perf_counter()
                if torch.cuda.is_available() and device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                gen = _reset_supp_arm_rng(sid, f"{rec_ds}:{arm}", 100, device)
                agent = None
                tparams = 0
                val_prim: Optional[float] = None
                if arm != "frozen_base":
                    agent, tparams, rl_st = _train_rl_freetext_arm(
                        llm, tokenizer, embed_layer, embed_rms, ptok_xml, h_fixed,
                        pdata["train_idx"], pdata["val_idx"], pdata["all_y"], ver_type, None, ["no", "yes"], "yes",
                        basis_bank, init_sd, rl_cfgs[arm],
                        args.bfs_rl_epochs, args.bfs_rl_batch_size, args.bfs_group_size, args.bfs_cf_group_size,
                        args.bfs_max_batches, args.bfs_inner_epochs, args.bfs_gen_max_new_tokens,
                        args.bfs_gen_temp, args.bfs_gen_chunk_size, gen, device, agent_cls=ManifoldSoftTokenAgent
                    )
                    val_prim = float(rl_st["val_primary"])

                gen = _reset_supp_arm_rng(sid, f"{rec_ds}:{arm}", 300, device)
                te_idx = pdata["test_idx"]
                y_te = pdata["all_y"][te_idx].tolist()
                k_eval = int(args.bfs_k_eval)
                if agent is None:
                    sm = None
                    te_in = te_idx.repeat_interleave(k_eval)
                    y_in = [y for y in y_te for _ in range(k_eval)]
                else:
                    agent.eval()
                    mu_te, std_te, _ = agent.encode_params(h_fixed[te_idx])
                    z_te = agent.projector.sample_rollouts(mu_te, std_te, num_samples=k_eval)
                    sm = agent.map_to_llm_embeds(z_te)
                    te_in = te_idx
                    y_in = y_te

                r_true, parsed, has_rat, texts = _generate_and_verify_batch(
                    llm, tokenizer, embed_layer, ptok_xml, te_in, sm, y_in, ver_type, None, True,
                    args.bfs_gen_max_new_tokens, True, args.bfs_gen_temp, args.bfs_gen_chunk_size, device
                )
                r_mat = r_true.detach().cpu().to(torch.float32).view(len(y_te), k_eval)
                p_mat = [parsed[i * k_eval : (i + 1) * k_eval] for i in range(len(y_te))]
                logits_te = _binary_logits_from_parsed(p_mat, "yes")
                scores_pos = 1.0 / (1.0 + np.exp(-(logits_te[:, 1] - logits_te[:, 0])))
                preds_bin = (scores_pos >= 0.5).astype(np.int64)
                y_te_np = np.asarray(y_te, dtype=np.int64)
                auc = float(roc_auc_score(y_te_np, scores_pos))
                acc = float(accuracy_score(y_te_np, preds_bin))
                f1 = float(f1_score(y_te_np, preds_bin, average="macro", zero_division=0))
                pos_pred_rate = float(np.mean(preds_bin))
                tie_frac = float(1.0 - len(np.unique(np.round(scores_pos, 6))) / max(1, len(scores_pos)))

                strict_xml = sum(1 for t in texts if "<answer>" in t.lower() and "</answer>" in t.lower() and "<rationale>" in t.lower()) / max(1, len(texts))
                parse_rate = sum(1 for p in parsed if p is not None) / max(1, len(parsed))
                pk = compute_pass_at_k_curve(r_mat, ks=(1, 2, 4))
                bfs_vram = (
                    float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                    if (torch.cuda.is_available() and device.type == "cuda")
                    else 0.0
                )
                import tokenizers as _tk
                import transformers as _tf

                rec = {
                    "dataset": rec_ds,
                    "arm": arm,
                    "seed": sid,
                    "split_id": sid,
                    "metric_name": "roc_auc",
                    "primary_metric": auc,
                    "val_primary_metric": (None if arm == "frozen_base" else float(val_prim)),
                    "trainable_params": int(tparams),
                    "config": {
                        "mode": "rev_exact_bfs",
                        "run_id": f"rev_exact_bfs:{args.model_tag}:{rec_ds}:s{sid}",
                        "core_lock_sha256": get_core_lock_sha256(),
                        "base_dataset": base_ds,
                        "model_tag": args.model_tag,
                        "attn_implementation": attn_impl,
                        "device_type": device_type,
                        "dtype": dtype_name,
                        "split_mask_sha256": bundle.split_mask_sha256,
                        "model_identity_sha256": model_id,
                        "data_file_sha256": dsha_rec,
                        "protocol_fingerprint": bfs_fp_rec,
                        "torch_version": str(torch.__version__),
                        "cuda_version": str(torch.version.cuda or "none"),
                        "transformers_version": getattr(_tf, "__version__", "unknown"),
                        "tokenizers_version": getattr(_tk, "__version__", "unknown"),
                        "truncation_stats": ptok_xml.truncation_stats(),
                        "pair_sha256": pair_sha,
                        "dist3_leak_count": dist3_lk,
                        "egosep_pair_probe_test_auc": (
                            float(roc_auc_score(y_te_np, np.asarray(probe_sc, dtype=np.float64)))
                            if len(np.unique(y_te_np)) >= 2
                            else 0.5
                        ),
                        "gen_parse_rate": float(parse_rate),
                        "strict_xml_rate": float(strict_xml),
                        "gen_rationale_rate": float(sum(has_rat) / max(1, len(has_rat))),
                        "pos_pred_rate": pos_pred_rate,
                        "score_tie_frac": tie_frac,
                        "binary_metrics": {"accuracy": acc, "macro_f1": f1, "roc_auc": auc},
                        "wall_time_sec": time.perf_counter() - t0,
                        "peak_vram_mb": bfs_vram,
                    },
                    "generative_eval": {
                        "pass_at_k": pk,
                        "R_true": float(r_mat[:, 0].mean().item()),
                        "R_perm": 0.0,
                        "spurious_reward_gap": 0.0,
                    },
                }
                append_locked_record(args.ledger_path, rec)
                done.add(("rev_exact_bfs", args.model_tag, rec_ds, sid, arm))
                print(f"[REV_BFS][{args.model_tag} {rec_ds} s={sid}][{arm}] auc={auc:.3f} p@1={pk['pass@1']:.3f} p@4={pk['pass@4']:.3f} pos_rate={pos_pred_rate:.3f} tie={tie_frac:.3f} xml={strict_xml:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="RLVR-Graph Revision A800 GPU Runner")
    ap.add_argument(
        "--mode",
        required=True,
        choices=["tokenizer_audit", "matched_suite", "exact_bfs_multihop", "exact_bfs_classical"],
    )
    ap.add_argument("--model-path", default="")
    ap.add_argument("--model-tag", default="")
    ap.add_argument("--qwen15-path", default="<MODEL_DIR>/qwen15")
    ap.add_argument("--qwen7b-path", default="<MODEL_DIR>/qwen7b")
    ap.add_argument("--vicuna7b-path", default="<MODEL_DIR>/vicuna7b")
    ap.add_argument("--data-dir", default="<DATA_DIR>")
    ap.add_argument("--datasets", nargs="+", default=list(MATCHED_DATASETS))
    ap.add_argument("--split-ids", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--ledger-path", default="")
    ap.add_argument("--classical-out-json", default="")
    ap.add_argument("--max-prompt-len", type=int, default=256)
    ap.add_argument("--ce-batch-size", type=int, default=24)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--eval-samples", type=int, default=16)
    ap.add_argument("--passk-eval-cap", type=int, default=192)
    ap.add_argument("--test-cap", type=int, default=320)
    ap.add_argument("--val-cap", type=int, default=96)
    ap.add_argument("--max-batches", type=int, default=5)
    ap.add_argument("--bfs-tasks", nargs="+", default=None)
    ap.add_argument("--bfs-split-ids", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--bfs-train-size", type=int, default=240)
    ap.add_argument("--bfs-val-size", type=int, default=80)
    ap.add_argument("--bfs-test-size", type=int, default=128)
    ap.add_argument("--bfs-rl-epochs", type=int, default=3)
    ap.add_argument("--bfs-rl-batch-size", type=int, default=8)
    ap.add_argument("--bfs-group-size", type=int, default=4)
    ap.add_argument("--bfs-cf-group-size", type=int, default=2)
    ap.add_argument("--bfs-max-batches", type=int, default=6)
    ap.add_argument("--bfs-inner-epochs", type=int, default=4)
    ap.add_argument("--bfs-gen-max-new-tokens", type=int, default=64)
    ap.add_argument("--bfs-gen-temp", type=float, default=0.6)
    ap.add_argument("--bfs-gen-chunk-size", type=int, default=64)
    ap.add_argument("--bfs-k-eval", type=int, default=4)
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--arms", nargs="+", default=None)
    args = ap.parse_args()

    if args.mode == "tokenizer_audit":
        run_tokenizer_audit(args)
    elif args.mode == "matched_suite":
        run_matched_suite(args)
    elif args.mode == "exact_bfs_classical":
        run_exact_bfs_classical(args)
    else:
        run_exact_bfs_multihop(args)


if __name__ == "__main__":
    main()
