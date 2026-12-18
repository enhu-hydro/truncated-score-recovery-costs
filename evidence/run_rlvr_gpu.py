"""High-throughput bf16 A800 GPU runner for Paper 3 (RLVR-Graph) with GSPO + Counterfactual NSR."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import zlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_PKG_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from core.data_loader import (  # noqa: E402
    GraphBundle,
    inspect_all_split_mask_hashes,
    inspect_split_mask_hashes,
    load_cora_planetoid_raw,
    load_local_npz,
)
from core.encoders import EgoSepGCN, build_active_param_groups  # noqa: E402
from core.ledger import (  # noqa: E402
    compute_data_file_sha256,
    compute_model_identity_sha256,
    float_exact_key,
    get_core_lock_sha256,
    load_completed_keys_checked,
    load_jsonl_records,
    make_protocol_fingerprint,
    sanitize_jsonl_partial_tail,
)
from core.llm_scoring import CandidateLabelScorer, PreTokenizedPrompts  # noqa: E402
from core.metrics import BestValTracker, compute_task_metrics  # noqa: E402
from core.protocol import DATASET_REGISTRY, build_tag_prompt  # noqa: E402

from generative_eval import (  # noqa: E402
    evaluate_generative_policy,
    record_generative_eval_to_ledger,
    verify_rationale_and_answer,
)
from gspo_nsr_loss import GSPONSRLoss  # noqa: E402
from stochastic_projector import StochasticGraphProjector, ensure_core_lock  # noqa: E402

ensure_core_lock()

ALL_PAPER3_ARMS = ("frozen_base", "ce_baseline", "unnorm_ppo", "gspo_no_nsr", "gspo_nsr")


def _derange_perm(n: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    perm = torch.randperm(n, generator=gen, device=device)
    same = perm == torch.arange(n, device=device)
    if same.any():
        idx = torch.nonzero(same, as_tuple=False).squeeze(-1)
        if idx.numel() == 1:
            j = (int(idx[0].item()) + 1) % n
            t = perm[idx[0]].clone()
            perm[idx[0]] = perm[j]
            perm[j] = t
        else:
            perm[idx] = perm[idx.roll(1)]
    return perm


def _stratified_subsample(
    idx: torch.Tensor, y: torch.Tensor, max_n: int, seed: int
) -> torch.Tensor:
    """Deterministic class-stratified subsample preserving label ratios."""
    n_total = int(idx.numel())
    if max_n <= 0 or n_total <= max_n:
        return idx
    rng = np.random.default_rng(int(seed))
    idx_np = idx.detach().cpu().numpy()
    y_np = y.detach().cpu().numpy()[idx_np]
    uniq, cnts = np.unique(y_np, return_counts=True)
    allocs = np.maximum(1, np.floor(cnts * (max_n / float(n_total))).astype(np.int64))
    while int(allocs.sum()) > max_n and bool((allocs > 1).any()):
        allocs[int(np.argmax(allocs))] -= 1
    chosen: List[np.ndarray] = []
    for cls, k in zip(uniq, allocs):
        pool = idx_np[y_np == cls]
        k_use = min(int(k), len(pool))
        sel = rng.choice(pool, size=k_use, replace=False) if len(pool) > k_use else pool
        chosen.append(sel)
    out = np.concatenate(chosen).astype(np.int64)
    if len(out) < max_n:
        rem = np.setdiff1d(idx_np, out, assume_unique=False)
        if len(rem) > 0:
            add = rng.choice(rem, size=min(max_n - len(out), len(rem)), replace=False)
            out = np.concatenate([out, add]).astype(np.int64)
    rng.shuffle(out)
    return torch.tensor(out[:max_n], dtype=torch.long, device=idx.device)


def _build_node_prompts(
    dataset: str, bundle: GraphBundle, max_neighbors: int = 3
) -> List[str]:
    edges_np = (
        bundle.edge_index.detach().cpu().numpy()
        if bundle.edge_index.numel() > 0
        else np.empty((2, 0), dtype=np.int64)
    )
    nbrs: Dict[int, List[int]] = {}
    for u, v in zip(edges_np[0].tolist(), edges_np[1].tolist()):
        lst = nbrs.setdefault(u, [])
        if len(lst) < max_neighbors:
            lst.append(v)

    x_cpu = bundle.x.detach().cpu()
    n_nodes = int(bundle.y.shape[0])
    prompts: List[str] = []
    for nid in range(n_nodes):
        ns = nbrs.get(nid, [])
        if bundle.node_text is not None:
            nd_txt = bundle.node_text[nid]
            nb_txt = [bundle.node_text[u] for u in ns]
        else:
            feat = x_cpu[nid]
            k_top = min(5, int(feat.numel()))
            _, dims = torch.topk(feat.abs(), k=k_top)
            sig = ", ".join(f"f{int(d)}={float(feat[d]):.2f}" for d in dims)
            nd_txt = f"Node {nid} deg={len(ns)} feat=[{sig}]"
            nb_txt = [f"Adjacent node {u}: norm={float(x_cpu[u].norm()):.2f}" for u in ns]
        prompts.append(
            build_tag_prompt(dataset_name=dataset, node_text=nd_txt, neighbor_summaries=nb_txt or None, strict_text=True)
        )
    return prompts


class LatentSoftTokenAgent(nn.Module):
    """Stochastic continuous graph-token policy mapped over a frozen LLM prototype basis bank."""

    def __init__(
        self,
        basis_bank: torch.Tensor,
        embed_rms: float,
        in_dim: int = 64,
        hidden_dim: int = 64,
        init_log_std: float = -0.10,
    ) -> None:
        super().__init__()
        token_dim, phrase_tokens, llm_hidden = [int(x) for x in basis_bank.shape]
        self.num_tokens = 1
        self.phrase_tokens = phrase_tokens
        self.token_dim = token_dim
        self.llm_hidden = llm_hidden
        self.register_buffer("basis_bank", basis_bank.detach().clone())
        self.register_buffer("embed_rms", torch.tensor(float(embed_rms), dtype=torch.float32))
        self.projector = StochasticGraphProjector(
            in_dim=in_dim,
            num_tokens=1,
            token_dim=token_dim,
            hidden_dim=hidden_dim,
            init_log_std=init_log_std,
            min_log_std=-4.0,
            max_log_std=1.5,
            verify_lock=False,
        )
        self.register_buffer("shared_const_h", None)

    def set_shared_const_h(self, h_const: torch.Tensor) -> None:
        h_buf = h_const.detach().clone().reshape(1, -1).to(self.basis_bank.device)
        self.register_buffer("shared_const_h", h_buf)

    def encode_params(self, h_feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.shared_const_h is not None:
            mu0, std0, lsd0 = self.projector(self.shared_const_h)
            n = int(h_feats.shape[0])
            return mu0.expand(n, -1, -1), std0.expand(n, -1, -1), lsd0.expand(n, -1, -1)
        return self.projector(h_feats)

    def map_to_llm_embeds(self, z: torch.Tensor) -> torch.Tensor:
        """Coherently blend 4-token prototype phrases via [N_flat, d_lat] mixture weights."""
        zf = z.reshape(-1, self.token_dim)
        w = F.softmax(zf, dim=-1)
        out = torch.einsum("nd,dmk->nmk", w, self.basis_bank)
        return F.layer_norm(out, (self.llm_hidden,)) * self.embed_rms


def _arm_rng_seed(split_seed: int, arm_name: str, offset: int) -> int:
    arm_code = zlib.crc32(arm_name.encode("utf-8")) % 10000
    return int((int(split_seed) * 100003 + arm_code * 97 + int(offset)) & 0x7FFFFFFF)


VAL_RELOAD_PATH_VERSION = "v20_unified_subset_encode"


def _build_primary_fp(
    args: argparse.Namespace,
    attn_impl: str = "eager",
    model_identity_sha256: str = "",
    data_file_sha256: str = "",
    device_type: str = "cuda",
    dtype_name: str = "bfloat16",
    val_reload_path_version: str = VAL_RELOAD_PATH_VERSION,
    torch_version: Optional[str] = None,
) -> str:
    eff_torch = str(torch.__version__) if torch_version is None else str(torch_version)
    return make_protocol_fingerprint(
        {
            "mode": "llm_gpu",
            "scorer_version": "v2_aligned_pos_ids",
            "val_reload_path_version": str(val_reload_path_version),
            "torch_version": eff_torch,
            "attn_implementation": str(attn_impl),
            "device_type": str(device_type),
            "dtype": str(dtype_name),
            "max_prompt_len": int(args.max_prompt_len),
            "val_eval_cap": int(args.val_eval_cap),
            "passk_eval_cap": int(args.passk_eval_cap),
            "eval_samples": int(args.eval_samples),
            "ce_epochs": int(args.ce_epochs),
            "rl_epochs": int(args.rl_epochs),
            "inner_epochs": int(args.inner_epochs),
            "ce_batch_size": int(args.ce_batch_size),
            "rl_batch_size": int(args.rl_batch_size),
            "eval_batch_size": int(args.eval_batch_size),
            "kv_chunk_rows": int(args.kv_chunk_rows),
            "max_batches": int(args.max_batches),
            "group_size": int(args.group_size),
            "cf_group_size": int(args.cf_group_size),
            "sample_temp": float_exact_key(args.sample_temp),
            "basis_split_isolated": True,
            "model_identity_sha256": str(model_identity_sha256),
            "data_file_sha256": str(data_file_sha256),
        }
    )


def _load_done_arms(
    ledger_path: Optional[str],
    expected_fp: Optional[str] = None,
    *,
    target_cohorts: Optional[set] = None,
    expected_model_sha: str = "",
    expected_data_sha: str = "",
    expected_split_hashes: Optional[Dict[int, str]] = None,
    expected_dataset: Optional[str] = None,
    all_split_hashes: Optional[Dict[int, str]] = None,
    expected_val_reload_version: str = VAL_RELOAD_PATH_VERSION,
    expected_torch_version: Optional[str] = None,
) -> set:
    if target_cohorts is not None and expected_fp is not None:
        eff_torch = str(torch.__version__) if expected_torch_version is None else expected_torch_version
        checked = load_completed_keys_checked(
            ledger_path=ledger_path,
            target_cohorts=target_cohorts,
            expected_fp=expected_fp,
            expected_model_sha=expected_model_sha,
            expected_data_sha=expected_data_sha,
            expected_split_hashes=expected_split_hashes or {},
            expected_dataset=expected_dataset,
            default_mode="llm_gpu",
            all_split_hashes=all_split_hashes,
            expected_val_reload_version=expected_val_reload_version,
            expected_torch_version=eff_torch,
        )
        return {(m, d, s, a) for (_, m, d, s, a) in checked}
    raise ValueError("target_cohorts and expected_fp are required for resume safety")


def main() -> None:
    ap = argparse.ArgumentParser(description="RLVR-Graph bf16 A800 GPU runner")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASET_REGISTRY.keys()))
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--split-ids", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--ledger-path", required=True)
    ap.add_argument("--max-prompt-len", type=int, default=256)
    ap.add_argument("--ce-batch-size", type=int, default=24)
    ap.add_argument("--rl-batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--kv-chunk-rows", type=int, default=256)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--cf-group-size", type=int, default=3)
    ap.add_argument("--eval-samples", type=int, default=16)
    ap.add_argument("--val-eval-cap", type=int, default=512)
    ap.add_argument("--passk-eval-cap", type=int, default=192)
    ap.add_argument("--ce-epochs", type=int, default=4)
    ap.add_argument("--rl-epochs", type=int, default=5)
    ap.add_argument("--inner-epochs", type=int, default=4)
    ap.add_argument("--max-batches", type=int, default=14)
    ap.add_argument("--sample-temp", type=float, default=0.25)
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--arms", nargs="+", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError("--require-cuda specified but CUDA is unavailable")
    device_type = device.type
    dtype_name = "bfloat16" if device.type == "cuda" else "float32"

    model_id = compute_model_identity_sha256(args.model_path)
    data_sha = compute_data_file_sha256(args.data_path, args.dataset)
    expected_split_hashes = inspect_split_mask_hashes(args.data_path, args.dataset, args.split_ids)
    all_split_hashes = inspect_all_split_mask_hashes(args.data_path, args.dataset, args.split_ids)
    expected_fp = _build_primary_fp(
        args,
        attn_impl="eager",
        model_identity_sha256=model_id,
        data_file_sha256=data_sha,
        device_type=device_type,
        dtype_name=dtype_name,
    )
    sanitize_jsonl_partial_tail(args.ledger_path)
    target_arms = tuple(args.arms) if args.arms else ALL_PAPER3_ARMS
    target_cohorts = {("llm_gpu", args.model_tag, args.dataset, int(sid)) for sid in args.split_ids}
    done_arms = _load_done_arms(
        args.ledger_path,
        expected_fp=expected_fp,
        target_cohorts=target_cohorts,
        expected_model_sha=model_id,
        expected_data_sha=data_sha,
        expected_split_hashes=expected_split_hashes,
        expected_dataset=args.dataset,
        all_split_hashes=all_split_hashes,
    )
    pending = [
        sid
        for sid in args.split_ids
        if not all((args.model_tag, args.dataset, int(sid), arm) in done_arms for arm in target_arms)
    ]
    if not pending:
        print(f"[SKIP] {args.model_tag}/{args.dataset} splits={args.split_ids} already complete.")
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = DATASET_REGISTRY[args.dataset]
    print(f"[Paper3] Loading {args.model_path} ({args.model_tag}) for {args.dataset} splits={pending}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="eager",
    ).to(device)
    for p in llm.parameters():
        p.requires_grad_(False)
    llm.eval()
    attn_impl = str(getattr(llm.config, "_attn_implementation", "eager"))
    if attn_impl != "eager":
        raise RuntimeError(f"Expected eager attention backend, got {attn_impl!r}")
    proto_fp = _build_primary_fp(
        args,
        attn_impl=attn_impl,
        model_identity_sha256=model_id,
        data_file_sha256=data_sha,
        device_type=device_type,
        dtype_name=dtype_name,
    )
    llm_hidden = int(llm.config.hidden_size)
    embed_layer = llm.get_input_embeddings()
    embed_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-3).item())
    scorer = CandidateLabelScorer(tokenizer, spec.class_names, device=device)

    # Scaffold tokens for teacher-forced CE baseline (Theorem 1 collapse mechanism)
    scaffold_text = " <rationale>Analyzing node features and citation context.</rationale><answer>"
    scaffold_ids = torch.tensor(tokenizer.encode(scaffold_text, add_special_tokens=False), dtype=torch.long, device=device)
    ans_toks_per_class = [torch.tensor(seq, dtype=torch.long, device=device) for seq in scorer.class_seqs]

    n_extra = max(4, 8 - spec.num_classes)
    d_lat = spec.num_classes + n_extra
    d_tot = d_lat

    for split_id in pending:
        seed = int(split_id)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        t_s0 = time.perf_counter()

        bundle = (
            load_cora_planetoid_raw(args.data_path, seed=seed, add_self_loops=False, device=device)
            if (args.dataset == "cora" and os.path.isdir(args.data_path))
            else load_local_npz(args.data_path, args.dataset, split_id=split_id, add_self_loops=False, device=device)
        )
        prompts = _build_node_prompts(args.dataset, bundle, max_neighbors=3)
        ptok = PreTokenizedPrompts(tokenizer, prompts, max_length=args.max_prompt_len)

        # Strictly per-split zero-graph prototype basis calibration (stratified train_idx anchors only)
        t_precal0 = time.perf_counter()
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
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
        if device.type == "cuda":
            torch.cuda.empty_cache()
        y_val_np = bundle.y[bundle.val_idx].cpu().numpy()
        val_llm_idx = (
            _stratified_subsample(bundle.val_idx, bundle.y, args.val_eval_cap, seed + 17)
            if args.val_eval_cap > 0
            else bundle.val_idx
        )
        y_val_llm_np = bundle.y[val_llm_idx].cpu().numpy()

        # Pre-encode EgoSepGCN strictly on train_idx -> frozen h_fixed [N, 64]
        enc_gnn = EgoSepGCN(int(bundle.x.shape[1]), hidden_dim=64, num_layers=2, dropout=0.1).to(device)
        probe_cls = nn.Linear(64, spec.num_classes).to(device)
        opt_enc = torch.optim.AdamW(
            list(enc_gnn.parameters()) + list(probe_cls.parameters()), lr=1e-2, weight_decay=5e-4
        )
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
                pm = compute_task_metrics(args.dataset, pv, y_val_np)["primary_metric"]
                tr_enc.update(
                    st_e,
                    pm,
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
            probe_te_lg = probe_cls(h_fixed[bundle.test_idx]).cpu().numpy()
        egosep_probe_val_prim = float(best_enc.val_score)
        egosep_probe_test_prim = float(
            compute_task_metrics(args.dataset, probe_te_lg, bundle.y[bundle.test_idx].cpu().numpy())["primary_metric"]
        )
        precal_wall_time_sec = float(time.perf_counter() - t_precal0)
        precal_peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            if (torch.cuda.is_available() and device.type == "cuda")
            else 0.0
        )
        del enc_gnn, probe_cls, opt_enc

        # Shared initial projector weights across CE baseline and all RLVR arms
        torch.manual_seed(seed + 77)
        proto_init_agent = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
        init_proj_sd = copy.deepcopy(proto_init_agent.projector.state_dict())
        del proto_init_agent

        def score_llm_nodes(
            node_idx: torch.Tensor,
            soft_tokens: Optional[torch.Tensor] = None,
            kv_chunk: int = 32,
        ) -> torch.Tensor:
            max_rows = max(8, int(args.eval_batch_size))
            kv_eff = max(16, int(args.kv_chunk_rows))
            if soft_tokens is None:
                total_n = int(node_idx.numel())
                if total_n <= max_rows:
                    emb, mask = ptok.build_left_padded_inputs(embed_layer, node_idx, soft_tokens=None, device=device)
                    sc, _ = scorer.score_batch(llm, emb, mask, kv_chunk_rows=kv_eff, need_hidden=False)
                    return sc
                parts = []
                for s_i in range(0, total_n, max_rows):
                    nb_i = node_idx[s_i : s_i + max_rows]
                    emb, mask = ptok.build_left_padded_inputs(embed_layer, nb_i, soft_tokens=None, device=device)
                    sc, _ = scorer.score_batch(llm, emb, mask, kv_chunk_rows=kv_eff, need_hidden=False)
                    parts.append(sc)
                return torch.cat(parts, dim=0)

            n_soft = int(soft_tokens.shape[0])
            n_ids = int(node_idx.numel())
            if n_soft != n_ids:
                rep = n_soft // n_ids
                exp_ids = node_idx.repeat_interleave(rep)
            else:
                exp_ids = node_idx
            if n_soft <= max_rows:
                emb, mask = ptok.build_left_padded_inputs(embed_layer, exp_ids, soft_tokens=soft_tokens, device=device)
                sc, _ = scorer.score_batch(llm, emb, mask, kv_chunk_rows=kv_eff, need_hidden=False)
                return sc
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
        def eval_full_arm(
            arm_name: str,
            agent: Optional[LatentSoftTokenAgent],
            deterministic_z: bool = False,
            run_gen_audit: bool = False,
        ) -> Tuple[Dict[str, Any], float, float]:
            def _eval_split_full(idx_t: torch.Tensor) -> Tuple[np.ndarray, torch.Tensor, float]:
                y_np = bundle.y[idx_t].cpu().numpy()
                if agent is None:
                    lgs = []
                    for s in range(0, int(idx_t.numel()), args.eval_batch_size):
                        nb = idx_t[s : s + args.eval_batch_size]
                        lgs.append(score_llm_nodes(nb, None, kv_chunk=256).cpu())
                    lg_np = torch.cat(lgs, dim=0).numpy()
                    mu_dummy = torch.ones((len(idx_t), 1, d_lat), device=device)
                    prim = compute_task_metrics(args.dataset, lg_np, y_np)["primary_metric"]
                    return lg_np, mu_dummy, prim

                agent.eval()
                mu_sub, _, _ = agent.encode_params(h_fixed[idx_t])
                soft_mean = agent.map_to_llm_embeds(mu_sub)
                lgs = []
                for s in range(0, int(idx_t.numel()), args.eval_batch_size):
                    ed = min(int(idx_t.numel()), s + args.eval_batch_size)
                    nb = idx_t[s:ed]
                    lgs.append(score_llm_nodes(nb, soft_mean[s:ed], kv_chunk=256).cpu())
                lg_np = torch.cat(lgs, dim=0).numpy()
                prim = compute_task_metrics(args.dataset, lg_np, y_np)["primary_metric"]
                return lg_np, mu_sub.detach(), prim

            _, _, val_prim = _eval_split_full(val_llm_idx)
            test_lg_np, mu_te_full, test_prim = _eval_split_full(bundle.test_idx)

            n_te = int(bundle.test_idx.numel())
            if n_te <= args.passk_eval_cap:
                pk_idx = bundle.test_idx
            else:
                stride = torch.linspace(0, n_te - 1, steps=args.passk_eval_cap, device=device).long()
                pk_idx = bundle.test_idx[stride]
            ev_seed = _arm_rng_seed(seed, arm_name, 300)
            np.random.seed(ev_seed % (2**32 - 1))
            eval_gen = torch.Generator(device=device).manual_seed(ev_seed)
            torch.manual_seed(ev_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(ev_seed)
            m_pk = int(pk_idx.numel())
            perm_pk = _derange_perm(m_pk, eval_gen, device=device)

            r_true_list = []
            r_perm_list = []
            if agent is None:
                for s in range(0, m_pk, args.eval_batch_size):
                    nb = pk_idx[s : s + args.eval_batch_size]
                    lg = score_llm_nodes(nb, None, kv_chunk=256)
                    probs = F.softmax(lg / args.sample_temp, dim=-1)
                    preds = torch.multinomial(probs, num_samples=args.eval_samples, replacement=True)
                    yb = bundle.y[nb].unsqueeze(1).expand(-1, args.eval_samples)
                    r_b = (preds == yb).float().cpu()
                    r_true_list.append(r_b)
                    r_perm_list.append(r_b)
            else:
                mu_pk, std_pk, _ = agent.encode_params(h_fixed[pk_idx])
                if deterministic_z:
                    mu_cf_pk = mu_pk[perm_pk]
                    for s in range(0, m_pk, args.eval_batch_size):
                        ed = min(m_pk, s + args.eval_batch_size)
                        nb = pk_idx[s:ed]
                        yb = bundle.y[nb].unsqueeze(1).expand(-1, args.eval_samples)
                        lg_t = score_llm_nodes(nb, agent.map_to_llm_embeds(mu_pk[s:ed]), kv_chunk=256)
                        pr_t = F.softmax(lg_t / args.sample_temp, dim=-1)
                        pred_t = torch.multinomial(pr_t, num_samples=args.eval_samples, replacement=True)
                        r_true_list.append((pred_t == yb).float().cpu())

                        lg_c = score_llm_nodes(nb, agent.map_to_llm_embeds(mu_cf_pk[s:ed]), kv_chunk=256)
                        pr_c = F.softmax(lg_c / args.sample_temp, dim=-1)
                        pred_c = torch.multinomial(pr_c, num_samples=args.eval_samples, replacement=True)
                        r_perm_list.append((pred_c == yb).float().cpu())
                else:
                    z_true = agent.projector.sample_rollouts(mu_pk, std_pk, num_samples=args.eval_samples)
                    z_cf = z_true[perm_pk]

                    step_n = max(1, args.eval_batch_size // args.eval_samples)
                    for s in range(0, m_pk, step_n):
                        ed = min(m_pk, s + step_n)
                        nb = pk_idx[s:ed]
                        cur_b = ed - s

                        emb_t = agent.map_to_llm_embeds(z_true[s:ed])
                        lg_t = score_llm_nodes(nb, emb_t, kv_chunk=256)
                        pr_t = F.softmax(lg_t / args.sample_temp, dim=-1)
                        pred_t = torch.multinomial(pr_t, num_samples=1).squeeze(-1).view(cur_b, args.eval_samples)
                        yb = bundle.y[nb].unsqueeze(1).expand(cur_b, args.eval_samples)
                        r_true_list.append((pred_t == yb).float().cpu())

                        emb_c = agent.map_to_llm_embeds(z_cf[s:ed])
                        lg_c = score_llm_nodes(nb, emb_c, kv_chunk=256)
                        pr_c = F.softmax(lg_c / args.sample_temp, dim=-1)
                        pred_c = torch.multinomial(pr_c, num_samples=1).squeeze(-1).view(cur_b, args.eval_samples)
                        r_perm_list.append((pred_c == yb).float().cpu())

            r_true_pk = torch.cat(r_true_list, dim=0)
            r_perm_pk = torch.cat(r_perm_list, dim=0)

            summary = evaluate_generative_policy(
                rewards_true=r_true_pk,
                mu=mu_te_full,
                rewards_perm=r_perm_pk,
                ks=(1, 2, 4, 8, 16),
                dataset_name=args.dataset,
                logits=test_lg_np,
                labels=bundle.y[bundle.test_idx].cpu().numpy(),
            )

            if run_gen_audit and agent is not None:
                audit_n = min(32, m_pk)
                aud_idx = pk_idx[:audit_n]
                aud_prompts = [
                    (prompts[int(i)].rsplit("Answer:", 1)[0] + "Provide a concise rationale in <rationale>...</rationale> then final label in <answer>...</answer>:\n")
                    for i in aud_idx.tolist()
                ]
                aud_ptok = PreTokenizedPrompts(tokenizer, aud_prompts, max_length=args.max_prompt_len + 32)
                mu_a = agent.map_to_llm_embeds(agent.encode_params(h_fixed[aud_idx])[0])
                emb_a, mask_a = aud_ptok.build_left_padded_inputs(embed_layer, list(range(audit_n)), soft_tokens=mu_a, device=device)
                gen_out = llm.generate(
                    inputs_embeds=emb_a,
                    attention_mask=mask_a,
                    max_new_tokens=32,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
                tail = gen_out[:, -min(32, gen_out.shape[1]) :]
                texts = tokenizer.batch_decode(tail, skip_special_tokens=True)
                n_parsed = 0
                n_rat = 0
                for tx, y_v in zip(texts, bundle.y[aud_idx].tolist()):
                    _, parsed, has_r = verify_rationale_and_answer(
                        tx, y_v, task_type="node_classification", dataset_name=args.dataset, require_rationale=False
                    )
                    if parsed is not None:
                        n_parsed += 1
                    if has_r:
                        n_rat += 1
                summary["gen_audit_parsed_rate"] = n_parsed / max(1, audit_n)
                summary["gen_audit_rationale_rate"] = n_rat / max(1, audit_n)

            return summary, val_prim, test_prim

        allowed_arms = set(args.arms) if args.arms else set(ALL_PAPER3_ARMS)
        import transformers as _tf, tokenizers as _tk
        core_lock_sha = get_core_lock_sha256()
        base_cfg = {
            "mode": "llm_gpu",
            "run_id": f"llm_gpu:{args.model_tag}:{args.dataset}:s{split_id}",
            "core_lock_sha256": core_lock_sha,
            "model_tag": args.model_tag,
            "scorer_version": "v2_aligned_pos_ids",
            "val_reload_path_version": VAL_RELOAD_PATH_VERSION,
            "attn_implementation": attn_impl,
            "device_type": device_type,
            "dtype": dtype_name,
            "basis_split_isolated": True,
            "split_mask_sha256": bundle.split_mask_sha256,
            "model_identity_sha256": model_id,
            "data_file_sha256": data_sha,
            "protocol_fingerprint": proto_fp,
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda or "none"),
            "transformers_version": getattr(_tf, "__version__", "unknown"),
            "tokenizers_version": getattr(_tk, "__version__", "unknown"),
            "truncation_stats": ptok.truncation_stats(),
            "egosep_probe_val_prim": egosep_probe_val_prim,
            "egosep_probe_test_prim": egosep_probe_test_prim,
            "precal_wall_time_sec": precal_wall_time_sec,
            "precal_peak_vram_mb": precal_peak_vram_mb,
            "group_size": args.group_size,
            "cf_group_size": args.cf_group_size,
            "eval_samples": args.eval_samples,
            "d_lat": d_lat,
            "d_tot": d_tot,
            "val_eval_cap": int(args.val_eval_cap),
            "val_eval_size": int(val_llm_idx.numel()),
            "val_total_size": int(bundle.val_idx.numel()),
            "test_size": int(bundle.test_idx.numel()),
        }

        # 1) Frozen Base
        if "frozen_base" in allowed_arms and (args.model_tag, args.dataset, split_id, "frozen_base") not in done_arms:
            t_fb0 = time.perf_counter()
            if torch.cuda.is_available() and device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            fb_sum, fb_val, _ = eval_full_arm("frozen_base", None, deterministic_z=True)
            fb_vram = (
                float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                if (torch.cuda.is_available() and device.type == "cuda")
                else 0.0
            )
            fb_cfg = {**base_cfg, "wall_time_sec": time.perf_counter() - t_fb0, "peak_vram_mb": fb_vram}
            rec_fb = record_generative_eval_to_ledger(
                args.ledger_path, args.dataset, "frozen_base", seed, split_id, fb_sum, fb_val, 0, fb_cfg
            )
            done_arms.add((args.model_tag, args.dataset, split_id, "frozen_base"))
            print(
                f"[P3][{args.model_tag}][{args.dataset} s={split_id}][frozen_base] "
                f"{rec_fb['metric_name']}={rec_fb['primary_metric']:.4f} p@1={fb_sum['pass_at_k']['pass@1']:.3f} p@8={fb_sum['pass_at_k']['pass@8']:.3f}"
            )

        # 2) CE Baseline (Teacher-Forced Rationale Scaffold + Answer -> Token Collapse)
        if "ce_baseline" in allowed_arms and (args.model_tag, args.dataset, split_id, "ce_baseline") not in done_arms:
            t_ce0 = time.perf_counter()
            if torch.cuda.is_available() and device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            ce_agent = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
            ce_agent.projector.load_state_dict(init_proj_sd)
            ce_groups = build_active_param_groups(
                {"projector": ce_agent.projector}, ["projector"], {"projector": 6e-3}
            )
            ce_params = [p for grp in ce_groups for p in grp["params"]]
            ce_tparams = sum(p.numel() for p in ce_params)
            opt_ce = torch.optim.AdamW(ce_groups, weight_decay=0.25)
            tracker_ce = BestValTracker(higher_is_better=True)

            scaf_emb = embed_layer(scaffold_ids)
            l_scaf = int(scaffold_ids.numel())

            ce_tr_seed = _arm_rng_seed(seed, "ce_baseline", 100)
            np.random.seed(ce_tr_seed % (2**32 - 1))
            gen_ce = torch.Generator(device=device).manual_seed(ce_tr_seed)
            torch.manual_seed(ce_tr_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(ce_tr_seed)
            for ep in range(1, args.ce_epochs + 1):
                ce_agent.train()
                p_tr = bundle.train_idx[torch.randperm(bundle.train_idx.numel(), generator=gen_ce, device=device)]
                if p_tr.numel() > args.max_batches * args.ce_batch_size:
                    p_tr = p_tr[: args.max_batches * args.ce_batch_size]
                for s in range(0, int(p_tr.numel()), args.ce_batch_size):
                    nb = p_tr[s : s + args.ce_batch_size]
                    n_nb = int(nb.numel())
                    opt_ce.zero_grad()
                    for ms in range(0, n_nb, 4):
                        nb_m = nb[ms : ms + 4]
                        mu_b = ce_agent.encode_params(h_fixed[nb_m])[0]
                        soft_b = ce_agent.map_to_llm_embeds(mu_b)
                        emb_p, mask_p = ptok.build_left_padded_inputs(embed_layer, nb_m, soft_tokens=soft_b, device=device)

                        ans_first = torch.tensor(
                            [ans_toks_per_class[int(y_v)][0].item() for y_v in bundle.y[nb_m].tolist()],
                            dtype=torch.long,
                            device=device,
                        )
                        ans_emb = embed_layer(ans_first).unsqueeze(1)
                        scaf_exp = scaf_emb.unsqueeze(0).expand(nb_m.numel(), l_scaf, llm_hidden)
                        seq_emb = torch.cat([emb_p, scaf_exp, ans_emb], dim=1)
                        ones_tail = torch.ones((nb_m.numel(), l_scaf + 1), dtype=mask_p.dtype, device=device)
                        seq_mask = torch.cat([mask_p, ones_tail], dim=1)
                        pos_seq = (seq_mask.long().cumsum(dim=-1) - 1).clamp_min(0)

                        t_p = int(emb_p.shape[1])
                        base_m = getattr(llm, "model", None)
                        if base_m is not None:
                            h_seq = base_m(inputs_embeds=seq_emb, attention_mask=seq_mask, position_ids=pos_seq, use_cache=False).last_hidden_state
                            pred_logits = llm.lm_head(h_seq[:, t_p - 1 : t_p + l_scaf, :]).float()
                        else:
                            out = llm(inputs_embeds=seq_emb, attention_mask=seq_mask, position_ids=pos_seq, use_cache=False)
                            pred_logits = out.logits[:, t_p - 1 : t_p + l_scaf, :].float()
                        tgt_ids = torch.cat([scaffold_ids.unsqueeze(0).expand(nb_m.numel(), l_scaf), ans_first.unsqueeze(1)], dim=1)
                        loss = F.cross_entropy(pred_logits.reshape(-1, pred_logits.shape[-1]), tgt_ids.reshape(-1)) * (
                            float(nb_m.numel()) / float(n_nb)
                        )
                        loss.backward()
                    torch.nn.utils.clip_grad_norm_(ce_params, max_norm=2.0)
                    opt_ce.step()

                if ep % 2 == 0 or ep == args.ce_epochs:
                    ce_agent.eval()
                    with torch.no_grad():
                        sm_val = ce_agent.map_to_llm_embeds(ce_agent.encode_params(h_fixed[val_llm_idx])[0])
                        v_lgs = [
                            score_llm_nodes(
                                val_llm_idx[s : min(int(val_llm_idx.numel()), s + args.eval_batch_size)],
                                sm_val[s : min(int(val_llm_idx.numel()), s + args.eval_batch_size)],
                                kv_chunk=256,
                            ).cpu()
                            for s in range(0, int(val_llm_idx.numel()), args.eval_batch_size)
                        ]
                        vm = compute_task_metrics(args.dataset, torch.cat(v_lgs, dim=0).numpy(), y_val_llm_np)["primary_metric"]
                        tracker_ce.update(ep, vm, copy.deepcopy(ce_agent.state_dict()))

            best_ce = tracker_ce.finalize()
            ce_agent.load_state_dict(best_ce.payload)
            ce_sum, ce_val, _ = eval_full_arm("ce_baseline", ce_agent, deterministic_z=True)
            ce_vram = (
                float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                if (torch.cuda.is_available() and device.type == "cuda")
                else 0.0
            )
            ce_cfg = {
                **base_cfg,
                "selected_epoch": int(best_ce.step),
                "selected_val_metric": float(best_ce.val_score),
                "wall_time_sec": time.perf_counter() - t_ce0,
                "peak_vram_mb": ce_vram,
            }
            rec_ce = record_generative_eval_to_ledger(
                args.ledger_path, args.dataset, "ce_baseline", seed, split_id, ce_sum, ce_val, ce_tparams, ce_cfg
            )
            done_arms.add((args.model_tag, args.dataset, split_id, "ce_baseline"))
            print(
                f"[P3][{args.model_tag}][{args.dataset} s={split_id}][ce_baseline] "
                f"{rec_ce['metric_name']}={rec_ce['primary_metric']:.4f} erank_r={ce_sum['erank_raw']:.2f} "
                f"disp={ce_sum['cosine_dispersion']:.3f} gap={ce_sum['spurious_reward_gap']:.3f}"
            )
            del ce_agent, opt_ce
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 3) Pure Zero-Order RLVR Arms (UnnormPPO, GSPO No-NSR, GSPO+NSR)
        rl_needed = [
            (aname, r_mode, a_mode)
            for aname, r_mode, a_mode in [
                ("unnorm_ppo", "unnormalized_ppo", "no_cf"),
                ("gspo_no_nsr", "gspo", "no_cf"),
                ("gspo_nsr", "gspo", "full"),
            ]
            if aname in allowed_arms and (args.model_tag, args.dataset, split_id, aname) not in done_arms
        ]
        for arm_name, ratio_mode, ablation_mode in rl_needed:
            t_rl0 = time.perf_counter()
            if torch.cuda.is_available() and device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            agent = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
            agent.projector.load_state_dict(init_proj_sd)
            if ratio_mode == "unnormalized_ppo":
                lr_rl = 1.8e-2
                clip_eps_arm = 0.15
            else:
                lr_rl = 2.8e-2
                clip_eps_arm = 0.12

            rl_groups = build_active_param_groups(
                {"projector": agent.projector}, ["projector"], {"projector": lr_rl}
            )
            rl_params = [p for grp in rl_groups for p in grp["params"]]
            rl_tparams = sum(p.numel() for p in rl_params)
            opt_rl = torch.optim.AdamW(rl_groups, weight_decay=1e-4)
            crit = GSPONSRLoss(
                clip_eps=clip_eps_arm,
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
            tracker_rl = BestValTracker(higher_is_better=True)

            @torch.no_grad()
            def _eval_rl_val() -> float:
                agent.eval()
                st_v = agent.map_to_llm_embeds(agent.encode_params(h_fixed[val_llm_idx])[0])
                vl = [
                    score_llm_nodes(
                        val_llm_idx[s : min(int(val_llm_idx.numel()), s + args.eval_batch_size)],
                        st_v[s : min(int(val_llm_idx.numel()), s + args.eval_batch_size)],
                        kv_chunk=256,
                    ).cpu()
                    for s in range(0, int(val_llm_idx.numel()), args.eval_batch_size)
                ]
                return compute_task_metrics(args.dataset, torch.cat(vl, dim=0).numpy(), y_val_llm_np)["primary_metric"]

            tracker_rl.update(0, _eval_rl_val(), copy.deepcopy(agent.state_dict()))

            ratio_vars: List[float] = []
            rl_tr_seed = _arm_rng_seed(seed, arm_name, 100)
            np.random.seed(rl_tr_seed % (2**32 - 1))
            gen_rl = torch.Generator(device=device).manual_seed(rl_tr_seed)
            torch.manual_seed(rl_tr_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(rl_tr_seed)
            for ep in range(1, args.rl_epochs + 1):
                agent.train()
                p_tr = bundle.train_idx[torch.randperm(bundle.train_idx.numel(), generator=gen_rl, device=device)]
                if p_tr.numel() > args.max_batches * args.rl_batch_size:
                    p_tr = p_tr[: args.max_batches * args.rl_batch_size]
                for s in range(0, int(p_tr.numel()), args.rl_batch_size):
                    nb = p_tr[s : s + args.rl_batch_size]
                    cur_b = int(nb.numel())
                    perm_b = _derange_perm(cur_b, gen_rl, device=device)

                    with torch.no_grad():
                        mu_ob, std_ob, _ = agent.encode_params(h_fixed[nb])
                        z_true = agent.projector.sample_rollouts(mu_ob, std_ob, num_samples=args.group_size)
                        z_cf = agent.projector.sample_rollouts(
                            mu_ob[perm_b], std_ob[perm_b], num_samples=args.cf_group_size
                        )
                        lp_old = agent.projector.coord_log_prob(z_true, mu_ob, std_ob)
                        cf_lp_old = agent.projector.coord_log_prob(z_cf, mu_ob[perm_b], std_ob[perm_b])

                        yb_t = bundle.y[nb].unsqueeze(1).expand(cur_b, args.group_size)
                        lg_rt = score_llm_nodes(nb, agent.map_to_llm_embeds(z_true), kv_chunk=256)
                        pr_rt = F.softmax(lg_rt / args.sample_temp, dim=-1)
                        pred_rt = torch.multinomial(pr_rt, num_samples=1).squeeze(-1).view(cur_b, args.group_size)
                        r_true = (pred_rt == yb_t).float()

                        yb_c = bundle.y[nb].unsqueeze(1).expand(cur_b, args.cf_group_size)
                        lg_rc = score_llm_nodes(nb, agent.map_to_llm_embeds(z_cf), kv_chunk=256)
                        pr_rc = F.softmax(lg_rc / args.sample_temp, dim=-1)
                        pred_rc = torch.multinomial(pr_rc, num_samples=1).squeeze(-1).view(cur_b, args.cf_group_size)
                        diff_cls = (bundle.y[nb[perm_b]] != bundle.y[nb]).unsqueeze(1).float()
                        r_cf = (pred_rc == yb_c).float() * diff_cls

                    for _ in range(args.inner_epochs):
                        mu_nb, std_nb, _ = agent.encode_params(h_fixed[nb])
                        lp_new = agent.projector.coord_log_prob(z_true, mu_nb, std_nb)
                        cf_lp_new = agent.projector.coord_log_prob(z_cf, mu_nb[perm_b], std_nb[perm_b])
                        ent = agent.projector.analytic_entropy(std_nb, normalize_by_dim=True)
                        loss, diag = crit(
                            lp_new,
                            lp_old,
                            r_true,
                            rewards_cf=r_cf,
                            cf_log_prob_new=cf_lp_new,
                            cf_log_prob_old=cf_lp_old,
                            entropy_per_dim=ent,
                        )
                        if ablation_mode == "full":
                            loss = loss + 0.02 * (mu_nb.mean(dim=0) ** 2).mean()
                        ratio_vars.append(float(diag["ratio_var"]))
                        opt_rl.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(rl_params, max_norm=1.5)
                        opt_rl.step()

                tracker_rl.update(ep, _eval_rl_val(), copy.deepcopy(agent.state_dict()))

            best_rl = tracker_rl.finalize()
            agent.load_state_dict(best_rl.payload)
            rl_sum, rl_val, _ = eval_full_arm(
                arm_name, agent, deterministic_z=False, run_gen_audit=(arm_name == "gspo_nsr" and int(split_id) == 0)
            )
            rl_vram = (
                float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                if (torch.cuda.is_available() and device.type == "cuda")
                else 0.0
            )
            arm_cfg = {
                **base_cfg,
                "ratio_mode": ratio_mode,
                "ablation_mode": ablation_mode,
                "selected_epoch": int(best_rl.step),
                "selected_val_metric": float(best_rl.val_score),
                "mean_ratio_var": float(np.mean(ratio_vars)) if ratio_vars else 0.0,
                "wall_time_sec": time.perf_counter() - t_rl0,
                "peak_vram_mb": rl_vram,
                "gen_audit_parsed_rate": rl_sum.get("gen_audit_parsed_rate"),
                "gen_audit_rationale_rate": rl_sum.get("gen_audit_rationale_rate"),
            }
            rec_rl = record_generative_eval_to_ledger(
                args.ledger_path, args.dataset, arm_name, seed, split_id, rl_sum, rl_val, rl_tparams, arm_cfg
            )
            done_arms.add((args.model_tag, args.dataset, split_id, arm_name))
            print(
                f"[P3][{args.model_tag}][{args.dataset} s={split_id}][{arm_name}] "
                f"{rec_rl['metric_name']}={rec_rl['primary_metric']:.4f} "
                f"erank_r={rl_sum['erank_raw']:.2f} disp={rl_sum['cosine_dispersion']:.3f} "
                f"gap={rl_sum['spurious_reward_gap']:.3f} p@1={rl_sum['pass_at_k']['pass@1']:.3f} p@8={rl_sum['pass_at_k']['pass@8']:.3f}"
            )
            del agent, opt_rl, crit
            if device.type == "cuda":
                torch.cuda.empty_cache()

        print(f"[P3] Completed {args.model_tag}/{args.dataset} split {split_id} in {time.perf_counter()-t_s0:.1f}s")


if __name__ == "__main__":
    main()
