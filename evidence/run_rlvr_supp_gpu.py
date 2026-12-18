"""Supplementary GPU/CPU experiment suite for Paper 3 (RLVR-Graph, IEEE TNNLS).

Supports four strictly isolated supplementary modes writing exclusively to new JSONLs:
1. ablations: EgoSepGCN probe reference, CE diagnostic audit, Coord-PPO, PSR-only,
   NSR-only, Weak-NSR, and Strong-NSR across matched splits and backbones.
2. gen_freetext: Genuine autoregressive `llm.generate()` free-text <rationale>...</rationale>
   <answer>...</answer> RLVR training and evaluation (parse rate, rationale rate, pass@k,
   spurious-reward gap, and qualitative generation samples).
3. multihop_edge: Leakage-free verifiable 2-hop bridge (`multi_hop`) and held-out
   edge explanation (`edge_explanation`) generative RLVR evaluation.
4. dim_scaling: Real-LLM latent dimension scaling D in {16, 64, 256, 1024} comparing
   unnormalized_ppo, coord_ppo, and GSPO+NSR (Proposition 3 stress test).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
import time
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

_PKG_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from core.data_loader import (  # noqa: E402
    GraphBundle,
    inspect_all_split_mask_hashes,
    inspect_split_mask_hashes,
    load_cora_planetoid_raw,
    load_local_npz,
    symmetric_norm_adj,
)
from core.encoders import EgoSepGCN, build_active_param_groups  # noqa: E402
from core.ledger import (  # noqa: E402
    append_locked_record,
    compute_data_file_sha256,
    compute_inmemory_model_identity_sha256,
    compute_model_identity_sha256,
    float_exact_key,
    get_core_lock_sha256,
    load_completed_keys_checked,
    load_jsonl_records,
    make_protocol_fingerprint,
    sanitize_jsonl_partial_tail,
)
from core.llm_scoring import (  # noqa: E402
    CandidateLabelScorer,
    PreTokenizedPrompts,
    _slice_repeat_kv_cache,
)
from core.metrics import BestValTracker, compute_task_metrics  # noqa: E402
from core.protocol import DATASET_REGISTRY, build_tag_prompt  # noqa: E402

from generative_eval import (  # noqa: E402
    evaluate_generative_policy,
    record_generative_eval_to_ledger,
    verify_rationale_and_answer,
)
from gspo_nsr_loss import GSPONSRLoss  # noqa: E402
from run_rlvr_gpu import (  # noqa: E402
    LatentSoftTokenAgent,
    _build_node_prompts,
    _derange_perm,
)
from stochastic_projector import (  # noqa: E402
    compute_token_diagnostics,
    ensure_core_lock,
)

ensure_core_lock()

_END_ANSWER_RE = re.compile(r"</answer>", re.IGNORECASE)
_HAS_RATIONALE_CLOSE_RE = re.compile(r"</rationale>", re.IGNORECASE)
_HAS_RATIONALE_OPEN_RE = re.compile(r"<rationale>", re.IGNORECASE)
_RATIONALE_TAG_RE = re.compile(r"<rationale>\s*(.*?)\s*</rationale>", re.IGNORECASE | re.DOTALL)


def load_graph_bundle(
    data_path: str, dataset: str, split_id: int, device: torch.device
) -> GraphBundle:
    """Load Planetoid raw Cora directory or registered .npz graph bundle."""
    if dataset == "cora" and os.path.isdir(data_path):
        return load_cora_planetoid_raw(
            data_path, seed=int(split_id), add_self_loops=False, device=device
        )
    return load_local_npz(
        data_path, dataset, split_id=int(split_id), add_self_loops=False, device=device
    )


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


def _supp_arm_seed(split_seed: int, arm_name: str, offset: int) -> int:
    arm_code = zlib.crc32(arm_name.encode("utf-8")) % 10000
    return int((int(split_seed) * 100003 + arm_code * 97 + int(offset)) & 0x7FFFFFFF)


def _reset_supp_arm_rng(
    split_seed: int, arm_name: str, offset: int, device: torch.device
) -> torch.Generator:
    """Reset NumPy, PyTorch CPU/CUDA, and per-arm Generator RNGs independently of arm execution order."""
    s = _supp_arm_seed(split_seed, arm_name, offset)
    np.random.seed(s % (2**32 - 1))
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    return torch.Generator(device=device).manual_seed(s)


def _supp_runtime_provenance(
    mode: str, model_tag: str, dataset: str, split_id: int
) -> Dict[str, Any]:
    import tokenizers as _tk
    import transformers as _tf

    return {
        "run_id": f"{mode}:{model_tag}:{dataset}:s{int(split_id)}",
        "core_lock_sha256": get_core_lock_sha256(),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda or "none"),
        "transformers_version": getattr(_tf, "__version__", "unknown"),
        "tokenizers_version": getattr(_tk, "__version__", "unknown"),
    }


def _build_supp_fp(
    mode: str,
    args: argparse.Namespace,
    attn_impl: str = "eager",
    model_identity_sha256: str = "",
    data_file_sha256: str = "",
    device_type: str = "cuda",
    dtype_name: str = "bfloat16",
) -> str:
    fields: Dict[str, Any] = {
        "mode": mode,
        "scorer_version": "v2_aligned_pos_ids",
        "attn_implementation": str(attn_impl),
        "device_type": str(device_type),
        "dtype": str(dtype_name),
        "max_prompt_len": int(args.max_prompt_len),
        "ce_batch_size": int(args.ce_batch_size),
        "rl_batch_size": int(args.rl_batch_size),
        "eval_batch_size": int(args.eval_batch_size),
        "kv_chunk_rows": int(args.kv_chunk_rows),
        "group_size": int(args.group_size),
        "cf_group_size": int(args.cf_group_size),
        "eval_samples": int(args.eval_samples),
        "val_eval_cap": int(args.val_eval_cap),
        "passk_eval_cap": int(args.passk_eval_cap),
        "ce_epochs": int(args.ce_epochs),
        "rl_epochs": int(args.rl_epochs),
        "inner_epochs": int(args.inner_epochs),
        "max_batches": int(args.max_batches),
        "sample_temp": float_exact_key(args.sample_temp),
        "cal_steps": int(args.cal_steps),
        "basis_split_isolated": True,
        "model_identity_sha256": str(model_identity_sha256),
        "data_file_sha256": str(data_file_sha256),
    }
    if mode == "supp_dim_scaling":
        fields["max_d"] = max(int(d) for d in args.dims)
    return make_protocol_fingerprint(fields)


def _build_gen_freetext_fp(
    args: argparse.Namespace,
    attn_impl: str = "eager",
    model_identity_sha256: str = "",
    data_file_sha256: str = "",
    device_type: str = "cuda",
    dtype_name: str = "bfloat16",
) -> str:
    return make_protocol_fingerprint(
        {
            "mode": "supp_gen_freetext",
            "attn_implementation": str(attn_impl),
            "device_type": str(device_type),
            "dtype": str(dtype_name),
            "max_prompt_len": int(args.max_prompt_len),
            "ce_epochs": int(args.ce_epochs),
            "ce_batch_size": int(args.ce_batch_size),
            "rl_epochs": int(args.rl_epochs),
            "rl_batch_size": int(args.rl_batch_size),
            "inner_epochs": int(args.inner_epochs),
            "group_size": int(args.group_size),
            "cf_group_size": int(args.cf_group_size),
            "max_batches": int(args.max_batches),
            "eval_batch_size": int(args.eval_batch_size),
            "kv_chunk_rows": int(args.kv_chunk_rows),
            "gen_eval_cap": int(args.gen_eval_cap),
            "gen_samples": int(args.gen_samples),
            "gen_max_new_tokens": int(args.gen_max_new_tokens),
            "gen_temp": float_exact_key(args.gen_temp),
            "gen_chunk_size": int(args.gen_chunk_size),
            "model_identity_sha256": str(model_identity_sha256),
            "data_file_sha256": str(data_file_sha256),
        }
    )


def _build_multihop_edge_fp(
    ttype: str,
    args: argparse.Namespace,
    attn_impl: str = "eager",
    model_identity_sha256: str = "",
    data_file_sha256: str = "",
    device_type: str = "cuda",
    dtype_name: str = "bfloat16",
) -> str:
    return make_protocol_fingerprint(
        {
            "mode": "supp_multihop_edge",
            "task_type": str(ttype),
            "attn_implementation": str(attn_impl),
            "device_type": str(device_type),
            "dtype": str(dtype_name),
            "max_prompt_len": int(args.max_prompt_len),
            "pair_train_size": int(args.pair_train_size),
            "pair_val_size": int(args.pair_val_size),
            "pair_test_size": int(args.pair_test_size),
            "ce_epochs": int(args.ce_epochs),
            "ce_batch_size": int(args.ce_batch_size),
            "rl_epochs": int(args.rl_epochs),
            "rl_batch_size": int(args.rl_batch_size),
            "inner_epochs": int(args.inner_epochs),
            "group_size": int(args.group_size),
            "cf_group_size": int(args.cf_group_size),
            "max_batches": int(args.max_batches),
            "eval_batch_size": int(args.eval_batch_size),
            "kv_chunk_rows": int(args.kv_chunk_rows),
            "gen_samples": int(args.gen_samples),
            "gen_max_new_tokens": int(args.gen_max_new_tokens),
            "gen_temp": float_exact_key(args.gen_temp),
            "gen_chunk_size": int(args.gen_chunk_size),
            "model_identity_sha256": str(model_identity_sha256),
            "data_file_sha256": str(data_file_sha256),
        }
    )


def _resolve_supp_identities(
    args: argparse.Namespace, extra_overrides: Dict[str, Any]
) -> Tuple[str, str, Dict[int, str], Dict[int, str], str]:
    """Resolve (model_id, data_sha, split_hashes, all_split_hashes, expected_attn_impl) before loading heavy LLMs."""
    llm_ov = extra_overrides.get("llm")
    if llm_ov is not None:
        model_id = compute_inmemory_model_identity_sha256(llm_ov)
        attn_exp = str(getattr(getattr(llm_ov, "config", None), "_attn_implementation", "eager") or "eager")
        if attn_exp != "eager":
            raise RuntimeError(f"Expected eager attention backend, got {attn_exp!r}")
    else:
        model_id = compute_model_identity_sha256(args.model_path)
        attn_exp = "eager"

    if "bundle_fn" in extra_overrides:
        split_hashes: Dict[int, str] = {}
        sig_parts: List[str] = []
        for sid in args.split_ids:
            isid = int(sid)
            b = extra_overrides["bundle_fn"](isid)
            split_hashes[isid] = str(b.split_mask_sha256)
            sig_parts.append(f"{isid}:{b.split_mask_sha256}:{tuple(b.x.shape)}:{int(b.y.sum().item())}")
        all_split_hashes = dict(split_hashes)
        data_sha = str(
            extra_overrides.get("data_sha256")
            or hashlib.sha256("|".join(sig_parts).encode("utf-8")).hexdigest()
        )
    else:
        data_sha = compute_data_file_sha256(args.data_path, args.dataset)
        split_hashes = inspect_split_mask_hashes(args.data_path, args.dataset, args.split_ids)
        all_split_hashes = inspect_all_split_mask_hashes(args.data_path, args.dataset, args.split_ids)
    return model_id, data_sha, split_hashes, all_split_hashes, attn_exp


def _load_done_keys(
    ledger_path: Optional[str],
    expected_fp: Optional[str] = None,
    *,
    target_cohorts: Optional[set] = None,
    expected_model_sha: str = "",
    expected_data_sha: str = "",
    expected_split_hashes: Optional[Dict[int, str]] = None,
    expected_dataset: Optional[str] = None,
    default_mode: str = "supp_ablations",
    all_split_hashes: Optional[Dict[int, str]] = None,
) -> set:
    """Track completed (model_tag, dataset, split_id, arm) keys for resume-safety."""
    if target_cohorts is not None and expected_fp is not None:
        checked = load_completed_keys_checked(
            ledger_path=ledger_path,
            target_cohorts=target_cohorts,
            expected_fp=expected_fp,
            expected_model_sha=expected_model_sha,
            expected_data_sha=expected_data_sha,
            expected_split_hashes=expected_split_hashes or {},
            expected_dataset=expected_dataset,
            default_mode=default_mode,
            all_split_hashes=all_split_hashes,
        )
        return {(m, d, s, a) for (_, m, d, s, a) in checked}
    raise ValueError("target_cohorts and expected_fp are required for resume safety")


def _prepare_tokenizer_and_llm(
    model_path: str,
    device: torch.device,
    tokenizer_override: Any = None,
    llm_override: Any = None,
) -> Tuple[Any, nn.Module, int, nn.Module, float]:
    """Load frozen causal LM + left-padded tokenizer or reuse injected test doubles."""
    if tokenizer_override is not None and llm_override is not None:
        tokenizer = tokenizer_override
        llm = llm_override.to(device)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        llm = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            attn_implementation="eager",
        ).to(device)

    attn_impl = str(getattr(getattr(llm, "config", None), "_attn_implementation", "eager") or "eager")
    if attn_impl != "eager":
        raise RuntimeError(f"Expected eager attention backend, got {attn_impl!r}")

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.pad_token_id = 0

    for p in llm.parameters():
        p.requires_grad_(False)
    llm.eval()

    llm_hidden = int(llm.config.hidden_size)
    embed_layer = llm.get_input_embeddings()
    embed_rms = float(
        embed_layer.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-3).item()
    )
    return tokenizer, llm, llm_hidden, embed_layer, embed_rms


class ManifoldSoftTokenAgent(LatentSoftTokenAgent):
    """Manifold-anchored soft-token agent preserving vocabulary embedding geometry."""

    def map_to_llm_embeds(self, z: torch.Tensor) -> torch.Tensor:
        zf = z.reshape(-1, self.token_dim)
        w = F.softmax(zf, dim=-1)
        return torch.einsum("nd,dmk->nmk", w, self.basis_bank)


def _build_vocab_manifold_basis_bank(
    tokenizer: Any,
    embed_layer: nn.Module,
    class_names: Sequence[str],
    d_lat: int,
    device: torch.device,
    phrase_tokens: int = 8,
    is_pair_task: bool = False,
) -> torch.Tensor:
    """Build [d_lat, phrase_tokens, llm_hidden] basis purely from real vocabulary embeddings."""
    if is_pair_task:
        phrases = [
            " Graph topology indicates no link: no.",
            " Graph topology indicates valid link: yes.",
        ]
    else:
        phrases = [f" Graph evidence suggests {cname}." for cname in class_names]

    neutral_pool = [
        " Local neighborhood structure carries context.",
        " Node attributes provide structural evidence.",
        " Graph connectivity signals are informative.",
        " Structural features guide this prediction.",
    ]
    n_extra = max(0, int(d_lat) - len(phrases))
    for i in range(n_extra):
        phrases.append(neutral_pool[i % len(neutral_pool)])
    phrases = phrases[: int(d_lat)]

    fill_cands = (
        tokenizer.encode(" ", add_special_tokens=False)
        or tokenizer.encode(".", add_special_tokens=False)
        or [tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0]
    )
    fill_id = int(fill_cands[0])

    rows: List[List[int]] = []
    for ph in phrases:
        ids = [int(t) for t in tokenizer.encode(ph, add_special_tokens=False)]
        if len(ids) >= phrase_tokens:
            ids = ids[:phrase_tokens]
        else:
            ids = ids + [fill_id] * (phrase_tokens - len(ids))
        rows.append(ids)
    ids_t = torch.tensor(rows, dtype=torch.long, device=device)
    with torch.no_grad():
        return embed_layer(ids_t).detach().float()


class NoLeadingSpaceLabelScorer(CandidateLabelScorer):
    """Exact prefix-deduplicated multi-token scorer without prepending a leading space."""

    def __init__(
        self,
        tokenizer: Any,
        class_names: Sequence[str],
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(tokenizer=tokenizer, class_names=class_names, device=device)
        dev = device if device is not None else torch.device("cpu")
        class_seqs: List[List[int]] = []
        for cname in self.class_names:
            seq = list(tokenizer.encode(cname, add_special_tokens=False))
            if not seq:
                seq = list(tokenizer.encode(" " + cname, add_special_tokens=False))
            if not seq:
                raise ValueError(f"Empty token sequence for label '{cname}'")
            class_seqs.append([int(t) for t in seq])

        self.class_seqs = class_seqs
        self.class_lengths = [len(s) for s in class_seqs]
        self.first_token_ids = [s[0] for s in class_seqs]

        proper_prefs = {tuple(s[:-1]) for s in class_seqs if len(s) > 1}
        kept_paths: List[Tuple[int, ...]] = []
        for pref in sorted(proper_prefs, key=lambda x: (-len(x), x)):
            if not any(k[: len(pref)] == pref for k in kept_paths):
                kept_paths.append(pref)
        self.kept_paths = kept_paths
        self.num_prefix_paths = len(kept_paths)
        self.max_prefix_len = max((len(p) for p in kept_paths), default=0)

        if self.num_prefix_paths > 0:
            p_ids = torch.full(
                (self.num_prefix_paths, self.max_prefix_len),
                self.pad_id,
                dtype=torch.long,
                device=dev,
            )
            p_mask = torch.zeros(
                (self.num_prefix_paths, self.max_prefix_len), dtype=torch.long, device=dev
            )
            for m, path in enumerate(kept_paths):
                p_ids[m, : len(path)] = torch.tensor(path, dtype=torch.long, device=dev)
                p_mask[m, : len(path)] = 1
            self.prefix_ids = p_ids
            self.prefix_mask = p_mask
        else:
            self.prefix_ids = torch.empty((0, 0), dtype=torch.long, device=dev)
            self.prefix_mask = torch.empty((0, 0), dtype=torch.long, device=dev)

        gather_specs: List[Tuple[int, int, int, int]] = []
        for c_idx, seq in enumerate(class_seqs):
            for t in range(1, len(seq)):
                sub_pref = tuple(seq[:t])
                matched_path = -1
                for m, path in enumerate(kept_paths):
                    if path[:t] == sub_pref:
                        matched_path = m
                        break
                if matched_path < 0:
                    raise RuntimeError(f"Prefix alignment error for {self.class_names[c_idx]}")
                gather_specs.append((c_idx, matched_path, t - 1, seq[t]))
        self.gather_specs = gather_specs
        self.first_ids_t = torch.tensor(self.first_token_ids, dtype=torch.long, device=dev)
        self.lengths_t = torch.tensor(self.class_lengths, dtype=torch.float32, device=dev).unsqueeze(0)
        if gather_specs:
            self.g_cls = torch.tensor([g[0] for g in gather_specs], dtype=torch.long, device=dev)
            self.g_path = torch.tensor([g[1] for g in gather_specs], dtype=torch.long, device=dev)
            self.g_pos = torch.tensor([g[2] for g in gather_specs], dtype=torch.long, device=dev)
            self.g_tok = torch.tensor([g[3] for g in gather_specs], dtype=torch.long, device=dev)
        else:
            empty = torch.empty((0,), dtype=torch.long, device=dev)
            self.g_cls = empty
            self.g_path = empty
            self.g_pos = empty
            self.g_tok = empty


def _calibrate_basis_bank(
    llm: nn.Module,
    embed_layer: nn.Module,
    embed_rms: float,
    llm_hidden: int,
    num_classes: int,
    ptok_cal: PreTokenizedPrompts,
    anchor_nodes: torch.Tensor,
    scorer: CandidateLabelScorer,
    d_lat: int,
    device: torch.device,
    suffix_ids_list: Optional[List[torch.Tensor]] = None,
    cal_steps: int = 35,
    fmt_loss_weight: float = 0.25,
    cal_seed: int = 2026,
) -> torch.Tensor:
    """Calibrate zero-label prototype basis phrases over frozen LLM weights."""
    torch.manual_seed(int(cal_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cal_seed))
    g_cal = torch.Generator(device=device).manual_seed(int(cal_seed))
    p_proto = nn.Parameter(torch.randn(num_classes, 4, llm_hidden, generator=g_cal, device=device) * 0.02)
    opt_pr = torch.optim.AdamW([p_proto], lr=2e-2)
    proto_bs = max(12, min(32, max(num_classes * 2, 16)))

    def _suffix_ce(
        e_base: torch.Tensor, m_base: torch.Tensor, suf_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        suf_emb = embed_layer(suf_ids).unsqueeze(0).expand(e_base.shape[0], -1, -1)
        suf_mask = torch.ones((e_base.shape[0], int(suf_ids.numel())), dtype=m_base.dtype, device=device)
        e_cat = torch.cat([e_base, suf_emb], dim=1)
        m_cat = torch.cat([m_base, suf_mask], dim=1)
        k_s = int(suf_ids.numel())
        fmt_emb = torch.cat([e_base, suf_emb[:, : k_s - 1, :]], dim=1) if k_s > 1 else e_base
        fmt_mask = torch.cat([m_base, suf_mask[:, : k_s - 1]], dim=1) if k_s > 1 else m_base
        fmt_pos = (fmt_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        base_m = getattr(llm, "model", None)
        if base_m is not None:
            h_f = base_m(inputs_embeds=fmt_emb, attention_mask=fmt_mask, position_ids=fmt_pos, use_cache=False).last_hidden_state
            lg_f = llm.lm_head(h_f[:, -k_s:, :]).float()
        else:
            lg_f = llm(inputs_embeds=fmt_emb, attention_mask=fmt_mask, position_ids=fmt_pos, use_cache=False).logits[:, -k_s:, :].float()
        tgt_f = suf_ids.unsqueeze(0).expand(e_base.shape[0], k_s)
        ce = F.cross_entropy(lg_f.reshape(-1, lg_f.shape[-1]), tgt_f.reshape(-1))
        return ce, e_cat, m_cat

    for step_idx in range(cal_steps):
        nb_a = anchor_nodes[
            torch.randint(0, int(anchor_nodes.numel()), (proto_bs,), generator=g_cal, device=device)
        ]
        yc_all = torch.arange(nb_a.numel(), device=device) % num_classes
        opt_pr.zero_grad()
        for ms in range(0, int(nb_a.numel()), 2):
            nb_m = nb_a[ms : ms + 2]
            yc_m = yc_all[ms : ms + 2]
            suf_ids = suffix_ids_list[step_idx % len(suffix_ids_list)] if suffix_ids_list else None

            st_m = F.layer_norm(p_proto[yc_m], (llm_hidden,)) * embed_rms
            e_m_base, m_m_base = ptok_cal.build_left_padded_inputs(
                embed_layer, nb_m, soft_tokens=st_m, device=device
            )
            e_m, m_m = e_m_base, m_m_base
            loss_fmt = torch.zeros((), device=device, dtype=torch.float32)
            if suf_ids is not None:
                ce_suf, e_m, m_m = _suffix_ce(e_m_base, m_m_base, suf_ids)
                if fmt_loss_weight > 0.0:
                    loss_fmt = float(fmt_loss_weight) * ce_suf
            sc_m, _ = scorer.score_batch(llm, e_m, m_m, kv_chunk_rows=16, need_hidden=False)
            loss_m = (F.cross_entropy(sc_m, yc_m) + loss_fmt) * (
                float(nb_m.numel()) / float(nb_a.numel())
            )
            loss_m.backward()
        opt_pr.step()

    proto_bank = (F.layer_norm(p_proto.detach(), (llm_hidden,)) * embed_rms).detach()
    n_extra = max(0, int(d_lat) - num_classes)
    if n_extra == 0:
        return proto_bank[:d_lat]

    extra_scale = 0.20 if suffix_ids_list else 0.35
    g_b = g_cal
    extra_b = (
        F.normalize(
            torch.randn(n_extra, 4, llm_hidden, generator=g_b, device=device), dim=-1
        )
        * embed_rms
        * extra_scale
    )
    return torch.cat([proto_bank, extra_b], dim=0).detach()


def _train_egosep_encoder(
    bundle: GraphBundle,
    num_classes: int,
    dataset: str,
    device: torch.device,
) -> Tuple[torch.Tensor, np.ndarray, float, float, int]:
    """Train EgoSepGCN strictly on train_idx and return frozen h_fixed + probe ref metrics."""
    y_val_np = bundle.y[bundle.val_idx].detach().cpu().numpy()
    y_test_np = bundle.y[bundle.test_idx].detach().cpu().numpy()

    enc_gnn = EgoSepGCN(int(bundle.x.shape[1]), hidden_dim=64, num_layers=2, dropout=0.1).to(
        device
    )
    probe_cls = nn.Linear(64, num_classes).to(device)
    tparams = sum(p.numel() for p in enc_gnn.parameters()) + sum(
        p.numel() for p in probe_cls.parameters()
    )
    opt_enc = torch.optim.AdamW(
        list(enc_gnn.parameters()) + list(probe_cls.parameters()),
        lr=1e-2,
        weight_decay=5e-4,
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
                logits_all = probe_cls(enc_gnn(bundle.x, bundle.adj_norm))
                pv = logits_all[bundle.val_idx].detach().cpu().numpy()
            pm = compute_task_metrics(dataset, pv, y_val_np)["primary_metric"]
            tr_enc.update(
                st_e,
                pm,
                (copy.deepcopy(enc_gnn.state_dict()), copy.deepcopy(probe_cls.state_dict())),
            )

    best_ep = tr_enc.finalize()
    enc_sd, probe_sd = best_ep.payload
    enc_gnn.load_state_dict(enc_sd)
    probe_cls.load_state_dict(probe_sd)
    enc_gnn.eval()
    probe_cls.eval()
    for p in enc_gnn.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        h_fixed = enc_gnn(bundle.x, bundle.adj_norm).detach()
        test_lg_np = probe_cls(h_fixed[bundle.test_idx]).detach().cpu().numpy()
    test_prim = compute_task_metrics(dataset, test_lg_np, y_test_np)["primary_metric"]
    return h_fixed, test_lg_np, float(best_ep.val_score), float(test_prim), int(tparams)


def _batched_score_nodes(
    llm: nn.Module,
    embed_layer: nn.Module,
    scorer: CandidateLabelScorer,
    ptok: PreTokenizedPrompts,
    node_idx: torch.Tensor,
    soft_tokens: Optional[torch.Tensor],
    eval_batch_size: int,
    device: torch.device,
    kv_chunk: int = 512,
) -> torch.Tensor:
    """Chunked batched scoring through frozen LLM + CandidateLabelScorer."""
    max_rows = max(8, int(eval_batch_size))
    kv_eff = max(16, int(kv_chunk))
    if soft_tokens is None:
        total_n = int(node_idx.numel())
        parts = []
        for s_i in range(0, total_n, max_rows):
            nb_i = node_idx[s_i : s_i + max_rows]
            emb, mask = ptok.build_left_padded_inputs(
                embed_layer, nb_i, soft_tokens=None, device=device
            )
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


def _train_ce_arm(
    llm: nn.Module,
    embed_layer: nn.Module,
    embed_rms: float,
    llm_hidden: int,
    scorer: CandidateLabelScorer,
    ptok: PreTokenizedPrompts,
    h_fixed: torch.Tensor,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    y_all: torch.Tensor,
    dataset_for_metric: Optional[str],
    basis_bank: torch.Tensor,
    init_proj_sd: Dict[str, Any],
    scaffold_ids: torch.Tensor,
    first_tok_per_class: List[int],
    ce_epochs: int,
    ce_batch_size: int,
    eval_batch_size: int,
    max_batches: int,
    gen: torch.Generator,
    device: torch.device,
    val_logits_fn: Optional[Any] = None,
    kv_chunk_rows: int = 512,
    post_ans_ids: Optional[torch.Tensor] = None,
    agent_cls: Any = LatentSoftTokenAgent,
) -> Tuple[LatentSoftTokenAgent, int, float]:
    """Train deterministic teacher-forced cross-entropy baseline (Theorem 1 collapse)."""
    ce_agent = agent_cls(
        basis_bank, embed_rms=embed_rms, in_dim=int(h_fixed.shape[1])
    ).to(device)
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
    post_emb = embed_layer(post_ans_ids) if post_ans_ids is not None else None
    l_post = int(post_ans_ids.numel()) if post_ans_ids is not None else 0
    y_val_np = y_all[val_idx].detach().cpu().numpy()

    for ep in range(1, ce_epochs + 1):
        ce_agent.train()
        p_tr = train_idx[torch.randperm(train_idx.numel(), generator=gen, device=device)]
        if p_tr.numel() > max_batches * ce_batch_size:
            p_tr = p_tr[: max_batches * ce_batch_size]
        for s in range(0, int(p_tr.numel()), ce_batch_size):
            nb = p_tr[s : s + ce_batch_size]
            n_nb = int(nb.numel())
            opt_ce.zero_grad()
            for ms in range(0, n_nb, 4):
                nb_m = nb[ms : ms + 4]
                mu_b = ce_agent.encode_params(h_fixed[nb_m])[0]
                soft_b = ce_agent.map_to_llm_embeds(mu_b)
                emb_p, mask_p = ptok.build_left_padded_inputs(
                    embed_layer, nb_m, soft_tokens=soft_b, device=device
                )

                ans_first = torch.tensor(
                    [first_tok_per_class[int(yv)] for yv in y_all[nb_m].tolist()],
                    dtype=torch.long,
                    device=device,
                )
                ans_emb = embed_layer(ans_first).unsqueeze(1)
                scaf_exp = scaf_emb.unsqueeze(0).expand(nb_m.numel(), l_scaf, llm_hidden)
                if post_emb is not None and post_ans_ids is not None:
                    post_exp = post_emb.unsqueeze(0).expand(nb_m.numel(), l_post, llm_hidden)
                    seq_emb = torch.cat([emb_p, scaf_exp, ans_emb, post_exp], dim=1)
                    ones_tail = torch.ones(
                        (nb_m.numel(), l_scaf + 1 + l_post), dtype=mask_p.dtype, device=device
                    )
                    tgt_ids = torch.cat(
                        [
                            scaffold_ids.unsqueeze(0).expand(nb_m.numel(), l_scaf),
                            ans_first.unsqueeze(1),
                            post_ans_ids.unsqueeze(0).expand(nb_m.numel(), l_post),
                        ],
                        dim=1,
                    )
                else:
                    seq_emb = torch.cat([emb_p, scaf_exp, ans_emb], dim=1)
                    ones_tail = torch.ones(
                        (nb_m.numel(), l_scaf + 1), dtype=mask_p.dtype, device=device
                    )
                    tgt_ids = torch.cat(
                        [
                            scaffold_ids.unsqueeze(0).expand(nb_m.numel(), l_scaf),
                            ans_first.unsqueeze(1),
                        ],
                        dim=1,
                    )
                seq_mask = torch.cat([mask_p, ones_tail], dim=1)
                pos_seq = (seq_mask.long().cumsum(dim=-1) - 1).clamp_min(0)

                t_p = int(emb_p.shape[1])
                t_pred_end = t_p + l_scaf + l_post
                base_m = getattr(llm, "model", None)
                if base_m is not None:
                    h_seq = base_m(
                        inputs_embeds=seq_emb, attention_mask=seq_mask, position_ids=pos_seq, use_cache=False
                    ).last_hidden_state
                    pred_logits = llm.lm_head(h_seq[:, t_p - 1 : t_pred_end, :]).float()
                else:
                    out = llm(inputs_embeds=seq_emb, attention_mask=seq_mask, position_ids=pos_seq, use_cache=False)
                    pred_logits = out.logits[:, t_p - 1 : t_pred_end, :].float()
                loss = F.cross_entropy(
                    pred_logits.reshape(-1, pred_logits.shape[-1]), tgt_ids.reshape(-1)
                ) * (float(nb_m.numel()) / float(n_nb))
                loss.backward()
            torch.nn.utils.clip_grad_norm_(ce_params, max_norm=2.0)
            opt_ce.step()

        if ep % 2 == 0 or ep == ce_epochs:
            ce_agent.eval()
            with torch.no_grad():
                if val_logits_fn is not None:
                    vm = float(val_logits_fn(ce_agent))
                elif dataset_for_metric is not None:
                    sm_val = ce_agent.map_to_llm_embeds(ce_agent.encode_params(h_fixed[val_idx])[0])
                    vl = _batched_score_nodes(
                        llm,
                        embed_layer,
                        scorer,
                        ptok,
                        val_idx,
                        sm_val,
                        eval_batch_size,
                        device,
                        kv_chunk=kv_chunk_rows,
                    )
                    vm = compute_task_metrics(dataset_for_metric, vl.cpu().numpy(), y_val_np)[
                        "primary_metric"
                    ]
                else:
                    raise ValueError("Either val_logits_fn or dataset_for_metric must be set")
                tracker_ce.update(ep, vm, copy.deepcopy(ce_agent.state_dict()))

    best = tracker_ce.finalize()
    ce_agent.load_state_dict(best.payload)
    ce_agent.eval()
    ce_agent._selected_epoch = int(best.step)
    return ce_agent, ce_tparams, float(best.val_score)


def _train_rl_scorer_arm(
    llm: nn.Module,
    embed_layer: nn.Module,
    embed_rms: float,
    scorer: CandidateLabelScorer,
    ptok: PreTokenizedPrompts,
    h_fixed: torch.Tensor,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    y_all: torch.Tensor,
    dataset: str,
    basis_bank: torch.Tensor,
    init_proj_sd: Dict[str, Any],
    spec_cfg: Dict[str, Any],
    rl_epochs: int,
    rl_batch_size: int,
    eval_batch_size: int,
    group_size: int,
    cf_group_size: int,
    max_batches: int,
    inner_epochs: int,
    sample_temp: float,
    gen: torch.Generator,
    device: torch.device,
    kv_chunk_rows: int = 512,
) -> Tuple[LatentSoftTokenAgent, int, Dict[str, float]]:
    """Train one RLVR arm via CandidateLabelScorer rollouts (ablations & dim_scaling)."""
    agent = LatentSoftTokenAgent(
        basis_bank, embed_rms=embed_rms, in_dim=int(h_fixed.shape[1])
    ).to(device)
    if (
        init_proj_sd is not None
        and agent.projector.mu_head.bias.shape == init_proj_sd["mu_head.bias"].shape
    ):
        agent.projector.load_state_dict(init_proj_sd)

    lr_rl = float(spec_cfg["lr"])
    rl_groups = build_active_param_groups(
        {"projector": agent.projector}, ["projector"], {"projector": lr_rl}
    )
    rl_params = [p for grp in rl_groups for p in grp["params"]]
    rl_tparams = sum(p.numel() for p in rl_params)
    opt_rl = torch.optim.AdamW(rl_groups, weight_decay=1e-4)

    crit = GSPONSRLoss(
        clip_eps=float(spec_cfg.get("clip_eps", 0.12)),
        eta_cf=float(spec_cfg.get("eta_cf", 1.0)),
        cf_baseline_mix=float(spec_cfg.get("cf_baseline_mix", 0.65)),
        lambda_psr=float(spec_cfg.get("lambda_psr", 1.0)),
        lambda_nsr=float(spec_cfg.get("lambda_nsr", 1.1)),
        lambda_cf_repel=float(spec_cfg.get("lambda_cf_repel", 0.45)),
        wrong_nsr_floor=float(spec_cfg.get("wrong_nsr_floor", 0.08)),
        entropy_floor=0.25,
        entropy_coef=0.03,
        ratio_mode=str(spec_cfg["ratio_mode"]),
        ablation_mode=str(spec_cfg["ablation_mode"]),
        verify_lock=False,
    )

    y_val_np = y_all[val_idx].detach().cpu().numpy()
    tracker = BestValTracker(higher_is_better=True)

    @torch.no_grad()
    def _eval_val() -> float:
        agent.eval()
        st_v = agent.map_to_llm_embeds(agent.encode_params(h_fixed[val_idx])[0])
        vl = _batched_score_nodes(
            llm,
            embed_layer,
            scorer,
            ptok,
            val_idx,
            st_v,
            eval_batch_size,
            device,
            kv_chunk=kv_chunk_rows,
        )
        return float(
            compute_task_metrics(dataset, vl.cpu().numpy(), y_val_np)["primary_metric"]
        )

    tracker.update(0, _eval_val(), copy.deepcopy(agent.state_dict()))

    ratio_vars: List[float] = []
    ratio_maxs: List[float] = []
    clip_fracs: List[float] = []
    ent_dims: List[float] = []
    raw_log_std_list: List[float] = []
    ablation_mode = str(spec_cfg["ablation_mode"])
    center_reg = float(spec_cfg.get("center_reg", 0.02 if ablation_mode != "psr_only" else 0.0))

    for ep in range(1, rl_epochs + 1):
        agent.train()
        p_tr = train_idx[torch.randperm(train_idx.numel(), generator=gen, device=device)]
        if p_tr.numel() > max_batches * rl_batch_size:
            p_tr = p_tr[: max_batches * rl_batch_size]
        for s in range(0, int(p_tr.numel()), rl_batch_size):
            nb = p_tr[s : s + rl_batch_size]
            cur_b = int(nb.numel())
            perm_b = _derange_perm(cur_b, gen, device=device)

            with torch.no_grad():
                mu_ob, std_ob, _ = agent.encode_params(h_fixed[nb])
                z_true = agent.projector.sample_rollouts(mu_ob, std_ob, num_samples=group_size)
                z_cf = agent.projector.sample_rollouts(
                    mu_ob[perm_b], std_ob[perm_b], num_samples=cf_group_size
                )
                lp_old = agent.projector.coord_log_prob(z_true, mu_ob, std_ob)
                cf_lp_old = agent.projector.coord_log_prob(z_cf, mu_ob[perm_b], std_ob[perm_b])

                yb_t = y_all[nb].unsqueeze(1).expand(cur_b, group_size)
                lg_rt = _batched_score_nodes(
                    llm,
                    embed_layer,
                    scorer,
                    ptok,
                    nb,
                    agent.map_to_llm_embeds(z_true),
                    eval_batch_size,
                    device,
                    kv_chunk=kv_chunk_rows,
                )
                pr_rt = F.softmax(lg_rt / sample_temp, dim=-1)
                pred_rt = (
                    torch.multinomial(pr_rt, num_samples=1)
                    .squeeze(-1)
                    .view(cur_b, group_size)
                )
                r_true = (pred_rt == yb_t).float()

                yb_c = y_all[nb].unsqueeze(1).expand(cur_b, cf_group_size)
                lg_rc = _batched_score_nodes(
                    llm,
                    embed_layer,
                    scorer,
                    ptok,
                    nb,
                    agent.map_to_llm_embeds(z_cf),
                    eval_batch_size,
                    device,
                    kv_chunk=kv_chunk_rows,
                )
                pr_rc = F.softmax(lg_rc / sample_temp, dim=-1)
                pred_rc = (
                    torch.multinomial(pr_rc, num_samples=1)
                    .squeeze(-1)
                    .view(cur_b, cf_group_size)
                )
                diff_cls = (y_all[nb[perm_b]] != y_all[nb]).unsqueeze(1).float()
                r_cf = (pred_rc == yb_c).float() * diff_cls

            for _ in range(inner_epochs):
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
                if center_reg > 0.0:
                    loss = loss + center_reg * (mu_nb.mean(dim=0) ** 2).mean()
                with torch.no_grad():
                    raw_diff = (lp_new.sum(dim=(-2, -1)) - lp_old.sum(dim=(-2, -1))).float()
                    raw_log_std_list.append(
                        float(raw_diff.std(unbiased=False).item())
                        if raw_diff.numel() > 1
                        else 0.0
                    )
                ratio_vars.append(float(diag["ratio_var"]))
                ratio_maxs.append(float(diag["ratio_max"]))
                clip_fracs.append(float(diag["clip_frac"]))
                ent_dims.append(float(diag["mean_entropy_per_dim"]))
                opt_rl.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(rl_params, max_norm=1.5)
                opt_rl.step()

        tracker.update(ep, _eval_val(), copy.deepcopy(agent.state_dict()))

    best = tracker.finalize()
    agent.load_state_dict(best.payload)
    agent.eval()
    stats = {
        "val_primary": float(best.val_score),
        "selected_epoch": int(best.step),
        "mean_ratio_var": float(np.mean(ratio_vars)) if ratio_vars else 0.0,
        "median_ratio_var": float(np.median(ratio_vars)) if ratio_vars else 0.0,
        "max_ratio_var": float(np.max(ratio_vars)) if ratio_vars else 0.0,
        "mean_ratio_max": float(np.mean(ratio_maxs)) if ratio_maxs else 1.0,
        "mean_clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        "mean_entropy_per_dim": float(np.mean(ent_dims)) if ent_dims else 0.0,
        "mean_raw_log_ratio_std": float(np.mean(raw_log_std_list)) if raw_log_std_list else 0.0,
    }
    return agent, rl_tparams, stats


@torch.no_grad()
def _eval_scorer_arm(
    llm: nn.Module,
    embed_layer: nn.Module,
    scorer: CandidateLabelScorer,
    ptok: PreTokenizedPrompts,
    h_fixed: torch.Tensor,
    val_idx: torch.Tensor,
    test_idx: torch.Tensor,
    y_all: torch.Tensor,
    dataset: str,
    agent: Optional[LatentSoftTokenAgent],
    deterministic_z: bool,
    eval_batch_size: int,
    eval_samples: int,
    passk_eval_cap: int,
    sample_temp: float,
    gen: torch.Generator,
    device: torch.device,
    kv_chunk_rows: int = 512,
    precomputed_val_prim: Optional[float] = None,
) -> Tuple[Dict[str, Any], float, Dict[str, Any]]:
    """Evaluate scorer-based arm on full val/test + pass@k + extra token diagnostics."""
    def _eval_split(idx_t: torch.Tensor) -> Tuple[np.ndarray, torch.Tensor, float]:
        y_np = y_all[idx_t].detach().cpu().numpy()
        if agent is None:
            lg_np = _batched_score_nodes(
                llm, embed_layer, scorer, ptok, idx_t, None, eval_batch_size, device, kv_chunk=kv_chunk_rows
            ).cpu().numpy()
            mu_dummy = torch.ones((len(idx_t), 1, 8), device=device)
            prim = compute_task_metrics(dataset, lg_np, y_np)["primary_metric"]
            return lg_np, mu_dummy, float(prim)
        agent.eval()
        mu_sub = agent.encode_params(h_fixed[idx_t])[0]
        soft_mean = agent.map_to_llm_embeds(mu_sub)
        lg_np = _batched_score_nodes(
            llm, embed_layer, scorer, ptok, idx_t, soft_mean, eval_batch_size, device, kv_chunk=kv_chunk_rows
        ).cpu().numpy()
        prim = compute_task_metrics(dataset, lg_np, y_np)["primary_metric"]
        return lg_np, mu_sub.detach(), float(prim)

    val_prim = (
        float(precomputed_val_prim)
        if precomputed_val_prim is not None
        else _eval_split(val_idx)[2]
    )
    test_lg_np, mu_te_full, _ = _eval_split(test_idx)

    n_te = int(test_idx.numel())
    if n_te <= passk_eval_cap:
        pk_idx = test_idx
    else:
        stride = torch.linspace(0, n_te - 1, steps=passk_eval_cap, device=device).long()
        pk_idx = test_idx[stride]
    m_pk = int(pk_idx.numel())
    perm_pk = _derange_perm(m_pk, gen, device=device)

    r_true_list: List[torch.Tensor] = []
    r_perm_list: List[torch.Tensor] = []
    if agent is None:
        lg = _batched_score_nodes(
            llm, embed_layer, scorer, ptok, pk_idx, None, eval_batch_size, device, kv_chunk=kv_chunk_rows
        )
        probs = F.softmax(lg / sample_temp, dim=-1)
        preds = torch.multinomial(probs, num_samples=eval_samples, replacement=True)
        yb = y_all[pk_idx].unsqueeze(1).expand(-1, eval_samples)
        r_b = (preds == yb).float().cpu()
        r_true_list.append(r_b)
        r_perm_list.append(r_b)
    else:
        mu_pk, std_pk, _ = agent.encode_params(h_fixed[pk_idx])
        if deterministic_z:
            yb = y_all[pk_idx].unsqueeze(1).expand(-1, eval_samples)
            lg_t = _batched_score_nodes(
                llm,
                embed_layer,
                scorer,
                ptok,
                pk_idx,
                agent.map_to_llm_embeds(mu_pk),
                eval_batch_size,
                device,
                kv_chunk=kv_chunk_rows,
            )
            pred_t = torch.multinomial(
                F.softmax(lg_t / sample_temp, dim=-1), num_samples=eval_samples, replacement=True
            )
            r_true_list.append((pred_t == yb).float().cpu())

            lg_c = _batched_score_nodes(
                llm,
                embed_layer,
                scorer,
                ptok,
                pk_idx,
                agent.map_to_llm_embeds(mu_pk[perm_pk]),
                eval_batch_size,
                device,
                kv_chunk=kv_chunk_rows,
            )
            pred_c = torch.multinomial(
                F.softmax(lg_c / sample_temp, dim=-1), num_samples=eval_samples, replacement=True
            )
            r_perm_list.append((pred_c == yb).float().cpu())
        else:
            z_true = agent.projector.sample_rollouts(mu_pk, std_pk, num_samples=eval_samples)
            z_cf = z_true[perm_pk]
            step_n = max(1, eval_batch_size // max(1, eval_samples))
            for s in range(0, m_pk, step_n):
                ed = min(m_pk, s + step_n)
                nb = pk_idx[s:ed]
                cur_b = ed - s
                yb = y_all[nb].unsqueeze(1).expand(cur_b, eval_samples)

                lg_t = _batched_score_nodes(
                    llm,
                    embed_layer,
                    scorer,
                    ptok,
                    nb,
                    agent.map_to_llm_embeds(z_true[s:ed]),
                    eval_batch_size,
                    device,
                    kv_chunk=kv_chunk_rows,
                )
                pred_t = (
                    torch.multinomial(F.softmax(lg_t / sample_temp, dim=-1), num_samples=1)
                    .squeeze(-1)
                    .view(cur_b, eval_samples)
                )
                r_true_list.append((pred_t == yb).float().cpu())

                lg_c = _batched_score_nodes(
                    llm,
                    embed_layer,
                    scorer,
                    ptok,
                    nb,
                    agent.map_to_llm_embeds(z_cf[s:ed]),
                    eval_batch_size,
                    device,
                    kv_chunk=kv_chunk_rows,
                )
                pred_c = (
                    torch.multinomial(F.softmax(lg_c / sample_temp, dim=-1), num_samples=1)
                    .squeeze(-1)
                    .view(cur_b, eval_samples)
                )
                r_perm_list.append((pred_c == yb).float().cpu())

    summary = evaluate_generative_policy(
        rewards_true=torch.cat(r_true_list, dim=0),
        mu=mu_te_full,
        rewards_perm=torch.cat(r_perm_list, dim=0),
        ks=(1, 2, 4, 8, 16),
        dataset_name=dataset,
        logits=test_lg_np,
        labels=y_all[test_idx].detach().cpu().numpy(),
    )
    extra_diag = {
        "centered_energy_ratio": summary.get("centered_energy_ratio"),
        "token_mean_norm": summary.get("token_mean_norm"),
        "batch_token_std": summary.get("batch_token_std"),
        "mean_cosine_sim": summary.get("mean_cosine_sim"),
        "erank_flat_centered": summary.get("erank_flat_centered"),
        "pass_at_k_perm": summary.get("pass_at_k_perm"),
    }
    return summary, float(val_prim), extra_diag


def _build_xml_prompts_from_base(
    base_prompts: Sequence[str], class_names: Sequence[str]
) -> List[str]:
    """Convert canonical TAG prompts to rotating concrete Answer-then-Rationale XML prompts."""
    out: List[str] = []
    n_cls = max(1, len(class_names))
    for idx, bp in enumerate(base_prompts):
        stem = bp.rsplit("Answer:", 1)[0].rstrip()
        ex_lbl = class_names[idx % n_cls]
        xml_p = (
            f"{stem}\n\n"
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


def _clean_decoded_xml(raw_text: str) -> str:
    """Truncate decoded continuation cleanly after XML closing tags without fabricating tags."""
    tx = (raw_text or "").strip()
    m_ans = _END_ANSWER_RE.search(tx)
    m_rat = _HAS_RATIONALE_CLOSE_RE.search(tx)
    if m_ans and m_rat:
        tx = tx[: max(m_ans.end(), m_rat.end())]
    elif m_rat:
        tx = tx[: m_rat.end()]
    elif m_ans:
        tx = tx[: m_ans.end()]
    return tx.strip()


@torch.no_grad()
def _generate_and_verify_batch(
    llm: nn.Module,
    tokenizer: Any,
    embed_layer: nn.Module,
    ptok: PreTokenizedPrompts,
    item_idx: torch.Tensor,
    soft_tokens: Optional[torch.Tensor],
    y_targets: Sequence[Any],
    task_type: str,
    dataset_name: Optional[str],
    require_rationale: bool,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    gen_chunk_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, List[Optional[str]], List[bool], List[str]]:
    """Run batched `llm.generate(inputs_embeds=...)` and verify decoded XML outputs."""
    if soft_tokens is not None and int(soft_tokens.shape[0]) != int(item_idx.numel()):
        rep = int(soft_tokens.shape[0]) // int(item_idx.numel())
        exp_ids = item_idx.repeat_interleave(rep)
        exp_targets = [t for t in y_targets for _ in range(rep)]
    else:
        exp_ids = item_idx
        exp_targets = list(y_targets)

    total_n = int(exp_ids.numel())
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else pad_id)

    decoded_all: List[str] = []
    rewards_list: List[float] = []
    parsed_list: List[Optional[str]] = []
    rat_list: List[bool] = []

    for s_i in range(0, total_n, max(1, int(gen_chunk_size))):
        ed_i = min(total_n, s_i + max(1, int(gen_chunk_size)))
        st_sub = soft_tokens[s_i:ed_i] if soft_tokens is not None else None
        emb, mask = ptok.build_left_padded_inputs(
            embed_layer, exp_ids[s_i:ed_i], soft_tokens=st_sub, device=device
        )
        gen_kwargs: Dict[str, Any] = {
            "inputs_embeds": emb,
            "attention_mask": mask,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = 0.9
        gen_out = llm.generate(**gen_kwargs)
        if int(gen_out.shape[1]) > int(max_new_tokens):
            gen_out = gen_out[:, -int(max_new_tokens) :]
        for row_ids, tgt in zip(gen_out.tolist(), exp_targets[s_i:ed_i]):
            raw = tokenizer.decode(row_ids, skip_special_tokens=True)
            cleaned = _clean_decoded_xml(raw)
            tgt_eval = (
                ("true" if int(tgt) == 1 else "false")
                if (task_type in ("multi_hop", "edge_explanation") and isinstance(tgt, (int, np.integer)))
                else tgt
            )
            rew, parsed, has_r = verify_rationale_and_answer(
                cleaned,
                tgt_eval,
                task_type=task_type,
                dataset_name=dataset_name,
                require_rationale=require_rationale,
            )
            m_r = _RATIONALE_TAG_RE.search(cleaned)
            if not (m_r and len(m_r.group(1).strip()) >= 8):
                has_r = False
                if require_rationale:
                    rew = 0.0
            decoded_all.append(cleaned)
            rewards_list.append(float(rew))
            parsed_list.append(parsed)
            rat_list.append(bool(has_r))

    return (
        torch.tensor(rewards_list, dtype=torch.float32, device=device),
        parsed_list,
        rat_list,
        decoded_all,
    )


def _norm_str(s: str) -> str:
    return re.sub(r"\s+", "_", s.strip()).lower()


def _binary_logits_from_parsed(
    parsed_matrix: List[List[Optional[str]]], positive_label: str
) -> np.ndarray:
    """Convert sampled free-text parsed answers [N, K] into calibrated binary logits [N, 2]."""
    pos_norm = _norm_str(positive_label)
    if pos_norm in ("yes", "true", "1", "connected"):
        pos_aliases = {"yes", "true", "1", "connected"}
    else:
        pos_aliases = {pos_norm}
    rows: List[List[float]] = []
    for row in parsed_matrix:
        valid = [p for p in row if p is not None]
        if not valid:
            p1 = 0.5
        else:
            p1 = sum(1 for p in valid if _norm_str(p) in pos_aliases) / float(len(valid))
        p1 = min(max(p1, 1e-4), 1.0 - 1e-4)
        rows.append([float(np.log(1.0 - p1)), float(np.log(p1))])
    return np.asarray(rows, dtype=np.float64)


def _train_rl_freetext_arm(
    llm: nn.Module,
    tokenizer: Any,
    embed_layer: nn.Module,
    embed_rms: float,
    ptok_xml: PreTokenizedPrompts,
    h_fixed: torch.Tensor,
    train_idx: torch.Tensor,
    val_sub_idx: torch.Tensor,
    y_all: torch.Tensor,
    task_type: str,
    dataset_name_for_verify: Optional[str],
    class_names: Sequence[str],
    positive_label: Optional[str],
    basis_bank: torch.Tensor,
    init_proj_sd: Dict[str, Any],
    spec_cfg: Dict[str, Any],
    rl_epochs: int,
    rl_batch_size: int,
    group_size: int,
    cf_group_size: int,
    max_batches: int,
    inner_epochs: int,
    gen_max_new_tokens: int,
    gen_temp: float,
    gen_chunk_size: int,
    gen: torch.Generator,
    device: torch.device,
    agent_cls: Any = LatentSoftTokenAgent,
) -> Tuple[LatentSoftTokenAgent, int, Dict[str, float]]:
    """Pure black-box RLVR training using decoded `llm.generate()` XML rewards."""
    agent = agent_cls(
        basis_bank, embed_rms=embed_rms, in_dim=int(h_fixed.shape[1])
    ).to(device)
    agent.projector.load_state_dict(init_proj_sd)
    rl_groups = build_active_param_groups(
        {"projector": agent.projector}, ["projector"], {"projector": float(spec_cfg["lr"])}
    )
    rl_params = [p for grp in rl_groups for p in grp["params"]]
    rl_tparams = sum(p.numel() for p in rl_params)
    opt_rl = torch.optim.AdamW(rl_groups, weight_decay=1e-4)

    crit = GSPONSRLoss(
        clip_eps=float(spec_cfg.get("clip_eps", 0.12)),
        eta_cf=1.0,
        cf_baseline_mix=0.65,
        lambda_psr=float(spec_cfg.get("lambda_psr", 1.0)),
        lambda_nsr=float(spec_cfg.get("lambda_nsr", 1.1)),
        lambda_cf_repel=float(spec_cfg.get("lambda_cf_repel", 0.45)),
        wrong_nsr_floor=float(spec_cfg.get("wrong_nsr_floor", 0.08)),
        entropy_floor=0.25,
        entropy_coef=0.03,
        ratio_mode=str(spec_cfg.get("ratio_mode", "gspo")),
        ablation_mode=str(spec_cfg.get("ablation_mode", "full")),
        verify_lock=False,
    )
    tracker = BestValTracker(higher_is_better=True)

    @torch.no_grad()
    def _eval_val_gen() -> float:
        agent.eval()
        mu_v, std_v, _ = agent.encode_params(h_fixed[val_sub_idx])
        yv = y_all[val_sub_idx].tolist()
        if positive_label is not None:
            k_val = 4
            z_v = agent.projector.sample_rollouts(mu_v, std_v, num_samples=k_val)
            r_v, parsed_v, _, _ = _generate_and_verify_batch(
                llm,
                tokenizer,
                embed_layer,
                ptok_xml,
                val_sub_idx,
                agent.map_to_llm_embeds(z_v),
                yv,
                task_type,
                dataset_name_for_verify,
                True,
                gen_max_new_tokens,
                True,
                gen_temp,
                gen_chunk_size,
                device,
            )
            p_mat = [parsed_v[i * k_val : (i + 1) * k_val] for i in range(len(yv))]
            logits_v = _binary_logits_from_parsed(p_mat, positive_label)
            y_v_np = y_all[val_sub_idx].detach().cpu().numpy()
            if len(np.unique(y_v_np)) >= 2:
                auc = float(roc_auc_score(y_v_np, logits_v[:, 1] - logits_v[:, 0]))
                return auc
            return float(r_v.mean().item())
        r_v, _, _, _ = _generate_and_verify_batch(
            llm,
            tokenizer,
            embed_layer,
            ptok_xml,
            val_sub_idx,
            agent.map_to_llm_embeds(mu_v),
            yv,
            task_type,
            dataset_name_for_verify,
            True,
            gen_max_new_tokens,
            False,
            gen_temp,
            gen_chunk_size,
            device,
        )
        return float(r_v.mean().item())

    tracker.update(0, _eval_val_gen(), copy.deepcopy(agent.state_dict()))
    ratio_vars: List[float] = []
    ablation_mode = str(spec_cfg.get("ablation_mode", "full"))

    for ep in range(1, rl_epochs + 1):
        agent.train()
        p_tr = train_idx[torch.randperm(train_idx.numel(), generator=gen, device=device)]
        if p_tr.numel() > max_batches * rl_batch_size:
            p_tr = p_tr[: max_batches * rl_batch_size]
        for s in range(0, int(p_tr.numel()), rl_batch_size):
            nb = p_tr[s : s + rl_batch_size]
            cur_b = int(nb.numel())
            perm_b = _derange_perm(cur_b, gen, device=device)

            with torch.no_grad():
                mu_ob, std_ob, _ = agent.encode_params(h_fixed[nb])
                z_true = agent.projector.sample_rollouts(mu_ob, std_ob, num_samples=group_size)
                z_cf = agent.projector.sample_rollouts(
                    mu_ob[perm_b], std_ob[perm_b], num_samples=cf_group_size
                )
                lp_old = agent.projector.coord_log_prob(z_true, mu_ob, std_ob)
                cf_lp_old = agent.projector.coord_log_prob(z_cf, mu_ob[perm_b], std_ob[perm_b])
                yt_list = y_all[nb].tolist()

                rt_flat, _, _, _ = _generate_and_verify_batch(
                    llm,
                    tokenizer,
                    embed_layer,
                    ptok_xml,
                    nb,
                    agent.map_to_llm_embeds(z_true),
                    yt_list,
                    task_type,
                    dataset_name_for_verify,
                    True,
                    gen_max_new_tokens,
                    True,
                    gen_temp,
                    gen_chunk_size,
                    device,
                )
                r_true = rt_flat.view(cur_b, group_size)

                rc_flat, _, _, _ = _generate_and_verify_batch(
                    llm,
                    tokenizer,
                    embed_layer,
                    ptok_xml,
                    nb,
                    agent.map_to_llm_embeds(z_cf),
                    yt_list,
                    task_type,
                    dataset_name_for_verify,
                    True,
                    gen_max_new_tokens,
                    True,
                    gen_temp,
                    gen_chunk_size,
                    device,
                )
                diff_cls = (y_all[nb[perm_b]] != y_all[nb]).unsqueeze(1).float()
                r_cf = rc_flat.view(cur_b, cf_group_size) * diff_cls

            for _ in range(inner_epochs):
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

        tracker.update(ep, _eval_val_gen(), copy.deepcopy(agent.state_dict()))

    best = tracker.finalize()
    agent.load_state_dict(best.payload)
    agent.eval()
    return agent, rl_tparams, {
        "val_primary": float(best.val_score),
        "mean_ratio_var": float(np.mean(ratio_vars)) if ratio_vars else 0.0,
    }


@torch.no_grad()
def _eval_freetext_arm(
    llm: nn.Module,
    tokenizer: Any,
    embed_layer: nn.Module,
    ptok_xml: PreTokenizedPrompts,
    h_fixed: torch.Tensor,
    test_sub_idx: torch.Tensor,
    y_all: torch.Tensor,
    task_type: str,
    dataset_name_for_verify: Optional[str],
    dataset_for_registry: Optional[str],
    class_names: Sequence[str],
    positive_label: Optional[str],
    agent: Optional[LatentSoftTokenAgent],
    deterministic_z: bool,
    gen_samples: int,
    gen_max_new_tokens: int,
    gen_temp: float,
    gen_chunk_size: int,
    gen: torch.Generator,
    device: torch.device,
    scorer_base: Optional[CandidateLabelScorer] = None,
    ptok_base: Optional[PreTokenizedPrompts] = None,
    full_test_idx: Optional[torch.Tensor] = None,
    eval_batch_size: int = 128,
    kv_chunk_rows: int = 512,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Evaluate genuine decoded free-text pass@k, parse rate, rationale rate, and spurious gap."""
    m_pk = int(test_sub_idx.numel())
    perm_pk = _derange_perm(m_pk, gen, device=device)
    y_list = y_all[test_sub_idx].tolist()
    k_eval = int(gen_samples)
    ks_use = tuple(k for k in (1, 2, 4, 8, 16) if k <= k_eval)
    if not ks_use:
        ks_use = (1,)

    if agent is None:
        mu_te = torch.ones((m_pk, 1, 8), device=device)
        rep_idx = test_sub_idx.repeat_interleave(k_eval)
        r_flat, parsed_flat, rat_flat, tx_flat = _generate_and_verify_batch(
            llm,
            tokenizer,
            embed_layer,
            ptok_xml,
            rep_idx,
            None,
            [y for y in y_list for _ in range(k_eval)],
            task_type,
            dataset_name_for_verify,
            True,
            gen_max_new_tokens,
            True,
            gen_temp,
            gen_chunk_size,
            device,
        )
        r_true = r_flat.view(m_pk, k_eval).cpu()
        r_perm = r_true.clone()
    else:
        agent.eval()
        mu_pk, std_pk, _ = agent.encode_params(h_fixed[test_sub_idx])
        mu_te = mu_pk.detach()
        if deterministic_z:
            z_true = mu_pk.unsqueeze(1).expand(-1, k_eval, -1, -1).contiguous()
            z_cf = mu_pk[perm_pk].unsqueeze(1).expand(-1, k_eval, -1, -1).contiguous()
        else:
            z_true = agent.projector.sample_rollouts(mu_pk, std_pk, num_samples=k_eval)
            z_cf = z_true[perm_pk]

        r_t_flat, parsed_flat, rat_flat, tx_flat = _generate_and_verify_batch(
            llm,
            tokenizer,
            embed_layer,
            ptok_xml,
            test_sub_idx,
            agent.map_to_llm_embeds(z_true),
            y_list,
            task_type,
            dataset_name_for_verify,
            True,
            gen_max_new_tokens,
            True,
            gen_temp,
            gen_chunk_size,
            device,
        )
        r_c_flat, _, _, _ = _generate_and_verify_batch(
            llm,
            tokenizer,
            embed_layer,
            ptok_xml,
            test_sub_idx,
            agent.map_to_llm_embeds(z_cf),
            y_list,
            task_type,
            dataset_name_for_verify,
            True,
            gen_max_new_tokens,
            True,
            gen_temp,
            gen_chunk_size,
            device,
        )
        r_true = r_t_flat.view(m_pk, k_eval).cpu()
        r_perm = r_c_flat.view(m_pk, k_eval).cpu()

    p_mat = [parsed_flat[i * k_eval : (i + 1) * k_eval] for i in range(m_pk)]
    gen_parse_rate = sum(1 for p in parsed_flat if p is not None) / float(max(1, len(parsed_flat)))
    gen_rationale_rate = sum(1 for b in rat_flat if b) / float(max(1, len(rat_flat)))

    logits_for_eval: Optional[np.ndarray] = None
    labels_for_eval: Optional[np.ndarray] = None
    if positive_label is not None:
        logits_for_eval = _binary_logits_from_parsed(p_mat, positive_label)
        labels_for_eval = y_all[test_sub_idx].detach().cpu().numpy()

    summary = evaluate_generative_policy(
        rewards_true=r_true,
        mu=mu_te,
        rewards_perm=r_perm,
        ks=ks_use,
        dataset_name=dataset_for_registry,
        logits=logits_for_eval,
        labels=labels_for_eval,
    )

    samples = []
    for i in range(min(5, m_pk)):
        samples.append(
            {
                "item_idx": int(test_sub_idx[i].item()),
                "true_label": class_names[int(y_list[i])],
                "parsed_label": parsed_flat[i * k_eval],
                "has_rationale": bool(rat_flat[i * k_eval]),
                "reward": float(r_true[i, 0].item()),
                "text": tx_flat[i * k_eval][:260],
            }
        )

    scorer_full_prim = None
    if (
        scorer_base is not None
        and ptok_base is not None
        and full_test_idx is not None
        and dataset_for_registry is not None
    ):
        st_full = (
            agent.map_to_llm_embeds(agent.encode_params(h_fixed[full_test_idx])[0])
            if agent is not None
            else None
        )
        lg_full = _batched_score_nodes(
            llm,
            embed_layer,
            scorer_base,
            ptok_base,
            full_test_idx,
            st_full,
            eval_batch_size,
            device,
            kv_chunk=kv_chunk_rows,
        )
        scorer_full_prim = float(
            compute_task_metrics(
                dataset_for_registry, lg_full.cpu().numpy(), y_all[full_test_idx].cpu().numpy()
            )["primary_metric"]
        )

    binary_metrics: Dict[str, Any] = {}
    if logits_for_eval is not None and labels_for_eval is not None:
        preds_bin = logits_for_eval.argmax(axis=1)
        acc_b = float(accuracy_score(labels_for_eval, preds_bin))
        f1_b = float(f1_score(labels_for_eval, preds_bin, average="macro", zero_division=0))
        auc_b = (
            float(roc_auc_score(labels_for_eval, logits_for_eval[:, 1] - logits_for_eval[:, 0]))
            if len(np.unique(labels_for_eval)) >= 2
            else acc_b
        )
        binary_metrics = {"roc_auc": auc_b, "accuracy": acc_b, "macro_f1": f1_b}

    extra_info = {
        "gen_parse_rate": float(gen_parse_rate),
        "gen_rationale_rate": float(gen_rationale_rate),
        "centered_energy_ratio": summary.get("centered_energy_ratio"),
        "scorer_full_test_primary": scorer_full_prim,
        "binary_metrics": binary_metrics,
        "sample_generations": samples,
    }
    return summary, extra_info


def _build_pair_task_data(
    bundle: GraphBundle,
    task_type: str,
    split_id: int,
    train_size: int,
    val_size: int,
    test_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Construct strictly leakage-free multi_hop or edge_explanation pair dataset & prompts."""
    n_nodes = int(bundle.y.shape[0])
    e_np = bundle.edge_index.detach().cpu().numpy()
    u_arr, v_arr = e_np[0], e_np[1]
    keep = u_arr < v_arr
    undir_all = np.stack([u_arr[keep], v_arr[keep]], axis=1)
    edge_set_all = {(int(a), int(b)) for a, b in undir_all.tolist()}

    rng = np.random.default_rng(1000 + int(split_id))
    adj_list_full: List[List[int]] = [[] for _ in range(n_nodes)]
    for a, b in sorted(edge_set_all):
        adj_list_full[a].append(b)
        adj_list_full[b].append(a)

    if task_type == "edge_explanation":
        n_edges = len(undir_all)
        perm_e = rng.permutation(n_edges)
        max_holdout = max(4, n_edges // 5)
        n_val_pos = min(val_size // 2, max(2, max_holdout // 2))
        n_te_pos = min(test_size // 2, max(2, max_holdout - n_val_pos))
        te_pos = [tuple(int(x) for x in undir_all[i]) for i in perm_e[:n_te_pos]]
        va_pos = [
            tuple(int(x) for x in undir_all[i]) for i in perm_e[n_te_pos : n_te_pos + n_val_pos]
        ]
        tr_pool = [tuple(int(x) for x in undir_all[i]) for i in perm_e[n_te_pos + n_val_pos :]]
        tr_edges_np = (
            np.asarray(tr_pool, dtype=np.int64)
            if tr_pool
            else np.empty((0, 2), dtype=np.int64)
        )
        adj_norm_graph = symmetric_norm_adj(
            n_nodes, tr_edges_np, add_self_loops=False, device=device
        )
        train_adj_list: List[List[int]] = [[] for _ in range(n_nodes)]
        for a, b in tr_pool:
            train_adj_list[a].append(b)
            train_adj_list[b].append(a)

        n_tr_pos = min(train_size // 2, len(tr_pool))
        tr_pos = tr_pool[:n_tr_pos]

        # Negative pairs strictly not in edge_set_all (mix of 2-hop hard negatives + random)
        need_neg = len(tr_pos) + len(va_pos) + len(te_pos)
        neg_set = set()
        # Hard 2-hop non-edges via train_adj_list
        cand_nodes = rng.permutation(n_nodes)
        for u in cand_nodes.tolist():
            nbrs_u = train_adj_list[u]
            if not nbrs_u:
                continue
            for w in nbrs_u[:8]:
                for z in train_adj_list[w][:8]:
                    if z != u:
                        pair = (min(u, z), max(u, z))
                        if pair not in edge_set_all and pair not in neg_set:
                            neg_set.add(pair)
                            if len(neg_set) >= need_neg // 2:
                                break
                if len(neg_set) >= need_neg // 2:
                    break
            if len(neg_set) >= need_neg // 2:
                break
        while len(neg_set) < need_neg:
            a = int(rng.integers(0, n_nodes))
            b = int(rng.integers(0, n_nodes))
            if a == b:
                continue
            pair = (min(a, b), max(a, b))
            if pair not in edge_set_all and pair not in neg_set:
                neg_set.add(pair)
        neg_list = sorted(neg_set)
        rng.shuffle(neg_list)
        tr_neg = neg_list[: len(tr_pos)]
        va_neg = neg_list[len(tr_pos) : len(tr_pos) + len(va_pos)]
        te_neg = neg_list[len(tr_pos) + len(va_pos) : len(tr_pos) + len(va_pos) + len(te_pos)]
        graph_for_prompts = train_adj_list
        if not (set(te_pos).isdisjoint(set(tr_pool)) and set(va_pos).isdisjoint(set(tr_pool))):
            raise ValueError("Edge explanation held-out positive edges overlap training graph edges")
    else:
        # multi_hop: exact 2-hop connected pairs (not direct 1-hop) vs distance >= 4 pairs
        adj_norm_graph = bundle.adj_norm
        graph_for_prompts = adj_list_full
        need_each = (train_size + val_size + test_size) // 2 + 4
        pos_2hop: set = set()
        far_neg: set = set()
        seeds_u = rng.permutation(n_nodes).tolist()
        for u in seeds_u:
            one_hop = set(adj_list_full[u])
            if not one_hop:
                continue
            two_hop = set()
            for w in one_hop:
                for z in adj_list_full[w]:
                    if z != u and z not in one_hop:
                        two_hop.add(z)
            for z in sorted(two_hop)[:6]:
                pair = (min(u, z), max(u, z))
                if pair not in edge_set_all:
                    pos_2hop.add(pair)
            # Distance >= 4 via 3-hop BFS exclusion
            three_hop = set(one_hop) | two_hop | {u}
            for w in sorted(two_hop)[:24]:
                for z in adj_list_full[w][:12]:
                    three_hop.add(z)
            for _ in range(6):
                z = int(rng.integers(0, n_nodes))
                if z not in three_hop:
                    far_neg.add((min(u, z), max(u, z)))
            if len(pos_2hop) >= need_each and len(far_neg) >= need_each:
                break
        while len(far_neg) < len(pos_2hop):
            a = int(rng.integers(0, n_nodes))
            b = int(rng.integers(0, n_nodes))
            if a != b and (min(a, b), max(a, b)) not in edge_set_all:
                far_neg.add((min(a, b), max(a, b)))

        pos_list = sorted(pos_2hop)
        neg_list = sorted(far_neg)
        rng.shuffle(pos_list)
        rng.shuffle(neg_list)
        m_avail = min(len(pos_list), len(neg_list))
        n_tr_p = min(train_size // 2, max(4, int(m_avail * 0.55)))
        n_va_p = min(val_size // 2, max(2, int((m_avail - n_tr_p) * 0.4)))
        n_te_p = min(test_size // 2, max(2, m_avail - n_tr_p - n_va_p))
        tr_pos, va_pos, te_pos = (
            pos_list[:n_tr_p],
            pos_list[n_tr_p : n_tr_p + n_va_p],
            pos_list[n_tr_p + n_va_p : n_tr_p + n_va_p + n_te_p],
        )
        tr_neg, va_neg, te_neg = (
            neg_list[:n_tr_p],
            neg_list[n_tr_p : n_tr_p + n_va_p],
            neg_list[n_tr_p + n_va_p : n_tr_p + n_va_p + n_te_p],
        )

    def _pack(ps: List[Tuple[int, int]], ns: List[Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray]:
        pairs = np.asarray(ps + ns, dtype=np.int64)
        lbls = np.asarray([1] * len(ps) + [0] * len(ns), dtype=np.int64)
        perm = rng.permutation(len(pairs))
        return pairs[perm], lbls[perm]

    tr_pairs, tr_y = _pack(tr_pos, tr_neg)
    va_pairs, va_y = _pack(va_pos, va_neg)
    te_pairs, te_y = _pack(te_pos, te_neg)

    all_pairs = np.concatenate([tr_pairs, va_pairs, te_pairs], axis=0)
    all_y = np.concatenate([tr_y, va_y, te_y], axis=0)
    n_tr, n_va, n_te = len(tr_pairs), len(va_pairs), len(te_pairs)
    train_idx = torch.arange(0, n_tr, dtype=torch.long, device=device)
    val_idx = torch.arange(n_tr, n_tr + n_va, dtype=torch.long, device=device)
    test_idx = torch.arange(n_tr + n_va, n_tr + n_va + n_te, dtype=torch.long, device=device)

    x_cpu = bundle.x.detach().cpu()
    degs = [len(nbrs) for nbrs in graph_for_prompts]
    prompts: List[str] = []
    q_desc = (
        "Determine whether Node A and Node B share a direct held-out edge in the graph."
        if task_type == "edge_explanation"
        else "Determine whether Node A and Node B are connected via a 2-hop relational bridge."
    )
    for pair_idx, (a, b) in enumerate(all_pairs.tolist()):
        def _nsum(nid: int, tag: str) -> str:
            feat = x_cpu[nid]
            kt = min(4, int(feat.numel()))
            _, dims = torch.topk(feat.abs(), k=kt)
            sig = ", ".join(f"f{int(d)}={float(feat[d]):.2f}" for d in dims)
            mnd = (
                float(np.mean([degs[w] for w in graph_for_prompts[nid]]))
                if graph_for_prompts[nid]
                else 0.0
            )
            return f"{tag} (node_{nid}): deg={degs[nid]}, mean_nbr_deg={mnd:.1f}, top_feats=[{sig}]"

        ex_pair_lbl = "yes" if (pair_idx % 2 == 1) else "no"
        p_txt = (
            f"Task: {q_desc}\n\n"
            f"{_nsum(a, 'Node A')}\n{_nsum(b, 'Node B')}\n\n"
            "Candidate Labels: no, yes\n\n"
            "Format Example:\n"
            f"<answer>{ex_pair_lbl}</answer>\n"
            "<rationale>Structural graph tokens indicate compatible multi-hop connectivity between endpoints.</rationale>\n\n"
            "Output strictly `yes` or `no` inside <answer>...</answer> followed by one concise sentence inside <rationale>...</rationale>. "
            "Always include both <answer> and <rationale> tags.\n"
            "Output:"
        )
        prompts.append(p_txt)

    return {
        "adj_norm": adj_norm_graph,
        "all_pairs": torch.tensor(all_pairs, dtype=torch.long, device=device),
        "all_y": torch.tensor(all_y, dtype=torch.long, device=device),
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "prompts": prompts,
        "heldout_pos_edges": va_pos + te_pos,
        "train_graph_edges": list({(min(a, b), max(a, b)) for u, nbrs in enumerate(graph_for_prompts) for a, b in [(u, v) for v in nbrs]}),
    }


def _run_ablations(args: argparse.Namespace, device: torch.device, extra_overrides: Dict[str, Any]) -> None:
    device_type = device.type
    dtype_name = "bfloat16" if device.type == "cuda" else "float32"
    model_id, data_sha, expected_split_hashes, all_split_hashes, attn_exp = _resolve_supp_identities(
        args, extra_overrides
    )
    proto_fp = _build_supp_fp(
        "supp_ablations",
        args,
        attn_impl=attn_exp,
        model_identity_sha256=model_id,
        data_file_sha256=data_sha,
        device_type=device_type,
        dtype_name=dtype_name,
    )
    default_arms = [
        "egosep_probe_ref",
        "ce_diag_audit",
        "coord_ppo",
        "psr_only",
        "nsr_only",
        "nsr_weak",
        "nsr_strong",
    ]
    target_arms = args.arms if args.arms else default_arms
    sanitize_jsonl_partial_tail(args.ledger_path)
    target_cohorts = {("supp_ablations", args.model_tag, args.dataset, int(sid)) for sid in args.split_ids}
    done = _load_done_keys(
        args.ledger_path,
        expected_fp=proto_fp,
        target_cohorts=target_cohorts,
        expected_model_sha=model_id,
        expected_data_sha=data_sha,
        expected_split_hashes=expected_split_hashes,
        expected_dataset=args.dataset,
        default_mode="supp_ablations",
        all_split_hashes=all_split_hashes,
    )

    pending = [
        sid
        for sid in args.split_ids
        if not all((args.model_tag, args.dataset, int(sid), arm) in done for arm in target_arms)
    ]
    if not pending:
        print(f"[SKIP][ablations] {args.model_tag}/{args.dataset} splits={args.split_ids} done.")
        return

    tokenizer, llm, llm_hidden, embed_layer, embed_rms = _prepare_tokenizer_and_llm(
        args.model_path,
        device,
        tokenizer_override=extra_overrides.get("tokenizer"),
        llm_override=extra_overrides.get("llm"),
    )
    spec = DATASET_REGISTRY[args.dataset]
    scorer = CandidateLabelScorer(tokenizer, spec.class_names, device=device)
    attn_impl = str(getattr(getattr(llm, "config", None), "_attn_implementation", "eager") or "eager")
    if attn_impl != "eager":
        raise RuntimeError(f"Expected eager attention backend, got {attn_impl!r}")
    proto_fp = _build_supp_fp(
        "supp_ablations",
        args,
        attn_impl=attn_impl,
        model_identity_sha256=model_id,
        data_file_sha256=data_sha,
        device_type=device_type,
        dtype_name=dtype_name,
    )

    scaffold_text = " <rationale>Analyzing node features and citation context.</rationale><answer>"
    scaffold_ids = torch.tensor(
        tokenizer.encode(scaffold_text, add_special_tokens=False), dtype=torch.long, device=device
    )
    first_tok_cls = [int(seq[0]) for seq in scorer.class_seqs]
    d_lat = spec.num_classes + max(4, 8 - spec.num_classes)

    rl_configs: Dict[str, Dict[str, Any]] = {
        "coord_ppo": {
            "ratio_mode": "coord_ppo",
            "ablation_mode": "full",
            "lr": 1.8e-2,
            "clip_eps": 0.12,
            "lambda_psr": 1.0,
            "lambda_nsr": 1.1,
            "lambda_cf_repel": 0.45,
            "wrong_nsr_floor": 0.08,
        },
        "psr_only": {
            "ratio_mode": "gspo",
            "ablation_mode": "psr_only",
            "lr": 2.8e-2,
            "clip_eps": 0.12,
            "lambda_psr": 1.0,
            "lambda_nsr": 0.0,
            "lambda_cf_repel": 0.0,
            "wrong_nsr_floor": 0.0,
            "center_reg": 0.0,
        },
        "nsr_only": {
            "ratio_mode": "gspo",
            "ablation_mode": "nsr_only",
            "lr": 2.8e-2,
            "clip_eps": 0.12,
            "lambda_psr": 0.0,
            "lambda_nsr": 1.1,
            "lambda_cf_repel": 0.45,
            "wrong_nsr_floor": 0.08,
        },
        "nsr_weak": {
            "ratio_mode": "gspo",
            "ablation_mode": "full",
            "lr": 2.8e-2,
            "clip_eps": 0.12,
            "lambda_psr": 1.0,
            "lambda_nsr": 1.0,
            "lambda_cf_repel": 0.15,
            "wrong_nsr_floor": 0.02,
        },
        "nsr_strong": {
            "ratio_mode": "gspo",
            "ablation_mode": "full",
            "lr": 2.8e-2,
            "clip_eps": 0.12,
            "lambda_psr": 1.0,
            "lambda_nsr": 1.3,
            "lambda_cf_repel": 0.80,
            "wrong_nsr_floor": 0.15,
        },
    }

    for split_id in pending:
        seed = int(split_id)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        gen = torch.Generator(device=device).manual_seed(seed + 100)

        bundle = (
            extra_overrides["bundle_fn"](split_id)
            if "bundle_fn" in extra_overrides
            else load_graph_bundle(args.data_path, args.dataset, split_id, device)
        )
        prompts = _build_node_prompts(args.dataset, bundle, max_neighbors=3)
        ptok = PreTokenizedPrompts(tokenizer, prompts, max_length=args.max_prompt_len)

        # Strictly per-split basis calibration (stratified train_idx anchors only)
        anchor_tr = _stratified_subsample(
            bundle.train_idx, bundle.y, min(32, int(bundle.train_idx.numel())), seed + 2026
        )
        basis_bank = _calibrate_basis_bank(
            llm,
            embed_layer,
            embed_rms,
            llm_hidden,
            spec.num_classes,
            ptok,
            anchor_tr,
            scorer,
            d_lat=d_lat,
            device=device,
            cal_steps=args.cal_steps,
            cal_seed=2026 + split_id,
        )
        del anchor_tr

        h_fixed, probe_test_lg, probe_val_prim, probe_test_prim, probe_tparams = _train_egosep_encoder(
            bundle, spec.num_classes, args.dataset, device
        )
        val_sel_idx = _stratified_subsample(
            bundle.val_idx, bundle.y, args.val_eval_cap, seed + 17
        )

        torch.manual_seed(seed + 77)
        proto_agent = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
        init_proj_sd = copy.deepcopy(proto_agent.projector.state_dict())
        del proto_agent

        base_cfg = {
            "mode": "supp_ablations",
            **_supp_runtime_provenance("supp_ablations", args.model_tag, args.dataset, split_id),
            "model_tag": args.model_tag,
            "model_path": f"<MODEL_DIR>/{args.model_tag}",
            "d_lat": d_lat,
            "val_eval_cap": int(args.val_eval_cap),
            "val_eval_size": int(val_sel_idx.numel()),
            "val_total_size": int(bundle.val_idx.numel()),
            "test_size": int(bundle.test_idx.numel()),
            "scorer_version": getattr(scorer, "scorer_version", "v2_aligned_pos_ids"),
            "attn_implementation": attn_impl,
            "device_type": device_type,
            "dtype": dtype_name,
            "basis_split_isolated": True,
            "split_mask_sha256": bundle.split_mask_sha256,
            "model_identity_sha256": model_id,
            "data_file_sha256": data_sha,
            "protocol_fingerprint": proto_fp,
            "truncation_stats": ptok.truncation_stats(),
            "egosep_probe_val_prim": float(probe_val_prim),
            "egosep_probe_test_prim": float(probe_test_prim),
        }

        if (
            "egosep_probe_ref" in target_arms
            and (args.model_tag, args.dataset, split_id, "egosep_probe_ref") not in done
        ):
            _reset_supp_arm_rng(seed, "egosep_probe_ref", 300, device)
            probs_p = F.softmax(torch.tensor(probe_test_lg), dim=-1)
            yb_p = bundle.y[bundle.test_idx].cpu().unsqueeze(1).expand(-1, args.eval_samples)
            preds_p = torch.multinomial(probs_p, num_samples=args.eval_samples, replacement=True)
            r_p = (preds_p == yb_p).float()
            sum_p = evaluate_generative_policy(
                rewards_true=r_p,
                mu=h_fixed[bundle.test_idx].unsqueeze(1),
                ks=(1, 2, 4, 8, 16),
                dataset_name=args.dataset,
                logits=probe_test_lg,
                labels=bundle.y[bundle.test_idx].detach().cpu().numpy(),
            )
            record_generative_eval_to_ledger(
                args.ledger_path,
                args.dataset,
                "egosep_probe_ref",
                seed,
                split_id,
                sum_p,
                probe_val_prim,
                probe_tparams,
                {**base_cfg, "egosep_probe_test_prim": probe_test_prim, "wall_time_sec": 0.0, "peak_vram_mb": 0.0},
            )
            done.add((args.model_tag, args.dataset, split_id, "egosep_probe_ref"))
            print(
                f"[SUPP][abl][{args.model_tag}][{args.dataset} s={split_id}][egosep_probe_ref] prim={probe_test_prim:.4f}"
            )

        if (
            "ce_diag_audit" in target_arms
            and (args.model_tag, args.dataset, split_id, "ce_diag_audit") not in done
        ):
            t0 = time.perf_counter()
            if torch.cuda.is_available() and device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            gen = _reset_supp_arm_rng(seed, "ce_diag_audit", 100, device)
            ce_agent, ce_tparams, ce_val_sel = _train_ce_arm(
                llm,
                embed_layer,
                embed_rms,
                llm_hidden,
                scorer,
                ptok,
                h_fixed,
                bundle.train_idx,
                val_sel_idx,
                bundle.y,
                args.dataset,
                basis_bank,
                init_proj_sd,
                scaffold_ids,
                first_tok_cls,
                args.ce_epochs,
                args.ce_batch_size,
                args.eval_batch_size,
                args.max_batches,
                gen,
                device,
                kv_chunk_rows=args.kv_chunk_rows,
            )
            gen = _reset_supp_arm_rng(seed, "ce_diag_audit", 300, device)
            ce_sum, ce_val, ce_extra = _eval_scorer_arm(
                llm,
                embed_layer,
                scorer,
                ptok,
                h_fixed,
                val_sel_idx,
                bundle.test_idx,
                bundle.y,
                args.dataset,
                ce_agent,
                True,
                args.eval_batch_size,
                args.eval_samples,
                args.passk_eval_cap,
                args.sample_temp,
                gen,
                device,
                kv_chunk_rows=args.kv_chunk_rows,
                precomputed_val_prim=ce_val_sel,
            )
            ce_vram = (
                float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                if (torch.cuda.is_available() and device.type == "cuda")
                else 0.0
            )
            rec = record_generative_eval_to_ledger(
                args.ledger_path,
                args.dataset,
                "ce_diag_audit",
                seed,
                split_id,
                ce_sum,
                ce_val,
                ce_tparams,
                {
                    **base_cfg,
                    "selected_epoch": getattr(ce_agent, "_selected_epoch", None),
                    "wall_time_sec": time.perf_counter() - t0,
                    "peak_vram_mb": ce_vram,
                    "extra_token_diag": ce_extra,
                },
            )
            done.add((args.model_tag, args.dataset, split_id, "ce_diag_audit"))
            print(
                f"[SUPP][abl][{args.model_tag}][{args.dataset} s={split_id}][ce_diag_audit] "
                f"prim={rec['primary_metric']:.4f} cer={ce_extra['centered_energy_ratio']:.4f}"
            )
            del ce_agent

        for arm_name, spec_cfg in rl_configs.items():
            if arm_name not in target_arms:
                continue
            if (args.model_tag, args.dataset, split_id, arm_name) in done:
                continue
            t0 = time.perf_counter()
            if torch.cuda.is_available() and device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            gen = _reset_supp_arm_rng(seed, arm_name, 100, device)
            agent, rl_tparams, rl_stats = _train_rl_scorer_arm(
                llm,
                embed_layer,
                embed_rms,
                scorer,
                ptok,
                h_fixed,
                bundle.train_idx,
                val_sel_idx,
                bundle.y,
                args.dataset,
                basis_bank,
                init_proj_sd,
                spec_cfg,
                args.rl_epochs,
                args.rl_batch_size,
                args.eval_batch_size,
                args.group_size,
                args.cf_group_size,
                args.max_batches,
                args.inner_epochs,
                args.sample_temp,
                gen,
                device,
                kv_chunk_rows=args.kv_chunk_rows,
            )
            gen = _reset_supp_arm_rng(seed, arm_name, 300, device)
            rl_sum, rl_val, rl_extra = _eval_scorer_arm(
                llm,
                embed_layer,
                scorer,
                ptok,
                h_fixed,
                val_sel_idx,
                bundle.test_idx,
                bundle.y,
                args.dataset,
                agent,
                False,
                args.eval_batch_size,
                args.eval_samples,
                args.passk_eval_cap,
                args.sample_temp,
                gen,
                device,
                kv_chunk_rows=args.kv_chunk_rows,
                precomputed_val_prim=rl_stats["val_primary"],
            )
            rl_vram = (
                float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                if (torch.cuda.is_available() and device.type == "cuda")
                else 0.0
            )
            arm_cfg = {
                **base_cfg,
                **{k: v for k, v in spec_cfg.items()},
                **rl_stats,
                "wall_time_sec": time.perf_counter() - t0,
                "peak_vram_mb": rl_vram,
                "extra_token_diag": rl_extra,
            }
            rec = record_generative_eval_to_ledger(
                args.ledger_path,
                args.dataset,
                arm_name,
                seed,
                split_id,
                rl_sum,
                rl_val,
                rl_tparams,
                arm_cfg,
            )
            done.add((args.model_tag, args.dataset, split_id, arm_name))
            print(
                f"[SUPP][abl][{args.model_tag}][{args.dataset} s={split_id}][{arm_name}] "
                f"prim={rec['primary_metric']:.4f} p@8={rl_sum['pass_at_k'].get('pass@8', rl_sum['pass_at_k'].get('pass@1', 0.0)):.3f} "
                f"disp={rl_sum['cosine_dispersion']:.3f} rvar={rl_stats['mean_ratio_var']:.2e}"
            )
            del agent
            if device.type == "cuda":
                torch.cuda.empty_cache()


def _run_gen_freetext(args: argparse.Namespace, device: torch.device, extra_overrides: Dict[str, Any]) -> None:
    device_type = device.type
    dtype_name = "bfloat16" if device.type == "cuda" else "float32"
    model_id, data_sha, expected_split_hashes, all_split_hashes, attn_exp = _resolve_supp_identities(
        args, extra_overrides
    )
    ft_fp = _build_gen_freetext_fp(
        args,
        attn_impl=attn_exp,
        model_identity_sha256=model_id,
        data_file_sha256=data_sha,
        device_type=device_type,
        dtype_name=dtype_name,
    )
    target_arms = args.arms if args.arms else ["frozen_base", "ce_baseline", "gspo_no_nsr", "gspo_nsr"]
    sanitize_jsonl_partial_tail(args.ledger_path)
    target_cohorts = {("supp_gen_freetext", args.model_tag, args.dataset, int(sid)) for sid in args.split_ids}
    done = _load_done_keys(
        args.ledger_path,
        expected_fp=ft_fp,
        target_cohorts=target_cohorts,
        expected_model_sha=model_id,
        expected_data_sha=data_sha,
        expected_split_hashes=expected_split_hashes,
        expected_dataset=args.dataset,
        default_mode="supp_gen_freetext",
        all_split_hashes=all_split_hashes,
    )

    pending = [
        sid
        for sid in args.split_ids
        if not all((args.model_tag, args.dataset, int(sid), arm) in done for arm in target_arms)
    ]
    if not pending:
        print(f"[SKIP][gen_freetext] {args.model_tag}/{args.dataset} splits={args.split_ids} done.")
        return

    tokenizer, llm, llm_hidden, embed_layer, embed_rms = _prepare_tokenizer_and_llm(
        args.model_path,
        device,
        tokenizer_override=extra_overrides.get("tokenizer"),
        llm_override=extra_overrides.get("llm"),
    )
    attn_impl = str(getattr(getattr(llm, "config", None), "_attn_implementation", "eager") or "eager")
    ft_fp = _build_gen_freetext_fp(
        args,
        attn_impl=attn_impl,
        model_identity_sha256=model_id,
        data_file_sha256=data_sha,
        device_type=device_type,
        dtype_name=dtype_name,
    )
    spec = DATASET_REGISTRY[args.dataset]
    scorer_base = CandidateLabelScorer(tokenizer, spec.class_names, device=device)
    xml_scorer = NoLeadingSpaceLabelScorer(tokenizer, spec.class_names, device=device)

    ans_open_ids = torch.tensor(
        tokenizer.encode("\n<answer>", add_special_tokens=False), dtype=torch.long, device=device
    )
    post_ans_ids = torch.tensor(
        tokenizer.encode(
            "</answer>\n<rationale>Analyzing node features and neighborhood links.</rationale>",
            add_special_tokens=False,
        ),
        dtype=torch.long,
        device=device,
    )
    first_tok_nospace = [int(seq[0]) for seq in xml_scorer.class_seqs]
    d_lat = spec.num_classes + max(4, 8 - spec.num_classes)
    basis_bank = _build_vocab_manifold_basis_bank(
        tokenizer=tokenizer,
        embed_layer=embed_layer,
        class_names=spec.class_names,
        d_lat=d_lat,
        device=device,
        phrase_tokens=8,
        is_pair_task=False,
    )

    pos_lbl = spec.class_names[1] if spec.primary_metric == "roc_auc" else None
    rl_specs = {
        "gspo_no_nsr": {
            "ratio_mode": "gspo",
            "ablation_mode": "no_cf",
            "lr": 2.8e-2,
            "clip_eps": 0.12,
            "lambda_psr": 1.0,
            "lambda_nsr": 1.1,
            "lambda_cf_repel": 0.0,
            "wrong_nsr_floor": 0.0,
        },
        "gspo_nsr": {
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

    for split_id in pending:
        seed = int(split_id)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        gen = torch.Generator(device=device).manual_seed(seed + 100)

        bundle = (
            extra_overrides["bundle_fn"](split_id)
            if "bundle_fn" in extra_overrides
            else load_graph_bundle(args.data_path, args.dataset, split_id, device)
        )
        base_prompts = _build_node_prompts(args.dataset, bundle, max_neighbors=3)
        xml_prompts = _build_xml_prompts_from_base(base_prompts, spec.class_names)
        ptok_base = PreTokenizedPrompts(tokenizer, base_prompts, max_length=args.max_prompt_len)
        ptok_xml = PreTokenizedPrompts(tokenizer, xml_prompts, max_length=args.max_prompt_len + 112)

        h_fixed, _, probe_val_prim_ft, probe_test_prim_ft, _ = _train_egosep_encoder(
            bundle, spec.num_classes, args.dataset, device
        )

        val_sub = _stratified_subsample(bundle.val_idx, bundle.y, min(48, int(bundle.val_idx.numel())), seed + 11)
        test_sub = _stratified_subsample(
            bundle.test_idx, bundle.y, args.gen_eval_cap, seed + 22
        )

        torch.manual_seed(seed + 77)
        proto_agent = ManifoldSoftTokenAgent(basis_bank, embed_rms=embed_rms).to(device)
        init_proj_sd = copy.deepcopy(proto_agent.projector.state_dict())
        del proto_agent

        base_cfg = {
            "mode": "supp_gen_freetext",
            **_supp_runtime_provenance("supp_gen_freetext", args.model_tag, args.dataset, split_id),
            "model_tag": args.model_tag,
            "model_path": f"<MODEL_DIR>/{args.model_tag}",
            "attn_implementation": attn_impl,
            "device_type": device_type,
            "dtype": dtype_name,
            "basis_split_isolated": True,
            "split_mask_sha256": bundle.split_mask_sha256,
            "model_identity_sha256": model_id,
            "data_file_sha256": data_sha,
            "truncation_stats": ptok_base.truncation_stats(),
            "xml_truncation_stats": ptok_xml.truncation_stats(),
            "egosep_probe_val_prim": float(probe_val_prim_ft),
            "egosep_probe_test_prim": float(probe_test_prim_ft),
            "gen_eval_cap": int(test_sub.numel()),
            "gen_samples": int(args.gen_samples),
            "gen_max_new_tokens": int(args.gen_max_new_tokens),
            "gen_temp": float(args.gen_temp),
            "protocol_fingerprint": ft_fp,
        }

        def _val_fn_ce(ag: LatentSoftTokenAgent) -> float:
            mu_v, std_v, _ = ag.encode_params(h_fixed[val_sub])
            yv = bundle.y[val_sub].tolist()
            if pos_lbl is not None:
                z_v = ag.projector.sample_rollouts(mu_v, std_v, num_samples=2)
                r_v, pv, _, _ = _generate_and_verify_batch(
                    llm, tokenizer, embed_layer, ptok_xml, val_sub, ag.map_to_llm_embeds(z_v),
                    yv, "node_classification", args.dataset, True, args.gen_max_new_tokens, True, args.gen_temp, args.gen_chunk_size, device
                )
                p_m = [pv[i * 2 : (i + 1) * 2] for i in range(len(yv))]
                lg_v = _binary_logits_from_parsed(p_m, pos_lbl)
                yvn = bundle.y[val_sub].cpu().numpy()
                return float(roc_auc_score(yvn, lg_v[:, 1] - lg_v[:, 0])) if len(np.unique(yvn)) >= 2 else float(r_v.mean().item())
            r_v, _, _, _ = _generate_and_verify_batch(
                llm, tokenizer, embed_layer, ptok_xml, val_sub, ag.map_to_llm_embeds(mu_v),
                yv, "node_classification", args.dataset, True, args.gen_max_new_tokens, False, args.gen_temp, args.gen_chunk_size, device
            )
            return float(r_v.mean().item())

        for arm_name in target_arms:
            if (args.model_tag, args.dataset, split_id, arm_name) in done:
                continue
            t0 = time.perf_counter()
            if torch.cuda.is_available() and device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            gen = _reset_supp_arm_rng(seed, arm_name, 100, device)
            agent: Optional[LatentSoftTokenAgent] = None
            tparams = 0
            val_prim: Optional[float] = None
            extra_stats: Dict[str, Any] = {}
            det_z = arm_name in ("frozen_base", "ce_baseline")

            if arm_name == "frozen_base":
                agent = None
            elif arm_name == "ce_baseline":
                agent, tparams, val_prim = _train_ce_arm(
                    llm,
                    embed_layer,
                    embed_rms,
                    llm_hidden,
                    scorer_base,
                    ptok_xml,
                    h_fixed,
                    bundle.train_idx,
                    val_sub,
                    bundle.y,
                    args.dataset,
                    basis_bank,
                    init_proj_sd,
                    ans_open_ids,
                    first_tok_nospace,
                    args.ce_epochs,
                    args.ce_batch_size,
                    args.eval_batch_size,
                    args.max_batches,
                    gen,
                    device,
                    val_logits_fn=_val_fn_ce,
                    kv_chunk_rows=args.kv_chunk_rows,
                    post_ans_ids=post_ans_ids,
                    agent_cls=ManifoldSoftTokenAgent,
                )
            else:
                agent, tparams, rl_st = _train_rl_freetext_arm(
                    llm,
                    tokenizer,
                    embed_layer,
                    embed_rms,
                    ptok_xml,
                    h_fixed,
                    bundle.train_idx,
                    val_sub,
                    bundle.y,
                    "node_classification",
                    args.dataset,
                    spec.class_names,
                    pos_lbl,
                    basis_bank,
                    init_proj_sd,
                    rl_specs[arm_name],
                    args.rl_epochs,
                    args.rl_batch_size,
                    args.group_size,
                    args.cf_group_size,
                    args.max_batches,
                    args.inner_epochs,
                    args.gen_max_new_tokens,
                    args.gen_temp,
                    args.gen_chunk_size,
                    gen,
                    device,
                    agent_cls=ManifoldSoftTokenAgent,
                )
                val_prim = rl_st["val_primary"]
                extra_stats.update(rl_st)

            gen = _reset_supp_arm_rng(seed, arm_name, 300, device)
            summary, gen_extra = _eval_freetext_arm(
                llm,
                tokenizer,
                embed_layer,
                ptok_xml,
                h_fixed,
                test_sub,
                bundle.y,
                "node_classification",
                args.dataset,
                args.dataset,
                spec.class_names,
                pos_lbl,
                agent,
                det_z,
                args.gen_samples,
                args.gen_max_new_tokens,
                args.gen_temp,
                args.gen_chunk_size,
                gen,
                device,
                scorer_base=scorer_base,
                ptok_base=ptok_base,
                full_test_idx=bundle.test_idx,
                eval_batch_size=args.eval_batch_size,
                kv_chunk_rows=args.kv_chunk_rows,
            )
            ft_vram = (
                float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                if (torch.cuda.is_available() and device.type == "cuda")
                else 0.0
            )
            rec_cfg = {
                **base_cfg,
                **extra_stats,
                "wall_time_sec": time.perf_counter() - t0,
                "peak_vram_mb": ft_vram,
                "gen_parse_rate": gen_extra["gen_parse_rate"],
                "gen_rationale_rate": gen_extra["gen_rationale_rate"],
                "centered_energy_ratio": gen_extra["centered_energy_ratio"],
                "scorer_full_test_primary": gen_extra["scorer_full_test_primary"],
                "sample_generations": gen_extra["sample_generations"] if int(split_id) == 0 else [],
            }
            rec = record_generative_eval_to_ledger(
                args.ledger_path,
                args.dataset,
                arm_name,
                seed,
                split_id,
                summary,
                val_prim,
                tparams,
                rec_cfg,
            )
            done.add((args.model_tag, args.dataset, split_id, arm_name))
            print(
                f"[SUPP][gen][{args.model_tag}][{args.dataset} s={split_id}][{arm_name}] "
                f"parse={gen_extra['gen_parse_rate']:.3f} rat={gen_extra['gen_rationale_rate']:.3f} "
                f"p@1={summary['pass_at_k']['pass@1']:.3f} p@4={summary['pass_at_k'].get('pass@4', 0.0):.3f} "
                f"gap={summary.get('spurious_reward_gap', 0.0):.3f} prim={rec['primary_metric']:.4f}"
            )
            del agent
            if device.type == "cuda":
                torch.cuda.empty_cache()


def _run_multihop_edge(args: argparse.Namespace, device: torch.device, extra_overrides: Dict[str, Any]) -> None:
    device_type = device.type
    dtype_name = "bfloat16" if device.type == "cuda" else "float32"
    model_id, data_sha, expected_split_hashes, all_split_hashes, attn_exp = _resolve_supp_identities(
        args, extra_overrides
    )
    task_types = (
        ["multi_hop", "edge_explanation"] if args.task_type == "both" else [args.task_type]
    )
    target_arms = args.arms if args.arms else ["frozen_base", "ce_baseline", "gspo_no_nsr", "gspo_nsr"]
    sanitize_jsonl_partial_tail(args.ledger_path)

    done = set()
    mh_fp_map: Dict[str, str] = {}
    pending_by_task: Dict[str, List[int]] = {}
    for ttype in task_types:
        ds_rec_name = f"{args.dataset}_{ttype}"
        fp_t = _build_multihop_edge_fp(
            ttype,
            args,
            attn_impl=attn_exp,
            model_identity_sha256=model_id,
            data_file_sha256=data_sha,
            device_type=device_type,
            dtype_name=dtype_name,
        )
        mh_fp_map[ttype] = fp_t
        target_cohorts_t = {("supp_multihop_edge", args.model_tag, ds_rec_name, int(sid)) for sid in args.split_ids}
        done_t = _load_done_keys(
            args.ledger_path,
            expected_fp=fp_t,
            target_cohorts=target_cohorts_t,
            expected_model_sha=model_id,
            expected_data_sha=data_sha,
            expected_split_hashes=expected_split_hashes,
            expected_dataset=ds_rec_name,
            default_mode="supp_multihop_edge",
            all_split_hashes=all_split_hashes,
        )
        done |= done_t
        pending_by_task[ttype] = [
            int(sid)
            for sid in args.split_ids
            if not all((args.model_tag, ds_rec_name, int(sid), arm) in done_t for arm in target_arms)
        ]

    if not any(pending_by_task.values()):
        print(f"[SKIP][multihop_edge] {args.model_tag}/{args.dataset} task_types={task_types} done.")
        return

    tokenizer, llm, llm_hidden, embed_layer, embed_rms = _prepare_tokenizer_and_llm(
        args.model_path,
        device,
        tokenizer_override=extra_overrides.get("tokenizer"),
        llm_override=extra_overrides.get("llm"),
    )
    attn_impl = str(getattr(getattr(llm, "config", None), "_attn_implementation", "eager") or "eager")
    pair_classes = ["no", "yes"]
    xml_scorer = NoLeadingSpaceLabelScorer(tokenizer, pair_classes, device=device)

    ans_open_ids = torch.tensor(
        tokenizer.encode("\n<answer>", add_special_tokens=False), dtype=torch.long, device=device
    )
    post_ans_ids = torch.tensor(
        tokenizer.encode(
            "</answer>\n<rationale>Analyzing pair structure and neighborhood links.</rationale>",
            add_special_tokens=False,
        ),
        dtype=torch.long,
        device=device,
    )
    first_tok_nospace = [int(seq[0]) for seq in xml_scorer.class_seqs]
    d_lat = 8
    rl_specs = {
        "gspo_no_nsr": {
            "ratio_mode": "gspo",
            "ablation_mode": "no_cf",
            "lr": 2.8e-2,
            "clip_eps": 0.12,
            "lambda_psr": 1.0,
            "lambda_nsr": 1.1,
            "lambda_cf_repel": 0.0,
            "wrong_nsr_floor": 0.0,
        },
        "gspo_nsr": {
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

    for ttype in task_types:
        ds_rec_name = f"{args.dataset}_{ttype}"
        pending = pending_by_task[ttype]
        if not pending:
            print(f"[SKIP][multihop_edge] {args.model_tag}/{ds_rec_name} done.")
            continue
        mh_fp = _build_multihop_edge_fp(
            ttype,
            args,
            attn_impl=attn_impl,
            model_identity_sha256=model_id,
            data_file_sha256=data_sha,
            device_type=device_type,
            dtype_name=dtype_name,
        )

        basis_bank = _build_vocab_manifold_basis_bank(
            tokenizer=tokenizer,
            embed_layer=embed_layer,
            class_names=pair_classes,
            d_lat=d_lat,
            device=device,
            phrase_tokens=8,
            is_pair_task=True,
        )

        for split_id in pending:
            seed = int(split_id)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            gen = torch.Generator(device=device).manual_seed(seed + 100)

            bundle = (
                extra_overrides["bundle_fn"](split_id)
                if "bundle_fn" in extra_overrides
                else load_graph_bundle(args.data_path, args.dataset, split_id, device)
            )
            pdata = _build_pair_task_data(
                bundle,
                ttype,
                split_id,
                args.pair_train_size,
                args.pair_val_size,
                args.pair_test_size,
                device,
            )
            ptok_xml = PreTokenizedPrompts(
                tokenizer, pdata["prompts"], max_length=args.max_prompt_len + 112
            )

            # Train EgoSepGCN + pair bilinear probe strictly on train_pairs & train adj_norm
            enc_gnn = EgoSepGCN(int(bundle.x.shape[1]), hidden_dim=64, num_layers=2, dropout=0.1).to(
                device
            )
            pair_head = nn.Linear(128, 2).to(device)
            opt_p = torch.optim.AdamW(
                list(enc_gnn.parameters()) + list(pair_head.parameters()),
                lr=1e-2,
                weight_decay=5e-4,
            )
            tr_p = BestValTracker(higher_is_better=True)
            all_pairs = pdata["all_pairs"]
            all_y = pdata["all_y"]
            y_va_np = all_y[pdata["val_idx"]].detach().cpu().numpy()

            def _pair_feats(h_nodes: torch.Tensor, pairs_t: torch.Tensor) -> torch.Tensor:
                hu = h_nodes[pairs_t[:, 0]]
                hv = h_nodes[pairs_t[:, 1]]
                return torch.cat([hu + hv, (hu - hv).abs()], dim=-1)

            for st_e in range(1, 51):
                enc_gnn.train()
                pair_head.train()
                hn = enc_gnn(bundle.x, pdata["adj_norm"])
                lg = pair_head(_pair_feats(hn, all_pairs[pdata["train_idx"]]))
                loss_e = F.cross_entropy(lg, all_y[pdata["train_idx"]])
                opt_p.zero_grad()
                loss_e.backward()
                opt_p.step()
                if st_e % 10 == 0:
                    enc_gnn.eval()
                    pair_head.eval()
                    with torch.no_grad():
                        hn_v = enc_gnn(bundle.x, pdata["adj_norm"])
                        lg_v = pair_head(_pair_feats(hn_v, all_pairs[pdata["val_idx"]])).cpu().numpy()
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
            enc_sd, _ = tr_p.finalize().payload
            enc_gnn.load_state_dict(enc_sd)
            enc_gnn.eval()
            with torch.no_grad():
                h_fixed = _pair_feats(enc_gnn(bundle.x, pdata["adj_norm"]), all_pairs).detach()
            del enc_gnn, pair_head, opt_p

            torch.manual_seed(seed + 77)
            proto_ag = ManifoldSoftTokenAgent(basis_bank, embed_rms=embed_rms, in_dim=128).to(device)
            init_proj_sd = copy.deepcopy(proto_ag.projector.state_dict())
            del proto_ag

            metric_ov = "roc_auc" if ttype == "edge_explanation" else "accuracy"
            pair_sha = hashlib.sha256(all_pairs.detach().cpu().numpy().tobytes()).hexdigest()
            base_cfg = {
                "mode": "supp_multihop_edge",
                **_supp_runtime_provenance("supp_multihop_edge", args.model_tag, ds_rec_name, split_id),
                "task_type": ttype,
                "base_dataset": args.dataset,
                "model_tag": args.model_tag,
                "model_path": f"<MODEL_DIR>/{args.model_tag}",
                "attn_implementation": attn_impl,
                "device_type": device_type,
                "dtype": dtype_name,
                "split_mask_sha256": bundle.split_mask_sha256,
                "model_identity_sha256": model_id,
                "data_file_sha256": data_sha,
                "pair_sha256": pair_sha,
                "truncation_stats": ptok_xml.truncation_stats(),
                "test_pairs": int(pdata["test_idx"].numel()),
                "gen_samples": int(args.gen_samples),
                "gen_max_new_tokens": int(args.gen_max_new_tokens),
                "protocol_fingerprint": mh_fp,
                "zero_edge_leakage_verified": True,
            }

            def _val_fn_pair_ce(ag: LatentSoftTokenAgent) -> float:
                mu_v, std_v, _ = ag.encode_params(h_fixed[pdata["val_idx"]])
                yv = all_y[pdata["val_idx"]].tolist()
                if metric_ov == "roc_auc":
                    z_v = ag.projector.sample_rollouts(mu_v, std_v, num_samples=2)
                    r_v, pv, _, _ = _generate_and_verify_batch(
                        llm,
                        tokenizer,
                        embed_layer,
                        ptok_xml,
                        pdata["val_idx"],
                        ag.map_to_llm_embeds(z_v),
                        yv,
                        ttype,
                        None,
                        True,
                        args.gen_max_new_tokens,
                        True,
                        args.gen_temp,
                        args.gen_chunk_size,
                        device,
                    )
                    p_m = [pv[i * 2 : (i + 1) * 2] for i in range(len(yv))]
                    lg_v = _binary_logits_from_parsed(p_m, "yes")
                    yvn = all_y[pdata["val_idx"]].cpu().numpy()
                    return (
                        float(roc_auc_score(yvn, lg_v[:, 1] - lg_v[:, 0]))
                        if len(np.unique(yvn)) >= 2
                        else float(r_v.mean().item())
                    )
                r_v, _, _, _ = _generate_and_verify_batch(
                    llm,
                    tokenizer,
                    embed_layer,
                    ptok_xml,
                    pdata["val_idx"],
                    ag.map_to_llm_embeds(mu_v),
                    yv,
                    ttype,
                    None,
                    True,
                    args.gen_max_new_tokens,
                    False,
                    args.gen_temp,
                    args.gen_chunk_size,
                    device,
                )
                return float(r_v.mean().item())

            for arm_name in target_arms:
                if (args.model_tag, ds_rec_name, split_id, arm_name) in done:
                    continue
                t0 = time.perf_counter()
                if torch.cuda.is_available() and device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                gen = _reset_supp_arm_rng(seed, f"{ds_rec_name}:{arm_name}", 100, device)
                agent: Optional[LatentSoftTokenAgent] = None
                tparams = 0
                val_prim: Optional[float] = None
                extra_st: Dict[str, Any] = {}
                det_z = arm_name in ("frozen_base", "ce_baseline")

                if arm_name == "ce_baseline":
                    agent, tparams, val_prim = _train_ce_arm(
                        llm,
                        embed_layer,
                        embed_rms,
                        llm_hidden,
                        xml_scorer,
                        ptok_xml,
                        h_fixed,
                        pdata["train_idx"],
                        pdata["val_idx"],
                        all_y,
                        None,
                        basis_bank,
                        init_proj_sd,
                        ans_open_ids,
                        first_tok_nospace,
                        args.ce_epochs,
                        args.ce_batch_size,
                        args.eval_batch_size,
                        args.max_batches,
                        gen,
                        device,
                        val_logits_fn=_val_fn_pair_ce,
                        kv_chunk_rows=args.kv_chunk_rows,
                        post_ans_ids=post_ans_ids,
                        agent_cls=ManifoldSoftTokenAgent,
                    )
                elif arm_name != "frozen_base":
                    agent, tparams, rl_st = _train_rl_freetext_arm(
                        llm,
                        tokenizer,
                        embed_layer,
                        embed_rms,
                        ptok_xml,
                        h_fixed,
                        pdata["train_idx"],
                        pdata["val_idx"],
                        all_y,
                        ttype,
                        None,
                        pair_classes,
                        "yes" if ttype == "edge_explanation" else None,
                        basis_bank,
                        init_proj_sd,
                        rl_specs[arm_name],
                        args.rl_epochs,
                        args.rl_batch_size,
                        args.group_size,
                        args.cf_group_size,
                        args.max_batches,
                        args.inner_epochs,
                        args.gen_max_new_tokens,
                        args.gen_temp,
                        args.gen_chunk_size,
                        gen,
                        device,
                        agent_cls=ManifoldSoftTokenAgent,
                    )
                    val_prim = rl_st["val_primary"]
                    extra_st.update(rl_st)

                # Evaluate with yes/no target mapping via local wrapper
                gen = _reset_supp_arm_rng(seed, f"{ds_rec_name}:{arm_name}", 300, device)
                y_orig_for_verify = torch.where(all_y == 1, torch.ones_like(all_y), torch.zeros_like(all_y))
                summary, gen_extra = _eval_freetext_arm(
                    llm,
                    tokenizer,
                    embed_layer,
                    ptok_xml,
                    h_fixed,
                    pdata["test_idx"],
                    y_orig_for_verify,
                    ttype,
                    None,
                    None,
                    pair_classes,
                    "yes",
                    agent,
                    det_z,
                    args.gen_samples,
                    args.gen_max_new_tokens,
                    args.gen_temp,
                    args.gen_chunk_size,
                    gen,
                    device,
                )
                bin_m = gen_extra["binary_metrics"]
                prim_ov = (
                    float(bin_m["roc_auc"])
                    if metric_ov == "roc_auc"
                    else float(summary["pass_at_k"]["pass@1"])
                )
                mh_vram = (
                    float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                    if (torch.cuda.is_available() and device.type == "cuda")
                    else 0.0
                )
                rec_cfg = {
                    **base_cfg,
                    **extra_st,
                    "wall_time_sec": time.perf_counter() - t0,
                    "peak_vram_mb": mh_vram,
                    "gen_parse_rate": gen_extra["gen_parse_rate"],
                    "gen_rationale_rate": gen_extra["gen_rationale_rate"],
                    "binary_metrics": bin_m,
                    "sample_generations": gen_extra["sample_generations"][:3]
                    if int(split_id) == 0
                    else [],
                }
                rec = record_generative_eval_to_ledger(
                    args.ledger_path,
                    ds_rec_name,
                    arm_name,
                    seed,
                    split_id,
                    summary,
                    val_prim,
                    tparams,
                    rec_cfg,
                    primary_metric_override=prim_ov,
                    metric_name_override=metric_ov,
                )
                done.add((args.model_tag, ds_rec_name, split_id, arm_name))
                print(
                    f"[SUPP][mh][{args.model_tag}][{ds_rec_name} s={split_id}][{arm_name}] "
                    f"{metric_ov}={rec['primary_metric']:.4f} p@1={summary['pass_at_k']['pass@1']:.3f} "
                    f"p@4={summary['pass_at_k'].get('pass@4', 0.0):.3f} gap={summary.get('spurious_reward_gap', 0.0):.3f}"
                )
                del agent
                if device.type == "cuda":
                    torch.cuda.empty_cache()


def _run_dim_scaling(args: argparse.Namespace, device: torch.device, extra_overrides: Dict[str, Any]) -> None:
    device_type = device.type
    dtype_name = "bfloat16" if device.type == "cuda" else "float32"
    model_id, data_sha, expected_split_hashes, all_split_hashes, attn_exp = _resolve_supp_identities(
        args, extra_overrides
    )
    proto_fp = _build_supp_fp(
        "supp_dim_scaling",
        args,
        attn_impl=attn_exp,
        model_identity_sha256=model_id,
        data_file_sha256=data_sha,
        device_type=device_type,
        dtype_name=dtype_name,
    )
    base_arm_list = args.arms if args.arms else ["unnorm_ppo", "coord_ppo", "gspo_nsr"]
    target_dim_arms = [f"{ba}_d{int(d)}" for d in args.dims for ba in base_arm_list]
    sanitize_jsonl_partial_tail(args.ledger_path)
    target_cohorts = {("supp_dim_scaling", args.model_tag, args.dataset, int(sid)) for sid in args.split_ids}
    done = _load_done_keys(
        args.ledger_path,
        expected_fp=proto_fp,
        target_cohorts=target_cohorts,
        expected_model_sha=model_id,
        expected_data_sha=data_sha,
        expected_split_hashes=expected_split_hashes,
        expected_dataset=args.dataset,
        default_mode="supp_dim_scaling",
        all_split_hashes=all_split_hashes,
    )
    pending_sids = [
        int(s)
        for s in args.split_ids
        if not all((args.model_tag, args.dataset, int(s), arm_n) in done for arm_n in target_dim_arms)
    ]
    if not pending_sids:
        print(f"[SKIP][dim_scaling] {args.model_tag}/{args.dataset} splits={args.split_ids} done.")
        return

    tokenizer, llm, llm_hidden, embed_layer, embed_rms = _prepare_tokenizer_and_llm(
        args.model_path,
        device,
        tokenizer_override=extra_overrides.get("tokenizer"),
        llm_override=extra_overrides.get("llm"),
    )
    spec = DATASET_REGISTRY[args.dataset]
    scorer = CandidateLabelScorer(tokenizer, spec.class_names, device=device)
    attn_impl = str(getattr(getattr(llm, "config", None), "_attn_implementation", "eager") or "eager")
    if attn_impl != "eager":
        raise RuntimeError(f"Expected eager attention backend, got {attn_impl!r}")
    proto_fp = _build_supp_fp(
        "supp_dim_scaling",
        args,
        attn_impl=attn_impl,
        model_identity_sha256=model_id,
        data_file_sha256=data_sha,
        device_type=device_type,
        dtype_name=dtype_name,
    )

    arm_templates = {
        "unnorm_ppo": {
            "ratio_mode": "unnormalized_ppo",
            "ablation_mode": "no_cf",
            "lr": 1.8e-2,
            "clip_eps": 0.15,
            "lambda_psr": 1.0,
            "lambda_nsr": 1.1,
            "lambda_cf_repel": 0.0,
            "wrong_nsr_floor": 0.0,
            "center_reg": 0.0,
        },
        "coord_ppo": {
            "ratio_mode": "coord_ppo",
            "ablation_mode": "full",
            "lr": 1.8e-2,
            "clip_eps": 0.12,
            "lambda_psr": 1.0,
            "lambda_nsr": 1.1,
            "lambda_cf_repel": 0.45,
            "wrong_nsr_floor": 0.08,
            "center_reg": 0.02,
        },
        "gspo_nsr": {
            "ratio_mode": "gspo",
            "ablation_mode": "full",
            "lr": 2.8e-2,
            "clip_eps": 0.12,
            "lambda_psr": 1.0,
            "lambda_nsr": 1.1,
            "lambda_cf_repel": 0.45,
            "wrong_nsr_floor": 0.08,
            "center_reg": 0.02,
        },
    }

    for split_id in pending_sids:
        seed = split_id
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        bundle = (
            extra_overrides["bundle_fn"](split_id)
            if "bundle_fn" in extra_overrides
            else load_graph_bundle(args.data_path, args.dataset, split_id, device)
        )
        prompts = _build_node_prompts(args.dataset, bundle, max_neighbors=3)
        ptok = PreTokenizedPrompts(tokenizer, prompts, max_length=args.max_prompt_len)
        anchor0 = _stratified_subsample(
            bundle.train_idx, bundle.y, min(32, int(bundle.train_idx.numel())), seed + 2026
        )
        h_fixed, _, _, _, _ = _train_egosep_encoder(bundle, spec.num_classes, args.dataset, device)
        val_sel_idx = _stratified_subsample(
            bundle.val_idx, bundle.y, args.val_eval_cap, seed + 17
        )

        max_d = max(int(d) for d in args.dims)
        basis_full = _calibrate_basis_bank(
            llm,
            embed_layer,
            embed_rms,
            llm_hidden,
            spec.num_classes,
            ptok,
            anchor0,
            scorer,
            d_lat=max(max_d, spec.num_classes),
            device=device,
            cal_steps=args.cal_steps,
            cal_seed=2026 + split_id,
        )

        for d_lat in args.dims:
            d_int = int(d_lat)
            basis_d = basis_full[:d_int].detach()
            for base_arm in base_arm_list:
                arm_name = f"{base_arm}_d{d_int}"
                if (args.model_tag, args.dataset, split_id, arm_name) in done:
                    continue
                t0 = time.perf_counter()
                if torch.cuda.is_available() and device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                gen = _reset_supp_arm_rng(seed, arm_name, 100, device)
                agent, tparams, rl_st = _train_rl_scorer_arm(
                    llm,
                    embed_layer,
                    embed_rms,
                    scorer,
                    ptok,
                    h_fixed,
                    bundle.train_idx,
                    val_sel_idx,
                    bundle.y,
                    args.dataset,
                    basis_d,
                    None,
                    arm_templates[base_arm],
                    args.rl_epochs,
                    args.rl_batch_size,
                    args.eval_batch_size,
                    args.group_size,
                    args.cf_group_size,
                    args.max_batches,
                    args.inner_epochs,
                    args.sample_temp,
                    gen,
                    device,
                    kv_chunk_rows=args.kv_chunk_rows,
                )
                gen = _reset_supp_arm_rng(seed, arm_name, 300, device)
                rl_sum, rl_val, rl_extra = _eval_scorer_arm(
                    llm,
                    embed_layer,
                    scorer,
                    ptok,
                    h_fixed,
                    val_sel_idx,
                    bundle.test_idx,
                    bundle.y,
                    args.dataset,
                    agent,
                    False,
                    args.eval_batch_size,
                    args.eval_samples,
                    args.passk_eval_cap,
                    args.sample_temp,
                    gen,
                    device,
                    kv_chunk_rows=args.kv_chunk_rows,
                    precomputed_val_prim=rl_st["val_primary"],
                )
                dim_vram = (
                    float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                    if (torch.cuda.is_available() and device.type == "cuda")
                    else 0.0
                )
                cfg = {
                    "mode": "supp_dim_scaling",
                    **_supp_runtime_provenance("supp_dim_scaling", args.model_tag, args.dataset, split_id),
                    "model_tag": args.model_tag,
                    "model_path": f"<MODEL_DIR>/{args.model_tag}",
                    "base_arm": base_arm,
                    "d_lat": d_int,
                    "ratio_mode": arm_templates[base_arm]["ratio_mode"],
                    "ablation_mode": arm_templates[base_arm]["ablation_mode"],
                    "scorer_version": getattr(scorer, "scorer_version", "v2_aligned_pos_ids"),
                    "attn_implementation": attn_impl,
                    "device_type": device_type,
                    "dtype": dtype_name,
                    "basis_split_isolated": True,
                    "split_mask_sha256": bundle.split_mask_sha256,
                    "model_identity_sha256": model_id,
                    "data_file_sha256": data_sha,
                    "protocol_fingerprint": proto_fp,
                    "val_eval_cap": int(args.val_eval_cap),
                    "val_eval_size": int(val_sel_idx.numel()),
                    "val_total_size": int(bundle.val_idx.numel()),
                    "test_size": int(bundle.test_idx.numel()),
                    "truncation_stats": ptok.truncation_stats(),
                    **rl_st,
                    "wall_time_sec": time.perf_counter() - t0,
                    "peak_vram_mb": dim_vram,
                    "extra_token_diag": rl_extra,
                }
                rec = record_generative_eval_to_ledger(
                    args.ledger_path,
                    args.dataset,
                    arm_name,
                    seed,
                    split_id,
                    rl_sum,
                    rl_val,
                    tparams,
                    cfg,
                )
                done.add((args.model_tag, args.dataset, split_id, arm_name))
                print(
                    f"[SUPP][dim][{args.model_tag}][{args.dataset} d={d_int}][{base_arm}] "
                    f"prim={rec['primary_metric']:.4f} p@8={rl_sum['pass_at_k'].get('pass@8', rl_sum['pass_at_k'].get('pass@1', 0.0)):.3f} "
                    f"rvar={rl_st['mean_ratio_var']:.2e} clip={rl_st['mean_clip_frac']:.3f} "
                    f"raw_std={rl_st['mean_raw_log_ratio_std']:.3f}"
                )
                del agent
                if device.type == "cuda":
                    torch.cuda.empty_cache()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="RLVR-Graph Supplementary GPU/CPU Runner")
    ap.add_argument(
        "--mode",
        required=True,
        choices=["ablations", "gen_freetext", "multihop_edge", "dim_scaling"],
    )
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASET_REGISTRY.keys()))
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--split-ids", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--ledger-path", required=True)
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--task-type", default="both", choices=["both", "multi_hop", "edge_explanation"])
    ap.add_argument("--dims", type=int, nargs="+", default=[16, 64, 256, 1024])
    ap.add_argument("--max-prompt-len", type=int, default=256)
    ap.add_argument("--ce-batch-size", type=int, default=24)
    ap.add_argument("--rl-batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--kv-chunk-rows", type=int, default=512)
    ap.add_argument("--gen-chunk-size", type=int, default=64)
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
    ap.add_argument("--gen-eval-cap", type=int, default=64)
    ap.add_argument("--gen-samples", type=int, default=8)
    ap.add_argument("--gen-max-new-tokens", type=int, default=80)
    ap.add_argument("--gen-temp", type=float, default=0.6)
    ap.add_argument("--pair-train-size", type=int, default=240)
    ap.add_argument("--pair-val-size", type=int, default=80)
    ap.add_argument("--pair-test-size", type=int, default=128)
    ap.add_argument("--cal-steps", type=int, default=35)
    ap.add_argument("--require-cuda", action="store_true")
    return ap


def run_with_args(
    args: argparse.Namespace,
    device: Optional[torch.device] = None,
    extra_overrides: Optional[Dict[str, Any]] = None,
) -> None:
    """Dispatch supplementary runner mode with optional injected CPU test doubles."""
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if getattr(args, "require_cuda", False) and dev.type != "cuda":
        raise RuntimeError("--require-cuda specified but CUDA is unavailable")
    ov = extra_overrides or {}
    if args.mode == "ablations":
        _run_ablations(args, dev, ov)
    elif args.mode == "gen_freetext":
        _run_gen_freetext(args, dev, ov)
    elif args.mode == "multihop_edge":
        _run_multihop_edge(args, dev, ov)
    elif args.mode == "dim_scaling":
        _run_dim_scaling(args, dev, ov)
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")


def main() -> None:
    args = build_arg_parser().parse_args()
    run_with_args(args)


if __name__ == "__main__":
    main()
