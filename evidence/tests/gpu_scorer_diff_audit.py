"""Real-backbone GPU audit comparing legacy unaligned prefill vs aligned v2 prefill vs unpadded reference."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from core.data_loader import load_local_npz  # noqa: E402
from core.ledger import (  # noqa: E402
    compute_data_file_sha256,
    compute_model_identity_sha256,
    compute_sha256,
    verify_core_lock,
    write_json_atomic,
)
from core.llm_scoring import CandidateLabelScorer, PreTokenizedPrompts, _slice_repeat_kv_cache  # noqa: E402
from core.protocol import DATASET_REGISTRY  # noqa: E402


def _make_run_id() -> str:
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{os.getpid()}"

NINE_DATASETS = (
    "cora",
    "pubmed",
    "actor",
    "tolokers",
    "wikics",
    "roman_empire",
    "amazon_ratings",
    "minesweeper",
    "questions",
)


def _write_json_report(out_json: str, payload: Dict[str, Any]) -> None:
    write_json_atomic(out_json, payload)


@torch.no_grad()
def score_legacy_unaligned_prefill(
    scorer: CandidateLabelScorer,
    llm: torch.nn.Module,
    full_emb: torch.Tensor,
    full_mask: torch.Tensor,
    kv_chunk_rows: int = 256,
) -> torch.Tensor:
    """Reproduce R5 prefill call without passing position_ids (while keeping continuation pos_ids)."""
    dev = full_emb.device
    if scorer.first_ids_t.device != dev:
        scorer.to(dev)
    bsz = int(full_emb.shape[0])
    use_cache = scorer.num_prefix_paths > 0
    has_split = hasattr(llm, "model") and hasattr(llm, "lm_head")
    if has_split:
        body_out = llm.model(inputs_embeds=full_emb, attention_mask=full_mask, use_cache=use_cache, output_hidden_states=False)
        logits_0 = llm.lm_head(body_out.last_hidden_state[:, -1:, :]).squeeze(1).float()
        pkv_all = body_out.past_key_values
    else:
        out = llm(inputs_embeds=full_emb, attention_mask=full_mask, use_cache=use_cache, output_hidden_states=False)
        logits_0 = out.logits[:, -1, :].float()
        pkv_all = out.past_key_values
    lp0 = F.log_softmax(logits_0, dim=-1)
    class_lp_sum = lp0[:, scorer.first_ids_t]
    if not use_cache:
        return class_lp_sum / scorer.lengths_t

    m_paths = scorer.num_prefix_paths
    l_pref = scorer.max_prefix_len
    chunk_b = max(1, int(kv_chunk_rows) // max(1, m_paths))
    prompt_lens = full_mask.long().sum(dim=1, keepdim=True)
    cont_chunks = []
    for s in range(0, bsz, chunk_b):
        e = min(bsz, s + chunk_b)
        nb = e - s
        pkv_sub = _slice_repeat_kv_cache(pkv_all, s, e, m_paths)
        mask_rep = full_mask[s:e].repeat_interleave(m_paths, dim=0)
        p_ids_rep = scorer.prefix_ids.unsqueeze(0).expand(nb, m_paths, l_pref).reshape(nb * m_paths, l_pref)
        p_mask_rep = scorer.prefix_mask.unsqueeze(0).expand(nb, m_paths, l_pref).reshape(nb * m_paths, l_pref)
        ext_mask = torch.cat([mask_rep, p_mask_rep], dim=1)
        pos_ids = prompt_lens[s:e].repeat_interleave(m_paths, dim=0) + torch.arange(l_pref, dtype=torch.long, device=dev).unsqueeze(0)
        if has_split:
            bp = llm.model(input_ids=p_ids_rep, attention_mask=ext_mask, position_ids=pos_ids, past_key_values=pkv_sub, use_cache=True, output_hidden_states=False)
            cont_logits = llm.lm_head(bp.last_hidden_state)
        else:
            out_p = llm(input_ids=p_ids_rep, attention_mask=ext_mask, position_ids=pos_ids, past_key_values=pkv_sub, use_cache=True)
            cont_logits = out_p.logits
        lp_p = F.log_softmax(cont_logits.float(), dim=-1).view(nb, m_paths, l_pref, -1)
        gathered = lp_p[:, scorer.g_path, scorer.g_pos, scorer.g_tok]
        ce = torch.zeros((nb, scorer.num_classes), dtype=torch.float32, device=dev)
        ce.index_add_(1, scorer.g_cls, gathered)
        cont_chunks.append(ce)
    return (class_lp_sum + torch.cat(cont_chunks, dim=0)) / scorer.lengths_t


@torch.no_grad()
def score_unpadded_single_ref(
    scorer: CandidateLabelScorer,
    llm: torch.nn.Module,
    embed_layer: torch.nn.Module,
    tok_ids: List[int],
    soft_row: torch.Tensor,
) -> torch.Tensor:
    dev = soft_row.device
    t_len = len(tok_ids)
    tail = min(2, t_len)
    head = t_len - tail
    pieces = []
    if head > 0:
        pieces.append(embed_layer(torch.tensor(tok_ids[:head], dtype=torch.long, device=dev)).unsqueeze(0))
    pieces.append(soft_row.to(dtype=embed_layer.weight.dtype).unsqueeze(0))
    if tail > 0:
        pieces.append(embed_layer(torch.tensor(tok_ids[head:], dtype=torch.long, device=dev)).unsqueeze(0))
    base_e = torch.cat(pieces, dim=1)
    tp = int(base_e.shape[1])
    bm = getattr(llm, "model", None)
    vals = []
    for c_seq in scorer.class_seqs:
        full_e = torch.cat([base_e, embed_layer(torch.tensor(c_seq, dtype=torch.long, device=dev)).unsqueeze(0)], dim=1)
        pos = torch.arange(full_e.shape[1], dtype=torch.long, device=dev).unsqueeze(0)
        msk = torch.ones((1, full_e.shape[1]), dtype=torch.long, device=dev)
        if bm is not None:
            hs = bm(inputs_embeds=full_e, attention_mask=msk, position_ids=pos, use_cache=False).last_hidden_state
            lg = llm.lm_head(hs[:, tp - 1 : tp + len(c_seq) - 1, :]).float()
        else:
            lg = llm(inputs_embeds=full_e, attention_mask=msk, position_ids=pos, use_cache=False).logits[:, tp - 1 : tp + len(c_seq) - 1, :].float()
        lp = F.log_softmax(lg, dim=-1)
        tot = sum(float(lp[0, j, tid].item()) for j, tid in enumerate(c_seq))
        vals.append(tot / float(len(c_seq)))
    return torch.tensor(vals, dtype=torch.float32)


def _resolve_thresholds(dtype_name: str, args: argparse.Namespace) -> Dict[str, float]:
    if dtype_name == "float32":
        defaults = {
            "max_v2_vs_ref_abs": 1e-3,
            "max_v2_vs_ref_median": 1e-4,
            "max_tv_mean": 1e-3,
            "max_flip_rate": 0.0,
            "max_pooled_flip_rate": 0.0,
        }
    else:
        defaults = {
            "max_v2_vs_ref_abs": 10.0,
            "max_v2_vs_ref_median": 0.50,
            "max_tv_mean": 0.25,
            "max_flip_rate": 0.25,
            "max_pooled_flip_rate": 0.10,
        }
    rate_keys = {"max_tv_mean", "max_flip_rate", "max_pooled_flip_rate"}
    for k in list(defaults.keys()):
        val = getattr(args, k, None)
        if val is not None:
            fv = float(val)
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError(f"Threshold --{k.replace('_', '-')} must be finite and >= 0.0, got {val!r}")
            if k in rate_keys and fv > 1.0:
                raise ValueError(f"Rate threshold --{k.replace('_', '-')} must be <= 1.0, got {val!r}")
            defaults[k] = fv
    return defaults


def run_diff_audit_with_loaded(
    args: argparse.Namespace,
    llm: torch.nn.Module,
    tokenizer: Any,
    device: torch.device,
    model_identity_sha256: str,
    transformers_version: str = "unknown",
    tokenizers_version: str = "unknown",
    ref_fn: Any = None,
    report_run_id: str = "",
) -> Dict[str, Any]:
    """Run scorer equivalence audit against a loaded causal LM and atomically write FAIL/PASS JSON."""
    run_id = report_run_id or _make_run_id()
    results: Dict[str, Any] = {
        "report_schema_version": "r6_v6",
        "report_run_id": run_id,
        "core_lock_sha256": "",
        "model_tag": args.model_tag,
        "model_identity_sha256": model_identity_sha256,
        "device": str(device),
        "dtype": "unknown",
        "attn_implementation": "unknown",
        "max_prompt_len": int(args.max_prompt_len),
        "transformers_version": transformers_version,
        "tokenizers_version": tokenizers_version,
        "thresholds": {},
        "datasets": {},
        "pooled_flip_rate": 1.0,
        "total_eval": 0,
        "total_flips_v2_vs_ref": 0,
        "gate_status": "FAIL",
        "gate_failures": [],
        "wall_time_sec": 0.0,
    }
    t0 = time.perf_counter()
    gate_failures: List[str] = []
    try:
        verify_core_lock()
        lock_fp = os.path.join(PKG_ROOT, "PACKAGE_SHA256_LOCK.json")
        results["core_lock_sha256"] = compute_sha256(lock_fp) if os.path.exists(lock_fp) else ""
        from run_rlvr_gpu import _build_node_prompts

        embed_layer = llm.get_input_embeddings()
        actual_dtype_name = str(embed_layer.weight.dtype).replace("torch.", "")
        attn_impl = str(getattr(getattr(llm, "config", None), "_attn_implementation", "eager"))
        results["dtype"] = str(embed_layer.weight.dtype)
        results["attn_implementation"] = attn_impl

        if attn_impl != "eager":
            gate_failures.append(f"Expected eager backend, got {attn_impl!r}")
        if getattr(args, "require_dtype", None) and actual_dtype_name != args.require_dtype:
            gate_failures.append(f"Dtype gate failed: actual={actual_dtype_name} != required={args.require_dtype}")
        try:
            thresholds = _resolve_thresholds(actual_dtype_name, args)
            results["thresholds"] = thresholds
        except ValueError as exc:
            thresholds = {}
            gate_failures.append(str(exc))

        if gate_failures:
            results["gate_failures"] = gate_failures
            results["wall_time_sec"] = time.perf_counter() - t0
            _write_json_report(args.out_json, results)
            return results

        embed_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-3).item())
        h_dim = int(llm.config.hidden_size)
        ref_scorer = ref_fn or score_unpadded_single_ref

        total_eval = 0
        total_flips = 0

        for ds in args.datasets:
            spec = DATASET_REGISTRY[ds]
            data_fp = os.path.join(args.data_dir, f"{ds}.npz")
            data_sha = compute_data_file_sha256(data_fp, ds)
            bundle = load_local_npz(data_fp, ds, split_id=0, add_self_loops=False, device=device)
            prompts = _build_node_prompts(ds, bundle, max_neighbors=3)
            ptok = PreTokenizedPrompts(tokenizer, prompts, max_length=int(args.max_prompt_len))
            tstats = ptok.truncation_stats()
            if getattr(args, "assert_zero_trunc", False) and (tstats["n_truncated"] != 0 or tstats["n_suffix_changed"] != 0):
                gate_failures.append(f"{args.model_tag}/{ds}: non-zero truncation under --assert-zero-trunc: {tstats}")

            scorer = CandidateLabelScorer(tokenizer, spec.class_names, device=device)
            idx = bundle.test_idx[: int(args.n_eval)]
            n_b = int(idx.numel())
            if n_b == 0:
                gate_failures.append(f"{args.model_tag}/{ds}: n_eval=0")
                continue
            torch.manual_seed(42)
            soft = F.layer_norm(torch.randn(n_b, 4, h_dim, device=device), (h_dim,)) * embed_rms

            with torch.no_grad():
                v2_parts, old_parts, ref_parts, rep_parts = [], [], [], []
                for s_i in range(0, n_b, 16):
                    e_i = min(n_b, s_i + 16)
                    emb_b, mask_b = ptok.build_left_padded_inputs(embed_layer, idx[s_i:e_i], soft_tokens=soft[s_i:e_i], device=device)
                    v2_c, _ = scorer.score_batch(llm, emb_b, mask_b, kv_chunk_rows=64, need_hidden=False)
                    old_c = score_legacy_unaligned_prefill(scorer, llm, emb_b, mask_b, kv_chunk_rows=64)
                    v2_rep_c, _ = scorer.score_batch(llm, emb_b, mask_b, kv_chunk_rows=64, need_hidden=False)
                    v2_parts.append(v2_c.cpu())
                    old_parts.append(old_c.cpu())
                    rep_parts.append(v2_rep_c.cpu())
                    del emb_b, mask_b, v2_c, old_c, v2_rep_c
                for i, nid in enumerate(idx.tolist()):
                    ref_parts.append(ref_scorer(scorer, llm, embed_layer, ptok.token_ids[int(nid)], soft[i]))
                sc_v2 = torch.cat(v2_parts, dim=0)
                sc_old = torch.cat(old_parts, dim=0)
                sc_v2_rep = torch.cat(rep_parts, dim=0)
                sc_ref = torch.stack(ref_parts, dim=0).cpu()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if not torch.isfinite(sc_v2).all() or not torch.isfinite(sc_ref).all():
                gate_failures.append(f"{args.model_tag}/{ds}: non-finite scores detected")
            diff_old_ref = (sc_old - sc_ref).abs().numpy()
            diff_v2_ref = (sc_v2 - sc_ref).abs().numpy()
            diff_v2_rep = float((sc_v2 - sc_v2_rep).abs().max().item())
            if diff_v2_rep != 0.0:
                gate_failures.append(f"{args.model_tag}/{ds}: non-deterministic v2 repeat diff={diff_v2_rep}")

            pred_old = sc_old.argmax(dim=-1).cpu().numpy()
            pred_v2 = sc_v2.argmax(dim=-1).cpu().numpy()
            pred_ref = sc_ref.argmax(dim=-1).cpu().numpy()

            p_old = F.softmax(sc_old / 0.25, dim=-1).cpu().numpy()
            p_v2 = F.softmax(sc_v2 / 0.25, dim=-1).cpu().numpy()
            p_ref = F.softmax(sc_ref / 0.25, dim=-1).cpu().numpy()
            tv_v2_ref = 0.5 * np.abs(p_v2 - p_ref).sum(axis=1)
            tv_old_v2 = 0.5 * np.abs(p_old - p_v2).sum(axis=1)

            v2_max_abs = float(diff_v2_ref.max())
            v2_med_abs = float(np.median(diff_v2_ref))
            flips_ref = int(np.sum(pred_v2 != pred_ref))
            flip_rate = float(flips_ref / max(1, n_b))
            tv_ref_mean = float(tv_v2_ref.mean())

            total_eval += n_b
            total_flips += flips_ref

            if v2_max_abs > thresholds["max_v2_vs_ref_abs"]:
                gate_failures.append(
                    f"{args.model_tag}/{ds}: v2_vs_ref_max_abs={v2_max_abs:.6f} > {thresholds['max_v2_vs_ref_abs']:.6f}"
                )
            if v2_med_abs > thresholds["max_v2_vs_ref_median"]:
                gate_failures.append(
                    f"{args.model_tag}/{ds}: v2_vs_ref_median_abs={v2_med_abs:.6f} > {thresholds['max_v2_vs_ref_median']:.6f}"
                )
            if tv_ref_mean > thresholds["max_tv_mean"]:
                gate_failures.append(
                    f"{args.model_tag}/{ds}: tv_v2_vs_ref_mean={tv_ref_mean:.6f} > {thresholds['max_tv_mean']:.6f}"
                )
            if flip_rate > thresholds["max_flip_rate"]:
                gate_failures.append(
                    f"{args.model_tag}/{ds}: flip_rate={flip_rate:.4f} ({flips_ref}/{n_b}) > {thresholds['max_flip_rate']:.4f}"
                )

            ds_info = {
                "n_eval": n_b,
                "num_classes": spec.num_classes,
                "data_file_sha256": data_sha,
                "split0_mask_sha256": bundle.split_mask_sha256,
                "class_token_lens": [len(s) for s in scorer.class_seqs],
                "num_prefix_paths": scorer.num_prefix_paths,
                "truncation_stats": tstats,
                "old_vs_ref_max_abs": float(diff_old_ref.max()),
                "old_vs_ref_p95_abs": float(np.percentile(diff_old_ref, 95)),
                "old_vs_ref_median_abs": float(np.median(diff_old_ref)),
                "v2_vs_ref_max_abs": v2_max_abs,
                "v2_vs_ref_p95_abs": float(np.percentile(diff_v2_ref, 95)),
                "v2_vs_ref_median_abs": v2_med_abs,
                "v2_repeat_max_abs": diff_v2_rep,
                "flip_old_vs_v2": int(np.sum(pred_old != pred_v2)),
                "flip_v2_vs_ref": flips_ref,
                "flip_v2_vs_ref_rate": flip_rate,
                "tv_old_vs_v2_mean": float(tv_old_v2.mean()),
                "tv_old_vs_v2_max": float(tv_old_v2.max()),
                "tv_v2_vs_ref_mean": tv_ref_mean,
            }
            results["datasets"][ds] = ds_info
            print(
                f"[AUDIT][{args.model_tag}][{ds}] old_err={ds_info['old_vs_ref_max_abs']:.4f} "
                f"v2_err={v2_max_abs:.5f} flips(old!=v2)={ds_info['flip_old_vs_v2']}/{n_b} "
                f"flips(v2!=ref)={flips_ref}/{n_b} trunc={tstats['n_truncated']}"
            )

        missing_ds = sorted(set(args.datasets) - set(results["datasets"].keys()))
        if missing_ds:
            gate_failures.append(f"Incomplete dataset coverage: missing {missing_ds}")
        if getattr(args, "require_9_datasets", False):
            miss9 = sorted(set(NINE_DATASETS) - set(results["datasets"].keys()))
            if miss9:
                gate_failures.append(f"Missing required 9-dataset coverage: {miss9}")

        pooled_flip_rate = float(total_flips / max(1, total_eval))
        if pooled_flip_rate > thresholds["max_pooled_flip_rate"]:
            gate_failures.append(
                f"{args.model_tag}: pooled_flip_rate={pooled_flip_rate:.4f} ({total_flips}/{total_eval}) > {thresholds['max_pooled_flip_rate']:.4f}"
            )

        results["pooled_flip_rate"] = pooled_flip_rate
        results["total_eval"] = total_eval
        results["total_flips_v2_vs_ref"] = total_flips
    except Exception as exc:
        gate_failures.append(f"{args.model_tag}: post-load audit exception: {type(exc).__name__}: {exc}")

    results["gate_status"] = "FAIL" if gate_failures else "PASS"
    results["gate_failures"] = gate_failures
    results["wall_time_sec"] = time.perf_counter() - t0
    _write_json_report(args.out_json, results)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--datasets", nargs="+", default=list(NINE_DATASETS))
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--max-prompt-len", type=int, default=256)
    ap.add_argument("--dtype", choices=["auto", "float32", "bfloat16"], default="auto")
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--require-dtype", choices=["float32", "bfloat16"], default=None)
    ap.add_argument("--require-9-datasets", action="store_true")
    ap.add_argument("--assert-zero-trunc", action="store_true")
    ap.add_argument("--max-v2-vs-ref-abs", type=float, default=None)
    ap.add_argument("--max-v2-vs-ref-median", type=float, default=None)
    ap.add_argument("--max-tv-mean", type=float, default=None)
    ap.add_argument("--max-flip-rate", type=float, default=None)
    ap.add_argument("--max-pooled-flip-rate", type=float, default=None)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    run_id = _make_run_id()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dtype == "float32":
        target_dtype = torch.float32
    elif args.dtype == "bfloat16":
        target_dtype = torch.bfloat16
    else:
        target_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    selected_dtype_name = str(target_dtype).replace("torch.", "")

    pre_failures: List[str] = []
    core_lock_sha256 = ""
    try:
        verify_core_lock()
        lock_fp = os.path.join(PKG_ROOT, "PACKAGE_SHA256_LOCK.json")
        core_lock_sha256 = compute_sha256(lock_fp) if os.path.exists(lock_fp) else ""
    except Exception as exc:
        pre_failures.append(f"Core lock verification error: {type(exc).__name__}: {exc}")

    if args.require_cuda and device.type != "cuda":
        pre_failures.append("--require-cuda specified but CUDA is unavailable")
    if args.require_dtype and selected_dtype_name != args.require_dtype:
        pre_failures.append(f"--require-dtype {args.require_dtype} violated (selected {selected_dtype_name} on {device.type})")
    if args.require_9_datasets:
        miss9 = sorted(set(NINE_DATASETS) - set(args.datasets))
        if miss9:
            pre_failures.append(f"--require-9-datasets missing datasets: {miss9}")
    try:
        thresholds = _resolve_thresholds(selected_dtype_name, args)
    except ValueError as exc:
        thresholds = {}
        pre_failures.append(str(exc))

    try:
        model_identity_sha256 = compute_model_identity_sha256(args.model_path)
    except Exception as exc:
        model_identity_sha256 = ""
        pre_failures.append(f"Model identity error: {exc}")

    if pre_failures:
        _write_json_report(
            args.out_json,
            {
                "report_schema_version": "r6_v6",
                "report_run_id": run_id,
                "core_lock_sha256": core_lock_sha256,
                "model_tag": args.model_tag,
                "model_identity_sha256": model_identity_sha256,
                "device": str(device),
                "dtype": str(target_dtype),
                "attn_implementation": "unknown",
                "max_prompt_len": int(args.max_prompt_len),
                "thresholds": thresholds,
                "datasets": {},
                "pooled_flip_rate": 1.0,
                "total_eval": 0,
                "total_flips_v2_vs_ref": 0,
                "gate_status": "FAIL",
                "gate_failures": pre_failures,
            },
        )
        for msg in pre_failures:
            print(f"[FAIL] {msg}", file=sys.stderr)
        sys.exit(2)

    try:
        import tokenizers
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        llm = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=target_dtype,
            attn_implementation="eager",
        ).to(device)
        llm.eval()
        for p in llm.parameters():
            p.requires_grad_(False)

        results = run_diff_audit_with_loaded(
            args=args,
            llm=llm,
            tokenizer=tokenizer,
            device=device,
            model_identity_sha256=model_identity_sha256,
            transformers_version=getattr(transformers, "__version__", "unknown"),
            tokenizers_version=getattr(tokenizers, "__version__", "unknown"),
            report_run_id=run_id,
        )
    except Exception as exc:
        err_msg = f"Post-load audit execution error: {type(exc).__name__}: {exc}"
        _write_json_report(
            args.out_json,
            {
                "report_schema_version": "r6_v6",
                "report_run_id": run_id,
                "core_lock_sha256": core_lock_sha256,
                "model_tag": args.model_tag,
                "model_identity_sha256": model_identity_sha256,
                "device": str(device),
                "dtype": str(target_dtype),
                "attn_implementation": "unknown",
                "max_prompt_len": int(args.max_prompt_len),
                "thresholds": thresholds,
                "datasets": {},
                "pooled_flip_rate": 1.0,
                "total_eval": 0,
                "total_flips_v2_vs_ref": 0,
                "gate_status": "FAIL",
                "gate_failures": [err_msg],
            },
        )
        print(f"[FAIL] {err_msg}", file=sys.stderr)
        sys.exit(2)

    if results.get("gate_status") != "PASS" or results.get("gate_failures"):
        for msg in results.get("gate_failures", []):
            print(f"[FAIL] {msg}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
