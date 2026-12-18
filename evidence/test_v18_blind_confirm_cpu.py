#!/usr/bin/env python3
"""CPU Pre-Flight Unit Tests for v18 Pre-Registered Blind Confirmation Runner (run_v18_blind_confirm_gpu.py).

Verifies:
  1. Same-trajectory calibration (_build_per_split_basis_trajectory) produces BIT-FOR-BIT identical step-16 basis_bank
     to v17 _build_per_split_basis_lowmem, identical extra_b residual anchors between step 16 and step 64, and non-zero
     prototype evolution from step 16 to step 64.
  2. Zero-leakage invariance of all four frozen readout rules (orig_mean_lp, total_seq_lp, minus_val_unp,
     val_nearest_centroid): permuting/mutating y_test does NOT alter predicted labels for any rule.
  3. Synthetic mechanistic recovery:
     - Length-asymmetry offset broken under orig_mean_lp is 100% recovered by minus_val_unp (zero test fitting).
     - Equal-length class offset broken under BOTH orig_mean_lp and total_seq_lp is 100% recovered by val_nearest_centroid
       fitted strictly on validation anchor score vectors.
  4. Fail-closed blind cell resume guard (rejects orphaned .npz/.pt, skips hash-verified cells, rejects hash tamper).
  5. Protocol JSON schema integrity (BLIND_CONFIRM_PROTOCOL_v18.json).
"""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile

import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SIBLING_PKG = os.path.join(os.path.dirname(_THIS_DIR), "paper3_rlvr_graph_r6")
PKG_ROOT = _THIS_DIR if os.path.isdir(os.path.join(_THIS_DIR, "core")) else _SIBLING_PKG
for _p in (_THIS_DIR, PKG_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.ledger import compute_sha256
from core.llm_scoring import CandidateLabelScorer, PreTokenizedPrompts
from core.protocol import DATASET_REGISTRY
from run_rlvr_v17_direct_vs_learned_gpu import _build_per_split_basis_lowmem, _tensor_sha256_f32
from run_v18_blind_confirm_gpu import (
    _build_per_split_basis_trajectory,
    _check_blind_resume,
    _load_completed_cells,
    evaluate_frozen_readout_rules,
    fit_val_nearest_centroids,
    predict_val_nearest_centroid,
)
from test_v17_direct_vs_learned_cpu import _ToyCausalLM, _ToyTokenizer


def run_all_tests() -> None:
    torch.manual_seed(7)
    device = torch.device("cpu")
    llm_hidden = 16
    num_classes = 3
    tok = _ToyTokenizer()
    llm = _ToyCausalLM(vocab_size=64, hidden_size=llm_hidden)
    embed_layer = llm.get_input_embeddings()
    embed_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-3).item())
    prompts = [f"Node {i} text alpha beta gamma" for i in range(48)]
    class_names = ["Diabetes_Mellitus_Experimental", "Diabetes_Mellitus_Type_1", "Diabetes_Mellitus_Type_2"]
    ptok = PreTokenizedPrompts(tok, prompts, max_length=32)
    scorer = CandidateLabelScorer(tok, class_names, device=device)
    train_idx = torch.arange(36, dtype=torch.long)
    y_all = torch.arange(48, dtype=torch.long) % num_classes

    # --- TEST 1: Bit-for-bit step-16 parity + shared extra_b + non-zero 16->64 update ---
    ref_16 = _build_per_split_basis_lowmem(
        llm, embed_layer, embed_rms, scorer, ptok, train_idx, y_all,
        split_id=5, num_classes=num_classes, llm_hidden=llm_hidden, device=device,
        micro_bs=4, kv_chunk_rows=12,
    )
    traj = _build_per_split_basis_trajectory(
        llm, embed_layer, embed_rms, scorer, ptok, train_idx, y_all,
        split_id=5, num_classes=num_classes, llm_hidden=llm_hidden, device=device,
        checkpoints=(16, 64), micro_bs=4, kv_chunk_rows=12,
    )
    assert _tensor_sha256_f32(traj[16]) == _tensor_sha256_f32(ref_16), "Step-16 basis_bank drifted from v17 reference!"
    assert torch.equal(traj[16][num_classes:], traj[64][num_classes:]), "Residual anchors extra_b differed between step 16 and 64!"
    proto_delta = float((traj[64][:num_classes] - traj[16][:num_classes]).norm().item())
    assert proto_delta > 1e-4, f"Prototypes did not evolve from step 16 to 64: delta={proto_delta}"
    print(f"[PASS Test 1] Step-16 SHA bit-for-bit parity verified, extra_b identical, ||proto64-proto16||={proto_delta:.4f}")

    # --- TEST 2: Zero-leakage & synthetic recovery for length bias and equal-length offset ---
    rng = np.random.RandomState(123)
    n_val, n_test = 60, 90
    val_anc = np.arange(n_val) % 3
    test_anc = np.arange(n_test) % 3
    y_test = test_anc.copy()
    y_test_shuffled = rng.permutation(y_test)

    # Case A: Equal-length classes [7,7,7] where class 1 anchor has score vector [-2.0, -0.9, -0.5] (argmax wrongly picks 2!)
    val_sc = np.zeros((n_val, 3), dtype=np.float64)
    test_sc = np.zeros((n_test, 3), dtype=np.float64)
    proto_vecs = np.array([
        [-0.3, -2.0, -2.0],
        [-2.0, -0.9, -0.5],  # Class 1 anchor still distinct in shape, but default argmax picks Class 2!
        [-2.0, -2.0, -0.2],
    ])
    for i in range(n_val):
        val_sc[i] = proto_vecs[val_anc[i]] + rng.normal(0, 0.02, size=3)
    for i in range(n_test):
        test_sc[i] = proto_vecs[test_anc[i]] + rng.normal(0, 0.02, size=3)

    cents = fit_val_nearest_centroids(val_sc, val_anc, 3)
    unp_bias = np.array([-0.6, -0.6, -0.6])
    res_a = evaluate_frozen_readout_rules(
        ds="pubmed", test_scores=test_sc, y_test=y_test, probe_pred_test=test_anc,
        class_lengths=[7, 7, 7], val_unprompted_mean=unp_bias, val_centroids=cents, class_names=class_names,
    )
    res_shuf = evaluate_frozen_readout_rules(
        ds="pubmed", test_scores=test_sc, y_test=y_test_shuffled, probe_pred_test=test_anc,
        class_lengths=[7, 7, 7], val_unprompted_mean=unp_bias, val_centroids=cents, class_names=class_names,
    )
    assert res_a["orig_mean_lp"]["probe_agree_rate"] < 0.70
    assert res_a["total_seq_lp"]["probe_agree_rate"] < 0.70  # Equal lengths cannot separate!
    assert res_a["val_nearest_centroid"]["probe_agree_rate"] == 1.0  # Nearest centroid recovers 100%!
    # Zero test-label leakage: probe_agree_n must be identical regardless of y_test!
    for rname in res_a:
        assert res_a[rname]["probe_agree_n"] == res_shuf[rname]["probe_agree_n"], f"Test label leakage in {rname}!"

    # Case B: Length-asymmetry bias [3, 5, 1] with unprompted offset [-0.5, -0.3, -3.0]
    unp_len = np.array([-0.5, -0.3, -3.0])
    sc_len = np.zeros((n_test, 3), dtype=np.float64)
    for i in range(n_test):
        # Each anchor boosts its own class by +2.4 above unprompted baseline -> class 2 reaches -0.6 < -0.3 (class 1)!
        sc_len[i] = unp_len.copy()
        sc_len[i, test_anc[i]] += 2.4
    res_b = evaluate_frozen_readout_rules(
        ds="pubmed", test_scores=sc_len, y_test=y_test, probe_pred_test=test_anc,
        class_lengths=[3, 5, 1], val_unprompted_mean=unp_len, val_centroids=None, class_names=class_names,
    )
    assert res_b["orig_mean_lp"]["probe_agree_rate"] < 0.70
    assert res_b["minus_val_unp"]["probe_agree_rate"] == 1.0
    print("[PASS Test 2] Zero-leakage & synthetic recovery (equal-length -> nearest_centroid 100%, length-bias -> minus_val_unp 100%).")

    # --- TEST 3: Fail-closed blind resume guard (all B-2 / r3/resume positive & negative cases) ---
    with tempfile.TemporaryDirectory() as td:
        lp = os.path.join(td, "blind.jsonl")
        npzp = os.path.join(td, "qwen15__pubmed__s5.npz")
        ckptp = os.path.join(td, "qwen15__pubmed__s5.pt")
        ck = ("qwen15", "pubmed", 5)
        assert _check_blind_resume(ck, {}, npzp, ckptp) == "run"
        np.savez_compressed(npzp, a=np.array([1]))
        try:
            _check_blind_resume(ck, {}, npzp, ckptp)
            raise AssertionError("Expected orphan failure")
        except RuntimeError:
            pass
        # Build realistic blind .npz matching 192 val / 512 test, all protocol static arms (4 at 16, 3 at 64), & learned seed arrays
        import hashlib as _hl

        te_ids_b = np.arange(512, dtype=np.int64)
        va_ids_b = np.arange(192, dtype=np.int64)
        te_ids_sha_b = _hl.sha256(te_ids_b.tobytes()).hexdigest()
        va_ids_sha_b = _hl.sha256(va_ids_b.tobytes()).hexdigest()
        y_val_b = np.arange(192, dtype=np.int64) % 3
        npz_b_dict = {
            "test_node_ids": te_ids_b,
            "y_test": np.arange(512, dtype=np.int64) % 3,
            "val_node_ids": va_ids_b,
            "y_val": y_val_b,
            "scores__raw_probe": np.zeros((512, 3), dtype=np.float32),
            "val_scores__raw_probe": np.zeros((192, 3), dtype=np.float32),
            "scores__unprompted": np.zeros((512, 3), dtype=np.float32),
            "val_scores__unprompted": np.zeros((192, 3), dtype=np.float32),
            "scores__learned_same_input_c_anchors__ts0": np.zeros((512, 3), dtype=np.float32),
            "val_scores__learned_same_input_c_anchors__ts0": np.zeros((192, 3), dtype=np.float32),
            "scores__learned_same_input_c_anchors__ts1": np.zeros((512, 3), dtype=np.float32),
            "val_scores__learned_same_input_c_anchors__ts1": np.zeros((192, 3), dtype=np.float32),
        }
        # Give direct_hard_anchor strictly higher val accuracy (1.0) than direct_soft_t2.0 (1/3) so non-winning static choice is testable
        val_hard_perfect = np.zeros((192, 3), dtype=np.float32)
        val_hard_perfect[np.arange(192), y_val_b] = 1.0
        for _st, _arms in ((16, ("direct_hard_anchor", "direct_soft_t0.5", "direct_soft_t1.0", "direct_soft_t2.0")), (64, ("direct_hard_anchor", "direct_soft_t0.5", "direct_soft_t1.0"))):
            for _sa in _arms:
                npz_b_dict[f"scores__cal_{_st}__{_sa}"] = np.zeros((512, 3), dtype=np.float32)
                npz_b_dict[f"val_scores__cal_{_st}__{_sa}"] = val_hard_perfect.copy() if _sa == "direct_hard_anchor" else np.zeros((192, 3), dtype=np.float32)
        np.savez_compressed(npzp, **npz_b_dict)
        torch.save({"ok": 1}, ckptp)
        mp_ok = {
            "model_identity_sha256": "1" * 64,
            "embed_weight_head_4096_f32_sha256": "2" * 64,
            "embed_weight_full_f32_sha256": "7" * 64,
            "key_file_sha256": {"config.json": "3" * 64, "tokenizer_config.json": "4" * 64, "tokenizer.json": "5" * 64, "generation_config.json": "6" * 64},
        }
        meta_ok = {
            "protocol_sha256": "a" * 64,
            "part": "part1_qwen15",
            "role": "unseen_s5",
            "data_file_sha256": "b" * 64,
            "split_mask_sha256": "c" * 64,
            "attn_implementation": "eager",
            "dtype": "torch.float32",
            "scorer_version": "v2_aligned_pos_ids",
            "val_ids_sha256": va_ids_sha_b,
            "test_ids_sha256": te_ids_sha_b,
            "val_cap": 192,
            "test_cap": 512,
            "eval_batch_size": 32,
            "cal_micro_bs": 4,
            "cal_kv_chunk": 32,
            "eval_kv_chunk": 64,
            "max_prompt_len": 256,
            "cal_steps": [16, 64],
            "model_provenance": mp_ok,
            "expected_learned_seeds": {
                "learned_same_input_c_anchors": [0, 1],
                "learned_full_hv_all_anchors": [],
            },
        }

        def _make_rule_entry(correct: int, probe_agree_n: int, n_test: int = 512):
            return {
                "accuracy": float(correct) / float(n_test),
                "macro_f1": float(correct) / float(n_test),
                "probe_agree_rate": float(probe_agree_n) / float(n_test),
                "correct": int(correct),
                "probe_agree_n": int(probe_agree_n),
                "n_test": int(n_test),
            }

        def _make_sa_entry(is_hard: bool, val_acc: float):
            corr = 512 if is_hard else 171
            rules = {
                "orig_mean_lp": _make_rule_entry(corr, 512),
                "total_seq_lp": _make_rule_entry(corr, 512),
                "minus_val_unp": _make_rule_entry(corr, 512),
            }
            if is_hard:
                rules["val_nearest_centroid"] = _make_rule_entry(corr, 512)
            return {"val_orig_primary": val_acc, "embed_disp": 0.1, "readout_rules": rules}

        def _base_rec():
            sa16 = {a: _make_sa_entry(a == "direct_hard_anchor", 1.0 if a == "direct_hard_anchor" else float(1.0 / 3.0)) for a in ("direct_hard_anchor", "direct_soft_t0.5", "direct_soft_t1.0", "direct_soft_t2.0")}
            sa64 = {a: _make_sa_entry(a == "direct_hard_anchor", 1.0 if a == "direct_hard_anchor" else float(1.0 / 3.0)) for a in ("direct_hard_anchor", "direct_soft_t0.5", "direct_soft_t1.0")}
            lr_rules = {
                "orig_mean_lp": _make_rule_entry(256, 410),
                "total_seq_lp": _make_rule_entry(256, 410),
                "minus_val_unp": _make_rule_entry(256, 410),
                "val_nearest_centroid": _make_rule_entry(256, 410),
            }
            cxc_ok = {
                "n_val_diag": 63,
                "readout_matrix": [[63, 0, 0], [0, 63, 0], [0, 0, 63]],
                "diag_nominal_rates": [1.0, 1.0, 1.0],
                "mean_own_margins": [1.0, 1.0, 1.0],
                "mean_scores": [[0.0, -1.0, -1.0], [-1.0, 0.0, -1.0], [-1.0, -1.0, 0.0]],
            }
            return {
                "model_tag": "qwen15", "dataset": "pubmed", "split_id": 5,
                "class_names": list(DATASET_REGISTRY["pubmed"].class_names),
                "protocol_sha256": "a" * 64, "part": "part1_qwen15", "role": "unseen_s5",
                "data_file_sha256": "b" * 64, "split_mask_sha256": "c" * 64, "attn_implementation": "eager",
                "dtype": "torch.float32", "scorer_version": "v2_aligned_pos_ids",
                "val_ids_sha256": va_ids_sha_b, "test_ids_sha256": te_ids_sha_b,
                "val_cap": 192, "test_cap": 512, "val_node_count": 192, "test_node_count": 512,
                "eval_batch_size": 32, "cal_micro_bs": 4, "cal_kv_chunk": 32, "eval_kv_chunk": 64,
                "max_prompt_len": 256, "cal_steps": [16, 64],
                "model_provenance": dict(mp_ok),
                "cxc_val_diag": {"cal_16": copy.deepcopy(cxc_ok), "cal_64": copy.deepcopy(cxc_ok)},
                "trajectory_2x2": {
                    "cal_16": {
                        "cal_steps": 16,
                        "basis_sha256": "8" * 64,
                        "chosen_static_arm_orig": "direct_hard_anchor",
                        "direct_val_best_orig": copy.deepcopy(sa16["direct_hard_anchor"]),
                        "static_arms": sa16,
                    },
                    "cal_64": {
                        "cal_steps": 64,
                        "basis_sha256": "9" * 64,
                        "chosen_static_arm_orig": "direct_hard_anchor",
                        "direct_val_best_orig": copy.deepcopy(sa64["direct_hard_anchor"]),
                        "static_arms": sa64,
                    },
                },
                "learned_arms": {
                    "learned_same_input_c_anchors": [
                        {"train_seed": 0, "readout_rules": copy.deepcopy(lr_rules)},
                        {"train_seed": 1, "readout_rules": copy.deepcopy(lr_rules)},
                    ],
                    "learned_full_hv_all_anchors": [],
                },
                "npz_sha256": compute_sha256(npzp), "ckpt_sha256": compute_sha256(ckptp),
            }

        with open(lp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(_base_rec()) + "\n")
        done = _load_completed_cells(lp)
        assert _check_blind_resume(ck, done, npzp, ckptp, expected_meta=meta_ok) == "skip"
        # Missing expected_meta or any protocol/data/split/model/runtime/seed mismatch must fail closed
        try:
            _check_blind_resume(ck, done, npzp, ckptp, expected_meta=None)
            raise AssertionError("Expected failure when expected_meta is omitted")
        except RuntimeError:
            pass
        mp_swapped = dict(mp_ok)
        mp_swapped["embed_weight_head_4096_f32_sha256"] = "f" * 64
        mp_tail_swapped = dict(mp_ok)
        mp_tail_swapped["embed_weight_full_f32_sha256"] = "e" * 64
        for bad_k, bad_v in (
            ("protocol_sha256", "d" * 64),
            ("data_file_sha256", "e" * 64),
            ("split_mask_sha256", "f" * 64),
            ("val_cap", 128),
            ("eval_batch_size", 16),
            ("cal_steps", [16]),
            ("model_provenance", mp_swapped),
            ("model_provenance", mp_tail_swapped),
            ("expected_learned_seeds", {"learned_same_input_c_anchors": [0], "learned_full_hv_all_anchors": []}),
        ):
            bad_m = dict(meta_ok)
            bad_m[bad_k] = bad_v
            try:
                _check_blind_resume(ck, done, npzp, ckptp, expected_meta=bad_m)
                raise AssertionError(f"Expected failure on {bad_k} mismatch")
            except RuntimeError:
                pass
        # v22/v23/v24 B-01 checks: counts, fractional split_id, missing learned readout_rules, non-winning mirrored static choice, out-of-range accuracy=8.0, swapped class_names, dropped cxc_val_diag
        def _mut_wrong_choice(r):
            tr = r["trajectory_2x2"]["cal_16"]
            tr["chosen_static_arm_orig"] = "direct_soft_t2.0"
            tr["direct_val_best_orig"] = copy.deepcopy(tr["static_arms"]["direct_soft_t2.0"])

        for desc, mutator in (
            ("test_node_count=1", lambda r: r.update(test_node_count=1)),
            ("fractional test_node_count=512.5", lambda r: r.update(test_node_count=512.5)),
            ("fractional split_id=5.5", lambda r: r.update(split_id=5.5)),
            ("deleted trajectory_2x2", lambda r: r.pop("trajectory_2x2")),
            ("fractional learned seed=0.5", lambda r: r["learned_arms"]["learned_same_input_c_anchors"][0].update(train_seed=0.5)),
            ("missing learned readout_rules", lambda r: r["learned_arms"]["learned_same_input_c_anchors"][0].pop("readout_rules")),
            ("empty direct_val_best_orig", lambda r: r["trajectory_2x2"]["cal_16"].update(direct_val_best_orig={})),
            ("missing hard readout_rules", lambda r: r["trajectory_2x2"]["cal_16"]["static_arms"]["direct_hard_anchor"].pop("readout_rules")),
            ("absent chosen_static_arm_orig", lambda r: r["trajectory_2x2"]["cal_16"].update(chosen_static_arm_orig="absent")),
            ("non-winning mirrored static choice", _mut_wrong_choice),
            ("static readout accuracy=8.0", lambda r: r["trajectory_2x2"]["cal_16"]["static_arms"]["direct_soft_t2.0"]["readout_rules"]["orig_mean_lp"].update(accuracy=8.0)),
            ("swapped class_names", lambda r: r["class_names"].reverse()),
            ("missing cxc_val_diag", lambda r: r.pop("cxc_val_diag")),
            ("missing learned val_nearest_centroid", lambda r: r["learned_arms"]["learned_same_input_c_anchors"][0]["readout_rules"].pop("val_nearest_centroid")),
            ("learned macro_f1=8.0", lambda r: r["learned_arms"]["learned_same_input_c_anchors"][0]["readout_rules"]["orig_mean_lp"].update(macro_f1=8.0)),
            ("non-integer readout correct=12.5", lambda r: r["learned_arms"]["learned_same_input_c_anchors"][0]["readout_rules"]["orig_mean_lp"].update(correct=12.5)),
            ("inconsistent cxc_val_diag row sum", lambda r: r["cxc_val_diag"]["cal_16"]["readout_matrix"][0].__setitem__(0, 64)),
            ("non-integer cxc_val_diag n_val_diag=63.5", lambda r: r["cxc_val_diag"]["cal_16"].update(n_val_diag=63.5)),
        ):
            bad_rec = _base_rec()
            mutator(bad_rec)
            with open(lp, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(bad_rec) + "\n")
            try:
                _check_blind_resume(ck, _load_completed_cells(lp), npzp, ckptp, expected_meta=meta_ok)
                raise AssertionError(f"Expected failure on v22/v23 B1 blind tamper: {desc}")
            except RuntimeError:
                pass
        # Rehashed .npz tamper probes: stripped static scores, deleted Soft(2.0) key+arrays, 1-col truncation, NaN entry, permuted test_node_ids
        for desc, rec_mut, arr_mut in (
            ("stripped all static cal scores", lambda r: None, lambda d: [d.pop(k) for k in list(d.keys()) if "__cal_" in k]),
            ("deleted Soft(2.0) key+arrays", lambda r: r["trajectory_2x2"]["cal_16"]["static_arms"].pop("direct_soft_t2.0"), lambda d: (d.pop("scores__cal_16__direct_soft_t2.0"), d.pop("val_scores__cal_16__direct_soft_t2.0"))),
            ("1-col static truncation", lambda r: None, lambda d: d.update(scores__cal_16__direct_hard_anchor=d["scores__cal_16__direct_hard_anchor"][:, :1])),
            ("NaN static score", lambda r: None, lambda d: d["scores__cal_16__direct_hard_anchor"].__setitem__((0, 0), float("nan"))),
            ("permuted test_node_ids", lambda r: None, lambda d: d.update(test_node_ids=d["test_node_ids"][::-1])),
        ):
            d_b = {k: v.copy() for k, v in npz_b_dict.items()}
            arr_mut(d_b)
            npzp_b = os.path.join(td, f"blind_{desc.replace(' ', '_').replace('(', '').replace(')', '').replace('.', '')}.npz")
            np.savez_compressed(npzp_b, **d_b)
            r_b = _base_rec()
            rec_mut(r_b)
            r_b["npz_sha256"] = compute_sha256(npzp_b)
            with open(lp, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(r_b) + "\n")
            try:
                _check_blind_resume(ck, _load_completed_cells(lp), npzp_b, ckptp, expected_meta=meta_ok)
                raise AssertionError(f"Expected failure on v23 B1 rehashed .npz tamper: {desc}")
            except RuntimeError:
                pass
        # Tamper .pt bytes -> fail closed
        with open(lp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(_base_rec()) + "\n")
        done = _load_completed_cells(lp)
        torch.save({"ok": 999}, ckptp)
        try:
            _check_blind_resume(ck, done, npzp, ckptp, expected_meta=meta_ok)
            raise AssertionError("Expected .pt hash tamper failure")
        except RuntimeError:
            pass
        torch.save({"ok": 1}, ckptp)
        np.savez_compressed(npzp, a=np.array([2]))  # Tamper .npz
        try:
            _check_blind_resume(ck, done, npzp, ckptp, expected_meta=meta_ok)
            raise AssertionError("Expected .npz hash tamper failure")
        except RuntimeError:
            pass
    print("[PASS Test 3] Fail-closed blind resume guard verified (clean skip + model/count/pt/npz/meta tamper rejects).")

    # --- TEST 4: Protocol JSON schema integrity ---
    proto_fp = os.path.join(_THIS_DIR, "BLIND_CONFIRM_PROTOCOL_v18.json")
    proto = json.load(open(proto_fp, "r", encoding="utf-8"))
    assert proto["frozen_before_opening_unseen_splits"] is True
    assert proto["factorial_2x2"]["factor_a_calibration_steps_same_trajectory"] == [16, 64]
    assert len(proto["part1_qwen15"]["cells_2x2"]) == 6
    assert len(proto["part2_vicuna7b"]["cells_2x2"]) == 3
    print(f"[PASS Test 4] Frozen protocol JSON verified ({compute_sha256(proto_fp)[:16]}...).")
    print("[V18_BLIND_CONFIRM_CPU_PREFLIGHT_ALL_PASS]")


if __name__ == "__main__":
    run_all_tests()
