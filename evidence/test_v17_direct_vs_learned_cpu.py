#!/usr/bin/env python3
"""CPU Pre-Flight Unit Tests & 2-Step Gradient Micro-Proof for Stage 1A (run_rlvr_v17_direct_vs_learned_gpu.py).

Verifies all three mandatory pre-GPU implementation checks from RLVR-Graph_TNNLS_Accept_验收与实施方案.md
plus Gate 0/1 gradient & RNG stream independence invariants on CPU in <10 seconds:
  1. One-hot direct anchor blending reproduces exact Eq. (5) LayerNorm(basis_bank[c]) * embed_rms element-by-element.
  2. Soft direct blending (T in {0.5, 1, 2}) and RestrictedAnchorSoftTokenAgent keep residual weights [C:] strictly 0.0,
     and compute Gaussian log-ratios & analytic entropy strictly over C active dimensions (zero tail dimensions).
  3. Identical (node_id, soft_prompt) yields exact identical CandidateLabelScorer scores across all arm pathways.
  4. Binary posterior (C=2) bypasses input LayerNorm (Identity) preserving continuous probability ordering, while
     post-blend LayerNorm(llm_hidden) * embed_rms remains intact.
  5. 2-step GSPO 6+0 gradient micro-proof on both RestrictedAnchorSoftTokenAgent (C-dim) and LatentSoftTokenAgent
     (64-dim) confirms non-zero parameter gradients, finite loss, zero frozen-LLM drift, and independent deterministic
     RNG streams across distinct (split_id, train_seed, arm_name) tuples.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile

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

from core.ledger import compute_sha256
from core.llm_scoring import CandidateLabelScorer, PreTokenizedPrompts
from gspo_nsr_loss import GSPONSRLoss
from run_rlvr_gpu import LatentSoftTokenAgent
from run_rlvr_v17_direct_vs_learned_gpu import (
    STATIC_TIE_BREAK_ORDER,
    RestrictedAnchorSoftTokenAgent,
    _cell_arm_seed,
    _check_cell_resume_state,
    _check_fp32_expand_trigger,
    _expected_arms_for_config,
    _inspect_existing_ledger_cells,
    _score_and_measure_deploy_cost,
    _select_best_static_arm,
    _select_stratified_local_positions,
    build_hard_anchor_weights,
    build_soft_anchor_weights,
    map_weights_to_llm_embeds,
    parse_args,
)


class _ToyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self) -> None:
        self._vocab = {"<pad>": 0, "<eos>": 1}

    def _tok_id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = len(self._vocab) + 2
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False):
        toks = text.strip().split()
        return [self._tok_id(t) % 60 + 2 for t in toks] if toks else [2]

    def __call__(self, texts, add_special_tokens: bool = True, truncation: bool = False, padding: bool = False, **kwargs):
        if isinstance(texts, str):
            return {"input_ids": self.encode(texts, add_special_tokens=add_special_tokens)}
        return {"input_ids": [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]}


class _ToyCausalLM(nn.Module):
    """Tiny deterministic causal LM supporting inputs_embeds, attention_mask, position_ids, past_key_values."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": hidden_size, "_attn_implementation": "eager"})()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(
        self,
        inputs_embeds=None,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=False,
        output_hidden_states=False,
        **kwargs,
    ):
        x = inputs_embeds if inputs_embeds is not None else self.embed(input_ids)
        # Position-aware deterministic mixing (depends on position_ids + prefix state)
        pos_scale = (position_ids.float().unsqueeze(-1) + 1.0) * 0.05 if position_ids is not None else 0.0
        if past_key_values is not None:
            ctx = past_key_values[0][0]  # [B, 1, H]
            h = torch.tanh(self.proj(x + 0.3 * ctx + pos_scale))
        else:
            # Causal prefix mean over valid tokens
            if attention_mask is not None:
                m = attention_mask.float().unsqueeze(-1)
                csum = (x * m).cumsum(dim=1)
                denom = m.cumsum(dim=1).clamp_min(1.0)
                ctx_seq = csum / denom
            else:
                ctx_seq = x.cumsum(dim=1) / torch.arange(1, x.shape[1] + 1, device=x.device).float().view(1, -1, 1)
            h = torch.tanh(self.proj(x + 0.3 * ctx_seq + pos_scale))
        logits = self.lm_head(h)
        pkv = ((h[:, -1:, :].detach(), h[:, -1:, :].detach()),) if use_cache else None
        return type("Out", (), {"logits": logits, "last_hidden_state": h, "past_key_values": pkv})()


def run_all_checks() -> None:
    torch.manual_seed(42)
    device = torch.device("cpu")
    num_classes = 7
    d_lat = 11  # 7 class anchors + 4 residual anchors (exact Cora layout)
    phrase_tokens = 4
    llm_hidden = 16
    embed_rms = 0.73

    basis_bank = torch.randn(d_lat, phrase_tokens, llm_hidden)
    probe_probs = F.softmax(torch.randn(12, num_classes) * 1.5, dim=-1)

    # --- CHECK 1: One-hot Hard direct anchor reproduces exact Eq. (5) element-by-element ---
    w_hard = build_hard_anchor_weights(probe_probs, d_lat)
    assert float(w_hard[:, num_classes:].abs().max().item()) == 0.0, "Hard weights leaked into residual anchors!"
    emb_hard = map_weights_to_llm_embeds(w_hard, basis_bank, embed_rms)
    pred_cls = torch.argmax(probe_probs, dim=-1)
    ref_hard = F.layer_norm(basis_bank[pred_cls], (llm_hidden,)) * embed_rms
    max_err_hard = float((emb_hard - ref_hard).abs().max().item())
    assert max_err_hard < 1e-6, f"Check 1 FAILED: one-hot max_err={max_err_hard}"
    # Also confirm that naively passing one-hot through softmax (LatentSoftTokenAgent) DOES alter weights!
    ag_full_ref = LatentSoftTokenAgent(basis_bank, embed_rms=embed_rms, in_dim=64)
    emb_wrong_softmax = ag_full_ref.map_to_llm_embeds(w_hard)
    diff_vs_wrong = float((emb_hard - emb_wrong_softmax).abs().max().item())
    assert diff_vs_wrong > 1e-2, f"Expected softmax on one-hot to differ from exact one-hot, got {diff_vs_wrong}"
    print(f"[PASS Check 1] One-hot exact Eq.(5) parity: max_err={max_err_hard:.2e} (vs naive softmax diff={diff_vs_wrong:.3f})")

    # --- CHECK 2: Soft direct blend & Restricted C-dim Learned Routing strictly zero residuals & C-dim log-ratio ---
    for t_val in (0.5, 1.0, 2.0):
        w_soft = build_soft_anchor_weights(probe_probs, d_lat, temperature=t_val)
        res_max = float(w_soft[:, num_classes:].abs().max().item())
        sum_err = float((w_soft.sum(dim=-1) - 1.0).abs().max().item())
        assert res_max == 0.0 and sum_err < 1e-6, f"Check 2 Soft(T={t_val}) failed: res={res_max}, sum_err={sum_err}"
        emb_soft = map_weights_to_llm_embeds(w_soft, basis_bank, embed_rms)
        assert emb_soft.shape == (12, phrase_tokens, llm_hidden) and bool(torch.isfinite(emb_soft).all().item())

    ag_c = RestrictedAnchorSoftTokenAgent(
        basis_bank=basis_bank, embed_rms=embed_rms, in_dim=num_classes, active_dim=num_classes, use_in_norm=True
    )
    mu_c, std_c, _ = ag_c.encode_params(probe_probs)
    assert tuple(mu_c.shape) == (12, 1, num_classes), f"Expected C-dim mu [12,1,{num_classes}], got {tuple(mu_c.shape)}"
    z_c = ag_c.projector.sample_rollouts(mu_c, std_c, num_samples=6)
    lp_c = ag_c.projector.coord_log_prob(z_c, mu_c, std_c)
    assert tuple(lp_c.shape) == (12, 6, 1, num_classes), f"Log-prob must be strictly C-dim, got {tuple(lp_c.shape)}"
    assert int(lp_c[0, 0].numel()) == num_classes, "Log-prob per rollout must have exactly C active scalars"
    w_c_full = ag_c.weights_from_z(mu_c)
    res_c_max = float(w_c_full[:, num_classes:].abs().max().item())
    assert res_c_max == 0.0, f"Restricted C-dim agent leaked residual weights: {res_c_max}"
    # Mutating residual anchors [C:] must NOT change RestrictedAnchorSoftTokenAgent embeddings at all!
    basis_mut = basis_bank.clone()
    basis_mut[num_classes:] = torch.randn_like(basis_mut[num_classes:]) * 999.0
    emb_c_orig = ag_c.map_to_llm_embeds(mu_c)
    ag_c_mut = copy.deepcopy(ag_c)
    ag_c_mut.basis_bank.copy_(basis_mut)
    emb_c_mut = ag_c_mut.map_to_llm_embeds(mu_c)
    mut_diff = float((emb_c_orig - emb_c_mut).abs().max().item())
    assert mut_diff == 0.0, f"Restricted C-dim embeddings depended on residual anchors: diff={mut_diff}"
    print(f"[PASS Check 2] Soft(T) & Restricted C-dim: residual_max=0.0, lp_shape={tuple(lp_c.shape)}, residual_mutation_diff={mut_diff:.1e}")

    # --- CHECK 3: Identical (node_id, soft_prompt) yields exact identical candidate scores across arms ---
    tok = _ToyTokenizer()
    llm = _ToyCausalLM(vocab_size=64, hidden_size=llm_hidden)
    prompts = [f"Node {i} text alpha beta gamma delta" for i in range(12)]
    class_names = [f"ClassName_{c}" for c in range(num_classes)]
    ptok = PreTokenizedPrompts(tok, prompts, max_length=64)
    scorer = CandidateLabelScorer(tok, class_names, device=device)
    node_ids = torch.arange(6, dtype=torch.long)

    # Construct identical soft prompt via (a) Direct weights and (b) Restricted agent weights
    z_fixed = torch.randn(6, 1, num_classes)
    w_from_ag = ag_c.weights_from_z(z_fixed)
    emb_path_a = map_weights_to_llm_embeds(w_from_ag, basis_bank, embed_rms)
    emb_path_b = ag_c.map_to_llm_embeds(z_fixed)
    e_a, m_a = ptok.build_left_padded_inputs(llm.get_input_embeddings(), node_ids, soft_tokens=emb_path_a, device=device)
    e_b, m_b = ptok.build_left_padded_inputs(llm.get_input_embeddings(), node_ids, soft_tokens=emb_path_b, device=device)
    sc_a, _ = scorer.score_batch(llm, e_a, m_a, kv_chunk_rows=6, need_hidden=False)
    sc_b, _ = scorer.score_batch(llm, e_b, m_b, kv_chunk_rows=6, need_hidden=False)
    sc_diff = float((sc_a - sc_b).abs().max().item())
    assert sc_diff == 0.0, f"Check 3 FAILED: identical prompt produced score diff {sc_diff}"
    print(f"[PASS Check 3] Cross-arm score invariance on identical (node, soft_prompt): max_diff={sc_diff:.1e}")

    # --- CHECK 4: Binary C=2 posterior bypasses input LayerNorm while preserving post-blend LayerNorm ---
    p_bin = torch.tensor([[0.90, 0.10], [0.60, 0.40], [0.51, 0.49]], dtype=torch.float32)
    ag_bin_noln = RestrictedAnchorSoftTokenAgent(
        basis_bank=basis_bank[:8], embed_rms=embed_rms, in_dim=2, active_dim=2, use_in_norm=False
    )
    assert isinstance(ag_bin_noln.projector.in_norm, nn.Identity)
    mu_bin = ag_bin_noln.encode_params(p_bin)[0].squeeze(1)
    # Distinct confidence levels must produce distinct embeddings (unlike LayerNorm(2) which collapses all p>0.5 to [+1,-1])
    dist_90_51 = float((mu_bin[0] - mu_bin[2]).norm().item())
    assert dist_90_51 > 1e-3, f"Binary No-LN failed to separate p=0.90 vs p=0.51: dist={dist_90_51}"
    print(f"[PASS Check 4] Binary C=2 No-LN preserves ranking confidence: ||mu(0.90)-mu(0.51)||={dist_90_51:.4f}")

    # --- CHECK 5: 2-step GSPO 6+0 gradient micro-proof + zero frozen LLM drift + independent RNG seeds ---
    llm_before = {k: v.detach().clone() for k, v in llm.state_dict().items()}
    crit = GSPONSRLoss(
        clip_eps=0.12, eta_cf=1.0, cf_baseline_mix=0.0, lambda_psr=1.0, lambda_nsr=1.1,
        lambda_cf_repel=0.0, wrong_nsr_floor=0.08, entropy_floor=0.25, entropy_coef=0.03,
        ratio_mode="gspo", ablation_mode="no_cf", verify_lock=False,
    )
    for lbl, ag_test, x_in in (
        ("Restricted_C_dim", ag_c, probe_probs[:6]),
        ("Full_64_dim", ag_full_ref, torch.randn(6, 64)),
    ):
        opt = torch.optim.AdamW(ag_test.projector.parameters(), lr=2.8e-2, weight_decay=1e-4)
        w0 = ag_test.projector.mu_head.weight.detach().clone()
        grad_norms = []
        for _step in range(2):
            with torch.no_grad():
                mu_o, std_o, _ = ag_test.encode_params(x_in)
                z_s = ag_test.projector.sample_rollouts(mu_o, std_o, num_samples=6)
                lp_o = ag_test.projector.coord_log_prob(z_s, mu_o, std_o)
                r_fake = torch.tensor([[1, 0, 1, 0, 0, 1]] * 6, dtype=torch.float32)
            mu_n, std_n, _ = ag_test.encode_params(x_in)
            lp_n = ag_test.projector.coord_log_prob(z_s, mu_n, std_n)
            ent = ag_test.projector.analytic_entropy(std_n, normalize_by_dim=True)
            loss, _ = crit(lp_n, lp_o, r_fake, entropy_per_dim=ent)
            loss = loss + 0.02 * (mu_n.mean(dim=0) ** 2).mean()
            assert torch.isfinite(loss), f"{lbl} non-finite loss"
            opt.zero_grad()
            loss.backward()
            gn = float(sum(p.grad.norm().item() for p in ag_test.projector.parameters() if p.grad is not None))
            grad_norms.append(gn)
            opt.step()
        delta_w = float((ag_test.projector.mu_head.weight.detach() - w0).norm().item())
        assert all(g > 0.0 for g in grad_norms) and delta_w > 0.0, f"{lbl} dead gradient: {grad_norms}, dw={delta_w}"
        print(f"[PASS Check 5:{lbl}] 2-step grads={[round(g, 4) for g in grad_norms]}, ||dW||={delta_w:.4f}")

    # Verify frozen LLM untouched
    for k, v in llm.state_dict().items():
        assert torch.equal(v, llm_before[k]), f"Frozen LLM drifted on {k}"

    # Verify independent RNG streams across (split_id, train_seed, arm) & deterministic static tie-break
    s_set = {
        _cell_arm_seed(s, ts, arm)
        for s in (0, 1)
        for ts in (0, 1, 2)
        for arm in ("learned_same_input_c_anchors", "learned_full_hv_all_anchors", "shared_const_6p0")
    }
    assert len(s_set) == 18, f"Seed collision across (split, train_seed, arm): {len(s_set)}/18"
    assert _select_best_static_arm({"direct_hard_anchor": 0.70, "direct_soft_t1.0": 0.70}) == "direct_hard_anchor"
    assert _select_best_static_arm({"direct_hard_anchor": 0.70, "direct_soft_t0.5": 0.72, "direct_soft_t2.0": 0.72}) == "direct_soft_t0.5"
    assert set(STATIC_TIE_BREAK_ORDER) == {"direct_hard_anchor", "direct_soft_t1.0", "direct_soft_t0.5", "direct_soft_t2.0"}
    exp_arms = _expected_arms_for_config((0.5, 1.0, 2.0))
    assert "direct_soft_t1.0" in exp_arms and "direct_soft_t1" not in exp_arms
    print("[PASS Check 6] Independent (split, train_seed, arm) seeds (18/18 unique) & deterministic static tie-break verified.")

    # --- CHECK 7: Class-stratified FP32 audit selector & Dual-Arm / +0.02 expansion trigger ---
    # Imbalanced 10-class test set (n=512), selecting n=64 must cover every class with 6..7 nodes
    y_imb = np.concatenate([np.full(120, 0), np.full(80, 1), *[np.full(39, c) for c in range(2, 10)]])[:512]
    pos_a = _select_stratified_local_positions(y_imb, 64, seed=316)
    pos_b = _select_stratified_local_positions(y_imb, 64, seed=316)
    assert np.array_equal(pos_a, pos_b) and pos_a.size == 64 and len(set(pos_a.tolist())) == 64
    cls_cnts = np.bincount(y_imb[pos_a], minlength=10)
    assert int(cls_cnts.min()) >= 6 and int(cls_cnts.max()) <= 7, f"Unbalanced stratified FP32 audit: {cls_cnts}"

    # Dual-arm + 0.02 threshold trigger tests
    trig0, r0 = _check_fp32_expand_trigger(
        {"direct_val_best": 0.75, "learned_full_hv_all_anchors": 0.50, "learned_same_input_c_anchors": 0.65},
        {"direct_val_best": 0.75, "learned_full_hv_all_anchors": 0.52, "learned_same_input_c_anchors": 0.64},
        threshold=0.02,
    )
    assert not trig0 and r0 == [], f"Unexpected trigger: {r0}"
    trig1, r1 = _check_fp32_expand_trigger(
        {"direct_val_best": 0.70, "learned_full_hv_all_anchors": 0.71, "learned_same_input_c_anchors": 0.68},
        {"direct_val_best": 0.70, "learned_full_hv_all_anchors": 0.69, "learned_same_input_c_anchors": 0.68},
        threshold=0.02,
    )
    assert trig1 and "sign_flip_full_vs_direct" in r1
    trig2, r2 = _check_fp32_expand_trigger(
        {"direct_val_best": 0.70, "learned_full_hv_all_anchors": 0.73, "learned_same_input_c_anchors": 0.68},
        {"direct_val_best": 0.70, "learned_full_hv_all_anchors": 0.71, "learned_same_input_c_anchors": 0.68},
        threshold=0.02,
    )
    assert trig2 and "threshold_0.02_cross_full_vs_direct" in r2
    trig3, r3 = _check_fp32_expand_trigger(
        {"direct_val_best": 0.70, "learned_full_hv_all_anchors": 0.60, "learned_same_input_c_anchors": 0.725},
        {"direct_val_best": 0.70, "learned_full_hv_all_anchors": 0.60, "learned_same_input_c_anchors": 0.715},
        threshold=0.02,
    )
    assert trig3 and "threshold_0.02_cross_same_vs_direct" in r3
    print(f"[PASS Check 7] Stratified FP32 audit (10-class counts={cls_cnts.tolist()}) & dual-arm/+0.02 triggers verified.")

    # --- CHECK 8: Fail-closed cell-level resume guard (all B-2 / r3/resume positive & negative cases) ---
    import hashlib as _hl
    from core.ledger import make_protocol_fingerprint as _mk_fp

    with tempfile.TemporaryDirectory() as td:
        lp = os.path.join(td, "ledger.jsonl")
        npzp = os.path.join(td, "qwen15__pubmed__s3__ts0.npz")
        ckptp = os.path.join(td, "qwen15__pubmed__s3__ts0.pt")
        ck = ("qwen15", "pubmed", 3, 0)
        assert _check_cell_resume_state(ck, exp_arms, {}, npzp, ckptp) == "run"

        # Orphaned .npz must raise
        np.savez_compressed(npzp, dummy=np.array([1]))
        try:
            _check_cell_resume_state(ck, exp_arms, {}, npzp, ckptp)
            raise AssertionError("Expected RuntimeError on orphaned .npz")
        except RuntimeError:
            pass

        # Build valid realistic .npz with matching IDs, labels, audit indices, and per-arm score arrays
        te_ids_arr = np.arange(16, dtype=np.int64)
        va_ids_arr = np.arange(100, 108, dtype=np.int64)
        y_te_arr = np.arange(16, dtype=np.int64) % 3
        y_va_arr = np.arange(8, dtype=np.int64) % 3
        aud_pos_arr = _select_stratified_local_positions(y_te_arr, 64, 3 + 313)
        npz_dict = {
            "test_node_ids": te_ids_arr,
            "y_test": y_te_arr,
            "val_node_ids": va_ids_arr,
            "y_val": y_va_arr,
            "fp32_audit_local_positions": aud_pos_arr,
            "fp32_audit_node_ids": te_ids_arr[aud_pos_arr],
        }
        for arm in exp_arms:
            npz_dict[f"scores__{arm}"] = np.zeros((16, 3), dtype=np.float32)
            npz_dict[f"val_scores__{arm}"] = np.zeros((8, 3), dtype=np.float32)
        for a_aud in ("direct_val_best", "learned_same_input_c_anchors", "learned_full_hv_all_anchors"):
            npz_dict[f"fp32_aud_scores__{a_aud}"] = np.zeros((16, 3), dtype=np.float32)
        np.savez_compressed(npzp, **npz_dict)
        torch.save({"ok": True}, ckptp)
        npz_sha = compute_sha256(npzp)
        ckpt_sha = compute_sha256(ckptp)
        te_ids_sha = _hl.sha256(te_ids_arr.tobytes()).hexdigest()
        va_ids_sha = _hl.sha256(va_ids_arr.tobytes()).hexdigest()
        dsha_hex = "1" * 64
        ssha_hex = "2" * 64
        bsha_hex = "3" * 64
        psha_hex = "4" * 64
        msha_hex = "5" * 64
        emb_hex = "6" * 64
        emb_full_hex = "f" * 64
        kf_ok = {"config.json": "a" * 64, "tokenizer_config.json": "b" * 64, "tokenizer.json": "c" * 64, "generation_config.json": "d" * 64}
        fp_true = _mk_fp({
            "mode": "v17_direct_vs_learned",
            "scorer_version": "v2_aligned_pos_ids",
            "attn_implementation": "eager",
            "model_tag": "qwen15",
            "dataset": "pubmed",
            "split_id": 3,
            "train_seed": 0,
            "data_file_sha256": dsha_hex,
            "split_mask_sha256": ssha_hex,
            "basis_bank_sha256": bsha_hex,
            "probe_post_sha256": psha_hex,
            "test_ids_sha256": te_ids_sha,
            "val_ids_sha256": va_ids_sha,
            "temp_grid": [0.5, 1.0, 2.0],
            "posterior_in_norm": "auto",
        })

        def _make_base_rows():
            rows_out = []
            for arm in exp_arms:
                rows_out.append({
                    "dataset": "pubmed",
                    "arm": arm,
                    "split_id": 3,
                    "seed": 0,
                    "config": {
                        "mode": "v17_direct_vs_learned",
                        "scorer_version": "v2_aligned_pos_ids",
                        "model_tag": "qwen15",
                        "train_seed": 0,
                        "dtype": "torch.float32",
                        "protocol_fingerprint": fp_true,
                        "model_identity_sha256": msha_hex,
                        "embed_weight_head_4096_f32_sha256": emb_hex,
                        "embed_weight_full_f32_sha256": emb_full_hex,
                        "key_file_sha256": dict(kf_ok),
                        "data_file_sha256": dsha_hex,
                        "split_mask_sha256": ssha_hex,
                        "basis_bank_sha256": bsha_hex,
                        "probe_post_sha256": psha_hex,
                        "test_ids_sha256": te_ids_sha,
                        "val_ids_sha256": va_ids_sha,
                        "test_node_count": 16,
                        "val_node_count": 8,
                        "attn_implementation": "eager",
                        "temp_grid": [0.5, 1.0, 2.0],
                        "posterior_in_norm": "auto",
                        "val_cap": 192,
                        "test_cap": 512,
                        "max_prompt_len": 256,
                        "eval_batch_size": 32,
                        "fp32_audit_n": 64,
                        "fp32_threshold": 0.02,
                        "fp32_audit": {"enabled": True, "audit_n": 16, "decision_threshold": 0.02, "expanded_to_full_test": False},
                        "node_scores_npz_sha256": npz_sha,
                        "cell_checkpoint_pt_sha256": ckpt_sha,
                    },
                })
            return rows_out

        def _write_rows(rows_list):
            with open(lp, "w", encoding="utf-8") as fh:
                for rr in rows_list:
                    fh.write(json.dumps(rr) + "\n")
            return _inspect_existing_ledger_cells(lp)

        cells_ok = _write_rows(_make_base_rows())
        pre_ok = {
            "mode": "v17_direct_vs_learned",
            "scorer_version": "v2_aligned_pos_ids",
            "attn_implementation": "eager",
            "dtype": "torch.float32",
            "model_identity_sha256": msha_hex,
            "embed_weight_head_4096_f32_sha256": emb_hex,
            "embed_weight_full_f32_sha256": emb_full_hex,
            "key_file_sha256": dict(kf_ok),
            "data_file_sha256": dsha_hex,
            "split_mask_sha256": ssha_hex,
            "temp_grid": [0.5, 1.0, 2.0],
            "posterior_in_norm": "auto",
            "val_cap": 192,
            "test_cap": 512,
            "max_prompt_len": 256,
            "eval_batch_size": 32,
            "fp32_audit_n": 64,
            "fp32_threshold": 0.02,
        }
        assert _check_cell_resume_state(ck, exp_arms, cells_ok, npzp, ckptp, expected_fp=fp_true, expected_pre_checks=pre_ok) == "skip"
        assert _check_cell_resume_state(ck, exp_arms, cells_ok, npzp, ckptp, expected_fp=None, expected_pre_checks=pre_ok) == "skip"

        # Passing neither expected_fp nor expected_pre_checks on an existing cell must fail closed
        try:
            _check_cell_resume_state(ck, exp_arms, cells_ok, npzp, ckptp, expected_fp=None, expected_pre_checks=None)
            raise AssertionError("Expected RuntimeError when skipping without fp or pre_checks")
        except RuntimeError:
            pass

        # Every changed model/runtime parameter must fail closed (mirrors r3/resume.py & r3/inject.py)
        for bad_k, bad_v in (
            ("data_file_sha256", "9" * 64),
            ("split_mask_sha256", "8" * 64),
            ("model_identity_sha256", "7" * 64),
            ("embed_weight_head_4096_f32_sha256", "e" * 64),
            ("embed_weight_full_f32_sha256", "0" * 64),
            ("dtype", "torch.bfloat16"),
            ("temp_grid", [0.5, 1.0]),
            ("posterior_in_norm", "none"),
            ("test_cap", 450),
            ("max_prompt_len", 32),
            ("eval_batch_size", 8),
            ("fp32_audit_n", 128),
        ):
            bad_pre = dict(pre_ok)
            bad_pre[bad_k] = bad_v
            try:
                _check_cell_resume_state(ck, exp_arms, cells_ok, npzp, ckptp, expected_fp=None, expected_pre_checks=bad_pre)
                raise AssertionError(f"Expected RuntimeError on pre_checks mismatch for {bad_k}")
            except RuntimeError:
                pass

        # v22/v23 B1 checks: missing val_node_count, fractional count, NaN threshold, tampered audit_n/decision_threshold, seed=9, train_seed=0.5, CLI nan, shape/NaN/missing FP32 arrays
        for desc, mutator in (
            ("missing val_node_count with changed test", lambda rs: (rs[0]["config"].update(test_node_count=15), rs[0]["config"].pop("val_node_count"))),
            ("fractional test_node_count", lambda rs: [rr["config"].update(test_node_count=16.5) for rr in rs]),
            ("fp32_threshold nan string", lambda rs: [rr["config"].update(fp32_threshold="nan") for rr in rs]),
            ("tampered fp32_audit.audit_n", lambda rs: [rr["config"]["fp32_audit"].update(audit_n=1) for rr in rs]),
            ("top-level seed=9 only", lambda rs: rs[0].update(seed=9)),
            ("fractional config.train_seed=0.5", lambda rs: rs[0]["config"].update(train_seed=0.5)),
            ("tampered fp32_audit.decision_threshold=0.95", lambda rs: rs[0]["config"]["fp32_audit"].update(decision_threshold=0.95)),
        ):
            rs_mut = _make_base_rows()
            mutator(rs_mut)
            try:
                _check_cell_resume_state(ck, exp_arms, _write_rows(rs_mut), npzp, ckptp, expected_fp=None, expected_pre_checks=pre_ok)
                raise AssertionError(f"Expected RuntimeError for v22/v23 B1 tamper case: {desc}")
            except RuntimeError:
                pass

        # CLI --fp32-threshold nan vs finite ledger must fail closed
        bad_cli_nan = dict(pre_ok, fp32_threshold=float("nan"))
        try:
            _check_cell_resume_state(ck, exp_arms, cells_ok, npzp, ckptp, expected_fp=None, expected_pre_checks=bad_cli_nan)
            raise AssertionError("Expected RuntimeError on non-finite expected fp32_threshold")
        except RuntimeError:
            pass

        # Rehashed .npz mutations: 1-column truncation, NaN score entry, deleted FP32 audit array/indices must all fail closed
        for desc, arr_mut in (
            ("1-col static truncation", lambda d: d.update(scores__direct_hard_anchor=d["scores__direct_hard_anchor"][:, :1])),
            ("NaN static score", lambda d: d["scores__direct_hard_anchor"].__setitem__((0, 0), float("nan"))),
            ("missing fp32_aud_scores", lambda d: d.pop("fp32_aud_scores__direct_val_best")),
            ("missing fp32_audit_local_positions", lambda d: d.pop("fp32_audit_local_positions")),
            ("missing fp32_audit_node_ids", lambda d: d.pop("fp32_audit_node_ids")),
        ):
            d_bad = {k: v.copy() for k, v in npz_dict.items()}
            arr_mut(d_bad)
            npzp_bad = os.path.join(td, f"bad_{desc.replace(' ', '_')}.npz")
            np.savez_compressed(npzp_bad, **d_bad)
            sha_bad = compute_sha256(npzp_bad)
            rs_bad = _make_base_rows()
            for rr in rs_bad:
                rr["config"]["node_scores_npz_sha256"] = sha_bad
            try:
                _check_cell_resume_state(ck, exp_arms, _write_rows(rs_bad), npzp_bad, ckptp, expected_fp=None, expected_pre_checks=pre_ok)
                raise AssertionError(f"Expected RuntimeError on rehashed .npz tamper: {desc}")
            except RuntimeError:
                pass

        # v24 B-01 expanded-audit trigger & cross-arm consistency checks (N=24 > audit_n=12 triggering full expansion)
        te24 = np.arange(24, dtype=np.int64)
        y24 = np.arange(24, dtype=np.int64) % 3
        pos12 = _select_stratified_local_positions(y24, 12, 3 + 313)
        d_exp = {
            "test_node_ids": te24, "y_test": y24,
            "val_node_ids": va_ids_arr, "y_val": y_va_arr,
            "fp32_audit_local_positions": pos12, "fp32_audit_node_ids": te24[pos12],
        }
        sc_good = np.zeros((24, 3), dtype=np.float32)
        sc_good[np.arange(24), y24] = 1.0
        sc_bad = np.zeros((24, 3), dtype=np.float32)
        for arm in exp_arms:
            d_exp[f"scores__{arm}"] = sc_good.copy() if arm == "learned_same_input_c_anchors" else sc_bad.copy()
            d_exp[f"val_scores__{arm}"] = np.zeros((8, 3), dtype=np.float32)
        for a_aud in ("direct_val_best", "learned_same_input_c_anchors", "learned_full_hv_all_anchors"):
            d_exp[f"fp32_aud_scores__{a_aud}"] = sc_bad[pos12].copy()  # flips same_vs_direct across 0.02!
            d_exp[f"fp32_full_scores__{a_aud}"] = sc_bad.copy()
        npzp_exp = os.path.join(td, "exp_ok.npz")
        np.savez_compressed(npzp_exp, **d_exp)
        sha_exp = compute_sha256(npzp_exp)
        te24_sha = _hl.sha256(te24.tobytes()).hexdigest()
        fp_exp = _mk_fp({
            "mode": "v17_direct_vs_learned", "scorer_version": "v2_aligned_pos_ids", "attn_implementation": "eager",
            "model_tag": "qwen15", "dataset": "pubmed", "split_id": 3, "train_seed": 0,
            "data_file_sha256": dsha_hex, "split_mask_sha256": ssha_hex, "basis_bank_sha256": bsha_hex,
            "probe_post_sha256": psha_hex, "test_ids_sha256": te24_sha, "val_ids_sha256": va_ids_sha,
            "temp_grid": [0.5, 1.0, 2.0], "posterior_in_norm": "auto",
        })
        pre_exp = dict(pre_ok, fp32_audit_n=12)

        def _make_exp_rows():
            rows_e = _make_base_rows()
            for rr in rows_e:
                rr["config"].update(
                    protocol_fingerprint=fp_exp, test_ids_sha256=te24_sha, test_node_count=24,
                    fp32_audit_n=12, node_scores_npz_sha256=sha_exp,
                    fp32_audit={"enabled": True, "audit_n": 12, "decision_threshold": 0.02, "expanded_to_full_test": True},
                )
            return rows_e

        assert _check_cell_resume_state(ck, exp_arms, _write_rows(_make_exp_rows()), npzp_exp, ckptp, expected_fp=None, expected_pre_checks=pre_exp) == "skip"
        # First arm only set False, or ALL arms falsely set False while trigger recomputes True, or missing/NaN full array must fail closed
        for desc_e, mut_e, edit_e in (
            ("first arm expanded=False only", lambda rs: next(r for r in rs if r["arm"] == sorted(exp_arms)[0])["config"]["fp32_audit"].update(expanded_to_full_test=False), None),
            ("all arms expanded=False contradicting trigger", lambda rs: [r["config"]["fp32_audit"].update(expanded_to_full_test=False) for r in rs], None),
            ("first arm False + dropped full Direct", lambda rs: next(r for r in rs if r["arm"] == sorted(exp_arms)[0])["config"]["fp32_audit"].update(expanded_to_full_test=False), lambda d: d.pop("fp32_full_scores__direct_val_best")),
            ("first arm False + NaN full Direct", lambda rs: next(r for r in rs if r["arm"] == sorted(exp_arms)[0])["config"]["fp32_audit"].update(expanded_to_full_test=False), lambda d: d["fp32_full_scores__direct_val_best"].__setitem__((0, 0), float("nan"))),
        ):
            rs_e = _make_exp_rows()
            mut_e(rs_e)
            npz_use = npzp_exp
            if edit_e is not None:
                d_m = {k: v.copy() for k, v in d_exp.items()}
                edit_e(d_m)
                npz_use = os.path.join(td, f"exp_{desc_e.replace(' ', '_')}.npz")
                np.savez_compressed(npz_use, **d_m)
                sh_m = compute_sha256(npz_use)
                for rr in rs_e:
                    rr["config"]["node_scores_npz_sha256"] = sh_m
            try:
                _check_cell_resume_state(ck, exp_arms, _write_rows(rs_e), npz_use, ckptp, expected_fp=None, expected_pre_checks=pre_exp)
                raise AssertionError(f"Expected RuntimeError for v24 expanded-audit tamper: {desc_e}")
            except RuntimeError:
                pass
        # Upfront rejection of non-finite --fp32-threshold on fresh run_direct_vs_learned invocation
        from run_rlvr_v17_direct_vs_learned_gpu import run_direct_vs_learned
        try:
            run_direct_vs_learned(parse_args(["--fp32-threshold", "nan"]))
            raise AssertionError("Expected ValueError on NaN --fp32-threshold at run_direct_vs_learned entry")
        except ValueError:
            pass

        # v22 D1 check: explicit CLI flags matching parser defaults MUST override --config-json
        from run_rlvr_v15_micro_gpu import _collect_model_file_provenance

        scr_cfg = os.path.join(_THIS_DIR, "SCREEN_CONFIG_v18_noncora_qwen15.json")
        if os.path.isfile(scr_cfg):
            a_cfg = parse_args(["--config-json", scr_cfg])
            assert a_cfg.test_cap == 512 and a_cfg.eval_batch_size == 32
            a_cli = parse_args(["--config-json", scr_cfg, "--test-cap", "0", "--eval-batch-size", "64"])
            assert a_cli.test_cap == 0 and a_cli.eval_batch_size == 64, (a_cli.test_cap, a_cli.eval_batch_size)
        # v22 D1 check: 4097th embedding element mutation MUST change full embedding hash
        mdir_emb = os.path.join(td, "emb_m")
        os.makedirs(mdir_emb, exist_ok=True)
        open(os.path.join(mdir_emb, "config.json"), "w", encoding="utf-8").write("{}")
        emb_t = nn.Embedding(128, 64)
        p1 = _collect_model_file_provenance(mdir_emb, emb_t)
        with torch.no_grad():
            emb_t.weight.view(-1)[4096] += 1.0
        p2 = _collect_model_file_provenance(mdir_emb, emb_t)
        assert p1["embed_weight_head_4096_f32_sha256"] == p2["embed_weight_head_4096_f32_sha256"]
        assert p1["embed_weight_full_f32_sha256"] != p2["embed_weight_full_f32_sha256"]

        # Uniform wrong fingerprint across ALL arms must fail closed even at early skip (expected_fp=None)
        rows_bad_fp = _make_base_rows()
        for rr in rows_bad_fp:
            rr["config"]["protocol_fingerprint"] = "a" * 24
        try:
            _check_cell_resume_state(ck, exp_arms, _write_rows(rows_bad_fp), npzp, ckptp, expected_fp=None, expected_pre_checks=pre_ok)
            raise AssertionError("Expected RuntimeError on uniform wrong protocol_fingerprint")
        except RuntimeError:
            pass

        # Omitting fingerprint on first arm ONLY must fail closed
        rows_miss_fp = _make_base_rows()
        del rows_miss_fp[0]["config"]["protocol_fingerprint"]
        try:
            _check_cell_resume_state(ck, exp_arms, _write_rows(rows_miss_fp), npzp, ckptp, expected_fp=None, expected_pre_checks=pre_ok)
            raise AssertionError("Expected RuntimeError on single-arm omitted protocol_fingerprint")
        except RuntimeError:
            pass

        # Omitting cell_checkpoint_pt_sha256 on ALL arms must fail closed
        rows_no_pt = _make_base_rows()
        for rr in rows_no_pt:
            del rr["config"]["cell_checkpoint_pt_sha256"]
        try:
            _check_cell_resume_state(ck, exp_arms, _write_rows(rows_no_pt), npzp, ckptp, expected_fp=None, expected_pre_checks=pre_ok)
            raise AssertionError("Expected RuntimeError when all .pt hashes are omitted")
        except RuntimeError:
            pass

        # Tampering test_node_count (1 vs 16 in npz) must fail closed
        rows_bad_cnt = _make_base_rows()
        for rr in rows_bad_cnt:
            rr["config"]["test_node_count"] = 1
        try:
            _check_cell_resume_state(ck, exp_arms, _write_rows(rows_bad_cnt), npzp, ckptp, expected_fp=None, expected_pre_checks=pre_ok)
            raise AssertionError("Expected RuntimeError on ledger vs npz test_node_count mismatch")
        except RuntimeError:
            pass

        # Partial cell (missing last arm) must fail closed
        rows_partial = _make_base_rows()[:-1]
        try:
            _check_cell_resume_state(ck, exp_arms, _write_rows(rows_partial), npzp, ckptp, expected_fp=None, expected_pre_checks=pre_ok)
            raise AssertionError("Expected RuntimeError on partial cell")
        except RuntimeError:
            pass
    print("[PASS Check 8] Fail-closed cell resume guard verified (clean skip + all 16 model/runtime/fp/pt/npz tamper rejects).")

    # --- CHECK 9: End-to-end single-node deploy timing & frozen SCREEN_CONFIG parsing ---
    def _toy_score_nodes(idx_t, st_t):
        e_t, m_t = ptok.build_left_padded_inputs(llm.get_input_embeddings(), idx_t, soft_tokens=st_t, device=device)
        sc_t, _ = scorer.score_batch(llm, e_t, m_t, kv_chunk_rows=6, need_hidden=False)
        return sc_t

    sc_dep, dep_dict = _score_and_measure_deploy_cost(
        _toy_score_nodes,
        node_ids,
        emb_path_b,
        device,
        n_single=3,
        make_single_soft_fn=lambda nb_1: ag_c.map_to_llm_embeds(ag_c.encode_params(probe_probs[nb_1])[0]),
    )
    assert sc_dep.shape == (6, num_classes)
    for k_dep in (
        "deploy_single_node_ms",
        "deploy_route_only_single_node_ms",
        "deploy_e2e_single_node_ms",
        "deploy_batch_sec",
        "deploy_batch_nodes_per_sec",
    ):
        assert k_dep in dep_dict and dep_dict[k_dep] > 0.0, f"Invalid deploy key {k_dep}: {dep_dict}"

    cfg_fp = os.path.join(_THIS_DIR, "SCREEN_CONFIG_v18_noncora_qwen15.json")
    if os.path.isfile(cfg_fp):
        pa = parse_args(["--config-json", cfg_fp, "--datasets", "pubmed", "--split-ids", "3"])
        assert pa.datasets == ["pubmed"] and pa.split_ids == [3]
        assert pa.train_seeds == [0] and pa.val_cap == 192 and pa.test_cap == 512 and pa.eval_batch_size == 32
        assert abs(pa.fp32_threshold - 0.02) < 1e-12
    print(f"[PASS Check 9] E2E single-node deploy timing ({dep_dict['deploy_e2e_single_node_ms']:.2f}ms) & SCREEN_CONFIG CLI override verified.")
    print("[V17_STAGE1A_CPU_PREFLIGHT_ALL_PASS]")


if __name__ == "__main__":
    run_all_checks()
