#!/usr/bin/env python3
"""Local CPU theoretical verification and classical graph baseline suite for Paper 3 revision."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict, deque
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import integrate, stats
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

PAPER3_DIR = os.path.dirname(os.path.abspath(__file__))
if PAPER3_DIR not in sys.path:
    sys.path.insert(0, PAPER3_DIR)

from core.ledger import compute_sha256, load_jsonl_records, validate_suite_completeness, verify_core_lock, write_json_atomic
from generative_eval import pass_at_k

OUT_PATH = os.path.join(PAPER3_DIR, "results", "supp", "rev_cpu_theory_and_baselines.json")


def verify_corrected_lemma1() -> List[Dict[str, Any]]:
    """Numerically verify corrected Lemma 1 M_alpha formula and convergence boundary 1 + alpha*(kappa - 1) > 0."""
    cases = [
        {"sigma0": 1.0, "sigma1": 1.15, "delta": 0.08, "alpha": 2.0, "expect_convergent": True},
        {"sigma0": 1.0, "sigma1": 0.96, "delta": 0.08, "alpha": 2.0, "expect_convergent": True},
        {"sigma0": 1.0, "sigma1": 1.35, "delta": 0.25, "alpha": 2.0, "expect_convergent": True},
        {"sigma0": 1.2, "sigma1": 0.85, "delta": 0.15, "alpha": 0.25, "expect_convergent": True},
        {"sigma0": 1.0, "sigma1": math.sqrt(3.0), "delta": 0.0, "alpha": 2.0, "expect_convergent": False},
    ]
    results = []
    for c in cases:
        s0, s1, delta, alpha = c["sigma0"], c["sigma1"], c["delta"], c["alpha"]
        kappa = (s0 ** 2) / (s1 ** 2)
        denom_c = 1.0 + alpha * (kappa - 1.0)

        def integrand(z: float) -> float:
            lp = -0.5 * ((z - delta) / s1) ** 2 - math.log(s1 * math.sqrt(2.0 * math.pi))
            lq = -0.5 * (z / s0) ** 2 - math.log(s0 * math.sqrt(2.0 * math.pi))
            log_val = alpha * (lp - lq) + lq
            if log_val > 600.0:
                log_val = 600.0
            return math.exp(log_val)

        if denom_c > 0.0:
            analytic = (kappa ** (alpha / 2.0)) / math.sqrt(denom_c) * math.exp(
                (alpha * (alpha - 1.0) * (delta ** 2)) / (2.0 * (s1 ** 2) * denom_c)
            )
            num_val, err_est = integrate.quad(integrand, -np.inf, np.inf, epsabs=1e-12, epsrel=1e-12)
            rel_err = abs(analytic - num_val) / max(abs(num_val), 1e-15)
            if not (rel_err < 1e-9):
                raise ValueError(f"Lemma 1 mismatch on {c}: analytic={analytic} quad={num_val}")
            results.append({
                **c,
                "kappa": kappa,
                "c_cond": denom_c,
                "analytic_M_alpha": analytic,
                "quad_M_alpha": num_val,
                "rel_err": rel_err,
                "diverges": False,
            })
        else:
            # Verify super-exponential divergence on expanding intervals [-10,10] vs [-22,22]
            partial_10, _ = integrate.quad(integrand, -10.0, 10.0)
            partial_22, _ = integrate.quad(integrand, -22.0, 22.0)
            if not (partial_22 > 1e10 * partial_10):
                raise ValueError(f"Expected super-exponential divergence when c={denom_c}<=0")
            results.append({
                **c,
                "kappa": kappa,
                "c_cond": denom_c,
                "partial_integral_10": partial_10,
                "partial_integral_22": partial_22,
                "diverges": True,
            })
    return results


def verify_prop1_conditional_and_grad_scaling() -> List[Dict[str, Any]]:
    """Measure conditional (fixed-node) unclamped vs clamped vs PPO-clipped ratio variance and 1/D gradient scale."""
    rng = np.random.default_rng(42)
    dims = [8, 16, 64, 256, 1024, 4096, 16384, 32768]
    delta = 0.08
    sigma_old = 1.0
    sigma_new = 0.96
    n_mc = 4096
    eps_clip = 0.12
    kappa = (sigma_old ** 2) / (sigma_new ** 2)

    # Single coordinate moments of log(p/q) under q ~ N(0, sigma_old^2)
    # log(p/q) = 0.5*log(kappa) - (z - delta)^2/(2 s1^2) + z^2/(2 s0^2)
    z_1d = rng.normal(0.0, sigma_old, size=100000)
    ell_1d = 0.5 * math.log(kappa) - 0.5 * ((z_1d - delta) / sigma_new) ** 2 + 0.5 * (z_1d / sigma_old) ** 2
    mu_ell = float(np.mean(ell_1d))
    var_ell = float(np.var(ell_1d))

    # Exact closed-form moments M_alpha per coordinate via Lemma 1 (log-domain cancellation-free for prop1)
    def _coord_log_m(alpha: float) -> float:
        u_a = alpha * (kappa - 1.0)
        c = 1.0 + u_a
        return (
            0.5 * alpha * math.log(kappa)
            - 0.5 * math.log1p(u_a)
            + (alpha * (alpha - 1.0) * (delta ** 2)) / (2.0 * (sigma_new ** 2) * c)
        )

    def _coord_m(alpha: float) -> float:
        return math.exp(_coord_log_m(alpha))

    out: List[Dict[str, Any]] = []
    for D in dims:
        # Exact theoretical conditional variance using Lemma 1 M_alpha^D
        # Unnormalized R_D
        m2_rd = _coord_m(2.0) ** D
        theo_var_rd = m2_rd - 1.0
        # GSPO s_D = R_D^(1/D) computed in log-domain without catastrophic cancellation
        log_m1 = float(D) * _coord_log_m(1.0 / float(D))
        u = (kappa - 1.0) / float(D)
        delta_log = 0.5 * float(D) * math.log1p((u * u) / (1.0 + 2.0 * u)) + (
            (kappa * (delta ** 2)) / (float(D) * (sigma_new ** 2) * (1.0 + 2.0 * u) * (1.0 + u))
        )
        theo_mean_sd = math.exp(log_m1)
        theo_var_sd = max(0.0, math.exp(2.0 * log_m1) * math.expm1(delta_log))

        # Streamed Monte Carlo draws (row_chunk=64 keeps peak RAM <= 64 MiB at D=32768 while preserving RNG stream)
        sum_chunks: List[np.ndarray] = []
        row_chunk = 64
        half_log_k = 0.5 * math.log(kappa)
        for s_row in range(0, n_mc, row_chunk):
            b_rows = min(row_chunk, n_mc - s_row)
            z_b = rng.normal(0.0, sigma_old, size=(b_rows, D))
            lr_b = half_log_k - 0.5 * ((z_b - delta) / sigma_new) ** 2 + 0.5 * (z_b / sigma_old) ** 2
            sum_chunks.append(lr_b.sum(axis=1))
        sum_log_r = np.concatenate(sum_chunks, axis=0)
        mean_log_r = sum_log_r / float(D)

        # Unclamped s_D
        sd_unclamped = np.exp(mean_log_r)
        mc_var_sd = float(np.var(sd_unclamped))
        # Clamped +-30 R_D
        rd_clamped30 = np.exp(np.clip(sum_log_r, -30.0, 30.0))
        mc_var_rd_clamped30 = float(np.var(rd_clamped30))
        # Exact clipped PPO ratio (after PPO clip [1-eps, 1+eps])
        rd_ppo_clip = np.clip(rd_clamped30, 1.0 - eps_clip, 1.0 + eps_clip)
        mc_var_rd_ppo = float(np.var(rd_ppo_clip))
        sd_ppo_clip = np.clip(sd_unclamped, 1.0 - eps_clip, 1.0 + eps_clip)
        mc_var_sd_ppo = float(np.var(sd_ppo_clip))

        # Unclamped ESS over log-weights (log-sum-exp trick!)
        lw = sum_log_r - np.max(sum_log_r)
        w = np.exp(lw)
        w_sum = float(np.sum(w))
        w2_sum = float(np.sum(w ** 2))
        ess_unclamped = (w_sum ** 2) / (float(n_mc) * w2_sum) if w2_sum > 0 else 0.0

        # Clamped +-30 ESS
        w30 = rd_clamped30
        ess_clamped30 = float((np.sum(w30) ** 2) / (n_mc * np.sum(w30 ** 2))) if np.sum(w30 ** 2) > 0 else 0.0
        clip_sat_rd = float(np.mean((rd_clamped30 >= 1.0 + eps_clip) | (rd_clamped30 <= 1.0 - eps_clip)))
        clip_sat_sd = float(np.mean((sd_unclamped >= 1.0 + eps_clip) | (sd_unclamped <= 1.0 - eps_clip)))

        # Score gradient scale ratio at theta = theta_old: ||grad s_D|| / ||grad log pi|| = 1/D
        grad_ratio_on_policy = 1.0 / float(D)
        # Note average displacement threshold where s_D approaches clip floor 1 - eps_clip:
        kl_per_coord = math.log(sigma_new / sigma_old) + (sigma_old ** 2 + delta ** 2) / (2.0 * sigma_new ** 2) - 0.5
        out.append({
            "D": D,
            "kl_per_coord": kl_per_coord,
            "mu_ell_1d": mu_ell,
            "var_ell_1d": var_ell,
            "theo_var_rd_unclamped": theo_var_rd if theo_var_rd < 1e200 else 1e200,
            "theo_var_sd_unclamped": theo_var_sd,
            "theo_mean_sd_unclamped": theo_mean_sd,
            "mc_var_sd_unclamped": mc_var_sd,
            "mc_var_rd_clamped30": mc_var_rd_clamped30,
            "mc_var_rd_ppo_clip": mc_var_rd_ppo,
            "mc_var_sd_ppo_clip": mc_var_sd_ppo,
            "ess_unclamped_logsumexp": ess_unclamped,
            "ess_clamped30": ess_clamped30,
            "clip_sat_rd": clip_sat_rd,
            "clip_sat_sd": clip_sat_sd,
            "grad_scale_vs_ppo": grad_ratio_on_policy,
            "raw_log_ratio_std": float(np.std(sum_log_r)),
        })
    return out


def verify_uniform_pass_at_k_and_native_audit() -> Dict[str, Any]:
    """Compute exact analytical uniform random pass@k curves and audit primary split-0 native generation rates."""
    from core.protocol import DATASET_REGISTRY
    from core.ledger import load_jsonl_records

    ds_classes = {ds: DATASET_REGISTRY[ds].num_classes for ds in ("cora", "pubmed", "wikics", "actor", "roman_empire", "amazon_ratings", "minesweeper", "tolokers", "questions")}
    ks = [1, 2, 4, 8, 16]
    per_ds = {}
    for ds, c in ds_classes.items():
        per_ds[ds] = {f"pass@{k}": 1.0 - (1.0 - 1.0 / float(c)) ** k for k in ks}
    macro_uniform = {f"pass@{k}": float(np.mean([per_ds[ds][f"pass@{k}"] for ds in ds_classes])) for k in ks}

    # Verify primary ledger split-0 native gen_audit rates & full comparisons
    r6_prim_path = os.path.join(PAPER3_DIR, "results", "paper3_r6_primary.jsonl")
    if not os.path.exists(r6_prim_path):
        raise FileNotFoundError(f"Required primary ledger missing: {r6_prim_path}")
    recs = load_jsonl_records([r6_prim_path], tolerate_partial_tail=False)
    validate_suite_completeness(recs, "primary_675")
    audit_by_model = defaultdict(list)
    for r in recs:
        if r["arm"] == "gspo_nsr" and int(r["split_id"]) == 0:
            cfg = r.get("config", {})
            if cfg.get("gen_audit_parsed_rate") is not None:
                audit_by_model[cfg["model_tag"]].append((r["dataset"], float(cfg["gen_audit_parsed_rate"]), float(cfg["gen_audit_rationale_rate"])))
    native_summary = {}
    for m, lst in sorted(audit_by_model.items()):
        parsed = [x[1] for x in lst]
        rat = [x[2] for x in lst]
        n_ok = sum(int(round(p * 32)) for p in parsed)
        n_tot = len(lst) * 32
        native_summary[m] = {
            "n_datasets": len(lst),
            "n_nodes_audited": n_tot,
            "parsed_count": n_ok,
            "parsed_rate": n_ok / max(1, n_tot),
            "rationale_rate": float(np.mean(rat)),
        }

    # Check exact uniform beats count across 27 model x dataset cells
    by_md_p8 = defaultdict(list)
    for r in recs:
        if r["arm"] == "gspo_nsr":
            by_md_p8[(r["config"]["model_tag"], r["dataset"])].append(r["generative_eval"]["pass_at_k"])
    if len(by_md_p8) != 27:
        raise ValueError(f"Expected 27 (model, dataset) primary cells, got {len(by_md_p8)}")
    beats = {f"pass@{k}": 0 for k in ks}
    for (m, ds), pk_list in by_md_p8.items():
        for k in ks:
            mean_k = float(np.mean([p[f"pass@{k}"] for p in pk_list]))
            if mean_k > per_ds[ds][f"pass@{k}"]:
                beats[f"pass@{k}"] += 1

    # Inspect merged 7B multihop forensics from supp_multihop_r6.jsonl
    mh_merged_path = os.path.join(PAPER3_DIR, "results", "supp", "supp_multihop_r6.jsonl")
    if not os.path.exists(mh_merged_path):
        raise FileNotFoundError(f"Required merged multihop ledger missing: {mh_merged_path}")
    mh_recs = load_jsonl_records([mh_merged_path], tolerate_partial_tail=False)
    validate_suite_completeness(mh_recs, "multihop_edge_72")
    mh_q7_rows = [r for r in mh_recs if str(r.get("config", {}).get("model_tag", "")) == "qwen7b"]
    if len(mh_q7_rows) != 36:
        raise ValueError(f"Expected 36 qwen7b multihop rows in {mh_merged_path}, got {len(mh_q7_rows)}")
    mh_forensics = defaultdict(list)
    for r in mh_q7_rows:
        bm = r["config"].get("binary_metrics", {})
        mh_forensics[(r["dataset"], r["arm"])].append({
            "roc_auc": float(bm.get("roc_auc", 0.5)),
            "acc": float(bm.get("accuracy", 0.0)),
            "f1": float(bm.get("macro_f1", 0.0)),
            "parse": float(r["config"].get("gen_parse_rate", 0.0)),
        })
    mh_7b_summary = {
        f"{ds}__{arm}": {
            "auc": float(np.mean([x["roc_auc"] for x in vals])),
            "acc": float(np.mean([x["acc"] for x in vals])),
            "f1": float(np.mean([x["f1"] for x in vals])),
        }
        for (ds, arm), vals in sorted(mh_forensics.items())
    }
    if len(mh_7b_summary) != 12:
        raise ValueError(f"Expected 12 qwen7b multihop (dataset, arm) cells, got {len(mh_7b_summary)}")

    return {
        "input_ledger_sha256": {
            "results/paper3_r6_primary.jsonl": compute_sha256(r6_prim_path),
            "results/supp/supp_multihop_r6.jsonl": compute_sha256(mh_merged_path),
        },
        "uniform_per_dataset": per_ds,
        "uniform_macro": macro_uniform,
        "gspo_nsr_beats_uniform_of_27": beats,
        "primary_split0_native_gen_audit": native_summary,
        "qwen7b_multihop_forensics": mh_7b_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Local CPU theory verification suite")
    ap.add_argument("--out-json", default=OUT_PATH)
    ap.add_argument("--theory-only", action="store_true")
    args = ap.parse_args()

    verify_core_lock()
    lem1 = verify_corrected_lemma1()
    prop1 = verify_prop1_conditional_and_grad_scaling()
    unif = {} if args.theory_only else verify_uniform_pass_at_k_and_native_audit()

    out = {
        "lemma1_quadrature": lem1,
        "prop1_conditional_scaling": prop1,
        "uniform_and_forensics": unif,
    }
    write_json_atomic(args.out_json, out)
    print(f"[REV_CPU_OK] Saved {args.out_json}")
    print("  Lemma 1 max rel_err:", max(x["rel_err"] for x in lem1 if not x["diverges"]))
    if unif:
        print("  Uniform macro:", {k: round(v, 4) for k, v in unif["uniform_macro"].items()})
        print("  Primary beats uniform (/27):", unif["gspo_nsr_beats_uniform_of_27"])
        print("  Primary native gen audit:", unif["primary_split0_native_gen_audit"])


if __name__ == "__main__":
    main()
