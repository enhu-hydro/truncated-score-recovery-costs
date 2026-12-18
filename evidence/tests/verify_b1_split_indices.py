#!/usr/bin/env python3
"""Self-contained offline verifier for B1 split integrity, dual-backbone s=5 hashes, and 21 archived eval NPZ files.

Verifies without requiring external raw graph archives:
  1. All 29 splits archived in results/v18/verified_split_indices_v20.npz (Cora s=0..4; PubMed, Actor, WikiCS,
     Amazon-Ratings s=0..5) satisfy strict bounds, uniqueness, and mutual train/val/test disjointness.
  2. Deterministic split_mask_sha256 computed from the archived index vectors matches BOTH:
     - results/supp/npz_split_integrity_audit.json (extended to 49 splits across 9 graphs, incl. all 4 s=5 splits), and
     - every record in results/v18/blind_confirm_qwen15.jsonl, blind_confirm_vicuna7b.jsonl,
       v18_noncora_screen.jsonl, and v17_cora_pilot_s0_ts0.jsonl.
  3. All 21 archived evaluation NPZ files (1 pilot + 8 screening + 6 Qwen blind + 6 Vicuna blind) satisfy:
     - val_node_ids is a unique subset of split val_idx (zero train/test overlap) with bit-for-bit y_val parity,
     - test_node_ids is a unique subset of split test_idx (zero train/val overlap) with bit-for-bit y_test parity,
     - exact reproduction of deterministic _stratified_sub(val_idx/test_idx, y, cap, split_seed+{17,29}).
  4. Reports exact E2 cross-split node reuse counts (s=5 vs screening s=3,4 and vs primary s=0..4 test union).
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from core.data_loader import _assert_disjoint_splits, compute_split_mask_sha256  # noqa: E402
from core.ledger import compute_sha256  # noqa: E402


def _stratified_sub_np(idx_np: np.ndarray, y_all_np: np.ndarray, max_n: int, seed: int) -> np.ndarray:
    """Exact NumPy mirror of run_rlvr_rev_gpu._stratified_sub for offline split-sampling verification."""
    if max_n <= 0 or int(idx_np.size) <= int(max_n):
        return idx_np.astype(np.int64)
    rng = np.random.default_rng(int(seed))
    y_np = y_all_np[idx_np]
    picked: List[int] = []
    for c in np.unique(y_np):
        c_idx = idx_np[y_np == c]
        k = max(1, int(round(int(max_n) * len(c_idx) / float(len(idx_np)))))
        chosen = rng.choice(c_idx, size=min(k, len(c_idx)), replace=False)
        picked.extend(chosen.tolist())
    rng.shuffle(picked)
    if len(picked) > int(max_n):
        picked = picked[: int(max_n)]
    return np.asarray(picked, dtype=np.int64)


def verify_all(pkg_root: str = PKG_ROOT) -> Dict[str, object]:
    v18_dir = os.path.join(pkg_root, "results", "v18")
    split_npz_p = os.path.join(v18_dir, "verified_split_indices_v20.npz")
    audit_json_p = os.path.join(pkg_root, "results", "supp", "npz_split_integrity_audit.json")
    if not os.path.isfile(split_npz_p):
        raise FileNotFoundError(f"Missing B1 split index archive: {split_npz_p}")
    audit_doc = json.load(open(audit_json_p, "r", encoding="utf-8"))

    target_splits: Dict[str, List[int]] = {
        "cora": [0, 1, 2, 3, 4],
        "pubmed": [0, 1, 2, 3, 4, 5],
        "actor": [0, 1, 2, 3, 4, 5],
        "wikics": [0, 1, 2, 3, 4, 5],
        "amazon_ratings": [0, 1, 2, 3, 4, 5],
    }

    split_data: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
    y_by_ds: Dict[str, np.ndarray] = {}
    verified_splits = 0

    with np.load(split_npz_p, allow_pickle=True) as z:
        meta = json.loads(str(z["metadata_json"].item()))
        for ds, sids in target_splits.items():
            y_all = np.asarray(z[f"{ds}__y"], dtype=np.int64)
            y_by_ds[ds] = y_all
            n_nodes = int(y_all.size)
            ds_audit = audit_doc["datasets"][ds]
            seen_hashes = set()
            for sid in sids:
                tr = np.asarray(z[f"{ds}__s{sid}__train"], dtype=np.int64)
                va = np.asarray(z[f"{ds}__s{sid}__val"], dtype=np.int64)
                te = np.asarray(z[f"{ds}__s{sid}__test"], dtype=np.int64)
                _assert_disjoint_splits(
                    n_nodes,
                    torch.from_numpy(tr),
                    torch.from_numpy(va),
                    torch.from_numpy(te),
                    f"{ds}_s{sid}",
                )
                h = compute_split_mask_sha256(torch.from_numpy(tr), torch.from_numpy(va), torch.from_numpy(te))
                if h in seen_hashes:
                    raise ValueError(f"Duplicate split hash on {ds} s={sid}: {h}")
                seen_hashes.add(h)
                exp_entry = ds_audit["splits"][str(sid)]
                if exp_entry["split_mask_sha256"] != h:
                    raise ValueError(f"Audit JSON split_mask_sha256 mismatch on {ds} s={sid}")
                if (int(tr.size), int(va.size), int(te.size)) != (
                    int(exp_entry["n_train"]),
                    int(exp_entry["n_val"]),
                    int(exp_entry["n_test"]),
                ):
                    raise ValueError(f"Split count mismatch on {ds} s={sid}")
                if meta[f"{ds}__s{sid}"]["split_mask_sha256"] != h:
                    raise ValueError(f"Metadata split_mask_sha256 mismatch on {ds} s={sid}")
                split_data[(ds, sid)] = {"train": tr, "val": va, "test": te}
                verified_splits += 1

    # Verify JSONL ledger split_mask_sha256 & data_file_sha256 across all v18 ledgers
    checked_jsonl_rows = 0
    for jname, is_blind in (
        ("blind_confirm_qwen15.jsonl", True),
        ("blind_confirm_vicuna7b.jsonl", True),
        ("v18_noncora_screen.jsonl", False),
        ("v17_cora_pilot_s0_ts0.jsonl", False),
    ):
        jp = os.path.join(v18_dir, jname)
        for ln in open(jp, "r", encoding="utf-8"):
            ln = ln.strip()
            if not ln:
                continue
            rec = json.loads(ln)
            ds = str(rec["dataset"])
            sid = int(rec["split_id"])
            src = rec if is_blind else rec["config"]
            exp_dsha = audit_doc["datasets"][ds]["data_file_sha256"]
            exp_ssha = audit_doc["datasets"][ds]["splits"][str(sid)]["split_mask_sha256"]
            if src["data_file_sha256"] != exp_dsha:
                raise ValueError(f"{jname} {ds} s={sid} data_file_sha256 mismatch")
            if src["split_mask_sha256"] != exp_ssha:
                raise ValueError(f"{jname} {ds} s={sid} split_mask_sha256 mismatch")
            checked_jsonl_rows += 1

    # Verify all 21 archived evaluation NPZ files
    eval_specs: List[Tuple[str, str, int, int, int]] = [
        ("qwen15__cora__s0__ts0.npz", "cora", 0, 0, 0),
    ]
    for ds in ("pubmed", "actor", "wikics", "amazon_ratings"):
        for sid in (3, 4):
            eval_specs.append((f"screen_node_scores/qwen15__{ds}__s{sid}__ts0.npz", ds, sid, 192, 512))
    for sub, tag in (("blind_node_scores", "qwen15"), ("blind_vicuna7b_node_scores", "vicuna7b")):
        for ds, sid in (("cora", 4), ("pubmed", 3), ("pubmed", 5), ("actor", 5), ("wikics", 5), ("amazon_ratings", 5)):
            eval_specs.append((f"{sub}/{tag}__{ds}__s{sid}.npz", ds, sid, 192, 512))

    verified_npz = 0
    for rel, ds, sid, val_cap, test_cap in eval_specs:
        ap = os.path.join(v18_dir, rel.replace("/", os.sep))
        sp = split_data[(ds, sid)]
        tr_set = set(sp["train"].tolist())
        va_set = set(sp["val"].tolist())
        te_set = set(sp["test"].tolist())
        y_all = y_by_ds[ds]
        with np.load(ap, allow_pickle=False) as z:
            val_ids = np.asarray(z["val_node_ids"], dtype=np.int64)
            test_ids = np.asarray(z["test_node_ids"], dtype=np.int64)
            y_val = np.asarray(z["y_val"], dtype=np.int64)
            y_test = np.asarray(z["y_test"], dtype=np.int64)
        if len(set(val_ids.tolist())) != int(val_ids.size):
            raise ValueError(f"Duplicate val_node_ids in {rel}")
        if len(set(test_ids.tolist())) != int(test_ids.size):
            raise ValueError(f"Duplicate test_node_ids in {rel}")
        if not set(val_ids.tolist()).issubset(va_set) or (set(val_ids.tolist()) & (tr_set | te_set)):
            raise ValueError(f"val_node_ids split violation in {rel}")
        if not set(test_ids.tolist()).issubset(te_set) or (set(test_ids.tolist()) & (tr_set | va_set)):
            raise ValueError(f"test_node_ids split violation in {rel}")
        if not np.array_equal(y_val, y_all[val_ids]):
            raise ValueError(f"y_val label mismatch in {rel}")
        if not np.array_equal(y_test, y_all[test_ids]):
            raise ValueError(f"y_test label mismatch in {rel}")
        # Verify exact deterministic stratified sampling reproduction
        exp_va = _stratified_sub_np(sp["val"], y_all, val_cap, sid + 17)
        exp_te = _stratified_sub_np(sp["test"], y_all, test_cap, sid + 29)
        if not np.array_equal(val_ids, exp_va):
            raise ValueError(f"val_node_ids deterministic sampling mismatch in {rel}")
        if not np.array_equal(test_ids, exp_te):
            raise ValueError(f"test_node_ids deterministic sampling mismatch in {rel}")
        verified_npz += 1

    # Compute exact E2 overlap counts for 4 non-Cora s=5 test sets (N=2,048)
    ov_screen: Dict[str, int] = {}
    ov_prim_union: Dict[str, int] = {}
    for ds in ("pubmed", "actor", "wikics", "amazon_ratings"):
        with np.load(os.path.join(v18_dir, "blind_node_scores", f"qwen15__{ds}__s5.npz"), allow_pickle=False) as z5:
            te5 = set(z5["test_node_ids"].tolist())
        scr_union = set()
        for sid in (3, 4):
            with np.load(os.path.join(v18_dir, "screen_node_scores", f"qwen15__{ds}__s{sid}__ts0.npz"), allow_pickle=False) as zs:
                scr_union |= set(zs["test_node_ids"].tolist())
        prim_union = set()
        for sid in range(5):
            prim_union |= set(split_data[(ds, sid)]["test"].tolist())
        ov_screen[ds] = len(te5 & scr_union)
        ov_prim_union[ds] = len(te5 & prim_union)

    summary = {
        "verified_splits": verified_splits,
        "verified_jsonl_rows": checked_jsonl_rows,
        "verified_eval_npz": verified_npz,
        "split_index_npz_sha256": compute_sha256(split_npz_p),
        "s5_overlap_with_screen_s34": ov_screen,
        "s5_overlap_with_screen_s34_total": sum(ov_screen.values()),
        "s5_overlap_with_primary_s04_test_union": ov_prim_union,
        "s5_overlap_with_primary_s04_test_union_total": sum(ov_prim_union.values()),
    }
    return summary


def main() -> None:
    res = verify_all()
    print(
        f"[B1_SPLIT_INDICES_VERIFIED_OK] splits={res['verified_splits']}/29 "
        f"jsonl_rows={res['verified_jsonl_rows']} eval_npz={res['verified_eval_npz']}/21 "
        f"ov_screen={res['s5_overlap_with_screen_s34_total']}/2048 "
        f"ov_prim04={res['s5_overlap_with_primary_s04_test_union_total']}/2048"
    )


if __name__ == "__main__":
    main()
