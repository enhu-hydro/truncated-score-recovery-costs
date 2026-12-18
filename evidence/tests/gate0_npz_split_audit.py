#!/usr/bin/env python3
"""Gate 0: Pre-launch production NPZ 5-split uniqueness & Wave 1 train-size verifier."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from typing import Any, Dict, List

import torch

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from core.data_loader import load_local_npz  # noqa: E402
from core.ledger import compute_data_file_sha256, compute_sha256, verify_core_lock, write_json_atomic  # noqa: E402

ALL_9_DATASETS = (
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
DEFAULT_WAVE1_DATASETS = ("pubmed", "actor", "cora", "tolokers")


def _make_run_id() -> str:
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{os.getpid()}"


def audit_npz_splits(
    data_dir: str,
    datasets: List[str],
    split_ids: List[int],
    wave1_datasets: List[str],
    min_wave1_train: int,
    report_run_id: str = "",
) -> Dict[str, Any]:
    """Load each dataset across split_ids and verify disjoint masks, unique split hashes, and train sizes."""
    verify_core_lock()
    lock_fp = os.path.join(PKG_ROOT, "PACKAGE_SHA256_LOCK.json")
    core_lock_sha = compute_sha256(lock_fp) if os.path.exists(lock_fp) else ""
    run_id = report_run_id or _make_run_id()
    failures: List[str] = []
    report_ds: Dict[str, Any] = {}
    wave1_set = set(wave1_datasets)

    for ds in datasets:
        npz_path = os.path.join(data_dir, f"{ds}.npz")
        try:
            data_sha = compute_data_file_sha256(npz_path, ds)
        except Exception as exc:
            failures.append(f"{ds}: {type(exc).__name__}: {exc}")
            continue
        splits_info: Dict[str, Any] = {}
        seen_hashes: Dict[str, int] = {}
        min_train = None

        for sid in split_ids:
            isid = int(sid)
            try:
                b = load_local_npz(npz_path, ds, split_id=isid, add_self_loops=False, device=torch.device("cpu"))
            except Exception as exc:
                failures.append(f"{ds} split={isid}: {type(exc).__name__}: {exc}")
                continue
            h = str(b.split_mask_sha256)
            n_tr = int(b.train_idx.numel())
            n_va = int(b.val_idx.numel())
            n_te = int(b.test_idx.numel())
            if len(h) != 64:
                failures.append(f"{ds} split={isid}: invalid split_mask_sha256={h!r}")
            if h in seen_hashes:
                failures.append(f"{ds}: split {isid} aliases split {seen_hashes[h]} (hash={h})")
            seen_hashes[h] = isid
            if min_train is None or n_tr < min_train:
                min_train = n_tr
            if ds in wave1_set and n_tr < int(min_wave1_train):
                failures.append(
                    f"Wave 1 dataset {ds} split={isid} has n_train={n_tr} < required {min_wave1_train}"
                )
            splits_info[str(isid)] = {
                "split_mask_sha256": h,
                "n_train": n_tr,
                "n_val": n_va,
                "n_test": n_te,
            }

        report_ds[ds] = {
            "data_file_sha256": data_sha,
            "unique_split_hashes": len(seen_hashes),
            "expected_splits": len(split_ids),
            "min_train_size": min_train,
            "splits": splits_info,
        }

    return {
        "report_schema_version": "r6_v6",
        "report_run_id": run_id,
        "core_lock_sha256": core_lock_sha,
        "gate_status": "FAIL" if failures else "PASS",
        "wave1_datasets": list(wave1_datasets),
        "min_wave1_train": int(min_wave1_train),
        "datasets": report_ds,
        "failures": failures,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate 0 NPZ 5-split uniqueness & train-size audit")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--datasets", nargs="+", default=list(ALL_9_DATASETS))
    ap.add_argument("--wave1-datasets", nargs="+", default=list(DEFAULT_WAVE1_DATASETS))
    ap.add_argument("--min-wave1-train", type=int, default=120)
    ap.add_argument("--split-ids", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    run_id = _make_run_id()

    try:
        res = audit_npz_splits(
            data_dir=args.data_dir,
            datasets=args.datasets,
            split_ids=args.split_ids,
            wave1_datasets=args.wave1_datasets,
            min_wave1_train=args.min_wave1_train,
            report_run_id=run_id,
        )
    except Exception as exc:
        res = {
            "report_schema_version": "r6_v6",
            "report_run_id": run_id,
            "core_lock_sha256": "",
            "gate_status": "FAIL",
            "wave1_datasets": list(args.wave1_datasets),
            "min_wave1_train": int(args.min_wave1_train),
            "datasets": {},
            "failures": [f"Audit execution error: {type(exc).__name__}: {exc}"],
        }
    write_json_atomic(args.out_json, res)

    print(f"[GATE0_NPZ] status={res['gate_status']} datasets={len(res['datasets'])}")
    if res["gate_status"] != "PASS" or res["failures"]:
        for item in res["failures"]:
            print(f"[FAIL] {item}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
