"""Standardized public TAG & heterophilous benchmark builder for GPU execution.

Provenance note: This helper fetches upstream PyTorch Geometric benchmarks (Platonov et al.
heterophilous suites, Planetoid Cora/PubMed, and WikiCS) into standardized `.npz` bundles.
The exact datasets, split counts (including Actor and 6-split `s=0..5` evaluation masks),
SHA-256 file digests, and split index vectors actually evaluated in the manuscript are
independently archived and verified in `results/supp/npz_split_integrity_audit.json` and
`results/v18/verified_split_indices_v20.npz` (checked offline by `tests/verify_b1_split_indices.py`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from typing import Dict

import numpy as np


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_standardized_npz(
    out_path: str,
    node_features: np.ndarray,
    node_labels: np.ndarray,
    edges: np.ndarray,
    train_masks: np.ndarray,
    val_masks: np.ndarray,
    test_masks: np.ndarray,
    node_text: list[str] | None = None,
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    kwargs = {
        "node_features": np.asarray(node_features, dtype=np.float32),
        "node_labels": np.asarray(node_labels, dtype=np.int64),
        "edges": np.asarray(edges, dtype=np.int64),
        "train_masks": np.asarray(train_masks, dtype=bool),
        "val_masks": np.asarray(val_masks, dtype=bool),
        "test_masks": np.asarray(test_masks, dtype=bool),
    }
    if node_text is not None:
        kwargs["node_text"] = np.asarray(node_text, dtype=object)
    np.savez_compressed(out_path, **kwargs)
    return sha256_file(out_path)


def download_pyg_heterophilous(out_dir: str) -> Dict[str, str]:
    """Download Platonov et al. heterophilous benchmarks & Planetoid via PyTorch Geometric."""
    from torch_geometric.datasets import HeterophilousGraphDataset, Planetoid, WikiCS

    manifest: Dict[str, str] = {}
    raw_dir = os.path.join(out_dir, "_pyg_raw")
    for ds_name in ["Roman-empire", "Amazon-ratings", "Minesweeper", "Tolokers", "Questions"]:
        ds = HeterophilousGraphDataset(root=raw_dir, name=ds_name)
        data = ds[0]
        key = ds_name.lower().replace("-", "_")
        digest = save_standardized_npz(
            os.path.join(out_dir, f"{key}.npz"),
            data.x.numpy(),
            data.y.numpy(),
            data.edge_index.t().numpy(),
            data.train_mask.t().numpy(),
            data.val_mask.t().numpy(),
            data.test_mask.t().numpy(),
        )
        manifest[f"{key}.npz"] = digest

    for ds_name in ["Cora", "PubMed"]:
        ds = Planetoid(root=raw_dir, name=ds_name)
        data = ds[0]
        key = ds_name.lower()
        y_np = data.y.numpy()
        n_nodes = int(len(y_np))
        tr_masks = np.zeros((5, n_nodes), dtype=bool)
        va_masks = np.zeros((5, n_nodes), dtype=bool)
        te_masks = np.zeros((5, n_nodes), dtype=bool)
        tr_masks[0] = np.asarray(data.train_mask.numpy(), dtype=bool)
        va_masks[0] = np.asarray(data.val_mask.numpy(), dtype=bool)
        te_masks[0] = np.asarray(data.test_mask.numpy(), dtype=bool)
        classes = np.unique(y_np)
        for sid in range(1, 5):
            rng = np.random.default_rng(sid)
            for cls in classes:
                c_idx = np.nonzero(y_np == cls)[0]
                rng.shuffle(c_idx)
                n_tr = int(round(len(c_idx) * 0.60))
                n_va = int(round(len(c_idx) * 0.20))
                tr_masks[sid, c_idx[:n_tr]] = True
                va_masks[sid, c_idx[n_tr : n_tr + n_va]] = True
                te_masks[sid, c_idx[n_tr + n_va :]] = True
        digest = save_standardized_npz(
            os.path.join(out_dir, f"{key}.npz"),
            data.x.numpy(),
            y_np,
            data.edge_index.t().numpy(),
            tr_masks,
            va_masks,
            te_masks,
        )
        manifest[f"{key}.npz"] = digest

    wikics = WikiCS(root=os.path.join(raw_dir, "wikics"))
    wdata = wikics[0]
    manifest["wikics.npz"] = save_standardized_npz(
        os.path.join(out_dir, "wikics.npz"),
        wdata.x.numpy(),
        wdata.y.numpy(),
        wdata.edge_index.t().numpy(),
        wdata.train_mask.t().numpy(),
        wdata.val_mask.t().numpy(),
        wdata.test_mask[None, :].numpy(),
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build standardized benchmark NPZ bundles and DATA_SHA256.json")
    ap.add_argument("--out-dir", required=True, help="Output directory for standardized .npz bundles")
    args = ap.parse_args()
    manifest = download_pyg_heterophilous(args.out_dir)
    manifest_path = os.path.join(args.out_dir, "DATA_SHA256.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    print(f"Wrote {len(manifest)} dataset digests to {manifest_path}")


if __name__ == "__main__":
    main()
