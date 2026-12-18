"""Leakage-free graph dataset loading and pure neighbor/self-loop adjacency utilities."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch


@dataclass
class GraphBundle:
    """Standardized graph tensor and split container."""

    name: str
    x: torch.Tensor
    y: torch.Tensor
    edge_index: torch.Tensor  # [2, E_undirected]
    adj_norm: torch.Tensor  # sparse symmetric normalized adjacency (default: no self-loops)
    train_idx: torch.Tensor
    val_idx: torch.Tensor
    test_idx: torch.Tensor
    node_text: Optional[List[str]]
    split_id: int
    split_mask_sha256: str = ""


def _canonical_undirected_edges(num_nodes: int, edges: np.ndarray, add_self_loops: bool) -> np.ndarray:
    edges_arr = np.asarray(edges, dtype=np.int64)
    if edges_arr.ndim != 2:
        raise ValueError(f"Expected 2D edges array, got shape {edges_arr.shape}")
    if edges_arr.shape[0] == 2 and edges_arr.shape[1] != 2:
        edges_arr = edges_arr.T
    if edges_arr.shape[1] != 2:
        raise ValueError(f"Edges must have shape [E, 2] or [2, E], got {edges_arr.shape}")

    src = edges_arr[:, 0]
    dst = edges_arr[:, 1]
    valid = (src >= 0) & (src < num_nodes) & (dst >= 0) & (dst < num_nodes)
    src, dst = src[valid], dst[valid]

    if not add_self_loops:
        non_loop = src != dst
        src, dst = src[non_loop], dst[non_loop]

    row = np.concatenate([src, dst])
    col = np.concatenate([dst, src])
    if add_self_loops:
        diag = np.arange(num_nodes, dtype=np.int64)
        row = np.concatenate([row, diag])
        col = np.concatenate([col, diag])

    pairs = np.stack([row, col], axis=1)
    if len(pairs) > 0:
        pairs = np.unique(pairs, axis=0)
    return pairs.T  # [2, E_sym]


def symmetric_norm_adj(
    num_nodes: int,
    edges: np.ndarray,
    add_self_loops: bool = False,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build D^{-1/2} A D^{-1/2}. Default add_self_loops=False keeps neighbor ops ego-free."""
    pairs = _canonical_undirected_edges(num_nodes, edges, add_self_loops=add_self_loops)
    dev = device if device is not None else torch.device("cpu")
    if pairs.shape[1] == 0:
        idx = torch.empty((2, 0), dtype=torch.long, device=dev)
        val = torch.empty((0,), dtype=torch.float32, device=dev)
        return torch.sparse_coo_tensor(idx, val, (num_nodes, num_nodes), device=dev).coalesce()

    idx = torch.tensor(pairs, dtype=torch.long, device=dev)
    deg = torch.zeros(num_nodes, dtype=torch.float32, device=dev)
    deg.scatter_add_(0, idx[0], torch.ones(idx.shape[1], dtype=torch.float32, device=dev))
    dinv = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
    val = dinv[idx[0]] * dinv[idx[1]]
    return torch.sparse_coo_tensor(idx, val, (num_nodes, num_nodes), device=dev).coalesce()


def _normalize_features_train_only(x: torch.Tensor, train_idx: torch.Tensor) -> torch.Tensor:
    """Row-L2 normalize binary/BoW features in [0,1]; standardize continuous features on train_idx only."""
    x_f = x.float()
    if x_f.numel() == 0:
        return x_f
    tr_x = x_f[train_idx]
    if tr_x.numel() == 0:
        raise ValueError("train_idx must be non-empty for train-only feature normalization")
    x_min = float(tr_x.min().item())
    x_max = float(tr_x.max().item())
    # Detect strictly sparse binary/BoW features on train_idx only (in [0, 1] and dim >= 32)
    is_binary_bow = (x_min >= 0.0 and x_max <= 1.0 and x_f.shape[1] >= 32)
    if is_binary_bow:
        norms = x_f.norm(dim=1, keepdim=True).clamp_min(1e-6)
        return x_f / norms
    mu = tr_x.mean(dim=0, keepdim=True)
    sd = tr_x.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-5)
    return (x_f - mu) / sd


def _assert_disjoint_splits(
    n_nodes: int,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    test_idx: torch.Tensor,
    dataset_name: str,
) -> None:
    """Enforce bounds, uniqueness, and strict mutual disjointness across train/val/test masks."""
    sets = {}
    for sname, t in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        arr = [int(v) for v in t.detach().cpu().tolist()]
        if arr and (min(arr) < 0 or max(arr) >= n_nodes):
            raise ValueError(f"{dataset_name} {sname}_idx out of bounds [0, {n_nodes})")
        s = set(arr)
        if len(s) != len(arr):
            raise ValueError(f"{dataset_name} {sname}_idx contains duplicate node IDs")
        sets[sname] = s
    if sets["train"] & sets["val"]:
        raise ValueError(f"{dataset_name}: train_idx overlaps val_idx")
    if sets["train"] & sets["test"]:
        raise ValueError(f"{dataset_name}: train_idx overlaps test_idx")
    if sets["val"] & sets["test"]:
        raise ValueError(f"{dataset_name}: val_idx overlaps test_idx")


def compute_split_mask_sha256(
    train_idx: torch.Tensor, val_idx: torch.Tensor, test_idx: torch.Tensor
) -> str:
    """Deterministic SHA-256 fingerprint over sorted (train, val, test) split index lists."""
    payload = {
        "train": sorted(int(v) for v in train_idx.detach().cpu().tolist()),
        "val": sorted(int(v) for v in val_idx.detach().cpu().tolist()),
        "test": sorted(int(v) for v in test_idx.detach().cpu().tolist()),
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _select_mask(
    masks: np.ndarray,
    split_id: int,
    n_nodes: int,
    mask_name: str,
    dataset_name: str,
    allow_shared_single_row: bool = False,
) -> torch.Tensor:
    """Select boolean split mask strictly without silent wrap-around or aliasing."""
    m = np.asarray(masks)
    if m.dtype != np.bool_:
        raise ValueError(f"{dataset_name} {mask_name} must have bool dtype, got {m.dtype}")
    if m.ndim not in (1, 2):
        raise ValueError(f"{dataset_name} {mask_name} must be 1D or 2D, got shape {m.shape}")
    if int(m.shape[-1]) != int(n_nodes):
        raise ValueError(
            f"{dataset_name} {mask_name} last dim {m.shape[-1]} != num_nodes {n_nodes}"
        )
    sid = int(split_id)
    if sid < 0:
        raise IndexError(f"{dataset_name} {mask_name}: negative split_id {sid} forbidden")
    if m.ndim == 1:
        if sid != 0 and not allow_shared_single_row:
            raise ValueError(
                f"{dataset_name} {mask_name} is 1D (shape={m.shape}); refusing to alias split_id={sid} onto split 0"
            )
        row = m
    else:
        if int(m.shape[0]) == 1 and sid != 0:
            if not allow_shared_single_row:
                raise ValueError(
                    f"{dataset_name} {mask_name} has only 1 row (shape={m.shape}); refusing to alias split_id={sid}"
                )
            row = m[0]
        elif sid >= int(m.shape[0]):
            raise IndexError(
                f"{dataset_name} {mask_name}: split_id={sid} out of range for shape {m.shape}"
            )
        else:
            row = m[sid]
    return torch.tensor(np.nonzero(row)[0], dtype=torch.long)


def load_local_npz(
    path: str,
    dataset_name: str,
    split_id: int = 0,
    allow_1d_vq: bool = False,
    add_self_loops: bool = False,
    device: Optional[torch.device] = None,
) -> GraphBundle:
    """Load an .npz graph archive with strict 1D-VQ guard and train-only standardization."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with np.load(path, allow_pickle=True) as d:
        x_np = np.asarray(d["node_features"], dtype=np.float32)
        y_np = np.asarray(d["node_labels"], dtype=np.int64)
        edges_np = np.asarray(d["edges"], dtype=np.int64)

        node_text: Optional[List[str]] = None
        if "node_text" in d.files:
            node_text = [str(t) for t in d["node_text"].tolist()]

        if x_np.ndim != 2:
            raise ValueError(f"{dataset_name}: node_features must be 2D, got {x_np.shape}")
        if x_np.shape[1] <= 1 and node_text is None and not allow_1d_vq:
            raise ValueError(
                f"{dataset_name} at '{path}' has 1D dummy/VQ node_features {x_np.shape} and no node_text. "
                "Refusing to silently load discrete VQ codes as continuous features."
            )

        n_nodes = int(len(y_np))
        train_idx = _select_mask(d["train_masks"], split_id, n_nodes, "train_masks", dataset_name, allow_shared_single_row=False)
        val_idx = _select_mask(d["val_masks"], split_id, n_nodes, "val_masks", dataset_name, allow_shared_single_row=False)
        allow_shared_test = (dataset_name == "wikics" and np.asarray(d["train_masks"]).ndim == 2 and np.asarray(d["train_masks"]).shape[0] >= 5)
        test_idx = _select_mask(d["test_masks"], split_id, n_nodes, "test_masks", dataset_name, allow_shared_single_row=allow_shared_test)
    _assert_disjoint_splits(n_nodes, train_idx, val_idx, test_idx, dataset_name)
    split_hash = compute_split_mask_sha256(train_idx, val_idx, test_idx)

    dev = device if device is not None else torch.device("cpu")
    x = _normalize_features_train_only(torch.from_numpy(x_np), train_idx).to(dev)
    y = torch.from_numpy(y_np).to(dev)
    train_idx = train_idx.to(dev)
    val_idx = val_idx.to(dev)
    test_idx = test_idx.to(dev)

    undir_edges = _canonical_undirected_edges(len(y_np), edges_np, add_self_loops=False)
    edge_index = torch.tensor(undir_edges, dtype=torch.long, device=dev)
    adj_norm = symmetric_norm_adj(len(y_np), edges_np, add_self_loops=add_self_loops, device=dev)

    return GraphBundle(
        name=dataset_name,
        x=x,
        y=y,
        edge_index=edge_index,
        adj_norm=adj_norm,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        node_text=node_text,
        split_id=split_id,
        split_mask_sha256=split_hash,
    )


def load_cora_planetoid_raw(
    cora_dir: str,
    seed: int = 0,
    add_self_loops: bool = False,
    device: Optional[torch.device] = None,
) -> GraphBundle:
    """Load raw Cora BoW features (2708 x 1433) from cora.content and cora.cites."""
    content_path = os.path.join(cora_dir, "cora.content")
    cites_path = os.path.join(cora_dir, "cora.cites")
    if not (os.path.exists(content_path) and os.path.exists(cites_path)):
        raise FileNotFoundError(f"cora.content / cora.cites not found in {cora_dir}")

    classes = [
        "Case_Based",
        "Genetic_Algorithms",
        "Neural_Networks",
        "Probabilistic_Methods",
        "Reinforcement_Learning",
        "Rule_Learning",
        "Theory",
    ]
    cls_to_id = {c: i for i, c in enumerate(classes)}

    paper_ids: List[str] = []
    feats: List[List[float]] = []
    labels: List[int] = []
    with open(content_path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            paper_ids.append(parts[0])
            feats.append([float(v) for v in parts[1:-1]])
            labels.append(cls_to_id[parts[-1]])

    id_to_idx = {pid: i for i, pid in enumerate(paper_ids)}
    edges: List[List[int]] = []
    with open(cites_path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            u, v = parts
            if u in id_to_idx and v in id_to_idx:
                edges.append([id_to_idx[u], id_to_idx[v]])

    x_np = np.asarray(feats, dtype=np.float32)
    y_np = np.asarray(labels, dtype=np.int64)
    edges_np = np.asarray(edges, dtype=np.int64)

    rng = np.random.default_rng(seed)
    tr_list, va_list, te_list = [], [], []
    for c in range(len(classes)):
        idx = np.nonzero(y_np == c)[0]
        rng.shuffle(idx)
        n_tr = int(round(len(idx) * 0.60))
        n_va = int(round(len(idx) * 0.20))
        tr_list.append(idx[:n_tr])
        va_list.append(idx[n_tr : n_tr + n_va])
        te_list.append(idx[n_tr + n_va :])

    dev = device if device is not None else torch.device("cpu")
    train_idx = torch.tensor(np.concatenate(tr_list), dtype=torch.long, device=dev)
    val_idx = torch.tensor(np.concatenate(va_list), dtype=torch.long, device=dev)
    test_idx = torch.tensor(np.concatenate(te_list), dtype=torch.long, device=dev)
    _assert_disjoint_splits(len(y_np), train_idx, val_idx, test_idx, "cora")
    split_hash = compute_split_mask_sha256(train_idx, val_idx, test_idx)

    x = _normalize_features_train_only(torch.from_numpy(x_np), train_idx.cpu()).to(dev)
    y = torch.from_numpy(y_np).to(dev)
    undir_edges = _canonical_undirected_edges(len(y_np), edges_np, add_self_loops=False)
    edge_index = torch.tensor(undir_edges, dtype=torch.long, device=dev)
    adj_norm = symmetric_norm_adj(len(y_np), edges_np, add_self_loops=add_self_loops, device=dev)

    return GraphBundle(
        name="cora",
        x=x,
        y=y,
        edge_index=edge_index,
        adj_norm=adj_norm,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        node_text=None,
        split_id=seed,
        split_mask_sha256=split_hash,
    )


def inspect_split_mask_hashes(
    data_path: str,
    dataset_name: str,
    split_ids: Sequence[int],
    allow_1d_vq: bool = False,
) -> Dict[int, str]:
    """Validate masks and compute deterministic split_mask_sha256 per split without GPU work."""
    hashes: Dict[int, str] = {}
    if dataset_name == "cora" and os.path.isdir(data_path):
        for sid in split_ids:
            isid = int(sid)
            b = load_cora_planetoid_raw(
                data_path, seed=isid, add_self_loops=False, device=torch.device("cpu")
            )
            hashes[isid] = str(b.split_mask_sha256)
        return hashes

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset file not found: {data_path}")

    with np.load(data_path, allow_pickle=True) as d:
        x_np = np.asarray(d["node_features"], dtype=np.float32)
        y_np = np.asarray(d["node_labels"], dtype=np.int64)
        node_text = [str(t) for t in d["node_text"].tolist()] if "node_text" in d.files else None
        if x_np.ndim != 2:
            raise ValueError(f"{dataset_name}: node_features must be 2D, got {x_np.shape}")
        if x_np.shape[1] <= 1 and node_text is None and not allow_1d_vq:
            raise ValueError(
                f"{dataset_name} at '{data_path}' has 1D dummy/VQ node_features {x_np.shape} and no node_text. "
                "Refusing to silently load discrete VQ codes as continuous features."
            )
        n_nodes = int(len(y_np))
        tr_masks = d["train_masks"]
        va_masks = d["val_masks"]
        te_masks = d["test_masks"]
        allow_shared_test = (
            dataset_name == "wikics"
            and np.asarray(tr_masks).ndim == 2
            and np.asarray(tr_masks).shape[0] >= 5
        )
        for sid in split_ids:
            isid = int(sid)
            tr_idx = _select_mask(tr_masks, isid, n_nodes, "train_masks", dataset_name, allow_shared_single_row=False)
            va_idx = _select_mask(va_masks, isid, n_nodes, "val_masks", dataset_name, allow_shared_single_row=False)
            te_idx = _select_mask(te_masks, isid, n_nodes, "test_masks", dataset_name, allow_shared_single_row=allow_shared_test)
            _assert_disjoint_splits(n_nodes, tr_idx, va_idx, te_idx, dataset_name)
            hashes[isid] = compute_split_mask_sha256(tr_idx, va_idx, te_idx)
    return hashes


def inspect_all_split_mask_hashes(
    data_path: str,
    dataset_name: str,
    requested_split_ids: Sequence[int],
    allow_1d_vq: bool = False,
) -> Dict[int, str]:
    """Compute split_mask_sha256 for all splits available in the archive plus any requested splits."""
    req = sorted({int(s) for s in requested_split_ids})
    if dataset_name == "cora" and os.path.isdir(data_path):
        return inspect_split_mask_hashes(data_path, dataset_name, req, allow_1d_vq=allow_1d_vq)
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset file not found: {data_path}")
    with np.load(data_path, allow_pickle=True) as d:
        tr_masks = np.asarray(d["train_masks"])
        n_avail = int(tr_masks.shape[0]) if tr_masks.ndim == 2 and tr_masks.shape[0] > 1 else 1
    all_sids = sorted(set(range(n_avail)) | set(req))
    return inspect_split_mask_hashes(data_path, dataset_name, all_sids, allow_1d_vq=allow_1d_vq)
