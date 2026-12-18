"""Single-source JSONL ledger, paired seed statistics, and SHA-256 lock verification."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

CANONICAL_9_DATASETS: Tuple[str, ...] = (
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
CANONICAL_WAVE1_DATASETS: Tuple[str, ...] = ("pubmed", "actor", "cora", "tolokers")
CANONICAL_FP32_DATASETS: Tuple[str, ...] = ("cora", "amazon_ratings")
SCORER_GPU_MODES: Set[str] = {"llm_gpu", "rev_matched_suite", "supp_ablations", "supp_dim_scaling"}
ALL_GPU_MODES: Set[str] = SCORER_GPU_MODES | {"supp_gen_freetext", "supp_multihop_edge", "rev_exact_bfs"}
LOCKED_BF16_BOUNDS: Dict[str, float] = {
    "max_v2_vs_ref_abs": 10.0,
    "max_v2_vs_ref_median": 0.50,
    "max_tv_mean": 0.25,
    "max_flip_rate": 0.25,
    "max_pooled_flip_rate": 0.10,
}
LOCKED_FP32_BOUNDS: Dict[str, float] = {
    "max_v2_vs_ref_abs": 0.0005,
    "max_v2_vs_ref_median": 0.0001,
    "max_tv_mean": 0.001,
    "max_flip_rate": 0.0,
    "max_pooled_flip_rate": 0.0,
}
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def is_strict_int(val: Any) -> bool:
    """Return True only for exact int instances (excluding bool)."""
    return isinstance(val, int) and not isinstance(val, bool)


def is_hex64(val: Any) -> bool:
    """Return True iff val is a 64-character hexadecimal SHA-256 string."""
    return isinstance(val, str) and bool(_HEX64_RE.match(val))


def infer_base_dataset(dataset_name: str, cfg: Optional[Dict[str, Any]] = None) -> str:
    """Resolve base dataset name from derived task names and enforce config.base_dataset agreement."""
    ds_str = str(dataset_name)
    derived_base = ds_str
    for suf in ("_multi_hop", "_edge_explanation", "_exact_2hop"):
        if ds_str.endswith(suf):
            derived_base = ds_str[: -len(suf)]
            break
    if cfg is not None and cfg.get("base_dataset") is not None:
        cfg_base = str(cfg["base_dataset"])
        if cfg_base != derived_base:
            raise ValueError(
                f"Mismatched base_dataset={cfg_base!r} for dataset={ds_str!r} (expected {derived_base!r})"
            )
    return derived_base


def write_json_atomic(path: str, payload: Dict[str, Any]) -> None:
    """Atomically write a JSON object via flush + fsync + os.replace()."""
    abs_path = os.path.abspath(path)
    out_dir = os.path.dirname(abs_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{abs_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, abs_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

REQUIRED_RECORD_FIELDS = {
    "dataset",
    "arm",
    "seed",
    "split_id",
    "metric_name",
    "primary_metric",
    "val_primary_metric",
    "trainable_params",
    "config",
}


def append_locked_record(jsonl_path: str, record: Dict[str, Any]) -> None:
    """Validate required fields and atomically append one JSONL result record."""
    missing = REQUIRED_RECORD_FIELDS - set(record.keys())
    if missing:
        raise ValueError(f"Record missing required fields: {sorted(missing)}")
    if not is_strict_int(record["seed"]):
        raise TypeError("record['seed'] must be strict int")
    if not is_strict_int(record["split_id"]):
        raise TypeError("record['split_id'] must be strict int")
    if not is_strict_int(record["trainable_params"]):
        raise TypeError("record['trainable_params'] must be strict int")
    pm = record["primary_metric"]
    if isinstance(pm, bool) or not isinstance(pm, (int, float)) or not math.isfinite(float(pm)):
        raise ValueError(f"record['primary_metric'] must be a finite number, got {pm!r}")
    vpm = record["val_primary_metric"]
    if vpm is None:
        if str(record.get("arm", "")) != "frozen_base":
            raise ValueError(
                f"record['val_primary_metric']=None is only permitted for untrained arm='frozen_base', got arm={record.get('arm')!r}"
            )
    elif isinstance(vpm, bool) or not isinstance(vpm, (int, float)) or not math.isfinite(float(vpm)):
        raise ValueError(f"record['val_primary_metric'] must be a finite number (or None on frozen_base), got {vpm!r}")
    os.makedirs(os.path.dirname(os.path.abspath(jsonl_path)), exist_ok=True)
    with open(jsonl_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def make_protocol_fingerprint(fields: Dict[str, Any]) -> str:
    """Build a canonical sorted SHA-256-backed protocol fingerprint over all run parameters."""
    canon = json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:24]


def _last_non_empty_line_info(raw_lines: List[bytes]) -> Tuple[int, bool]:
    """Return (index_of_last_non_empty_line, is_unterminated_trailing_line)."""
    last_idx = len(raw_lines) - 1
    while last_idx >= 0 and not raw_lines[last_idx].strip():
        last_idx -= 1
    if last_idx < 0:
        return -1, False
    is_unterminated = (last_idx == len(raw_lines) - 1) and (not raw_lines[last_idx].endswith(b"\n"))
    return last_idx, is_unterminated


def sanitize_jsonl_partial_tail(jsonl_path: str) -> bool:
    """Truncate ONLY an incomplete non-newline-terminated trailing JSONL line; raise on corrupt newline-terminated records."""
    if not jsonl_path or not os.path.exists(jsonl_path):
        return False
    with open(jsonl_path, "rb") as fh:
        raw_lines = fh.read().splitlines(keepends=True)
    if not raw_lines:
        return False
    last_idx, is_unterminated_tail = _last_non_empty_line_info(raw_lines)
    if last_idx < 0:
        return False

    # Never mask corruption on earlier completed lines.
    for i in range(last_idx):
        if raw_lines[i].strip():
            json.loads(raw_lines[i].decode("utf-8"))

    try:
        json.loads(raw_lines[last_idx].decode("utf-8"))
        if not raw_lines[-1].endswith(b"\n"):
            with open(jsonl_path, "ab") as fh:
                fh.write(b"\n")
        return False
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        if not is_unterminated_tail:
            raise ValueError(
                f"Corrupt newline-terminated JSONL record at end of {jsonl_path}: {exc}"
            ) from exc
        print(
            f"[WARN] Truncating incomplete trailing JSONL line in {jsonl_path}: {exc}",
            file=sys.stderr,
        )
        valid_bytes = b"".join(raw_lines[:last_idx])
        with open(jsonl_path, "wb") as fh:
            fh.write(valid_bytes)
        return True


def load_jsonl_records(paths: List[str], tolerate_partial_tail: bool = False) -> List[Dict[str, Any]]:
    """Load JSONL records using binary framing so UTF-8/JSON tail tolerance applies only to unterminated EOF writes."""
    records: List[Dict[str, Any]] = []
    for p in paths:
        with open(p, "rb") as fh:
            raw_lines = fh.read().splitlines(keepends=True)
        last_idx, is_unterminated_tail = _last_non_empty_line_info(raw_lines)
        for i, raw_ln in enumerate(raw_lines):
            if not raw_ln.strip():
                continue
            try:
                records.append(json.loads(raw_ln.decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                if tolerate_partial_tail and i == last_idx and is_unterminated_tail:
                    print(
                        f"[WARN] Skipping partial trailing JSONL line in {p}: {exc}",
                        file=sys.stderr,
                    )
                    continue
                raise
    return records


def paired_arm_comparison(
    records: List[Dict[str, Any]],
    dataset: str,
    arm_b: str,
    arm_a: str,
    n_boot: int = 5000,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """Compute exact seed-paired difference (arm_b - arm_a) with strict cohort checks."""
    map_a: Dict[int, float] = {}
    map_b: Dict[int, float] = {}
    metrics_seen = set()

    for r in records:
        if r.get("dataset") != dataset:
            continue
        arm = r.get("arm")
        seed = r.get("seed")
        if arm not in (arm_a, arm_b):
            continue
        metrics_seen.add(r.get("metric_name"))
        target_map = map_a if arm == arm_a else map_b
        if seed in target_map:
            raise ValueError(f"Duplicate seed {seed} for ({dataset}, {arm})")
        target_map[seed] = float(r["primary_metric"])

    if len(metrics_seen) != 1:
        raise ValueError(f"Inconsistent or missing metric_name for {dataset}: {metrics_seen}")
    if not map_a or not map_b:
        raise ValueError(f"Missing records for {dataset}: {arm_a}={len(map_a)}, {arm_b}={len(map_b)}")
    if set(map_a.keys()) != set(map_b.keys()):
        raise ValueError(
            f"Seed cohort mismatch on {dataset}: {arm_a}={sorted(map_a)} vs {arm_b}={sorted(map_b)}"
        )
    seeds = sorted(map_a.keys())
    if len(seeds) < 2:
        raise ValueError(f"At least 2 paired seeds required, got {len(seeds)}")

    vals_a = np.array([map_a[s] for s in seeds], dtype=np.float64)
    vals_b = np.array([map_b[s] for s in seeds], dtype=np.float64)
    if not (np.all(np.isfinite(vals_a)) and np.all(np.isfinite(vals_b))):
        raise ValueError(f"Non-finite primary_metric in paired comparison on {dataset}: {arm_a} vs {arm_b}")
    deltas = vals_b - vals_a

    mean_a = float(np.mean(vals_a))
    mean_b = float(np.mean(vals_b))
    mean_delta = float(np.mean(deltas))
    sd_sample = float(np.std(deltas, ddof=1))
    sd_pop = float(np.std(deltas, ddof=0))
    if sd_sample > 1e-12:
        from scipy import stats as st

        t_res = st.ttest_rel(vals_b, vals_a)
        t_stat = float(t_res.statistic) if math.isfinite(float(t_res.statistic)) else 0.0
        p_val = float(t_res.pvalue) if math.isfinite(float(t_res.pvalue)) else 1.0
    elif abs(mean_delta) < 1e-12:
        t_stat, p_val = 0.0, 1.0
    else:
        t_stat, p_val = float(np.sign(mean_delta) * 1e9), 0.0

    rng = np.random.default_rng(rng_seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    n = len(deltas)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = deltas[idx].mean()
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "dataset": dataset,
        "metric_name": next(iter(metrics_seen)),
        "arm_a": arm_a,
        "arm_b": arm_b,
        "seeds": seeds,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_delta": mean_delta,
        "per_seed_deltas": [float(d) for d in deltas],
        "sd_sample": sd_sample,
        "sd_pop": sd_pop,
        "t_stat": 0.0 if t_stat == 0.0 else float(f"{t_stat:.12g}"),
        "p_value": 0.0 if p_val == 0.0 else float(f"{p_val:.12g}"),
        "ci95": [float(ci_low), float(ci_high)],
    }


def canonicalize_json_floats(obj: Any, sig_digits: int = 12) -> Any:
    """Recursively quantize finite floats to sig_digits decimal precision for cross-OS JSON determinism."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float forbidden in canonical JSON payload: {obj!r}")
        return 0.0 if obj == 0.0 else float(f"{obj:.{sig_digits}g}")
    if isinstance(obj, dict):
        return {k: canonicalize_json_floats(v, sig_digits=sig_digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [canonicalize_json_floats(v, sig_digits=sig_digits) for v in obj]
    return obj


def compute_sha256(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def float_exact_key(val: float) -> str:
    """Return an exact canonical hex representation of a finite float so tiny deltas alter fingerprints."""
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite float parameter forbidden in fingerprint: {val!r}")
    return fv.hex()


def get_core_lock_sha256(lock_path: str | None = None) -> str:
    """Return the SHA-256 digest of PACKAGE_SHA256_LOCK.json for run provenance logging."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_lock = lock_path or os.path.join(root, "PACKAGE_SHA256_LOCK.json")
    if not os.path.exists(target_lock):
        return ""
    return compute_sha256(target_lock)


def verify_core_lock(lock_path: str | None = None, inputs_only: bool = False) -> Dict[str, str]:
    """Verify locked source/ledger SHA-256 manifest against PACKAGE_SHA256_LOCK.json.

    When inputs_only=True, downstream Phase-5 generated/figure/manifest/PDF build outputs are excluded so
    sequential rebuilds (build_assets -> build_figures -> compile_pdfs) verify all upstream code/sources/ledgers
    before mode_final_seal re-seals all 98 entries.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_lock = lock_path or os.path.join(root, "PACKAGE_SHA256_LOCK.json")
    if not os.path.exists(target_lock):
        if os.environ.get("RLVR_ALLOW_UNLOCKED_DEV") == "1":
            return {}
        raise FileNotFoundError(f"PACKAGE_SHA256_LOCK.json not found at {target_lock}")
    with open(target_lock, encoding="utf-8") as fh:
        payload = json.load(fh)
    files = payload.get("files", {})
    if not files:
        raise ValueError("Lock manifest contains empty 'files' map")
    skip_rels: Set[str] = set(PHASE5_BUILD_OUTPUT_RELS) if inputs_only else set()
    verified: Dict[str, str] = {}
    for rel_path, expected_hash in files.items():
        if rel_path in skip_rels:
            continue
        abs_path = os.path.join(root, rel_path.replace("/", os.sep))
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"Locked file missing: {rel_path}")
        actual = compute_sha256(abs_path)
        if actual != expected_hash:
            raise ValueError(
                f"SHA-256 mismatch on '{rel_path}': expected {expected_hash}, got {actual}"
            )
        verified[rel_path] = expected_hash
    return verified


def _hash_weight_file_signature(file_path: str) -> Any:
    return {"size": os.path.getsize(file_path), "sha256": compute_sha256(file_path)}


def compute_model_identity_sha256(model_path: str) -> str:
    """Compute a deterministic SHA-256 identity covering model config, tokenizer, and weight signatures."""
    if not model_path or not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path not found: {model_path}")
    if os.path.isfile(model_path):
        manifest = {"file": os.path.basename(model_path), "sig": _hash_weight_file_signature(model_path)}
        canon = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canon).hexdigest()

    meta_names = {"tokenizer.model", "spm.model", "merges.txt", "vocab.txt"}
    weight_exts = (".safetensors", ".bin", ".pt", ".pth")
    meta_entries: Dict[str, str] = {}
    weight_entries: Dict[str, Any] = {}
    for dp, _, fns in os.walk(model_path):
        for fn in sorted(fns):
            ap = os.path.join(dp, fn)
            rel = os.path.relpath(ap, model_path).replace(os.sep, "/")
            if fn.endswith(".json") or fn in meta_names:
                meta_entries[rel] = compute_sha256(ap)
            elif fn.endswith(weight_exts):
                weight_entries[rel] = _hash_weight_file_signature(ap)
    if not meta_entries and not weight_entries:
        raise ValueError(f"No model/tokenizer/weight files found in model_path: {model_path}")
    manifest = {"meta": meta_entries, "weights": weight_entries}
    canon = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


def compute_inmemory_model_identity_sha256(llm: Any) -> str:
    """Compute a deterministic SHA-256 identity for an in-memory injected test model."""
    import torch

    if llm is None:
        raise ValueError("Injected llm cannot be None")
    cfg_dict = llm.config.to_dict() if hasattr(llm, "config") and hasattr(llm.config, "to_dict") else {}
    h = hashlib.sha256()
    h.update(json.dumps(cfg_dict, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8"))
    params = list(llm.named_parameters()) if hasattr(llm, "named_parameters") else []
    total_numel = sum(int(p.numel()) for _, p in params)
    for name, p in params:
        h.update(f"{name}:{tuple(p.shape)}:{p.dtype}".encode("utf-8"))
        if total_numel <= 5_000_000:
            t = p.detach().cpu().contiguous()
            if t.dtype == torch.bfloat16:
                t = t.view(torch.int16)
            h.update(t.numpy().tobytes())
    return h.hexdigest()


def compute_data_file_sha256(data_path: str, dataset_name: str = "") -> str:
    """Compute SHA-256 over dataset archive (.npz) or raw Cora Planetoid files."""
    if not data_path or not os.path.exists(data_path):
        raise FileNotFoundError(f"Data path not found: {data_path}")
    if os.path.isdir(data_path):
        content_p = os.path.join(data_path, "cora.content")
        cites_p = os.path.join(data_path, "cora.cites")
        if not (os.path.exists(content_p) and os.path.exists(cites_p)):
            raise FileNotFoundError(f"cora.content / cora.cites missing in directory: {data_path}")
        manifest = {
            "dataset": str(dataset_name or "cora"),
            "cora.content": compute_sha256(content_p),
            "cora.cites": compute_sha256(cites_p),
        }
        canon = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canon).hexdigest()
    return compute_sha256(data_path)


def load_completed_keys_checked(
    ledger_path: Optional[str],
    target_cohorts: Set[Tuple[str, str, str, int]],
    expected_fp: str,
    expected_model_sha: str,
    expected_data_sha: str,
    expected_split_hashes: Dict[int, str],
    expected_dataset: Optional[str] = None,
    default_mode: str = "llm_gpu",
    expected_model_tag: Optional[str] = None,
    all_split_hashes: Optional[Dict[int, str]] = None,
    expected_val_reload_version: Optional[str] = None,
    expected_torch_version: Optional[str] = None,
) -> Set[Tuple[str, str, str, int, str]]:
    """Load completed keys with ledger-wide model_tag, dataset, bijective split, and cohort checks."""
    combined_splits: Dict[int, str] = {}
    for src_map in (all_split_hashes or {}, expected_split_hashes):
        for sid_k, sh_v in src_map.items():
            sid_i = int(sid_k)
            if not is_hex64(sh_v):
                raise RuntimeError(f"Invalid split_mask_sha256 for split={sid_i}: {sh_v!r}")
            sh_low = str(sh_v).lower()
            if sid_i in combined_splits and combined_splits[sid_i] != sh_low:
                raise RuntimeError(
                    f"Conflicting split_mask_sha256 for split={sid_i}: {combined_splits[sid_i]} vs {sh_low}"
                )
            combined_splits[sid_i] = sh_low

    seen_archive_hashes: Dict[str, int] = {}
    for sid_i, sh_low in sorted(combined_splits.items()):
        if sh_low in seen_archive_hashes:
            raise RuntimeError(
                f"Duplicate/aliased split_mask_sha256 across distinct splits in dataset archive "
                f"({seen_archive_hashes[sh_low]} vs {sid_i}: {sh_low})"
            )
        seen_archive_hashes[sh_low] = sid_i

    done: Set[Tuple[str, str, str, int, str]] = set()
    if not ledger_path or not os.path.exists(ledger_path):
        return done

    target_model_tags = {m for (_, m, _, _) in target_cohorts}
    if expected_model_tag:
        target_model_tags.add(str(expected_model_tag))
    target_mds = {(mode, m, ds) for (mode, m, ds, _) in target_cohorts}
    expected_base_ds = infer_base_dataset(expected_dataset) if expected_dataset else None

    sid_to_hashes: Dict[str, Dict[int, Set[str]]] = defaultdict(lambda: defaultdict(set))
    hash_to_sids: Dict[str, Dict[str, Set[int]]] = defaultdict(lambda: defaultdict(set))
    if expected_base_ds is not None:
        for sid_i, sh_low in combined_splits.items():
            sid_to_hashes[expected_base_ds][sid_i].add(sh_low)
            hash_to_sids[expected_base_ds][sh_low].add(sid_i)

    seen_torch_ver_by_mds: Dict[Tuple[str, str, str], str] = {}
    records = load_jsonl_records([ledger_path], tolerate_partial_tail=False)
    for r in records:
        cfg = r.get("config", {})
        r_mode = str(cfg.get("mode", default_mode))
        r_mtag = str(cfg.get("model_tag", ""))
        r_ds = str(r.get("dataset", ""))
        r_sid = int(r["split_id"])
        r_arm = str(r["arm"])

        r_fp = cfg.get("protocol_fingerprint")
        r_msha = cfg.get("model_identity_sha256")
        r_dsha = cfg.get("data_file_sha256")
        r_ssha = cfg.get("split_mask_sha256")
        r_tver = cfg.get("torch_version")

        if r_mtag in target_model_tags:
            if not is_hex64(r_msha) or str(r_msha).lower() != expected_model_sha.lower():
                raise RuntimeError(
                    f"Cross-split/dataset model_identity_sha256 conflict for model_tag={r_mtag!r} in {ledger_path}: "
                    f"existing={r_msha!r} vs current={expected_model_sha!r}. Use a fresh --ledger-path."
                )

        if (r_mode, r_mtag, r_ds) in target_mds:
            if (
                r_fp != expected_fp
                or not is_hex64(r_dsha)
                or str(r_dsha).lower() != expected_data_sha.lower()
                or (expected_val_reload_version is not None and cfg.get("val_reload_path_version") != expected_val_reload_version)
                or (expected_torch_version is not None and r_tver != expected_torch_version)
            ):
                raise RuntimeError(
                    f"Cross-split protocol/data/reload-version/runtime conflict for {(r_mode, r_mtag, r_ds)} in {ledger_path} "
                    f"(split={r_sid}, arm={r_arm}, reload_ver={cfg.get('val_reload_path_version')!r} vs "
                    f"{expected_val_reload_version!r}, torch={r_tver!r} vs {expected_torch_version!r}): "
                    "refusing to mix protocols, datasets, or runtime stacks. Use a fresh --ledger-path."
                )
            if isinstance(r_tver, str) and r_tver:
                mds_k = (r_mode, r_mtag, r_ds)
                if mds_k not in seen_torch_ver_by_mds:
                    seen_torch_ver_by_mds[mds_k] = r_tver
                elif seen_torch_ver_by_mds[mds_k] != r_tver:
                    raise RuntimeError(
                        f"Mixed torch_version within {(r_mode, r_mtag, r_ds)} in {ledger_path}: "
                        f"{seen_torch_ver_by_mds[mds_k]!r} vs {r_tver!r}. Use a fresh --ledger-path."
                    )

        if r_mode in ALL_GPU_MODES:
            r_base_ds = infer_base_dataset(r_ds, cfg)
            if expected_base_ds is not None and r_base_ds == expected_base_ds and expected_data_sha:
                if not is_hex64(r_dsha) or str(r_dsha).lower() != expected_data_sha.lower():
                    raise RuntimeError(
                        f"Cross-model/cohort data_file_sha256 conflict in {ledger_path} for ({r_base_ds}, "
                        f"mode={r_mode}, model={r_mtag}): existing={r_dsha!r} vs current={expected_data_sha!r}"
                    )
            if not is_hex64(r_ssha):
                raise RuntimeError(
                    f"Invalid/missing split_mask_sha256 in {ledger_path} for ({r_mode}, {r_mtag}, {r_ds} s={r_sid}): {r_ssha!r}"
                )
            r_ssha_low = str(r_ssha).lower()
            sid_to_hashes[r_base_ds][r_sid].add(r_ssha_low)
            hash_to_sids[r_base_ds][r_ssha_low].add(r_sid)
            if len(sid_to_hashes[r_base_ds][r_sid]) > 1:
                raise RuntimeError(
                    f"Cross-model/cohort split_mask_sha256 conflict in {ledger_path} for "
                    f"({r_base_ds}, split={r_sid}): existing={sorted(sid_to_hashes[r_base_ds][r_sid])}"
                )
            if len(hash_to_sids[r_base_ds][r_ssha_low]) > 1:
                raise RuntimeError(
                    f"Duplicate/aliased split_mask_sha256 across distinct split_ids on {r_base_ds} in {ledger_path}: "
                    f"splits={sorted(hash_to_sids[r_base_ds][r_ssha_low])} share {r_ssha_low}"
                )

        if (r_mode, r_mtag, r_ds, r_sid) in target_cohorts:
            if (
                r_fp != expected_fp
                or not is_hex64(r_msha)
                or str(r_msha).lower() != expected_model_sha.lower()
                or not is_hex64(r_dsha)
                or str(r_dsha).lower() != expected_data_sha.lower()
                or not is_hex64(r_ssha)
                or str(r_ssha).lower() != combined_splits.get(r_sid, "")
                or (expected_val_reload_version is not None and cfg.get("val_reload_path_version") != expected_val_reload_version)
                or (expected_torch_version is not None and r_tver != expected_torch_version)
            ):
                raise RuntimeError(
                    f"Protocol/identity conflict in existing ledger {ledger_path} for cohort "
                    f"{(r_mode, r_mtag, r_ds, r_sid)} arm={r_arm}: refusing to skip or append mixed runs. "
                    "Use a fresh --ledger-path."
                )
            done.add((r_mode, r_mtag, r_ds, r_sid, r_arm))
    return done


def _require_finite_ge0(val: Any, ctx: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Non-numeric field for {ctx}: {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or fv < 0.0:
        raise ValueError(f"Invalid negative or non-finite value for {ctx}: {val!r}")
    return fv


def _validate_trunc_dict(ts: Any, ctx: str) -> Tuple[float, float]:
    if not isinstance(ts, dict):
        raise ValueError(f"Missing or non-dict truncation block at {ctx}: {ts!r}")
    if "truncation_rate" not in ts or "suffix_changed_rate" not in ts:
        raise ValueError(f"Missing truncation_rate or suffix_changed_rate at {ctx}: {sorted(ts.keys())}")
    tr_r = _require_finite_ge0(ts["truncation_rate"], f"{ctx}.truncation_rate")
    sf_r = _require_finite_ge0(ts["suffix_changed_rate"], f"{ctx}.suffix_changed_rate")
    if tr_r > 1.0 or sf_r > 1.0:
        raise ValueError(f"Truncation rates must be <= 1.0 at {ctx}: {(tr_r, sf_r)}")
    if "n_truncated" in ts:
        ntr = ts["n_truncated"]
        if not is_strict_int(ntr) or ntr < 0:
            raise ValueError(f"Invalid n_truncated at {ctx}: {ntr!r}")
        if (ntr == 0) != (tr_r == 0.0):
            raise ValueError(f"Inconsistent n_truncated={ntr} vs truncation_rate={tr_r} at {ctx}")
    if "n_suffix_changed" in ts:
        nsf = ts["n_suffix_changed"]
        if not is_strict_int(nsf) or nsf < 0:
            raise ValueError(f"Invalid n_suffix_changed at {ctx}: {nsf!r}")
        if (nsf == 0) != (sf_r == 0.0):
            raise ValueError(f"Inconsistent n_suffix_changed={nsf} vs suffix_changed_rate={sf_r} at {ctx}")
    return tr_r, sf_r


def validate_gate0_npz_report(
    au_raw: Dict[str, Any],
    require_all_9: bool = False,
) -> Tuple[Dict[str, str], Dict[Tuple[str, int], str]]:
    """Strictly validate Gate 0 NPZ audit schema, PASS status, split uniqueness, and Wave 1 counts."""
    if not isinstance(au_raw, dict):
        raise ValueError("Gate 0 NPZ audit payload must be a JSON object")
    if au_raw.get("report_schema_version") != "r6_v6":
        raise ValueError(
            f"Gate 0 NPZ audit report_schema_version != 'r6_v6': {au_raw.get('report_schema_version')!r}"
        )
    if au_raw.get("gate_status") != "PASS" or au_raw.get("failures"):
        raise ValueError(
            f"Gate 0 NPZ audit is not clean PASS: status={au_raw.get('gate_status')!r}, failures={au_raw.get('failures')}"
        )
    ds_map = au_raw.get("datasets")
    if not isinstance(ds_map, dict) or not ds_map:
        raise ValueError("Gate 0 NPZ audit missing non-empty 'datasets' map")

    if require_all_9:
        missing9 = sorted(set(CANONICAL_9_DATASETS) - set(ds_map.keys()))
        if missing9:
            raise ValueError(f"Gate 0 NPZ audit missing required canonical datasets: {missing9}")
        if set(au_raw.get("wave1_datasets") or []) and not set(CANONICAL_WAVE1_DATASETS).issubset(
            set(au_raw["wave1_datasets"])
        ):
            raise ValueError(f"Gate 0 NPZ audit wave1_datasets incomplete: {au_raw.get('wave1_datasets')}")
        if is_strict_int(au_raw.get("min_wave1_train")) and int(au_raw["min_wave1_train"]) < 120:
            raise ValueError(f"Gate 0 NPZ audit min_wave1_train < 120: {au_raw.get('min_wave1_train')}")

    data_audit_map: Dict[str, str] = {}
    split_audit_map: Dict[Tuple[str, int], str] = {}
    for ds_name, ds_obj in ds_map.items():
        if not isinstance(ds_obj, dict):
            raise ValueError(f"Gate 0 NPZ audit invalid entry for {ds_name!r}")
        dsha = ds_obj.get("data_file_sha256")
        if not is_hex64(dsha):
            raise ValueError(f"Gate 0 NPZ audit invalid data_file_sha256 for {ds_name!r}: {dsha!r}")
        data_audit_map[str(ds_name)] = str(dsha).lower()

        sp_map = ds_obj.get("splits")
        if not isinstance(sp_map, dict) or not sp_map:
            raise ValueError(f"Gate 0 NPZ audit missing 'splits' for {ds_name!r}")
        if require_all_9 and ds_name in CANONICAL_9_DATASETS:
            for sid_req in range(5):
                if str(sid_req) not in sp_map:
                    raise ValueError(f"Gate 0 NPZ audit missing split {sid_req} for {ds_name!r}")

        seen_sp: Set[str] = set()
        for sid_str, sp_obj in sp_map.items():
            if not str(sid_str).isdigit() or not isinstance(sp_obj, dict):
                raise ValueError(f"Gate 0 NPZ audit invalid split key/entry ({ds_name}, {sid_str!r})")
            sid_i = int(sid_str)
            ssha = sp_obj.get("split_mask_sha256")
            if not is_hex64(ssha):
                raise ValueError(f"Gate 0 NPZ audit invalid split_mask_sha256 for {ds_name} s={sid_i}")
            ssha_low = str(ssha).lower()
            if ssha_low in seen_sp:
                raise ValueError(f"Gate 0 NPZ audit duplicate split hash across splits on {ds_name}: {ssha_low}")
            seen_sp.add(ssha_low)
            split_audit_map[(str(ds_name), sid_i)] = ssha_low

            if require_all_9 and ds_name in CANONICAL_9_DATASETS:
                n_tr = sp_obj.get("n_train")
                n_va = sp_obj.get("n_val")
                n_te = sp_obj.get("n_test")
                if not (is_strict_int(n_tr) and is_strict_int(n_va) and is_strict_int(n_te) and n_tr > 0 and n_va > 0 and n_te > 0):
                    raise ValueError(f"Gate 0 NPZ audit invalid split sizes on {ds_name} s={sid_i}: {(n_tr, n_va, n_te)}")
                if ds_name in CANONICAL_WAVE1_DATASETS and n_tr < 120:
                    raise ValueError(f"Gate 0 NPZ audit Wave 1 {ds_name} s={sid_i} n_train={n_tr} < 120")

    return data_audit_map, split_audit_map


def _validate_single_scorer_audit(
    model_tag: str,
    lbl: str,
    aud: Dict[str, Any],
    req_dtype: str,
    req_n_eval: int,
    bounds: Dict[str, float],
    required_datasets: Tuple[str, ...],
    exact_dataset_match: bool,
    data_audit_map: Optional[Dict[str, str]],
    split_audit_map: Optional[Dict[Tuple[str, int], str]],
) -> str:
    ctx = f"{lbl} scorer audit ({model_tag})"
    if not isinstance(aud, dict):
        raise ValueError(f"{ctx}: invalid JSON object")
    if aud.get("report_schema_version") != "r6_v6":
        raise ValueError(f"{ctx}: report_schema_version != 'r6_v6': {aud.get('report_schema_version')!r}")
    if aud.get("gate_status") != "PASS" or aud.get("gate_failures"):
        raise ValueError(f"{ctx}: not clean PASS: status={aud.get('gate_status')!r}, failures={aud.get('gate_failures')}")
    if str(aud.get("model_tag", "")) != str(model_tag):
        raise ValueError(f"{ctx}: model_tag mismatch: {aud.get('model_tag')!r} != {model_tag!r}")
    if not str(aud.get("device", "")).startswith("cuda"):
        raise ValueError(f"{ctx}: device must be cuda*, got {aud.get('device')!r}")
    if aud.get("attn_implementation") != "eager":
        raise ValueError(f"{ctx}: attn_implementation != 'eager': {aud.get('attn_implementation')!r}")
    if not is_strict_int(aud.get("max_prompt_len")) or int(aud["max_prompt_len"]) != 256:
        raise ValueError(f"{ctx}: max_prompt_len != 256: {aud.get('max_prompt_len')!r}")
    if str(aud.get("dtype", "")) != req_dtype:
        raise ValueError(f"{ctx}: dtype != {req_dtype!r}: {aud.get('dtype')!r}")

    msha = aud.get("model_identity_sha256")
    if not is_hex64(msha):
        raise ValueError(f"{ctx}: invalid/missing model_identity_sha256: {msha!r}")

    th = aud.get("thresholds")
    if not isinstance(th, dict):
        raise ValueError(f"{ctx}: missing 'thresholds' dict")
    if set(th.keys()) != set(bounds.keys()):
        raise ValueError(f"{ctx}: threshold keys mismatch: {sorted(th.keys())} != {sorted(bounds.keys())}")
    for tk, tbound in bounds.items():
        tv = _require_finite_ge0(th[tk], f"{ctx}.thresholds.{tk}")
        if tv > tbound + 1e-12:
            raise ValueError(f"{ctx}: loosened threshold {tk}={tv} > locked limit {tbound}")

    ds_dict = aud.get("datasets")
    if not isinstance(ds_dict, dict) or not ds_dict:
        raise ValueError(f"{ctx}: empty or missing 'datasets'")
    ds_keys = set(ds_dict.keys())
    req_set = set(required_datasets)
    if exact_dataset_match:
        if ds_keys != req_set:
            raise ValueError(f"{ctx}: datasets mismatch: missing={sorted(req_set - ds_keys)}, extra={sorted(ds_keys - req_set)}")
    else:
        if not req_set.issubset(ds_keys):
            raise ValueError(f"{ctx}: missing required datasets {sorted(req_set - ds_keys)}")
        if not ds_keys.issubset(set(CANONICAL_9_DATASETS)):
            raise ValueError(f"{ctx}: unexpected non-canonical datasets {sorted(ds_keys - set(CANONICAL_9_DATASETS))}")

    tot_eval = 0
    tot_flips = 0
    for ds_n, dv in ds_dict.items():
        dctx = f"{ctx}/{ds_n}"
        if not isinstance(dv, dict):
            raise ValueError(f"{dctx}: dataset entry must be a dict")
        n_ev = dv.get("n_eval")
        if not is_strict_int(n_ev) or int(n_ev) != int(req_n_eval):
            raise ValueError(f"{dctx}: n_eval={n_ev!r} != required {req_n_eval}")
        tr_r, sf_r = _validate_trunc_dict(dv.get("truncation_stats"), f"{dctx}.truncation_stats")
        if tr_r != 0.0 or sf_r != 0.0:
            raise ValueError(f"{dctx}: non-zero Gate 0 truncation {(tr_r, sf_r)}")

        dsha = dv.get("data_file_sha256")
        ssha0 = dv.get("split0_mask_sha256")
        if not is_hex64(dsha) or not is_hex64(ssha0):
            raise ValueError(f"{dctx}: invalid data_file_sha256 or split0_mask_sha256")
        if data_audit_map is not None:
            if ds_n not in data_audit_map:
                raise ValueError(f"{dctx}: dataset absent in Gate 0 NPZ audit")
            if str(dsha).lower() != data_audit_map[ds_n]:
                raise ValueError(f"{dctx}: data_file_sha256 mismatch vs Gate 0 NPZ audit")
        if split_audit_map is not None:
            if (ds_n, 0) not in split_audit_map:
                raise ValueError(f"{dctx}: split 0 absent in Gate 0 NPZ audit")
            if str(ssha0).lower() != split_audit_map[(ds_n, 0)]:
                raise ValueError(f"{dctx}: split0_mask_sha256 mismatch vs Gate 0 NPZ audit")

        vmax = _require_finite_ge0(dv.get("v2_vs_ref_max_abs"), f"{dctx}.v2_vs_ref_max_abs")
        vmed = _require_finite_ge0(dv.get("v2_vs_ref_median_abs"), f"{dctx}.v2_vs_ref_median_abs")
        tvmean = _require_finite_ge0(dv.get("tv_v2_vs_ref_mean"), f"{dctx}.tv_v2_vs_ref_mean")
        vrep = _require_finite_ge0(dv.get("v2_repeat_max_abs"), f"{dctx}.v2_repeat_max_abs")
        _require_finite_ge0(dv.get("old_vs_ref_max_abs"), f"{dctx}.old_vs_ref_max_abs")
        tv_old = _require_finite_ge0(dv.get("tv_old_vs_v2_mean"), f"{dctx}.tv_old_vs_v2_mean")
        if tv_old > 1.0 or tvmean > 1.0:
            raise ValueError(f"{dctx}: TV distance > 1.0")
        if vrep != 0.0:
            raise ValueError(f"{dctx}: non-deterministic v2_repeat_max_abs={vrep}")

        flips_old = dv.get("flip_old_vs_v2")
        flips_ref = dv.get("flip_v2_vs_ref")
        if not is_strict_int(flips_old) or flips_old < 0 or flips_old > int(n_ev):
            raise ValueError(f"{dctx}: invalid flip_old_vs_v2={flips_old!r}")
        if not is_strict_int(flips_ref) or flips_ref < 0 or flips_ref > int(n_ev):
            raise ValueError(f"{dctx}: invalid flip_v2_vs_ref={flips_ref!r}")
        recomp_fr = float(flips_ref) / float(n_ev)
        rep_fr = _require_finite_ge0(dv.get("flip_v2_vs_ref_rate"), f"{dctx}.flip_v2_vs_ref_rate")
        if abs(recomp_fr - rep_fr) > 1e-9:
            raise ValueError(f"{dctx}: flip_v2_vs_ref_rate mismatch {rep_fr} != {recomp_fr}")

        eff_abs = min(bounds["max_v2_vs_ref_abs"], float(th["max_v2_vs_ref_abs"]))
        if vmax > eff_abs:
            raise ValueError(f"{dctx}: v2_vs_ref_max_abs={vmax} > {eff_abs} (conflicts with reported/locked threshold)")
        eff_med = min(bounds["max_v2_vs_ref_median"], float(th["max_v2_vs_ref_median"]))
        if vmed > eff_med:
            raise ValueError(f"{dctx}: v2_vs_ref_median_abs={vmed} > {eff_med} (conflicts with reported/locked threshold)")
        eff_tv = min(bounds["max_tv_mean"], float(th["max_tv_mean"]))
        if tvmean > eff_tv:
            raise ValueError(f"{dctx}: tv_v2_vs_ref_mean={tvmean} > {eff_tv} (conflicts with reported/locked threshold)")
        eff_fr = min(bounds["max_flip_rate"], float(th["max_flip_rate"]))
        if recomp_fr > eff_fr:
            raise ValueError(f"{dctx}: flip_rate={recomp_fr} > {eff_fr} (conflicts with reported/locked threshold)")

        tot_eval += int(n_ev)
        tot_flips += int(flips_ref)

    rep_tot_eval = aud.get("total_eval")
    rep_tot_flips = aud.get("total_flips_v2_vs_ref")
    if not is_strict_int(rep_tot_eval) or int(rep_tot_eval) != tot_eval:
        raise ValueError(f"{ctx}: total_eval mismatch {rep_tot_eval!r} != {tot_eval}")
    if not is_strict_int(rep_tot_flips) or int(rep_tot_flips) != tot_flips:
        raise ValueError(f"{ctx}: total_flips_v2_vs_ref mismatch {rep_tot_flips!r} != {tot_flips}")
    recomp_pfr = float(tot_flips) / float(max(1, tot_eval))
    rep_pfr = _require_finite_ge0(aud.get("pooled_flip_rate"), f"{ctx}.pooled_flip_rate")
    if abs(recomp_pfr - rep_pfr) > 1e-9:
        raise ValueError(f"{ctx}: pooled_flip_rate mismatch {rep_pfr} != {recomp_pfr}")
    eff_pfr = min(bounds["max_pooled_flip_rate"], float(th["max_pooled_flip_rate"]))
    if recomp_pfr > eff_pfr:
        raise ValueError(f"{ctx}: pooled_flip_rate={recomp_pfr} > {eff_pfr} (conflicts with reported/locked threshold)")
    for tk, tbound in bounds.items():
        if abs(float(th[tk]) - tbound) > 1e-12:
            raise ValueError(f"{ctx}: non-canonical threshold {tk}={th[tk]} != locked plan {tbound}")
    return str(msha).lower()


def validate_gate0_scorer_reports(
    model_tags: Iterable[str],
    bf16_by_tag: Dict[str, Dict[str, Any]],
    fp32_by_tag: Dict[str, Dict[str, Any]],
    data_audit_map: Optional[Dict[str, str]] = None,
    split_audit_map: Optional[Dict[Tuple[str, int], str]] = None,
) -> Dict[str, Any]:
    """Verify BF16 (9 datasets, n=64) and FP32 (Cora+Amazon-Ratings, n=32) scorer reports under locked bounds."""
    model_sha_by_tag: Dict[str, str] = {}
    fp32_max_abs = 0.0
    for m in model_tags:
        if m not in bf16_by_tag:
            raise ValueError(f"Missing Gate 0 BF16 scorer audit for {m!r}")
        if m not in fp32_by_tag:
            raise ValueError(f"Missing Gate 0 FP32 scorer audit for {m!r}")
        b_aud = bf16_by_tag[m]
        f_aud = fp32_by_tag[m]
        bm = _validate_single_scorer_audit(
            m,
            "BF16",
            b_aud,
            req_dtype="torch.bfloat16",
            req_n_eval=64,
            bounds=LOCKED_BF16_BOUNDS,
            required_datasets=CANONICAL_9_DATASETS,
            exact_dataset_match=True,
            data_audit_map=data_audit_map,
            split_audit_map=split_audit_map,
        )
        fm = _validate_single_scorer_audit(
            m,
            "FP32",
            f_aud,
            req_dtype="torch.float32",
            req_n_eval=32,
            bounds=LOCKED_FP32_BOUNDS,
            required_datasets=CANONICAL_FP32_DATASETS,
            exact_dataset_match=True,
            data_audit_map=data_audit_map,
            split_audit_map=split_audit_map,
        )
        if bm != fm:
            raise ValueError(f"Model identity mismatch between BF16 and FP32 audits for {m}: {bm} != {fm}")
        for ds_n, f_dv in f_aud["datasets"].items():
            b_dv = b_aud["datasets"][ds_n]
            if str(f_dv["data_file_sha256"]).lower() != str(b_dv["data_file_sha256"]).lower():
                raise ValueError(f"Cross-precision data_file_sha256 mismatch on {m}/{ds_n}")
            if str(f_dv["split0_mask_sha256"]).lower() != str(b_dv["split0_mask_sha256"]).lower():
                raise ValueError(f"Cross-precision split0_mask_sha256 mismatch on {m}/{ds_n}")
            fp32_max_abs = max(fp32_max_abs, float(f_dv["v2_vs_ref_max_abs"]))
        model_sha_by_tag[str(m)] = bm
    return {"model_sha_by_tag": model_sha_by_tag, "fp32_max_abs": fp32_max_abs}


def validate_gpu_row_contract(
    r: Dict[str, Any],
    idx: int,
    require_cuda_bf16: bool = True,
) -> Tuple[float, float]:
    """Validate per-record GPU mode provenance, runtime device/dtype, truncation blocks, and pair/BFS locks."""
    cfg = r.get("config")
    if not isinstance(cfg, dict):
        raise ValueError(f"GPU record[{idx}] missing 'config' dict")
    mode = str(cfg.get("mode", ""))
    mtag = str(cfg.get("model_tag", ""))
    ds = str(r.get("dataset", ""))
    arm = str(r.get("arm", ""))
    sid = r.get("split_id")
    seed = r.get("seed")
    ctx = f"row[{idx}]({mode}/{mtag}/{ds} s={sid}/{arm})"

    if not is_strict_int(sid) or not is_strict_int(seed):
        raise ValueError(f"{ctx}: split_id ({sid!r}) and seed ({seed!r}) must be strict ints")
    if int(seed) != int(sid):
        raise ValueError(f"{ctx}: seed ({seed}) != split_id ({sid})")

    if mode not in ALL_GPU_MODES:
        raise ValueError(f"{ctx}: unexpected GPU mode {mode!r}")
    _ = infer_base_dataset(ds, cfg)
    if cfg.get("attn_implementation") != "eager":
        raise ValueError(f"{ctx}: attn_implementation != 'eager': {cfg.get('attn_implementation')!r}")
    if require_cuda_bf16:
        if cfg.get("device_type") != "cuda":
            raise ValueError(f"{ctx}: device_type != 'cuda': {cfg.get('device_type')!r}")
        if cfg.get("dtype") != "bfloat16":
            raise ValueError(f"{ctx}: dtype != 'bfloat16': {cfg.get('dtype')!r}")

    pfp = cfg.get("protocol_fingerprint")
    if not isinstance(pfp, str) or not pfp:
        raise ValueError(f"{ctx}: missing protocol_fingerprint")
    for hf in ("model_identity_sha256", "data_file_sha256", "split_mask_sha256"):
        if not is_hex64(cfg.get(hf)):
            raise ValueError(f"{ctx}: invalid/missing {hf}={cfg.get(hf)!r}")

    tr_r, sf_r = _validate_trunc_dict(cfg.get("truncation_stats"), f"{ctx}.truncation_stats")
    if mode == "supp_gen_freetext":
        xtr_r, xsf_r = _validate_trunc_dict(cfg.get("xml_truncation_stats"), f"{ctx}.xml_truncation_stats")
        tr_r = max(tr_r, xtr_r)
        sf_r = max(sf_r, xsf_r)
    elif "xml_truncation_stats" in cfg:
        xtr_r, xsf_r = _validate_trunc_dict(cfg.get("xml_truncation_stats"), f"{ctx}.xml_truncation_stats")
        tr_r = max(tr_r, xtr_r)
        sf_r = max(sf_r, xsf_r)

    if mode in SCORER_GPU_MODES:
        if cfg.get("scorer_version") != "v2_aligned_pos_ids":
            raise ValueError(f"{ctx}: scorer_version != 'v2_aligned_pos_ids': {cfg.get('scorer_version')!r}")
        if cfg.get("basis_split_isolated") is not True:
            raise ValueError(f"{ctx}: basis_split_isolated != True: {cfg.get('basis_split_isolated')!r}")
    elif mode == "supp_gen_freetext":
        if cfg.get("basis_split_isolated") is not True:
            raise ValueError(f"{ctx}: basis_split_isolated != True: {cfg.get('basis_split_isolated')!r}")
    elif mode == "supp_multihop_edge":
        if cfg.get("zero_edge_leakage_verified") is not True:
            raise ValueError(f"{ctx}: zero_edge_leakage_verified != True")
        if not is_hex64(cfg.get("pair_sha256")):
            raise ValueError(f"{ctx}: invalid/missing pair_sha256={cfg.get('pair_sha256')!r}")
    elif mode == "rev_exact_bfs":
        dlk = cfg.get("dist3_leak_count")
        if not is_strict_int(dlk) or dlk != 0:
            raise ValueError(f"{ctx}: dist3_leak_count != 0: {dlk!r}")
        if not is_hex64(cfg.get("pair_sha256")):
            raise ValueError(f"{ctx}: invalid/missing pair_sha256={cfg.get('pair_sha256')!r}")

    return tr_r, sf_r


CANONICAL_MODELS = ("qwen15", "qwen7b", "vicuna7b")
CANONICAL_PRIMARY_ARMS = ("frozen_base", "ce_baseline", "unnorm_ppo", "gspo_no_nsr", "gspo_nsr")
CANONICAL_MATCHED_ARMS = (
    "frozen_cal_base",
    "ce_scaf_first",
    "ce_full_seq",
    "ce_cand_direct",
    "gspo_nocf_bare",
    "gspo_nocf_matched",
    "gspo_nocf_qmatched",
    "gspo_shared_const",
    "gspo_shared_nocf",
    "gspo_cf_full",
)
CANONICAL_ABLATION_ARMS = (
    "egosep_probe_ref",
    "ce_diag_audit",
    "coord_ppo",
    "psr_only",
    "nsr_only",
    "nsr_weak",
    "nsr_strong",
)
CANONICAL_FREETEXT_ARMS = ("frozen_base", "ce_baseline", "gspo_no_nsr", "gspo_nsr")
CANONICAL_EXACT_BFS_ARMS = ("frozen_base", "gspo_nocf", "gspo_cf_full")

EXPECTED_SUITE_KEYS: Dict[str, Set[Tuple[str, str, str, int, str]]] = {
    "primary_675": {
        ("llm_gpu", m, ds, s, arm)
        for m in CANONICAL_MODELS
        for ds in CANONICAL_9_DATASETS
        for s in range(5)
        for arm in CANONICAL_PRIMARY_ARMS
    },
    "matched_280": {
        ("rev_matched_suite", m, ds, s, arm)
        for (m, ds, s) in (
            [("qwen15", d, s) for d in CANONICAL_WAVE1_DATASETS for s in (0, 1, 2)]
            + [(m, d, s) for m in ("qwen7b", "vicuna7b") for d in CANONICAL_WAVE1_DATASETS for s in (0, 1)]
        )
        for arm in CANONICAL_MATCHED_ARMS
    },
    "ablations_210": {
        ("supp_ablations", m, ds, s, arm)
        for (m, dss) in (
            ("qwen15", ("cora", "tolokers", "amazon_ratings", "roman_empire")),
            ("qwen7b", ("cora", "tolokers", "amazon_ratings", "roman_empire")),
            ("vicuna7b", ("cora", "tolokers")),
        )
        for ds in dss
        for s in (0, 1, 2)
        for arm in CANONICAL_ABLATION_ARMS
    },
    "dim_scaling_24": {
        ("supp_dim_scaling", m, "cora", 0, f"{ba}_d{dl}")
        for m in ("qwen15", "qwen7b")
        for dl in (16, 64, 256, 1024)
        for ba in ("unnorm_ppo", "coord_ppo", "gspo_nsr")
    },
    "gen_freetext_64": {
        ("supp_gen_freetext", m, ds, s, arm)
        for (m, sids) in (("qwen15", (0, 1, 2)), ("qwen7b", (0, 1, 2)), ("vicuna7b", (0, 1)))
        for ds in ("cora", "tolokers")
        for s in sids
        for arm in CANONICAL_FREETEXT_ARMS
    },
    "multihop_edge_72": {
        ("supp_multihop_edge", m, ds, s, arm)
        for m in ("qwen15", "qwen7b")
        for ds in ("cora_multi_hop", "cora_edge_explanation", "tolokers_edge_explanation")
        for s in (0, 1, 2)
        for arm in CANONICAL_FREETEXT_ARMS
    },
    "exact_bfs_27": {
        ("rev_exact_bfs", m, ds, s, arm)
        for (m, dss) in (
            ("qwen15", ("cora_exact_2hop",)),
            ("qwen7b", ("cora_exact_2hop", "cora_edge_explanation")),
        )
        for ds in dss
        for s in (0, 1, 2)
        for arm in CANONICAL_EXACT_BFS_ARMS
    },
    "cpu_prop3_24": {
        ("cpu_prop3_scaling", "cpu", "cora", 0, f"{rm}_d{dl}")
        for dl in (8, 16, 64, 256, 1024, 4096, 16384, 32768)
        for rm in ("unnormalized_ppo", "coord_ppo", "gspo")
    },
    "v14_ce_factorial_48": {
        ("rev_v14_ce_factorial", "qwen15", ds, s, arm)
        for ds in ("pubmed", "cora")
        for s in (0, 1, 2)
        for arm in (
            "ce_scaf_first_wd25",
            "ce_scaf_first_wd1e4",
            "ce_scaf_full_wd25",
            "ce_scaf_full_wd1e4",
            "ce_noscaf_first_wd25",
            "ce_noscaf_first_wd1e4",
            "ce_noscaf_full_wd25",
            "ce_noscaf_full_wd1e4",
        )
    },
    "v14_probe_posterior_40": {
        ("rev_v14_probe_posterior", "qwen15", ds, s, arm)
        for ds in ("pubmed", "actor", "cora", "tolokers")
        for s in (0, 1)
        for arm in (
            "full_hv_binary_6p0",
            "probe_post_binary_6p0",
            "probe_post_cf_4p2",
            "full_hv_expprob_6p0",
            "shared_const_6p0",
        )
    },
    "v14_ratio_kl_18": {
        ("rev_v14_ratio_kl_controlled", "qwen15", "cora", 0, f"{rm}_d{dl}_lr{lr_s}")
        for dl in (11, 256)
        for rm in ("unnormalized_ppo", "coord_ppo", "gspo")
        for lr_s in ("3e-3", "1e-2", "3e-2")
    },
    "v15_tolokers_logodds_12": {
        ("rev_v15_tolokers_logodds", "qwen15", "tolokers", s, arm)
        for s in (0, 1)
        for arm in (
            "full_hv_binary_6p0",
            "probe_post_ln2_6p0",
            "probe_post_no_ln_6p0",
            "probe_logodds_no_ln_6p0",
            "probe_logodds_expprob_6p0",
            "shared_const_6p0",
        )
    },
    "v15_xml_probe_baseline_30": {
        ("rev_v15_xml_probe_baseline", m, ds, s, arm)
        for (m, ds) in (("qwen15", "cora"), ("qwen15", "tolokers"), ("qwen7b", "cora"))
        for s in (0, 1)
        for arm in (
            "frozen_base_xml",
            "probe_text_hard_xml",
            "probe_text_post_xml",
            "gspo_nocf_xml",
            "gspo_cf_xml",
        )
    },
    "v15_ratio_kl_multisplit_108": {
        ("rev_v15_ratio_kl_multisplit", "qwen15", ds, s, f"{rm}_d{dl}_lr{lr_s}")
        for (ds, d_nat) in (("cora", 11), ("pubmed", 8))
        for s in (0, 1, 2)
        for dl in (d_nat, 256)
        for rm in ("unnormalized_ppo", "coord_ppo", "gspo")
        for lr_s in ("3e-3", "1e-2", "3e-2")
    },
}

MODE_TO_FULL_SUITE: Dict[str, Tuple[str, int]] = {
    "llm_gpu": ("primary_675", 675),
    "rev_matched_suite": ("matched_280", 280),
    "supp_ablations": ("ablations_210", 210),
    "supp_dim_scaling": ("dim_scaling_24", 24),
    "supp_gen_freetext": ("gen_freetext_64", 64),
    "supp_multihop_edge": ("multihop_edge_72", 72),
    "rev_exact_bfs": ("exact_bfs_27", 27),
    "cpu_prop3_scaling": ("cpu_prop3_24", 24),
    "rev_v14_ce_factorial": ("v14_ce_factorial_48", 48),
    "rev_v14_probe_posterior": ("v14_probe_posterior_40", 40),
    "rev_v14_ratio_kl_controlled": ("v14_ratio_kl_18", 18),
    "rev_v15_tolokers_logodds": ("v15_tolokers_logodds_12", 12),
    "rev_v15_xml_probe_baseline": ("v15_xml_probe_baseline_30", 30),
    "rev_v15_ratio_kl_multisplit": ("v15_ratio_kl_multisplit_108", 108),
}


def canonical_record_key(r: Dict[str, Any], idx: int = 0) -> Tuple[str, str, str, int, str]:
    """Return canonical deduplication key (mode, model_tag, dataset, split_id, arm) and enforce seed == split_id."""
    cfg = r.get("config") if isinstance(r.get("config"), dict) else {}
    mode = str(cfg.get("mode") or "primary")
    mtag = str(cfg.get("model_tag") or ("cpu" if mode == "cpu_prop3_scaling" else ""))
    ds = str(r.get("dataset", ""))
    arm = str(r.get("arm", ""))
    sid = r.get("split_id")
    seed = r.get("seed")
    if not is_strict_int(sid) or not is_strict_int(seed):
        raise ValueError(f"record[{idx}] ({mode}/{mtag}/{ds}/{arm}): split_id={sid!r} and seed={seed!r} must be strict ints")
    if int(seed) != int(sid):
        raise ValueError(f"record[{idx}] ({mode}/{mtag}/{ds}/{arm}): seed={seed} != split_id={sid}")
    return (mode, mtag, ds, int(sid), arm)


def validate_suite_completeness(records: List[Dict[str, Any]], suite_name: str) -> None:
    """Verify exact planned (mode, model_tag, dataset, split_id, arm) cohort coverage and zero duplicates."""
    if suite_name not in EXPECTED_SUITE_KEYS:
        raise ValueError(f"Unknown canonical suite {suite_name!r}; expected one of {sorted(EXPECTED_SUITE_KEYS)}")
    expected = EXPECTED_SUITE_KEYS[suite_name]
    seen: Set[Tuple[str, str, str, int, str]] = set()
    dups: List[Tuple[str, str, str, int, str]] = []
    for i, r in enumerate(records):
        k = canonical_record_key(r, i)
        if k in seen:
            dups.append(k)
        seen.add(k)
    if dups:
        raise ValueError(f"Suite {suite_name}: duplicate canonical keys ({len(dups)}): {dups[:3]}")
    if len(records) != len(expected) or seen != expected:
        missing = sorted(expected - seen)
        extra = sorted(seen - expected)
        raise ValueError(
            f"Suite {suite_name} cohort mismatch (rows={len(records)}, expected={len(expected)}): "
            f"missing({len(missing)})={missing[:4]}, extra({len(extra)})={extra[:4]}"
        )


CANONICAL_ASSET_INPUT_RELS: Tuple[str, ...] = tuple(
    sorted(
        [
            "results/paper3_r6_primary.jsonl",
            "results/supp/rev_matched_suite.jsonl",
            "results/supp/rev_exact_bfs_multihop.jsonl",
            "results/supp/supp_ablations_r6.jsonl",
            "results/supp/supp_dim_scaling_r6.jsonl",
            "results/supp/supp_gen_freetext_r6.jsonl",
            "results/supp/supp_multihop_r6.jsonl",
            "results/supp/paper3_cpu_prop3_scaling.jsonl",
            "results/supp/npz_split_integrity_audit.json",
            "results/supp/rev_exact_bfs_classical.json",
            "results/supp/rev_cpu_theory_and_baselines.json",
            "results/supp/rev_tokenizer_audit.json",
            "results/supp/rev_v14_ce_factorial.jsonl",
            "results/supp/rev_v14_probe_posterior.jsonl",
            "results/supp/rev_v14_ratio_kl_controlled.jsonl",
            "results/supp/rev_v14_bf16_rescore.json",
            "results/supp/rev_v15_tolokers_logodds.jsonl",
            "results/supp/rev_v15_xml_probe_baseline.jsonl",
            "results/supp/rev_v15_ratio_kl_multisplit.jsonl",
        ]
        + [f"results/supp/scorer_diff_audit_{m}.json" for m in CANONICAL_MODELS]
        + [f"results/supp/scorer_diff_audit_{m}_fp32.json" for m in CANONICAL_MODELS]
    )
)

CANONICAL_ASSET_OUTPUT_RELS: Tuple[str, ...] = (
    "manuscript/generated/macros_metrics.tex",
    "manuscript/generated/sanitized_relational_val_view.json",
    "manuscript/generated/verified_numbers.json",
    "manuscript/source_data/fig2_passk_macro.csv",
    "manuscript/source_data/fig2_primary_datasets.csv",
    "manuscript/source_data/fig3_cpu_scaling.csv",
    "manuscript/source_data/fig3_gpu_scaling.csv",
    "manuscript/source_data/fig3_rev_cpu_prop1.csv",
    "manuscript/source_data/fig4_ablations.csv",
    "manuscript/source_data/fig4_rev_matched.csv",
    "manuscript/source_data/fig5_freetext.csv",
    "manuscript/source_data/fig5_multihop.csv",
    "manuscript/tables/tab1_primary_main.tex",
    "manuscript/tables/tab2_collapse_diagnostics.tex",
    "manuscript/tables/tab3_matched_ce_and_cf.tex",
    "manuscript/tables/tab4_ablations_dimscaling.tex",
    "manuscript/tables/tab5_freetext_multihop.tex",
    "manuscript/tables/tab_supp_full_tables.tex",
)

CANONICAL_FIGURE_STEMS: Tuple[str, ...] = (
    "fig1_framework",
    "fig2_main_passk_grounding",
    "fig3_prop3_scaling",
    "fig4_ablations_pareto",
    "fig5_freetext_multihop",
)

CANONICAL_FIGURE_INPUT_RELS: Tuple[str, ...] = tuple(
    rel
    for rel in CANONICAL_ASSET_OUTPUT_RELS
    if rel == "manuscript/generated/verified_numbers.json" or rel.startswith("manuscript/source_data/")
)

CANONICAL_FIGURE_OUTPUT_RELS: Tuple[str, ...] = tuple(
    sorted(f"manuscript/figures/{stem}.{ext}" for stem in CANONICAL_FIGURE_STEMS for ext in ("pdf", "png", "svg"))
)

CANONICAL_V18_OUTPUT_RELS: Tuple[str, ...] = (
    "manuscript/generated/macros_v18.tex",
    "manuscript/generated/v18_verified_numbers.json",
    "manuscript/tables/tab6_direct_vs_learned_readout.tex",
    "manuscript/tables/tab_supp_v18_full.tex",
)

PHASE5_BUILD_OUTPUT_RELS: Tuple[str, ...] = tuple(
    sorted(
        set(CANONICAL_ASSET_OUTPUT_RELS)
        | set(CANONICAL_V18_OUTPUT_RELS)
        | set(CANONICAL_FIGURE_OUTPUT_RELS)
        | {
            "manuscript/build_qa/asset_build_manifest.json",
            "manuscript/build_qa/figure_build_manifest.json",
            "manuscript/build_qa/pdf_build_manifest.json",
            "manuscript/main.pdf",
            "manuscript/supplementary.pdf",
        }
    )
)


def _verify_manifest_hash_map(
    pkg_root: str,
    mf_label: str,
    sec_name: str,
    sec_map: Any,
    expected_rels: Tuple[str, ...],
) -> None:
    if not isinstance(sec_map, dict):
        raise ValueError(f"{mf_label} missing dict '{sec_name}'")
    exp_set = set(expected_rels)
    got_set = set(sec_map.keys())
    if got_set != exp_set:
        raise ValueError(
            f"{mf_label}.{sec_name} key set mismatch: missing={sorted(exp_set - got_set)}, "
            f"extra={sorted(got_set - exp_set)}"
        )
    for rel in expected_rels:
        exp_sha = sec_map[rel]
        if not is_hex64(exp_sha):
            raise ValueError(f"{mf_label}.{sec_name}[{rel!r}] invalid SHA-256: {exp_sha!r}")
        ap = os.path.join(pkg_root, rel.replace("/", os.sep))
        if not os.path.isfile(ap):
            raise FileNotFoundError(f"{mf_label} {sec_name} file missing on disk: {rel}")
        got_sha = compute_sha256(ap)
        if got_sha != str(exp_sha).lower():
            raise ValueError(
                f"Build provenance mismatch (Stale/modified {sec_name} file) in {mf_label}.{sec_name}[{rel!r}]: "
                f"disk={got_sha} != recorded={exp_sha}"
            )


def validate_asset_build_manifest(pkg_root: str, asset_mf_path: Optional[str] = None) -> Dict[str, Any]:
    """Verify exact input/output key sets and on-disk SHA-256s for manuscript/build_qa/asset_build_manifest.json."""
    mf_p = asset_mf_path or os.path.join(pkg_root, "manuscript", "build_qa", "asset_build_manifest.json")
    if not os.path.isfile(mf_p):
        raise FileNotFoundError(f"Missing manuscript/build_qa/asset_build_manifest.json: {mf_p}")
    with open(mf_p, "r", encoding="utf-8") as fh:
        asset_mf = json.load(fh)
    if not isinstance(asset_mf, dict) or asset_mf.get("report_schema_version") != "r6_v7":
        raise ValueError(
            f"Unexpected asset_build_manifest schema: {asset_mf.get('report_schema_version') if isinstance(asset_mf, dict) else type(asset_mf).__name__!r}"
        )
    if asset_mf.get("builder") != "manuscript/scripts/build_assets.py":
        raise ValueError(f"Unexpected asset_build_manifest builder: {asset_mf.get('builder')!r}")
    _verify_manifest_hash_map(pkg_root, "asset_build_manifest", "inputs", asset_mf.get("inputs"), CANONICAL_ASSET_INPUT_RELS)
    _verify_manifest_hash_map(pkg_root, "asset_build_manifest", "outputs", asset_mf.get("outputs"), CANONICAL_ASSET_OUTPUT_RELS)
    return asset_mf


def validate_phase5_build_manifests(pkg_root: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Verify exact key sets, cross-manifest hash parity, and on-disk SHA-256s for asset & figure build manifests."""
    asset_mf_p = os.path.join(pkg_root, "manuscript", "build_qa", "asset_build_manifest.json")
    fig_mf_p = os.path.join(pkg_root, "manuscript", "build_qa", "figure_build_manifest.json")
    asset_mf = validate_asset_build_manifest(pkg_root, asset_mf_p)
    if not os.path.isfile(fig_mf_p):
        raise FileNotFoundError(f"Missing manuscript/build_qa/figure_build_manifest.json: {fig_mf_p}")
    with open(fig_mf_p, "r", encoding="utf-8") as fh:
        fig_mf = json.load(fh)
    if not isinstance(fig_mf, dict) or fig_mf.get("report_schema_version") != "r6_v7":
        raise ValueError(
            f"Unexpected figure_build_manifest schema: {fig_mf.get('report_schema_version') if isinstance(fig_mf, dict) else type(fig_mf).__name__!r}"
        )
    if fig_mf.get("builder") != "manuscript/scripts/build_figures.py":
        raise ValueError(f"Unexpected figure_build_manifest builder: {fig_mf.get('builder')!r}")
    _verify_manifest_hash_map(pkg_root, "figure_build_manifest", "inputs", fig_mf.get("inputs"), CANONICAL_FIGURE_INPUT_RELS)
    _verify_manifest_hash_map(pkg_root, "figure_build_manifest", "outputs", fig_mf.get("outputs"), CANONICAL_FIGURE_OUTPUT_RELS)

    actual_asset_mf_sha = compute_sha256(asset_mf_p)
    if str(fig_mf.get("asset_manifest_sha256", "")).lower() != actual_asset_mf_sha:
        raise ValueError(
            f"figure_build_manifest.json asset_manifest_sha256 mismatch: {fig_mf.get('asset_manifest_sha256')!r} != {actual_asset_mf_sha}"
        )
    for rel in CANONICAL_FIGURE_INPUT_RELS:
        if str(fig_mf["inputs"][rel]).lower() != str(asset_mf["outputs"][rel]).lower():
            raise ValueError(
                f"Cross-manifest hash mismatch on {rel}: figure.inputs={fig_mf['inputs'][rel]} != asset.outputs={asset_mf['outputs'][rel]}"
            )
    return asset_mf, fig_mf
