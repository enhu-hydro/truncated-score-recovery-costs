#!/usr/bin/env python3
"""Offline cryptographic verifier for model checkpoint provenance across all 26 archived suites (B-1 audit)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

PKG_ROOT = Path(__file__).resolve().parent.parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model_provenance(pkg_root: Path = PKG_ROOT) -> Dict[str, Any]:
    reg_path = pkg_root / "results" / "supp" / "model_provenance_registry.json"
    if not reg_path.is_file():
        raise FileNotFoundError(f"Missing model provenance registry: {reg_path}")
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    hf_ref = reg["official_hf_reference"]
    catalog = reg["observed_identity_catalog"]
    suites = reg["suites"]

    # 1. Confirm Qwen2.5 BPE tokenizer.json is bit-identical across all 4 Qwen checkpoints
    qwen_tok_shas = {
        hf_ref[k]["key_file_sha256"]["tokenizer.json"]
        for k in ("qwen15_instruct", "qwen7b_instruct", "qwen15_base", "qwen7b_base")
    }
    if len(qwen_tok_shas) != 1 or next(iter(qwen_tok_shas)) != reg["summary"]["qwen25_shared_bpe_tokenizer_json_sha256"]:
        raise RuntimeError(f"Qwen2.5 shared tokenizer.json invariant broken: {qwen_tok_shas}")

    # 2. Confirm rev_tokenizer_audit.json matches official Instruct & Vicuna hashes
    tok_aud = json.loads((pkg_root / "results" / "supp" / "rev_tokenizer_audit.json").read_text(encoding="utf-8"))
    for mtag, vid in (("qwen15", "qwen15_instruct"), ("qwen7b", "qwen7b_instruct"), ("vicuna7b", "vicuna7b_v15")):
        th = tok_aud["models"][mtag]["tokenizer_hashes"]
        ref_kf = hf_ref[vid]["key_file_sha256"]
        for fn in ("tokenizer_config.json", "tokenizer.json"):
            if fn in th and th[fn] != ref_kf[fn]:
                raise RuntimeError(f"rev_tokenizer_audit.json mismatch on {mtag}/{fn}: {th[fn]} != {ref_kf[fn]}")

    # 3. Read pilot basis hash for cora_s0_7x7_anchor_diag.json linkage
    pilot_rows = [
        json.loads(ln)
        for ln in (pkg_root / "results" / "v18" / "v17_cora_pilot_s0_ts0.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    pilot_basis_sha = pilot_rows[0]["config"]["basis_bank_sha256"]
    pilot_model_id = pilot_rows[0]["config"]["model_identity_sha256"]

    # 4. Independently verify every registered suite file, row count, identity hash, key files, embed head, and within-suite purity
    total_rows_verified = 0
    for rel, spec in suites.items():
        fp = pkg_root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Registered suite file missing: {rel}")
        actual_sha = _sha256_file(fp)
        if actual_sha != spec["file_sha256"]:
            raise RuntimeError(f"Suite file SHA-256 mismatch for {rel}: disk={actual_sha} vs reg={spec['file_sha256']}")

        observed: Dict[str, Dict[str, Any]] = {}
        if fp.suffix == ".jsonl":
            for ln_no, ln in enumerate(fp.read_text(encoding="utf-8").splitlines(), 1):
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                cfg = rec.get("config") if isinstance(rec.get("config"), dict) else {}
                mtag = rec.get("model_tag") or cfg.get("model_tag")
                mp = rec.get("model_provenance") or cfg.get("model_provenance") or {}
                mid = rec.get("model_identity_sha256") or cfg.get("model_identity_sha256") or mp.get("model_identity_sha256")
                emb = mp.get("embed_weight_head_4096_f32_sha256") or cfg.get("embed_weight_head_4096_f32_sha256")
                kf_sources = [src_kf for src_kf in (mp.get("key_file_sha256"), cfg.get("key_file_sha256")) if isinstance(src_kf, dict)]
                if mid not in catalog:
                    raise RuntimeError(f"Unregistered model_identity_sha256 in {rel}:{ln_no}: {mid}")
                cat = catalog[mid]
                if cat["model_tag"] != mtag:
                    raise RuntimeError(f"model_tag mismatch in {rel}:{ln_no}: {mtag} vs {cat['model_tag']}")
                for kf in kf_sources:
                    ref_kf = hf_ref[cat["variant_id"]]["key_file_sha256"]
                    if set(kf.keys()) != set(ref_kf.keys()):
                        raise RuntimeError(f"HF key_file key-set mismatch in {rel}:{ln_no}: {sorted(kf.keys())} vs {sorted(ref_kf.keys())}")
                    for fn, hval in kf.items():
                        if hval != ref_kf[fn]:
                            raise RuntimeError(f"HF key_file mismatch in {rel}:{ln_no} {fn}: {hval} != {ref_kf[fn]}")
                if emb is not None and cat["embed_head_4096_f32_sha256"] is not None:
                    if emb != cat["embed_head_4096_f32_sha256"]:
                        raise RuntimeError(f"embed_head mismatch in {rel}:{ln_no}: {emb} != {cat['embed_head_4096_f32_sha256']}")
                k = f"{mtag}::{cat['variant_id']}::{mid}"
                if k not in observed:
                    observed[k] = {"model_tag": mtag, "variant_id": cat["variant_id"], "mid": mid, "emb": emb, "n": 0, "kf_verified": True}
                if not kf_sources:
                    observed[k]["kf_verified"] = False
                observed[k]["n"] += 1
                total_rows_verified += 1
        else:
            doc = json.loads(fp.read_text(encoding="utf-8"))
            if rel.endswith("cora_s0_7x7_anchor_diag.json"):
                if doc.get("basis_sha256") != pilot_basis_sha:
                    raise RuntimeError("Cora 7x7 basis_sha256 does not match v17_cora_pilot_s0_ts0.jsonl")
                cat = catalog[pilot_model_id]
                k = f"qwen15::{cat['variant_id']}::{pilot_model_id}"
                observed[k] = {"model_tag": "qwen15", "variant_id": cat["variant_id"], "mid": pilot_model_id, "emb": None, "n": 1, "kf_verified": False}
                total_rows_verified += 1
            elif "models" in doc and isinstance(doc["models"], dict):
                for mtag, mv in doc["models"].items():
                    mid = mv["model_identity_sha256"]
                    cat = catalog[mid]
                    k = f"{mtag}::{cat['variant_id']}::{mid}"
                    n_ds = len(mv.get("datasets", {}))
                    observed[k] = {"model_tag": mtag, "variant_id": cat["variant_id"], "mid": mid, "emb": None, "n": n_ds, "kf_verified": False}
                    total_rows_verified += n_ds
            else:
                mtag = doc.get("model_tag")
                mp = doc.get("model_provenance") or {}
                mid = doc.get("model_identity_sha256") or mp.get("model_identity_sha256")
                emb = doc.get("embed_weight_head_4096_f32_sha256") or mp.get("embed_weight_head_4096_f32_sha256")
                kf_sources = [src_kf for src_kf in (mp.get("key_file_sha256"), doc.get("key_file_sha256")) if isinstance(src_kf, dict)]
                if mid not in catalog:
                    raise RuntimeError(f"Unregistered model_identity_sha256 in {rel}: {mid}")
                cat = catalog[mid]
                for kf in kf_sources:
                    ref_kf = hf_ref[cat["variant_id"]]["key_file_sha256"]
                    if set(kf.keys()) != set(ref_kf.keys()) or any(kf[fn] != ref_kf[fn] for fn in ref_kf):
                        raise RuntimeError(f"HF key_file mismatch in {rel}")
                if emb is not None and cat["embed_head_4096_f32_sha256"] is not None:
                    if emb != cat["embed_head_4096_f32_sha256"]:
                        raise RuntimeError(f"embed_head mismatch in {rel}: {emb}")
                k = f"{mtag}::{cat['variant_id']}::{mid}"
                observed[k] = {"model_tag": mtag, "variant_id": cat["variant_id"], "mid": mid, "emb": emb, "n": 1, "kf_verified": bool(kf_sources)}
                total_rows_verified += 1

        # Verify within-suite variant purity (no Base/Instruct mixing for same model_tag)
        by_tag: Dict[str, Set[str]] = {}
        for ov in observed.values():
            by_tag.setdefault(ov["model_tag"], set()).add(ov["variant_id"])
        for mtag, vids in by_tag.items():
            if len(vids) != 1:
                raise RuntimeError(f"Mixed checkpoint variants inside {rel} for {mtag}: {vids}")

        # Exact parity with registered models list (including key_file_sha256_verified flag)
        reg_set = {(m["model_tag"], m["variant_id"], m["model_identity_sha256"], m["embed_weight_head_4096_f32_sha256"], int(m["row_count"]), bool(m["key_file_sha256_verified"])) for m in spec["models"]}
        obs_set = {(v["model_tag"], v["variant_id"], v["mid"], v["emb"], int(v["n"]), bool(v["kf_verified"])) for v in observed.values()}
        if reg_set != obs_set:
            raise RuntimeError(f"Registry mismatch for {rel}: reg={reg_set} vs obs={obs_set}")

    # 5. Explicitly verify the exact B-1 forensic separation: Qwen7B Base (XML) != Qwen7B Instruct (B2/Primary)
    xml_7b = next(m for m in suites["results/supp/rev_v15_xml_probe_baseline.jsonl"]["models"] if m["model_tag"] == "qwen7b")
    b2_7b = next(m for m in suites["results/supp/rev_v20_b2_val_reload_audit.json"]["models"] if m["model_tag"] == "qwen7b")
    prim_7b = next(m for m in suites["results/paper3_r6_primary.jsonl"]["models"] if m["model_tag"] == "qwen7b")
    assert xml_7b["variant_id"] == "qwen7b_base" and b2_7b["variant_id"] == "qwen7b_instruct" and prim_7b["variant_id"] == "qwen7b_instruct"
    assert b2_7b["model_identity_sha256"] == prim_7b["model_identity_sha256"]
    assert xml_7b["embed_weight_head_4096_f32_sha256"] != b2_7b["embed_weight_head_4096_f32_sha256"]

    summary = {
        "suites_verified": len(suites),
        "rows_verified": total_rows_verified,
        "distinct_identities": len(catalog),
        "within_suite_variant_pure": True,
    }
    print(
        f"[MODEL_PROVENANCE_VERIFIED_OK] suites={summary['suites_verified']}/{len(suites)} "
        f"rows={summary['rows_verified']} identities={summary['distinct_identities']} pure=True"
    )
    return summary


if __name__ == "__main__":
    verify_model_provenance()
