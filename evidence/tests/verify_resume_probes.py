#!/usr/bin/env python3
"""Self-contained offline resume-guard, entrypoint, and archive integrity probe suite (v24).

Usage:
    python -B tests/verify_resume_probes.py [path/to/release_root]

No LLM weights, CUDA, or external .pt files are required. All mutations run inside an
isolated temporary copy of the release root and are cleaned up on exit. Covers:
  1. Standard 112 probes (CLI 4, Embed 1, Guard17 23, Extra17 8, Guard18 24, Extra18 8, Stack 16, Logs 28).
  2. Extended 19 boundary probes (2 clean controls + 17 contract/semantic tamper cases, all 17/17 BLOCK).
  3. Production main() entrypoint checks (v17 & v18: 2 clean skips, 8 corrupted inputs BLOCK, + NaN CLI fresh-run reject).
  4. Unaltered archive integrity across all 8 screening cells and all 12 blind-confirm cells.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import platform
import re
import shutil
import sys
import tempfile
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _rows(path: Path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def _write(p: Path, rs) -> None:
    p.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rs), encoding="utf-8")


def _get_keys(row, names: str):
    return {k: row[k] for k in names.split()}


def _flip(path: Path) -> None:
    arr = bytearray(path.read_bytes())
    arr[len(arr) // 2] ^= 1
    path.write_bytes(arr)


def _hash_fp(fields) -> str:
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:24]


def run_probes(source_dir: Path) -> None:
    source = source_dir.resolve()
    with tempfile.TemporaryDirectory(prefix="v24_probes_") as tmp_s:
        base = Path(tmp_s)
        root = base / "isolate"
        shutil.copytree(source, root, ignore=shutil.ignore_patterns("__pycache__"))
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        sys.dont_write_bytecode = True

        import fitz  # type: ignore
        import numpy as np
        import torch

        import run_rlvr_gpu as primary
        import run_rlvr_v17_direct_vs_learned_gpu as v17
        import run_v18_blind_confirm_gpu as v18
        import tests.manage_r6_lifecycle as latex

        print("CPU", platform.python_version(), "torch", torch.__version__, "numpy", np.__version__, "PyMuPDF", fitz.VersionBind)
        torch.set_num_threads(1)
        counts: Counter = Counter()

        def record(group: str, name: str, success: bool, observed) -> None:
            counts[group, "Pass" if success else "Fail"] += 1
            if not success:
                print(group, "FAIL", name, "=>", str(observed).replace(str(base), "<temp>"), sep=" | ", flush=True)

        def attempt(group: str, name: str, fn, reason=None) -> None:
            try:
                result = fn()
            except (RuntimeError, ValueError) as exc:
                record(group, name, reason is not None and reason.lower() in str(exc).lower(), f"{type(exc).__name__} {exc}")
            else:
                record(group, name, reason is None and (result == "skip" or (type(result) is int and result > 0)), result)

        # --- 1. CLI explicit default override (4 checks) ---
        screen = root / "SCREEN_CONFIG_v18_noncora_qwen15.json"
        cfg = json.loads(screen.read_text(encoding="utf-8"))
        opts = ["test_cap", "max_prompt_len", "eval_batch_size", "fp32_audit_n", "fp32_threshold"]
        want = [0, 256, 64, 64, 0.02]
        flags = [part for k, val in zip(opts, want) for part in ("--" + k.replace("_", "-"), str(val))]
        conflict = base / "config.json"
        conflict.write_text(
            json.dumps(dict(cfg, test_cap=333, max_prompt_len=128, eval_batch_size=11, fp32_audit_n=9, decision_threshold_delta=0.008)),
            encoding="utf-8",
        )
        for p, expected_vals in [(screen, [512, 256, 32, 64, 0.02]), (conflict, [333, 128, 11, 9, 0.008])]:
            for explicit in (False, True):
                args_p = v17.parse_args(["--config-json", str(p)] + (flags if explicit else []))
                got = [getattr(args_p, k) for k in opts]
                record("CLI", p.name + (" explicit" if explicit else " defaults"), got == (want if explicit else expected_vals), got)

        # --- 2. Full embedding checksum sensitivity at element 4096 (1 check) ---
        toy = base / "toy"
        toy.mkdir()
        (toy / "config.json").write_text('{"model_type":"probe_toy"}', encoding="utf-8")
        (toy / "tokenizer.json").write_text("{}", encoding="utf-8")
        embed = torch.nn.Embedding(1025, 1024)
        with torch.no_grad():
            embed.weight.copy_((torch.arange(embed.weight.numel()).reshape_as(embed.weight) % 1024).float() / 1024)
            meta = v17._collect_model_file_provenance(str(toy), embed)
            direct = hashlib.sha256(embed.weight.numpy().tobytes()).hexdigest()
            embed.weight.view(-1)[4096] += 1
            changed = v18._collect_model_file_provenance(str(toy), embed)
            direct_changed = hashlib.sha256(embed.weight.numpy().tobytes()).hexdigest()
        full_k = "embed_weight_full_f32_sha256"
        record(
            "Embed",
            "element 4096, f32, 1049600 elements",
            meta[full_k] == direct and changed[full_k] == direct_changed and [k for k in meta if meta[k] != changed[k]] == [full_k],
            f"head={meta['embed_weight_head_4096_f32_sha256'][:16]}",
        )

        pt = base / "check.pt"
        torch.save({"fixture": torch.arange(16)}, pt)
        ptbytes = pt.read_bytes()
        ptsha = _sha(pt)
        data = root / "results" / "v18"
        npz = base / "test.npz"
        ledger = base / "live.jsonl"

        # --- 3. Standard v17 & v18 guards (23 + 8 + 24 + 8 = 63 checks) ---
        rs17 = [r for r in _rows(data / "v18_noncora_screen.jsonl") if r["dataset"] == "wikics" and r["split_id"] == 3]
        np17 = data / "screen_node_scores" / "qwen15__wikics__s3__ts0.npz"
        assert len(rs17) == 9 and all(_sha(np17) == r["config"]["node_scores_npz_sha256"] for r in rs17)
        pre = _get_keys(rs17[0]["config"], "mode scorer_version attn_implementation dtype data_file_sha256 split_mask_sha256")
        pre.update(
            _get_keys(cfg, "temp_grid posterior_in_norm val_cap test_cap max_prompt_len eval_batch_size fp32_audit_n"),
            fp32_threshold=cfg["decision_threshold_delta"],
            **meta,
        )
        key17 = ("qwen15", "wikics", 3, 0)
        arms17 = v17._expected_arms_for_config(pre["temp_grid"])
        orig17 = copy.deepcopy(rs17)
        for row in rs17:
            c = row["config"]
            c.update(pre, cell_checkpoint_pt_sha256=ptsha)
            c["protocol_fingerprint"] = _hash_fp(
                dict(
                    _get_keys(
                        c,
                        "mode scorer_version attn_implementation model_tag train_seed data_file_sha256 "
                        "split_mask_sha256 basis_bank_sha256 probe_post_sha256 test_ids_sha256 val_ids_sha256 "
                        "temp_grid posterior_in_norm",
                    ),
                    dataset=row["dataset"],
                    split_id=row["split_id"],
                )
            )

        proto_file = root / "BLIND_CONFIRM_PROTOCOL_v18.json"
        protocol = json.loads(proto_file.read_text(encoding="utf-8"))
        part = protocol["part1_qwen15"]
        cell = next(c for c in part["cells_2x2"] if c["dataset"] == "pubmed" and c["split_id"] == 5)
        np18 = data / "blind_node_scores" / "qwen15__pubmed__s5.npz"
        rs18 = [r for r in _rows(data / "blind_confirm_qwen15.jsonl") if r["dataset"] == "pubmed" and r["split_id"] == 5]
        assert len(rs18) == 1 and rs18[0]["protocol_sha256"] == _sha(proto_file) and rs18[0]["npz_sha256"] == _sha(np18)
        orig18 = copy.deepcopy(rs18)
        key18 = ("qwen15", "pubmed", 5)
        same_arm = "learned_same_input_c_anchors"
        all_arm = "learned_full_hv_all_anchors"
        expected = _get_keys(part, "val_cap test_cap eval_batch_size cal_micro_bs cal_kv_chunk eval_kv_chunk")
        expected.update(
            _get_keys(rs18[0], "attn_implementation dtype data_file_sha256 split_mask_sha256"),
            protocol_sha256=_sha(proto_file),
            part="part1_qwen15",
            role=cell["role"],
            scorer_version="v2_aligned_pos_ids",
            max_prompt_len=256,
            cal_steps=[16, 64],
            run_cxc_val_diag=bool(cell.get("run_cxc_val_diag", False)),
            model_provenance=meta,
        )
        with np.load(data / "verified_split_indices_v20.npz") as splits, np.load(np18) as evaluation:
            for fold, offset in (("val", 17), ("test", 29)):
                idx = splits["pubmed__s5__" + fold]
                rng = np.random.default_rng(5 + offset)
                y = splits["pubmed__y"][idx]
                cap = part[fold + "_cap"]
                ids = []
                for label in np.unique(y):
                    group = idx[y == label]
                    n = min(len(group), max(1, round(cap * len(group) / len(idx))))
                    ids.extend(rng.choice(group, size=n, replace=False).tolist())
                rng.shuffle(ids)
                a = np.array(ids[:cap], dtype=np.int64)
                assert np.array_equal(a, evaluation[fold + "_node_ids"])
                expected[fold + "_ids_sha256"] = hashlib.sha256(a.tobytes()).hexdigest()
        rs18[0].update(expected, ckpt_sha256=ptsha)
        expected["expected_learned_seeds"] = {same_arm: cell["learned_same_seeds"], all_arm: cell["learned_full_seeds"]}

        def inject(v: int, name: str, why=None, mut=None, edit=None, byte=None, extra: bool = False, historical: bool = False) -> None:
            original = np17 if v == 17 else np18
            shutil.copyfile(original, npz)
            pt.write_bytes(ptbytes)
            rs = copy.deepcopy((orig17 if v == 17 else orig18) if historical else (rs17 if v == 17 else rs18))
            params = copy.deepcopy(pre if v == 17 else expected)
            if mut:
                mut(rs, params)
            if byte:
                _flip(npz if byte == "npz" else pt)
            if edit:
                with np.load(original, allow_pickle=False) as archive:
                    arrays = {k: archive[k].copy() for k in archive.files}
                edit(arrays)
                np.savez_compressed(npz, **arrays)
                for row in rs:
                    if v == 17:
                        row["config"]["node_scores_npz_sha256"] = _sha(npz)
                    else:
                        row["npz_sha256"] = _sha(npz)
            _write(ledger, rs)

            def resume():
                if v == 17:
                    return v17._check_cell_resume_state(
                        key17, arms17, v17._inspect_existing_ledger_cells(str(ledger)), str(npz), str(pt), expected_pre_checks=params
                    )
                return v18._check_blind_resume(key18, v18._load_completed_cells(str(ledger)), str(npz), str(pt), expected_meta=params)

            attempt(("Extra" if extra else "Guard") + str(v), name, resume, why)

        def reach(r, v: int):
            return r[0]["config"] if v == 17 else r[0]

        for v in (17, 18):
            inject(v, "unaltered current-schema fixture")
            inject(v, "unaltered historical row (expected refusal)", "model_identity_sha256" if v == 17 else "scorer_version", historical=True)
            inject(v, "embed tail changed", full_k, lambda r, m, vv=v: (m if vv == 17 else m["model_provenance"]).update(changed))
            for n_k in ("val_node_count", "test_node_count"):
                inject(v, "remove " + n_k, "non-integer", lambda r, m, vv=v, nk=n_k: reach(r, vv).pop(nk))
                inject(v, n_k + "=512.5", "non-integer", lambda r, m, vv=v, nk=n_k: reach(r, vv).update({nk: 512.5}))
            inject(v, "eval_batch_size=128", "eval_batch_size", lambda r, m, vv=v: reach(r, vv).update(eval_batch_size=128))
            inject(v, "max_prompt_len=100", "max_prompt_len", lambda r, m, vv=v: reach(r, vv).update(max_prompt_len=100))
            inject(v, "test_cap=513", "test_cap", lambda r, m, vv=v: reach(r, vv).update(test_cap=513))
            inject(v, "single byte .pt", ".pt SHA", byte="pt")
            inject(v, "single byte .npz", ".npz SHA", byte="npz")
            st_name = "direct_hard_anchor" if v == 17 else "cal_16__direct_hard_anchor"
            lr_name = same_arm if v == 17 else same_arm + "__ts0"
            for kk in ("scores__" + st_name, "val_scores__" + st_name, "scores__" + lr_name, "val_scores__" + lr_name):
                inject(v, "delete " + kk + " + rehash", ".npz missing", edit=lambda a, k_=kk: a.pop(k_))
            inject(v, "delete test row + rehash", "row count mismatch", edit=lambda a, sn=st_name: a.update({"scores__" + sn: a["scores__" + sn][:-1]}))
            inject(v, "truncate static matrix to one column + rehash", "shape", edit=lambda a, sn=st_name: a.update({"scores__" + sn: a["scores__" + sn][:, :1]}), extra=True)
            inject(v, "static contains NaN + rehash", "finite", edit=lambda a, sn=st_name: a["scores__" + sn].__setitem__((0, 0), float("nan")), extra=True)
            inject(v, "permute test ids only + rehash", "test_ids_sha256", edit=lambda a: a.update(test_node_ids=a["test_node_ids"][::-1]), extra=True)

        inject(17, "all rows new protocol fingerprint", "protocol_fingerprint integrity mismatch", lambda r, m: [a["config"].update(protocol_fingerprint="f" * 24) for a in r])
        inject(17, "all rows config.train_seed=9", "orphaned", lambda r, m: [a["config"].update(train_seed=9) for a in r])
        inject(17, "one row config.train_seed=9", "partial", lambda r, m: r[0]["config"].update(train_seed=9))
        inject(17, 'fp32_threshold="nan"', "fp32_threshold", lambda r, m: r[0]["config"].update(fp32_threshold="nan"))
        inject(17, "fp32_audit.audit_n=1", "fp32_audit.audit_n", lambda r, m: r[0]["config"]["fp32_audit"].update(audit_n=1))
        inject(17, "temp grid changed", "temp_grid", lambda r, m: r[0]["config"].update(temp_grid=[0.5, 1.0, 4.0]))
        inject(17, "top-level seed=9 only", "seed", lambda r, m: r[0].update(seed=9), extra=True)
        inject(17, "config.train_seed=0.5", "seed", lambda r, m: r[0]["config"].update(train_seed=0.5), extra=True)
        inject(17, "fp32_audit.decision_threshold=0.95", "threshold", lambda r, m: r[0]["config"]["fp32_audit"].update(decision_threshold=0.95), extra=True)
        inject(17, "CLI --fp32-threshold nan vs finite ledger", "fp32_threshold", lambda r, m: m.update(fp32_threshold=v17.parse_args(["--fp32-threshold", "nan"]).fp32_threshold), extra=True)
        inject(17, "delete fp32 audit scores + rehash", "missing", edit=lambda a: a.pop("fp32_aud_scores__direct_val_best"), extra=True)

        inject(18, "protocol_sha256 changed", "protocol_sha256", lambda r, m: r[0].update(protocol_sha256="0" * 64))
        inject(18, "learned seed=9", "learned seeds mismatch", lambda r, m: r[0]["learned_arms"][same_arm][0].update(train_seed=9))
        inject(18, "delete trajectory_2x2", "trajectory_2x2", lambda r, m: r[0].pop("trajectory_2x2"))
        inject(18, "remove cal_64", "trajectory_2x2", lambda r, m: r[0]["trajectory_2x2"].pop("cal_64"))
        inject(18, "change cal_steps", "cal_steps", lambda r, m: r[0].update(cal_steps=[16, 128]))
        inject(18, "cal_micro_bs changed", "cal_micro_bs", lambda r, m: r[0].update(cal_micro_bs=99))
        soft_arm = "direct_soft_t2.0"
        dropsoft = lambda a: [a.pop(k + "cal_16__" + soft_arm) for k in ("scores__", "val_scores__")]
        inject(18, "delete Soft(2.0) test and val arrays only + rehash", ".npz missing", edit=dropsoft)
        inject(18, "delete Soft(2.0) key and both arrays + rehash", "missing/mismatched static_arms", lambda r, m: r[0]["trajectory_2x2"]["cal_16"]["static_arms"].pop(soft_arm), edit=dropsoft, extra=True)
        inject(18, "learned seed=0.5", "seed", lambda r, m: r[0]["learned_arms"][same_arm][0].update(train_seed=0.5), extra=True)
        inject(18, "empty direct_val_best_orig", "direct_val_best_orig", lambda r, m: r[0]["trajectory_2x2"]["cal_16"].update(direct_val_best_orig={}), extra=True)
        inject(18, "missing hard readout rules", "readout", lambda r, m: r[0]["trajectory_2x2"]["cal_16"]["static_arms"]["direct_hard_anchor"].pop("readout_rules"), extra=True)
        inject(18, "chosen_static_arm_orig points to absent candidate", "chosen_static_arm", lambda r, m: r[0]["trajectory_2x2"]["cal_16"].update(chosen_static_arm_orig="absent"), extra=True)

        # --- 4. Primary runtime-stack conflict guards (16 checks) ---
        primary_rows = _rows(root / "results/paper3_r6_primary.jsonl")
        current_torch = str(torch.__version__)
        p_args = argparse.Namespace(
            max_prompt_len=256, val_eval_cap=512, passk_eval_cap=192, eval_samples=16, ce_epochs=4, rl_epochs=5,
            inner_epochs=4, ce_batch_size=4, rl_batch_size=16, eval_batch_size=128, kv_chunk_rows=256,
            max_batches=14, group_size=6, cf_group_size=3, sample_temp=0.25,
        )
        for ds_p, sid_p in [("amazon_ratings", 3), ("questions", 1)]:
            records = [r for r in primary_rows if r["dataset"] == ds_p and r["config"]["model_tag"] == "qwen7b"]
            assert len(records) == 25
            c0 = records[0]["config"]
            model_sha, digest_sha = c0["model_identity_sha256"], c0["data_file_sha256"]
            masks = {r["split_id"]: r["config"]["split_mask_sha256"] for r in records}
            kw = dict(
                target_cohorts={("llm_gpu", "qwen7b", ds_p, sid_p)},
                expected_model_sha=model_sha,
                expected_data_sha=digest_sha,
                expected_split_hashes={sid_p: masks[sid_p]},
                expected_dataset=ds_p,
                all_split_hashes=masks,
            )
            fp1 = primary._build_primary_fp(p_args, model_identity_sha256=model_sha, data_file_sha256=digest_sha)
            fp2 = primary._build_primary_fp(p_args, model_identity_sha256=model_sha, data_file_sha256=digest_sha, torch_version="2.0.0+cu118")
            record("Stack", ds_p + " current fingerprint changes with runtime", fp1 != fp2, (fp1, fp2))
            for hist in (True, False):
                rs_p = copy.deepcopy(records)
                lbl_p = ds_p + (" historical" if hist else " current")
                controls = dict(kw, expected_fp=fp1)
                if hist:
                    controls.update(expected_fp=c0["protocol_fingerprint"], expected_val_reload_version=None, expected_torch_version=c0["torch_version"])
                else:
                    for r_x in rs_p:
                        r_x["config"].update(protocol_fingerprint=fp1, val_reload_path_version=primary.VAL_RELOAD_PATH_VERSION, torch_version=current_torch)
                _write(ledger, rs_p)

                def read_arms(ctrl=controls):
                    got = primary._load_done_arms(str(ledger), **ctrl)
                    assert len(got) == 5
                    return len(got)

                attempt("Stack", lbl_p + " clean control", read_arms)
                if hist:
                    attempt("Stack", lbl_p + " as-is under current protocol", lambda kw_=kw, f_=fp1: len(primary._load_done_arms(str(ledger), expected_fp=f_, **kw_)), "runtime conflict")
                for target_s in (sid_p, 0):
                    ch_rows = copy.deepcopy(rs_p)
                    next(r_x for r_x in ch_rows if r_x["split_id"] == target_s)["config"]["torch_version"] = "2.0.0+cu118"
                    _write(ledger, ch_rows)
                    attempt("Stack", f"{lbl_p} mixed at split={target_s}", read_arms, "runtime conflict")

        # --- 5. LaTeX log & PDF physical page-count guards (28 checks) ---
        for stem, min_pages, reqs in latex.PDF_DOC_SPECS:
            log_p = root / "manuscript" / f"{stem}.log"
            pdf_p = log_p.with_suffix(".pdf")
            blg_p = log_p.with_suffix(".blg")
            origlog, origpdf = log_p.read_bytes(), pdf_p.read_bytes()
            origblg = blg_p.read_bytes() if blg_p.exists() else None

            def parsed(st_=stem, mp_=min_pages, rq_=reqs):
                return latex._parse_log_and_recorder(str(root), st_, mp_, rq_)["pdf_pages"]

            attempt("Logs", stem + " control", parsed)
            for line, why in [
                ("Package epstopdf Warning: Shell escape feature is not enabled.", None),
                ("Label(s) may have changed", "unresolved"),
                ("Rerun to get outlines right", "unresolved"),
                ("Float too large for page", "error/warning"),
                (r"Overfull \hbox (0.1pt too wide)", "error/warning"),
                (r"Overfull \vbox (0.1pt too high)", "error/warning"),
                ("LaTeX Warning: dummy", "error/warning"),
                ("Package hyperref Warning: dummy", "error/warning"),
                ("Package epstopdf Warning: unrelated warning", "error/warning"),
                ("! Undefined control sequence.", "error/warning"),
            ]:
                log_p.write_bytes(origlog + b"\n" + line.encode() + b"\n")
                attempt("Logs", stem + " " + line, parsed, why)
            log_p.write_bytes(origlog)
            blg_p.write_bytes(b"Warning--test\n")
            attempt("Logs", stem + " BibTeX Warning--", parsed, "BibTeX warning")
            if origblg is None:
                blg_p.unlink()
            else:
                blg_p.write_bytes(origblg)
            doc = fitz.open(stream=origpdf, filetype="pdf")
            doc.new_page(width=612, height=792)
            num_pg = doc.page_count
            newpdf = doc.tobytes()
            doc.close()
            pdf_p.write_bytes(newpdf)
            replacement = f"Output written on {stem}.pdf ({num_pg} pages, {len(newpdf)} bytes).".encode()
            newlog, n_sub = re.subn(rb"Output written on [\s\S]{0,320}?\.pdf\s*\(\d+\s*pages?,\s*\d+\s*bytes?\)\.", replacement, origlog)
            assert n_sub == 1
            log_p.write_bytes(newlog)
            attempt("Logs", f"{stem} actual {num_pg} pages + synchronized log", parsed, "exceeds")
            pdf_p.write_bytes(origpdf)
            log_p.write_bytes(origlog)
            attempt("Logs", stem + " restored", parsed)

        std_total = sum(counts.values())
        std_fails = sum(v for (_, st), v in counts.items() if st == "Fail")
        assert std_total == 112 and std_fails == 0, f"Standard 112 failed: total={std_total}, fails={std_fails}"

        # --- 6. Extended 19 boundary probes (v24 B-01 closure: 2 clean SKIP + 17/17 BLOCK) ---
        actor_npz = data / "screen_node_scores" / "qwen15__actor__s3__ts0.npz"
        key_act = ("qwen15", "actor", 3, 0)
        pre_act = copy.deepcopy(pre)
        rs_act = [r for r in _rows(data / "v18_noncora_screen.jsonl") if r["dataset"] == "actor" and r["split_id"] == 3]
        assert len(rs_act) == 9 and all(r["config"]["node_scores_npz_sha256"] == _sha(actor_npz) for r in rs_act)
        for k in ["mode", "scorer_version", "attn_implementation", "dtype", "data_file_sha256", "split_mask_sha256"]:
            pre_act[k] = rs_act[0]["config"][k]
        for r in rs_act:
            c = r["config"]
            c.update(pre_act, cell_checkpoint_pt_sha256=ptsha)
            c["protocol_fingerprint"] = _hash_fp(
                dict(
                    _get_keys(
                        c,
                        "mode scorer_version attn_implementation model_tag train_seed data_file_sha256 "
                        "split_mask_sha256 basis_bank_sha256 probe_post_sha256 test_ids_sha256 val_ids_sha256 "
                        "temp_grid posterior_in_norm",
                    ),
                    dataset=r["dataset"],
                    split_id=r["split_id"],
                )
            )
        a0 = sorted(arms17)[0]
        fpkey = "fp32_full_scores__direct_val_best"

        def first_false(r, m):
            next(row for row in r if row["arm"] == a0)["config"]["fp32_audit"]["expanded_to_full_test"] = False

        def wrong_choice(r, m):
            tr = r[0]["trajectory_2x2"]["cal_16"]
            tr["chosen_static_arm_orig"] = soft_arm
            tr["direct_val_best_orig"] = copy.deepcopy(tr["static_arms"][soft_arm])

        def bad_metric(r, m):
            r[0]["trajectory_2x2"]["cal_16"]["static_arms"][soft_arm]["readout_rules"]["orig_mean_lp"]["accuracy"] = 8.0

        ext_counts: Counter = Counter()

        def run_ext(v: int, name: str, mut=None, edit=None, expect_skip: bool = False) -> None:
            src_f = actor_npz if v == 17 else np18
            r_x = copy.deepcopy(rs_act if v == 17 else rs18)
            m_x = copy.deepcopy(pre_act if v == 17 else expected)
            shutil.copyfile(src_f, npz)
            pt.write_bytes(ptbytes)
            if mut:
                mut(r_x, m_x)
            if edit:
                with np.load(src_f, allow_pickle=False) as zf:
                    arrs = {k: zf[k].copy() for k in zf.files}
                edit(arrs)
                np.savez_compressed(npz, **arrs)
                for row in r_x:
                    if v == 17:
                        row["config"]["node_scores_npz_sha256"] = _sha(npz)
                    else:
                        row["npz_sha256"] = _sha(npz)
            _write(ledger, r_x)
            try:
                if v == 17:
                    res = v17._check_cell_resume_state(
                        key_act, arms17, v17._inspect_existing_ledger_cells(str(ledger)), str(npz), str(pt), expected_pre_checks=m_x
                    )
                else:
                    res = v18._check_blind_resume(key18, v18._load_completed_cells(str(ledger)), str(npz), str(pt), expected_meta=m_x)
            except (RuntimeError, ValueError) as exc:
                obs = "BLOCK"
                if expect_skip:
                    raise AssertionError(f"Clean extended control unexpectedly blocked: {name} -> {exc}")
            else:
                assert res == "skip"
                obs = "SKIP"
                if not expect_skip:
                    raise AssertionError(f"Corrupted extended probe unexpectedly skipped: {name}")
            ext_counts["clean_skip" if expect_skip else "tamper_block"] += 1

        run_ext(17, "Actor s3 genuine expanded, current schema", expect_skip=True)
        run_ext(17, "drop full Direct + rehash", edit=lambda a: a.pop(fpkey))
        run_ext(17, "NaN full Direct + rehash", edit=lambda a: a[fpkey].__setitem__((0, 0), np.nan))
        run_ext(17, "first arm expansion false only", first_false)
        run_ext(17, "first arm expansion false + drop full Direct + rehash", first_false, lambda a: a.pop(fpkey))
        run_ext(17, "first arm expansion false + NaN full Direct + rehash", first_false, lambda a: a[fpkey].__setitem__((0, 0), np.nan))
        run_ext(17, "remove FP32 audit local positions + rehash", edit=lambda a: a.pop("fp32_audit_local_positions"))
        run_ext(17, "remove FP32 audit node IDs + rehash", edit=lambda a: a.pop("fp32_audit_node_ids"))
        run_ext(17, "permute val IDs + rehash", edit=lambda a: a.update(val_node_ids=a["val_node_ids"][::-1]))
        run_ext(18, "PubMed s5 genuine current schema", expect_skip=True)
        run_ext(18, "remove val IDs SHA field", lambda r, m: r[0].pop("val_ids_sha256"))
        run_ext(18, "remove test IDs SHA field", lambda r, m: r[0].pop("test_ids_sha256"))
        run_ext(18, "permute val IDs + rehash", edit=lambda a: a.update(val_node_ids=a["val_node_ids"][::-1]))
        run_ext(18, "split ID 5.5 by float conversion", lambda r, m: r[0].update(split_id=5.5))
        run_ext(18, "missing learned readout_rules", lambda r, m: r[0]["learned_arms"][same_arm][0].pop("readout_rules"))
        run_ext(18, "nonwinning but valid static choice + mirrored summary", wrong_choice)
        run_ext(18, "static readout accuracy=8.0", bad_metric)
        run_ext(18, "swapped class names", lambda r, m: r[0]["class_names"].reverse())
        run_ext(18, "drop CxC required by cell", lambda r, m: r[0].pop("cxc_val_diag"))
        assert ext_counts["clean_skip"] == 2 and ext_counts["tamper_block"] == 17

        # --- 7. Production main() entrypoint checks (2 clean skips + 8 corrupt blocks + 1 NaN CLI reject) ---
        tmp_run = base / "runner"
        tmp_run.mkdir()
        with torch.no_grad():
            embed.weight.view(-1)[4096] -= 1
        assert v17._collect_model_file_provenance(str(toy), embed) == meta
        tokenizer_mock = SimpleNamespace(pad_token_id=0, encode=lambda s, **k: list(s.encode("utf-8")))
        model_mock = SimpleNamespace(config=SimpleNamespace(hidden_size=embed.weight.shape[1]), get_input_embeddings=lambda: embed)
        ep_clean = ep_block = 0
        for v, mod, ds_e, sid_e in [(17, v17, "actor", 3), (18, v18, "pubmed", 5)]:
            with np.load(data / "verified_split_indices_v20.npz") as z_sp:
                labs = z_sp[ds_e + "__y"]
                masks_e = {}
                for fold in ("train", "val", "test"):
                    mat = np.zeros((sid_e + 1, len(labs)), dtype=bool)
                    for sp_i in range(sid_e + 1):
                        mat[sp_i, z_sp[f"{ds_e}__s{sp_i}__{fold}"]] = True
                    masks_e[fold + "_masks"] = mat
            graph_fp = tmp_run / (ds_e + ".npz")
            np.savez_compressed(
                graph_fp,
                node_features=np.zeros((len(labs), 2), dtype=np.float32),
                node_labels=labs,
                edges=np.array([[0, 1], [1, 2], [2, 3]]),
                **masks_e,
            )
            (tmp_run / "node_scores").mkdir(exist_ok=True)
            (tmp_run / "checkpoints").mkdir(exist_ok=True)
            orig_f = actor_npz if v == 17 else np18
            ep_npz = tmp_run / "node_scores" / orig_f.name
            (tmp_run / "checkpoints" / orig_f.with_suffix(".pt").name).write_bytes(ptbytes)
            lp_e = tmp_run / ("screen.jsonl" if v == 17 else "blind_confirm_qwen15.jsonl")
            cmd = ["--model-path", str(toy), "--data-dir", str(tmp_run)]
            if v == 17:
                cmd += [
                    "--config-json", str(screen), "--datasets", ds_e, "--split-ids", str(sid_e),
                    "--ledger-path", str(lp_e), "--scores-dir", str(tmp_run / "node_scores"),
                    "--checkpoints-dir", str(tmp_run / "checkpoints"),
                ]
                cases = [
                    ("clean", None, None),
                    ("NaN + rehash", None, lambda a: a[fpkey].__setitem__((0, 0), np.nan)),
                    ("first flag false + NaN + rehash", first_false, lambda a: a[fpkey].__setitem__((0, 0), np.nan)),
                    ("first flag false + remove matrix + rehash", first_false, lambda a: a.pop(fpkey)),
                ]
            else:
                cmd += [
                    "--protocol-json", str(proto_file), "--part", "part1_qwen15",
                    "--out-dir", str(tmp_run), "--only-datasets", ds_e, "--only-split-ids", str(sid_e),
                ]
                cases = [
                    ("clean", None, None),
                    ("drop val hash", lambda r, m: r[0].pop("val_ids_sha256"), None),
                    ("split 5.5", lambda r, m: r[0].update(split_id=5.5), None),
                    ("worse mirrored arm", wrong_choice, None),
                    ("static accuracy=8.0", bad_metric, None),
                    ("learned readout_rules absent", lambda r, m: r[0]["learned_arms"][same_arm][0].pop("readout_rules"), None),
                    ("learned val_nearest_centroid absent", lambda r, m: r[0]["learned_arms"][same_arm][0]["readout_rules"].pop("val_nearest_centroid"), None),
                    ("learned macro_f1=8.0", lambda r, m: r[0]["learned_arms"][same_arm][0]["readout_rules"]["orig_mean_lp"].update(macro_f1=8.0), None),
                    ("non-integer readout correct=12.5", lambda r, m: r[0]["learned_arms"][same_arm][0]["readout_rules"]["orig_mean_lp"].update(correct=12.5), None),
                    ("inconsistent cxc row sum", lambda r, m: r[0]["cxc_val_diag"]["cal_16"]["readout_matrix"][0].__setitem__(0, r[0]["cxc_val_diag"]["cal_16"]["n_val_diag"] + 1), None),
                    ("non-integer cxc n_val_diag=63.5", lambda r, m: r[0]["cxc_val_diag"]["cal_16"].update(n_val_diag=63.5), None),
                ]
            for lbl_c, mut_c, edit_c in cases:
                r_c = copy.deepcopy(rs_act if v == 17 else rs18)
                if mut_c:
                    mut_c(r_c, None)
                if edit_c:
                    with np.load(orig_f) as zf:
                        arrs_c = {k: zf[k].copy() for k in zf.files}
                    edit_c(arrs_c)
                    np.savez_compressed(ep_npz, **arrs_c)
                else:
                    shutil.copyfile(orig_f, ep_npz)
                for row_c in r_c:
                    cc = row_c["config"] if v == 17 else row_c
                    assert mod.inspect_split_mask_hashes(str(graph_fp), ds_e, [sid_e])[sid_e] == cc["split_mask_sha256"]
                    cc.update(dtype="torch.float32", data_file_sha256=_sha(graph_fp))
                    if v == 17:
                        cc["node_scores_npz_sha256"] = _sha(ep_npz)
                        cc["protocol_fingerprint"] = _hash_fp(
                            dict(
                                _get_keys(
                                    cc,
                                    "mode scorer_version attn_implementation model_tag train_seed data_file_sha256 "
                                    "split_mask_sha256 basis_bank_sha256 probe_post_sha256 test_ids_sha256 val_ids_sha256 "
                                    "temp_grid posterior_in_norm",
                                ),
                                dataset=ds_e,
                                split_id=sid_e,
                            )
                        )
                _write(lp_e, r_c)
                buf = io.StringIO()
                with patch.object(mod, "_load_llm", return_value=(tokenizer_mock, model_mock, cc["attn_implementation"])):
                    try:
                        with redirect_stdout(buf):
                            mod.main(cmd)
                    except (RuntimeError, ValueError):
                        assert lbl_c != "clean", f"Clean entrypoint {v} unexpectedly failed"
                        ep_block += 1
                    else:
                        assert lbl_c == "clean" and "[SKIP" in buf.getvalue(), f"Corrupted entrypoint {v}/{lbl_c} skipped!"
                        ep_clean += 1
        # Fresh-run NaN --fp32-threshold rejected before LLM load
        try:
            v17.main(["--model-path", str(toy), "--data-dir", str(tmp_run), "--ledger-path", str(tmp_run / "fresh.jsonl"), "--fp32-threshold", "nan"])
            raise AssertionError("Expected ValueError on NaN --fp32-threshold in v17.main()")
        except ValueError:
            ep_block += 1
        assert ep_clean == 2 and ep_block == 14

        # --- 8. Unaltered archived screening & blind-confirm integrity ---
        fkeys = ["direct_val_best", same_arm, all_arm]
        npos = nmatch = nexp = nfinite = 0
        for p_scr in sorted((data / "screen_node_scores").glob("*.npz")):
            ds_s = p_scr.stem.split("__")[1]
            sid_s = int(p_scr.stem.split("__")[2][1:])
            rset = [r for r in _rows(data / "v18_noncora_screen.jsonl") if r["dataset"] == ds_s and r["split_id"] == sid_s]
            assert len(rset) == 9 and all(r["config"]["node_scores_npz_sha256"] == _sha(p_scr) for r in rset)
            with np.load(p_scr) as zs:
                pos_s = zs["fp32_audit_local_positions"]
                assert np.array_equal(pos_s, v17._select_stratified_local_positions(zs["y_test"], 64, sid_s + 313))
                assert np.array_equal(zs["test_node_ids"][pos_s], zs["fp32_audit_node_ids"])
                npos += 1
                b_m = {k: float(np.mean(zs["scores__" + k][pos_s].argmax(1) == zs["y_test"][pos_s])) for k in fkeys}
                f_m = {k: float(np.mean(zs["fp32_aud_scores__" + k].argmax(1) == zs["y_test"][pos_s])) for k in fkeys}
                trig_s = v17._check_fp32_expand_trigger(b_m, f_m, 0.02)
                assert all(r["config"]["fp32_audit"]["expanded_to_full_test"] == trig_s[0] for r in rset)
                nmatch += 1
                if trig_s[0]:
                    nexp += 1
                    for k in fkeys:
                        arr_f = zs["fp32_full_scores__" + k]
                        assert np.isfinite(arr_f).all() and arr_f.shape == zs["scores__" + k].shape
                        nfinite += 1

        nsel = nrule = ntyp = 0
        for p_bl in sorted(data.glob("blind_confirm*.jsonl")):
            for r_b in _rows(p_bl):
                assert type(r_b["split_id"]) is int and r_b["class_names"] == list(v18.DATASET_REGISTRY[r_b["dataset"]].class_names)
                ntyp += 1
                f_b = data / ("blind_node_scores" if r_b["model_tag"] == "qwen15" else "blind_vicuna7b_node_scores") / f"{r_b['model_tag']}__{r_b['dataset']}__s{r_b['split_id']}.npz"
                assert _sha(f_b) == r_b["npz_sha256"]
                with np.load(f_b) as zb:
                    for cal_k, tr_b in r_b["trajectory_2x2"].items():
                        sc_v = {k: float(np.mean(zb["val_scores__" + cal_k + "__" + k].argmax(1) == zb["y_val"])) for k in tr_b["static_arms"]}
                        assert sc_v == {k: val["val_orig_primary"] for k, val in tr_b["static_arms"].items()}
                        assert v17._select_best_static_arm(sc_v) == tr_b["chosen_static_arm_orig"]
                        assert tr_b["direct_val_best_orig"] == tr_b["static_arms"][tr_b["chosen_static_arm_orig"]]
                        nsel += 1
                        for arm_b in tr_b["static_arms"].values():
                            for rule_b in arm_b["readout_rules"].values():
                                assert 0.0 <= rule_b["accuracy"] <= 1.0 and 0.0 <= rule_b["macro_f1"] <= 1.0 and 0.0 <= rule_b["probe_agree_rate"] <= 1.0
                                assert type(rule_b["correct"]) is int and type(rule_b["probe_agree_n"]) is int and type(rule_b["n_test"]) is int
                                nrule += 1
                    for arms_l in r_b["learned_arms"].values():
                        for arm_l in arms_l:
                            assert "val_nearest_centroid" in arm_l["readout_rules"]
                            for rule_l in arm_l["readout_rules"].values():
                                assert 0.0 <= rule_l["accuracy"] <= 1.0 and 0.0 <= rule_l["macro_f1"] <= 1.0 and 0.0 <= rule_l["probe_agree_rate"] <= 1.0
                                assert type(rule_l["correct"]) is int and type(rule_l["probe_agree_n"]) is int and type(rule_l["n_test"]) is int
                                nrule += 1
                    for cxc_e in r_b.get("cxc_val_diag", {}).values():
                        assert type(cxc_e["n_val_diag"]) is int and cxc_e["n_val_diag"] > 0
                        assert all(all(type(x) is int and 0 <= x <= cxc_e["n_val_diag"] for x in rw) and sum(rw) == cxc_e["n_val_diag"] for rw in cxc_e["readout_matrix"])

        print(
            f"[VERIFY_RESUME_PROBES_ALL_PASS] standard=112/112 extended_clean=2/2 extended_block=17/17 "
            f"entrypoint_clean={ep_clean}/2 entrypoint_block={ep_block}/14 "
            f"archived_screen={npos}/{nmatch}/{nexp}/{nfinite} archived_blind={ntyp}/{nsel}/{nrule}"
        )


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    run_probes(src)


if __name__ == "__main__":
    main()
