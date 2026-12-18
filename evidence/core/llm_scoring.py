"""Shared batched left-padded prompt builder and collision-free multi-token class scorer."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class PreTokenizedPrompts:
    """Tokenizes prompts once per dataset and constructs gap-free left-padded embeddings."""

    def __init__(
        self,
        tokenizer: Any,
        prompts: Sequence[str],
        max_length: int = 256,
        batch_tokenize_size: int = 2048,
    ) -> None:
        self.max_length = int(max_length)
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        self.pad_id = int(pad_id)

        token_ids: List[List[int]] = []
        n_truncated = 0
        n_suffix_changed = 0
        plist = list(prompts)
        for start in range(0, len(plist), batch_tokenize_size):
            chunk = plist[start : start + batch_tokenize_size]
            enc_full = tokenizer(
                chunk,
                add_special_tokens=True,
                truncation=False,
                padding=False,
            )
            for p_str, ids_raw in zip(chunk, enc_full["input_ids"]):
                if len(ids_raw) > self.max_length:
                    n_truncated += 1
                    orig_suffix_ids: List[int] = []
                    for marker in ("\n\nCandidate Labels:", "\n\nAnswer:", "Answer:"):
                        pos = p_str.rfind(marker)
                        if pos >= 0:
                            suf_txt = p_str[pos:]
                            cand_ids = [int(x) for x in tokenizer.encode(suf_txt, add_special_tokens=False)]
                            if cand_ids:
                                orig_suffix_ids = cand_ids
                                break
                    if orig_suffix_ids:
                        if len(orig_suffix_ids) <= self.max_length:
                            head_keep = self.max_length - len(orig_suffix_ids)
                            ids_tr = list(ids_raw[:head_keep]) + orig_suffix_ids
                        else:
                            ids_tr = list(ids_raw[: self.max_length])
                            n_suffix_changed += 1
                    else:
                        ids_tr = list(ids_raw[: self.max_length])
                        if ids_raw[-min(2, len(ids_raw)) :] != ids_tr[-min(2, len(ids_tr)) :]:
                            n_suffix_changed += 1
                    token_ids.append(ids_tr)
                else:
                    token_ids.append(list(ids_raw))
        self.token_ids = token_ids
        self.n_total_prompts = len(token_ids)
        self.n_truncated = int(n_truncated)
        self.n_suffix_changed = int(n_suffix_changed)

    def truncation_stats(self) -> Dict[str, Any]:
        tot = max(1, int(self.n_total_prompts))
        return {
            "n_total": int(self.n_total_prompts),
            "n_truncated": int(self.n_truncated),
            "truncation_rate": float(self.n_truncated) / float(tot),
            "n_suffix_changed": int(self.n_suffix_changed),
            "suffix_changed_rate": float(self.n_suffix_changed) / float(tot),
            "max_length": int(self.max_length),
        }

    def __len__(self) -> int:
        return len(self.token_ids)

    def build_left_padded_inputs(
        self,
        embed_layer: nn.Module,
        node_ids: Union[Sequence[int], torch.Tensor],
        soft_tokens: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build contiguous left-padded inputs_embeds [N, K_soft + T_max, d] and attention_mask.

        When `soft_tokens` has shape [B * G, K_soft, d] and `node_ids` has length B,
        each node ID is expanded `G` times cleanly to align with soft token rollouts.
        Padding sits strictly to the left of both soft tokens and prompt tokens so the
        final sequence index `-1` is always the exact end of every prompt (`Answer:`).
        """
        if isinstance(node_ids, torch.Tensor):
            ids = [int(x) for x in node_ids.detach().cpu().tolist()]
        else:
            ids = [int(x) for x in node_ids]
        if not ids:
            raise ValueError("node_ids must be non-empty")

        dev = device
        if dev is None:
            dev = soft_tokens.device if soft_tokens is not None else embed_layer.weight.device

        if soft_tokens is not None:
            if soft_tokens.ndim != 3:
                raise ValueError(f"Expected 3D soft_tokens [N, K, d], got {tuple(soft_tokens.shape)}")
            n_soft = int(soft_tokens.shape[0])
            if n_soft != len(ids):
                if n_soft > len(ids) and n_soft % len(ids) == 0:
                    rep = n_soft // len(ids)
                    ids = [nid for nid in ids for _ in range(rep)]
                else:
                    raise ValueError(
                        f"soft_tokens batch {n_soft} incompatible with len(node_ids)={len(ids)}"
                    )

        seqs = [self.token_ids[nid] for nid in ids]
        n_batch = len(seqs)
        max_txt = max(len(s) for s in seqs)

        input_ids = torch.full((n_batch, max_txt), self.pad_id, dtype=torch.long, device=dev)
        txt_mask = torch.zeros((n_batch, max_txt), dtype=torch.long, device=dev)
        for i, seq in enumerate(seqs):
            t_len = len(seq)
            if t_len > 0:
                input_ids[i, max_txt - t_len :] = torch.tensor(seq, dtype=torch.long, device=dev)
                txt_mask[i, max_txt - t_len :] = 1

        txt_emb = embed_layer(input_ids)
        if soft_tokens is None:
            return txt_emb, txt_mask

        k_soft = int(soft_tokens.shape[1])
        d_llm = int(txt_emb.shape[-1])
        total_len = k_soft + max_txt
        soft_cast = soft_tokens.to(device=dev, dtype=txt_emb.dtype)

        full_emb = torch.zeros((n_batch, total_len, d_llm), dtype=txt_emb.dtype, device=dev)
        full_mask = torch.zeros((n_batch, total_len), dtype=torch.long, device=dev)
        for i, seq in enumerate(seqs):
            t_len = len(seq)
            pad_i = max_txt - t_len
            tail_len = min(2, t_len)
            head_len = t_len - tail_len
            if head_len > 0:
                full_emb[i, pad_i : pad_i + head_len] = txt_emb[i, pad_i : pad_i + head_len]
            soft_start = pad_i + head_len
            full_emb[i, soft_start : soft_start + k_soft] = soft_cast[i]
            if tail_len > 0:
                full_emb[i, soft_start + k_soft :] = txt_emb[i, max_txt - tail_len :]
            full_mask[i, pad_i:] = 1
        return full_emb, full_mask


def _slice_repeat_kv_cache(
    pkv: Any,
    start: int,
    end: int,
    repeats: int,
) -> Any:
    """Slice batch [start:end] from past_key_values and repeat_interleave along batch dim."""
    is_dynamic = hasattr(pkv, "to_legacy_cache")
    legacy = pkv.to_legacy_cache() if is_dynamic else pkv
    rep_layers = []
    for k, v in legacy:
        ks = k[start:end].repeat_interleave(repeats, dim=0)
        vs = v[start:end].repeat_interleave(repeats, dim=0)
        rep_layers.append((ks, vs))
    if is_dynamic:
        return type(pkv).from_legacy_cache(tuple(rep_layers))
    return tuple(rep_layers)


class CandidateLabelScorer:
    """Exact prefix-deduplicated multi-token length-normalized class log-prob scorer.

    Avoids single-token shared-prefix collisions (e.g., `Diabetes_Mellitus_*`, `5.0_Stars_*`,
    `Actor_Cluster_*`, `cs.*`, or SentencePiece leading space tokens) without altering prompts.
    """

    scorer_version: str = "v2_aligned_pos_ids"

    def __init__(
        self,
        tokenizer: Any,
        class_names: Sequence[str],
        device: Optional[torch.device] = None,
    ) -> None:
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)
        if self.num_classes == 0:
            raise ValueError("class_names must be non-empty")

        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        self.pad_id = int(pad_id)

        class_seqs: List[List[int]] = []
        for cname in self.class_names:
            seq = list(tokenizer.encode(" " + cname, add_special_tokens=False))
            if not seq:
                seq = list(tokenizer.encode(cname, add_special_tokens=False))
            if not seq:
                raise ValueError(f"Tokenizer produced empty token sequence for class '{cname}'")
            class_seqs.append([int(t) for t in seq])
        self.class_seqs = class_seqs
        self.class_lengths = [len(s) for s in class_seqs]
        self.first_token_ids = [s[0] for s in class_seqs]

        # Build minimal set of maximal proper prefix paths for steps t >= 1
        proper_prefs = {tuple(s[:-1]) for s in class_seqs if len(s) > 1}
        kept_paths: List[Tuple[int, ...]] = []
        for pref in sorted(proper_prefs, key=lambda x: (-len(x), x)):
            if not any(k[: len(pref)] == pref for k in kept_paths):
                kept_paths.append(pref)
        self.kept_paths = kept_paths
        self.num_prefix_paths = len(kept_paths)
        self.max_prefix_len = max((len(p) for p in kept_paths), default=0)

        dev = device if device is not None else torch.device("cpu")
        if self.num_prefix_paths > 0:
            p_ids = torch.full(
                (self.num_prefix_paths, self.max_prefix_len), self.pad_id, dtype=torch.long, device=dev
            )
            p_mask = torch.zeros((self.num_prefix_paths, self.max_prefix_len), dtype=torch.long, device=dev)
            for m, path in enumerate(kept_paths):
                p_ids[m, : len(path)] = torch.tensor(path, dtype=torch.long, device=dev)
                p_mask[m, : len(path)] = 1
            self.prefix_ids = p_ids
            self.prefix_mask = p_mask
        else:
            self.prefix_ids = torch.empty((0, 0), dtype=torch.long, device=dev)
            self.prefix_mask = torch.empty((0, 0), dtype=torch.long, device=dev)

        # Continuation gather descriptors: (class_idx, path_idx, logit_pos, target_tok_id)
        gather_specs: List[Tuple[int, int, int, int]] = []
        for c_idx, seq in enumerate(class_seqs):
            for t in range(1, len(seq)):
                sub_pref = tuple(seq[:t])
                matched_path = -1
                for m, path in enumerate(kept_paths):
                    if path[:t] == sub_pref:
                        matched_path = m
                        break
                if matched_path < 0:
                    raise RuntimeError(f"Internal error mapping sub-prefix for class {self.class_names[c_idx]}")
                gather_specs.append((c_idx, matched_path, t - 1, seq[t]))
        self.gather_specs = gather_specs

        self.first_ids_t = torch.tensor(self.first_token_ids, dtype=torch.long, device=dev)
        self.lengths_t = torch.tensor(self.class_lengths, dtype=torch.float32, device=dev).unsqueeze(0)
        if gather_specs:
            self.g_cls = torch.tensor([g[0] for g in gather_specs], dtype=torch.long, device=dev)
            self.g_path = torch.tensor([g[1] for g in gather_specs], dtype=torch.long, device=dev)
            self.g_pos = torch.tensor([g[2] for g in gather_specs], dtype=torch.long, device=dev)
            self.g_tok = torch.tensor([g[3] for g in gather_specs], dtype=torch.long, device=dev)
        else:
            empty = torch.empty((0,), dtype=torch.long, device=dev)
            self.g_cls = empty
            self.g_path = empty
            self.g_pos = empty
            self.g_tok = empty

    def to(self, device: torch.device) -> "CandidateLabelScorer":
        self.prefix_ids = self.prefix_ids.to(device)
        self.prefix_mask = self.prefix_mask.to(device)
        self.first_ids_t = self.first_ids_t.to(device)
        self.lengths_t = self.lengths_t.to(device)
        self.g_cls = self.g_cls.to(device)
        self.g_path = self.g_path.to(device)
        self.g_pos = self.g_pos.to(device)
        self.g_tok = self.g_tok.to(device)
        return self

    def score_batch(
        self,
        llm: nn.Module,
        full_emb: torch.Tensor,
        full_mask: torch.Tensor,
        kv_chunk_rows: int = 512,
        need_hidden: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Score all classes with exact length-normalized sequence log-probabilities [B, C]."""
        dev = full_emb.device
        if self.first_ids_t.device != dev:
            self.to(dev)

        bsz = int(full_emb.shape[0])
        use_cache = self.num_prefix_paths > 0
        if use_cache:
            inner_llm = getattr(llm, "inner", llm)
            llm_cfg = getattr(inner_llm, "config", None)
            if llm_cfg is not None and str(getattr(llm_cfg, "model_type", "")).lower() == "qwen2":
                attn_impl = getattr(llm_cfg, "_attn_implementation", None)
                bad_impl = attn_impl not in (None, "eager")
                if not bad_impl:
                    base_m = getattr(inner_llm, "model", None)
                    layers = getattr(base_m, "layers", None) if base_m is not None else None
                    if layers and len(layers) > 0:
                        attn_cls = type(getattr(layers[0], "self_attn", None)).__name__.lower()
                        if "sdpa" in attn_cls or "flash" in attn_cls:
                            bad_impl = True
                            attn_impl = attn_cls
                if bad_impl:
                    raise RuntimeError(
                        f"Qwen2 multi-token left-padded KV-cache continuation requires attn_implementation='eager' "
                        f"(got {attn_impl!r}); SDPA/FlashAttention corrupts left-padded continuation masks."
                    )
        prompt_positions = (full_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        prompt_lens = full_mask.long().sum(dim=1, keepdim=True)  # [B, 1]
        has_split_head = hasattr(llm, "model") and hasattr(llm, "lm_head")
        if has_split_head:
            body_out = llm.model(
                inputs_embeds=full_emb,
                attention_mask=full_mask,
                position_ids=prompt_positions,
                use_cache=use_cache,
                output_hidden_states=False,
            )
            last_h = body_out.last_hidden_state[:, -1:, :]
            logits_0 = llm.lm_head(last_h).squeeze(1).float()
            h_last = last_h.squeeze(1).float() if need_hidden else None
            pkv_all = body_out.past_key_values
        else:
            out = llm(
                inputs_embeds=full_emb,
                attention_mask=full_mask,
                position_ids=prompt_positions,
                use_cache=use_cache,
                output_hidden_states=need_hidden,
            )
            logits_0 = out.logits[:, -1, :].float()
            h_last = (
                out.hidden_states[-1][:, -1, :].float()
                if (need_hidden and getattr(out, "hidden_states", None) is not None)
                else None
            )
            pkv_all = out.past_key_values

        lp0 = F.log_softmax(logits_0, dim=-1)
        class_lp_sum = lp0[:, self.first_ids_t]  # [B, C]

        if not use_cache:
            return class_lp_sum / self.lengths_t, h_last

        m_paths = self.num_prefix_paths
        l_pref = self.max_prefix_len
        chunk_b = max(1, int(kv_chunk_rows) // max(1, m_paths))

        cont_chunks: List[torch.Tensor] = []
        for s in range(0, bsz, chunk_b):
            e = min(bsz, s + chunk_b)
            nb = e - s
            pkv_sub = _slice_repeat_kv_cache(pkv_all, s, e, m_paths)
            mask_rep = full_mask[s:e].repeat_interleave(m_paths, dim=0)
            p_ids_rep = self.prefix_ids.unsqueeze(0).expand(nb, m_paths, l_pref).reshape(nb * m_paths, l_pref)
            p_mask_rep = self.prefix_mask.unsqueeze(0).expand(nb, m_paths, l_pref).reshape(nb * m_paths, l_pref)
            ext_mask = torch.cat([mask_rep, p_mask_rep], dim=1)

            base_pos = prompt_lens[s:e].repeat_interleave(m_paths, dim=0)  # [nb * m_paths, 1]
            pos_ids = base_pos + torch.arange(l_pref, dtype=torch.long, device=dev).unsqueeze(0)

            if has_split_head:
                bp = llm.model(
                    input_ids=p_ids_rep,
                    attention_mask=ext_mask,
                    position_ids=pos_ids,
                    past_key_values=pkv_sub,
                    use_cache=True,
                    output_hidden_states=False,
                )
                cont_logits = llm.lm_head(bp.last_hidden_state)
            else:
                out_p = llm(
                    input_ids=p_ids_rep,
                    attention_mask=ext_mask,
                    position_ids=pos_ids,
                    past_key_values=pkv_sub,
                    use_cache=True,
                )
                cont_logits = out_p.logits

            lp_p = F.log_softmax(cont_logits.float(), dim=-1).view(nb, m_paths, l_pref, -1)
            gathered = lp_p[:, self.g_path, self.g_pos, self.g_tok]  # [nb, G_steps]
            chunk_extra = torch.zeros((nb, self.num_classes), dtype=torch.float32, device=dev)
            chunk_extra.index_add_(1, self.g_cls, gathered)
            cont_chunks.append(chunk_extra)

        class_lp_sum = class_lp_sum + torch.cat(cont_chunks, dim=0)
        return class_lp_sum / self.lengths_t, h_last
