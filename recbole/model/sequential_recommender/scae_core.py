# -*- coding: utf-8 -*-
"""Backbone-agnostic Dual-Spectrum SCAE Core (shared by SCAE_SASRec, SCAE_GRU4Rec, SCAE_BERT4Rec).

Integrates all 4 stages into ONE clean, self-contained, zero-leakage module:
  - Stage 1: Exact train-only extraction (longest prefix+target per user, works for aug=False & aug=True)
             and scale-matched K-fold Out-Of-Fold (OOF) cross-fitting.
  - Stage 2: Dimensionless auto-scaling eta = c_eta * mean_diag(G_xx), lam = c_lam * mean_diag(G_xx),
             plus repeat-safe z-calibrated 0-init learned history gate (g_pres / raw_sd).
  - Stage 3: Automatic scalable solver selection (exact dense for I <= 25,000; Matrix-Free Streaming
             Woodbury-PCG for I > 25,000 -> linear VRAM).
  - Stage 4: Full-Catalog 2-Item Coherent OOF Tail-Chain Self-Distillation (0 extra inference params/latency!).
"""
import json
import os
import pickle
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

LAB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)


def znorm_scores(scores):
    """Per-user zero-mean unit-std normalization over real items 1..N-1."""
    sr = scores[:, 1:]
    mu = sr.mean(dim=1, keepdim=True)
    sd = sr.std(dim=1, keepdim=True).clamp(min=1e-5)
    out = torch.zeros_like(scores)
    out[:, 1:] = (sr - mu) / sd
    return out, sd


def _solve_seq_scae_dense_topk(G_xx_np, G_xy_np, G_sem_g, eta, lam, top_b, device):
    G_xx = torch.from_numpy(G_xx_np).to(device)
    G_xy = torch.from_numpy(G_xy_np).to(device)
    A = G_xx + eta * G_sem_g
    A.diagonal().add_(lam)
    C = G_xy + eta * G_sem_g
    P = torch.linalg.inv(A)
    W0 = P @ C
    mu = W0.diagonal() / P.diagonal().clamp(min=1e-12)
    W_real = W0 - P * mu.unsqueeze(0)
    W_real.fill_diagonal_(0.0)
    row_max_mean = W_real.clamp(min=0.0).max(dim=1).values.mean().item()
    vals, idx = torch.topk(W_real.clamp(min=0.0), k=top_b, dim=1, largest=True, sorted=True)
    out_idx = idx.long().cpu()
    out_vals = vals.float().cpu()
    del G_xx, G_xy, A, C, P, W0, W_real, vals, idx
    torch.cuda.empty_cache()
    return out_idx, out_vals, row_max_mean


def _build_fold_sparse_xy(user_seqs, user_ids_subset, n_real, gamma_tr, gram_mode="seq_prefix"):
    if gram_mode == "sym_bag":
        u_rows, u_cols = [], []
        for row_id, uid in enumerate(user_ids_subset):
            for x in set(user_seqs[uid]):
                if x > 0:
                    u_rows.append(row_id)
                    u_cols.append(x - 1)
        if not u_rows:
            empty = sp.csr_matrix((1, n_real), dtype=np.float32)
            return empty, empty
        Xb = sp.csr_matrix((np.ones(len(u_rows), dtype=np.float32), (u_rows, u_cols)), shape=(len(user_ids_subset), n_real))
        return Xb, Xb

    p_rows, p_cols, p_vals = [], [], []
    y_rows, y_cols = [], []
    row_id = 0
    for uid in user_ids_subset:
        full = user_seqs[uid]
        L_full = len(full)
        t_range = [L_full - 1] if gram_mode == "last_only" else range(1, L_full)
        for t in t_range:
            if t < 1 or t >= L_full:
                continue
            nxt = full[t]
            if nxt <= 0:
                continue
            y_rows.append(row_id)
            y_cols.append(nxt - 1)
            for k in range(t):
                prev = full[k]
                if prev > 0:
                    p_rows.append(row_id)
                    p_cols.append(prev - 1)
                    p_vals.append(gamma_tr ** (t - 1 - k))
            row_id += 1
    if row_id == 0:
        empty = sp.csr_matrix((1, n_real), dtype=np.float32)
        return empty, empty
    Xh = sp.csr_matrix((np.array(p_vals, dtype=np.float32), (p_rows, p_cols)), shape=(row_id, n_real))
    Yn = sp.csr_matrix((np.ones(len(y_rows), dtype=np.float32), (y_rows, y_cols)), shape=(row_id, n_real))
    return Xh, Yn


def build_or_load_scae_artifacts(config, dataset, n_items, hidden_size, user_id_field, item_seq_field, item_len_field, pos_item_field):
    """Build or load cached train-only Seq-SCAE + K-fold OOF + SCAE-Spectral 128-d embeddings."""
    ds_name = str(config["dataset"])
    enc_name = str(config["text_encoder"])
    seed = int(config["seed"])
    gram_mode = str(config["scae_gram_mode"]) if "scae_gram_mode" in config else "seq_prefix"
    auto_scale = bool(config["scae_auto_scale"]) if "scae_auto_scale" in config else True
    c_eta = float(config["scae_c_eta"]) if "scae_c_eta" in config else 0.25
    c_lam = float(config["scae_c_lam"]) if "scae_c_lam" in config else 20.0
    raw_eta = float(config["scae_eta"]) if "scae_eta" in config else 5.0
    raw_lam = float(config["scae_lam"]) if "scae_lam" in config else 250.0
    gamma_tr = float(config["scae_gamma_tr"]) if "scae_gamma_tr" in config else 0.8
    n_folds = int(config["scae_n_folds"]) if "scae_n_folds" in config else 5
    top_b = min(int(config["scae_top_b"]) if "scae_top_b" in config else 128, n_items - 1)
    svd_alpha = float(config["scae_svd_alpha"]) if "scae_svd_alpha" in config else 0.40
    reg_weight = float(config["reg_weight"]) if "reg_weight" in config else 50.0
    emb_scale = float(config["scale"]) if "scale" in config else 0.1
    sem_mode = str(config["scae_sem_mode"]) if "scae_sem_mode" in config else "full"
    sep_beta = float(config["scae_sep_beta"]) if "scae_sep_beta" in config else 0.35
    solver_mode = str(config["scae_solver_mode"]) if "scae_solver_mode" in config else "auto"
    tail_sampling = str(config["scae_tail_sampling"]) if "scae_tail_sampling" in config else "inv_sqrt"

    scale_tag = f"auto_ce{c_eta}_cl{c_lam}" if auto_scale else f"fix_e{raw_eta}_l{raw_lam}"
    sa_tag = "" if abs(svd_alpha - 0.40) < 1e-6 else f"_sa{svd_alpha:g}"
    extra_tag = ""
    if sem_mode != "full":
        extra_tag += f"_sm{sem_mode}"
        if sem_mode == "sep_blend":
            extra_tag += f"b{sep_beta:g}"
    if solver_mode != "auto":
        extra_tag += f"_sol{solver_mode}"
    if tail_sampling != "inv_sqrt":
        extra_tag += f"_ts{tail_sampling}"
    cache_dir = os.path.join(LAB_DIR, "tmp/scae_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(
        cache_dir,
        f"{ds_name}_{enc_name}_{gram_mode}_{scale_tag}_d{hidden_size}_b{top_b}{sa_tag}{extra_tag}_s{seed}.pt",
    )
    if os.path.exists(cache_file):
        art = torch.load(cache_file, weights_only=False)
        print(f"[SCAE] Loaded train-only cache <- {os.path.basename(cache_file)}", flush=True)
        return art

    t0 = time.time()
    # 1. Load exact ACE LLM embeddings
    id_map = json.load(open(f"./dataset/{ds_name}/id_map.json", "r"))["item2id"]
    loaded_feat = pickle.load(open(f"./dataset/{ds_name}/{enc_name}.pkl", "rb"))
    mapped_feat = np.zeros((n_items, loaded_feat.shape[1]), dtype=np.float32)
    for i, token in enumerate(dataset.field2id_token["item_id"]):
        if token == "[PAD]":
            continue
        mapped_feat[i] = loaded_feat[int(id_map[token]) - 1]

    # 2. Extract train-only sequences strictly from train_data._dataset (longest prefix+target per user)
    inter = dataset.inter_feat
    uids_np = inter[user_id_field].numpy()
    seqs_np = inter[item_seq_field].numpy()
    lens_np = inter[item_len_field].numpy()
    tgts_np = inter[pos_item_field].numpy()

    user_best = {}
    for u, seq, l, tgt in zip(uids_np, seqs_np, lens_np, tgts_np):
        u_int, l_int = int(u), int(l)
        if (u_int not in user_best) or (l_int > user_best[u_int][0]):
            user_best[u_int] = (l_int, [int(x) for x in seq[:l_int]] + [int(tgt)])
    user_seqs = {u: v[1] for u, v in user_best.items()}
    all_train_uids = sorted(user_seqs.keys())

    # Train-only item degrees for inverse-sqrt-degree tail-chain sampling
    n_real = n_items - 1
    deg = np.zeros(n_real, dtype=np.float64)
    for seq in user_seqs.values():
        for x in seq:
            if 1 <= x <= n_real:
                deg[x - 1] += 1.0
    if tail_sampling == "uniform":
        tail_w = np.ones(n_real, dtype=np.float64)
    else:
        tail_w = 1.0 / np.sqrt(np.maximum(deg, 1.0))
    tail_sample_probs = torch.from_numpy((tail_w / tail_w.sum()).astype(np.float32))

    # Deterministic K-fold user split
    n_users_total = max(int(dataset.user_num), (max(all_train_uids) + 1) if all_train_uids else 1)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(all_train_uids))
    user_fold_map = np.zeros(n_users_total, dtype=np.int64)
    fold_uid_lists = [[] for _ in range(n_folds)]
    for idx, pos in enumerate(perm):
        uid = all_train_uids[pos]
        fk = idx % n_folds
        user_fold_map[uid] = fk
        fold_uid_lists[fk].append(uid)

    # Build sparse fold matrices
    Xh_folds, Yn_folds = [], []
    for k in range(n_folds):
        xh_k, yn_k = _build_fold_sparse_xy(user_seqs, fold_uid_lists[k], n_real, gamma_tr, gram_mode=gram_mode)
        Xh_folds.append(xh_k)
        Yn_folds.append(yn_k)
    Xh_all = sp.vstack(Xh_folds, format="csr")
    Yn_all = sp.vstack(Yn_folds, format="csr")

    Xh_sq = Xh_all.copy()
    Xh_sq.data = Xh_sq.data ** 2
    mean_diag_gxx = float(np.asarray(Xh_sq.sum(axis=0)).mean())
    eta = c_eta * mean_diag_gxx if auto_scale else raw_eta
    lam = c_lam * mean_diag_gxx if auto_scale else raw_lam

    # Centered L2-normalized LLM features (+ optional spectral truncation control)
    solve_dev = config["device"]
    F_raw = mapped_feat[1:].astype(np.float64)
    Fc = F_raw - F_raw.mean(axis=0, keepdims=True)
    Fn_full = (Fc / (np.linalg.norm(Fc, axis=1, keepdims=True) + 1e-12)).astype(np.float32)

    if sem_mode in ("top128", "top512", "residual128", "top64_mid64"):
        U_f, S_f, _ = np.linalg.svd(Fn_full.astype(np.float64), full_matrices=False)
        if sem_mode == "top128":
            F_proj = U_f[:, :128] * S_f[:128]
        elif sem_mode == "top512":
            F_proj = U_f[:, :512] * S_f[:512]
        elif sem_mode == "residual128":
            F_proj = U_f[:, 128:] * S_f[128:]
        elif sem_mode == "top64_mid64":
            idx_sel = np.concatenate([np.arange(0, 64), np.arange(128, 192)])
            F_proj = U_f[:, idx_sel] * S_f[idx_sel]
        Fn = (F_proj / (np.linalg.norm(F_proj, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
    else:
        Fn = Fn_full

    use_woodbury = (n_real > 25000) or (solver_mode == "pcg512")
    print(
        f"[SCAE] Solving {ds_name}/{enc_name} ({len(all_train_uids)} users, {n_real} items, mode={gram_mode}, "
        f"sem_mode={sem_mode}, d_mean={mean_diag_gxx:.2f} -> eta={eta:.2f}, lam={lam:.1f}, "
        f"solver={'woodbury' if use_woodbury else 'dense'})",
        flush=True,
    )

    w_full_nbrs = torch.zeros((n_items, top_b), dtype=torch.long)
    w_full_vals = torch.zeros((n_items, top_b), dtype=torch.float32)
    w_oof_nbrs = torch.zeros((n_folds, n_items, top_b), dtype=torch.long)
    w_oof_vals = torch.zeros((n_folds, n_items, top_b), dtype=torch.float32)
    oof_scale = float(n_folds) / float(n_folds - 1)

    if use_woodbury:
        from scae_solver import solve_seq_scae_woodbury_pcg
        sr = 512 if solver_mode == "pcg512" else None
        cg_it = 10 if solver_mode == "pcg512" else 12
        idx_f, vals_f, _ = solve_seq_scae_woodbury_pcg(
            Xh_all, Yn_all, Fn, eta=eta, lam=lam, top_b=top_b, device=solve_dev, cg_iters=cg_it, sem_rank=sr
        )
        w_scale = 1.0 / max(vals_f[:, 0].mean().item(), 1e-6)
        w_full_nbrs[1:] = idx_f + 1
        w_full_vals[1:] = vals_f * w_scale
        for k in range(n_folds):
            xh_oof = sp.vstack([Xh_folds[j] for j in range(n_folds) if j != k], format="csr")
            yn_oof = sp.vstack([Yn_folds[j] for j in range(n_folds) if j != k], format="csr")
            xh_oof.data *= np.sqrt(oof_scale)
            yn_oof.data *= np.sqrt(oof_scale)
            ik, vk, _ = solve_seq_scae_woodbury_pcg(
                xh_oof, yn_oof, Fn, eta=eta, lam=lam, top_b=top_b, device=solve_dev, cg_iters=cg_it, sem_rank=sr
            )
            w_oof_nbrs[k, 1:] = ik + 1
            w_oof_vals[k, 1:] = vk * w_scale
    elif sem_mode == "sep_blend":
        # Independently fitted behavioral ridge (c_eta=0) + semantic-only ridge (zero behavioral term)
        Fn_g = torch.from_numpy(Fn).to(solve_dev)
        G_sem_g = Fn_g @ Fn_g.t()
        G_xx_folds = [(xh.T @ xh).toarray() for xh in Xh_folds]
        G_xy_folds = [(xh.T @ yn).toarray() for xh, yn in zip(Xh_folds, Yn_folds)]
        G_xx_all = sum(G_xx_folds)
        G_xy_all = sum(G_xy_folds)

        # Solve pure semantic-only ridge once: A_s = eta * G_sem + lam * I, C_s = eta * G_sem
        A_s = eta * G_sem_g.clone()
        A_s.diagonal().add_(lam)
        P_s = torch.linalg.inv(A_s)
        W0_s = P_s @ (eta * G_sem_g)
        W_sem = W0_s - P_s * (W0_s.diagonal() / P_s.diagonal().clamp(min=1e-12)).unsqueeze(0)
        W_sem.fill_diagonal_(0.0)
        W_sem_pos = W_sem.clamp(min=0.0)
        W_sem_norm = W_sem_pos / max(W_sem_pos.max(dim=1).values.mean().item(), 1e-6)
        del A_s, P_s, W0_s, W_sem, W_sem_pos

        def _solve_sep_blend(gxx_np, gxy_np):
            G_xx = torch.from_numpy(gxx_np).to(solve_dev)
            G_xy = torch.from_numpy(gxy_np).to(solve_dev)
            A_b = G_xx.clone()
            A_b.diagonal().add_(lam)
            P_b = torch.linalg.inv(A_b)
            W0_b = P_b @ G_xy
            W_b = W0_b - P_b * (W0_b.diagonal() / P_b.diagonal().clamp(min=1e-12)).unsqueeze(0)
            W_b.fill_diagonal_(0.0)
            W_b_pos = W_b.clamp(min=0.0)
            W_b_norm = W_b_pos / max(W_b_pos.max(dim=1).values.mean().item(), 1e-6)
            W_comb = (1.0 - sep_beta) * W_b_norm + sep_beta * W_sem_norm
            rmax = W_comb.max(dim=1).values.mean().item()
            vals, idx = torch.topk(W_comb, k=top_b, dim=1, largest=True, sorted=True)
            out_i, out_v = idx.long().cpu(), vals.float().cpu()
            del G_xx, G_xy, A_b, P_b, W0_b, W_b, W_b_pos, W_b_norm, W_comb, vals, idx
            torch.cuda.empty_cache()
            return out_i, out_v, rmax

        idx_f, vals_f, rmax = _solve_sep_blend(G_xx_all, G_xy_all)
        w_scale = 1.0 / max(rmax, 1e-6)
        w_full_nbrs[1:] = idx_f + 1
        w_full_vals[1:] = vals_f * w_scale
        for k in range(n_folds):
            gxx_oof = (G_xx_all - G_xx_folds[k]) * oof_scale
            gxy_oof = (G_xy_all - G_xy_folds[k]) * oof_scale
            ik, vk, _ = _solve_sep_blend(gxx_oof, gxy_oof)
            w_oof_nbrs[k, 1:] = ik + 1
            w_oof_vals[k, 1:] = vk * w_scale
        del Fn_g, G_sem_g, W_sem_norm, G_xx_folds, G_xy_folds, G_xx_all, G_xy_all
        torch.cuda.empty_cache()
    else:
        Fn_g = torch.from_numpy(Fn).to(solve_dev)
        G_sem_g = Fn_g @ Fn_g.t()
        G_xx_folds = [(xh.T @ xh).toarray() for xh in Xh_folds]
        G_xy_folds = [(xh.T @ yn).toarray() for xh, yn in zip(Xh_folds, Yn_folds)]
        G_xx_all = sum(G_xx_folds)
        G_xy_all = sum(G_xy_folds)

        idx_f, vals_f, rmax = _solve_seq_scae_dense_topk(G_xx_all, G_xy_all, G_sem_g, eta, lam, top_b, solve_dev)
        w_scale = 1.0 / max(rmax, 1e-6)
        w_full_nbrs[1:] = idx_f + 1
        w_full_vals[1:] = vals_f * w_scale

        for k in range(n_folds):
            gxx_oof = (G_xx_all - G_xx_folds[k]) * oof_scale
            gxy_oof = (G_xy_all - G_xy_folds[k]) * oof_scale
            ik, vk, _ = _solve_seq_scae_dense_topk(gxx_oof, gxy_oof, G_sem_g, eta, lam, top_b, solve_dev)
            w_oof_nbrs[k, 1:] = ik + 1
            w_oof_vals[k, 1:] = vk * w_scale
        del Fn_g, G_sem_g, G_xx_folds, G_xy_folds, G_xx_all, G_xy_all
        torch.cuda.empty_cache()

    # Build SCAE-Spectral 128-d input embeddings (propagating 3072-d F via top-32 positive W_full before ACE SVD)
    top_prop = min(32, top_b)
    pv = w_full_vals[1:, :top_prop].to(solve_dev)
    pi = (w_full_nbrs[1:, :top_prop] - 1).clamp(min=0).to(solve_dev)
    pv_norm = pv / (pv.sum(dim=1, keepdim=True) + 1e-12)
    F_raw_g = torch.from_numpy(mapped_feat[1:]).float().to(solve_dev)
    F_prop = torch.zeros_like(F_raw_g)
    for start in range(0, n_real, 1024):
        end = min(start + 1024, n_real)
        F_prop[start:end] = (pv_norm[start:end].unsqueeze(-1) * F_raw_g[pi[start:end]]).sum(dim=1)
    F_scae_np = (((1.0 - svd_alpha) * F_raw_g + svd_alpha * F_prop).cpu().numpy()).astype(np.float64)
    Us, Ss, _ = np.linalg.svd(F_scae_np, full_matrices=False)
    Xs = Us[:, :hidden_size] * np.sqrt((Ss[:hidden_size] ** 2) / (Ss[:hidden_size] ** 2 + reg_weight))
    Xs = Xs / (Xs.std() + 1e-12) * emb_scale
    spec_scae_svd = torch.zeros((n_items, hidden_size), dtype=torch.float32)
    spec_scae_svd[1:] = torch.from_numpy(Xs.astype(np.float32))
    del pv, pi, pv_norm, F_raw_g, F_prop
    torch.cuda.empty_cache()

    art = {
        "n_users_total": n_users_total,
        "user_fold_map": torch.from_numpy(user_fold_map),
        "tail_sample_probs": tail_sample_probs,
        "w_full_nbrs": w_full_nbrs,
        "w_full_vals": w_full_vals,
        "w_oof_nbrs": w_oof_nbrs,
        "w_oof_vals": w_oof_vals,
        "spec_scae_svd": spec_scae_svd,
        "meta": {"d_mean": mean_diag_gxx, "eta": eta, "lam": lam, "w_scale": w_scale},
    }
    torch.save(art, cache_file)
    print(f"[SCAE] Built & cached train-only artifacts in {time.time() - t0:.1f}s -> {os.path.basename(cache_file)}", flush=True)
    return art


class SCAEMixin:
    """Backbone-agnostic mixin providing SCAE-Spectral init, OOF KD, 2-Item Tail-Chain KD,
    0-init calibrated history gate, and optional Dual-Spectrum Z-Score fusion.
    Subclasses only need to implement `_encode_user_state(item_seq, item_seq_len) -> [B, D]`.
    """

    def _init_scae_core(self, config, dataset, emb_dim, extra_tokens=0):
        self.scae_gamma_ev = float(config["scae_gamma_ev"]) if "scae_gamma_ev" in config else 0.70
        self.scae_kd_weight = float(config["scae_kd_weight"]) if "scae_kd_weight" in config else 3.0
        self.scae_kd_temp = float(config["scae_kd_temp"]) if "scae_kd_temp" in config else 1.8
        self.scae_kd_topk = int(config["scae_kd_topk"]) if "scae_kd_topk" in config else 96
        self.scae_tail_weight = float(config["scae_tail_weight"]) if "scae_tail_weight" in config else 2.0
        self.scae_tail_batch = int(config["scae_tail_batch"]) if "scae_tail_batch" in config else 256
        self.scae_tail_mode = str(config["scae_tail_mode"]) if "scae_tail_mode" in config else "2item"
        self.scae_anchored = bool(config["scae_anchored"]) if "scae_anchored" in config else True
        self.scae_id_l2 = float(config["scae_id_l2"]) if "scae_id_l2" in config else 0.0005
        self.dual_alpha = float(config["dual_alpha"]) if "dual_alpha" in config else 0.18
        self.scae_use_oof = bool(config["scae_use_oof"]) if "scae_use_oof" in config else True
        self.scae_use_gate = bool(config["scae_use_gate"]) if "scae_use_gate" in config else True
        self._extra_tokens = extra_tokens
        self._emb_dim = emb_dim

        art = build_or_load_scae_artifacts(
            config, dataset, self.n_items, emb_dim,
            self.USER_ID, self.ITEM_SEQ, self.ITEM_SEQ_LEN, self.POS_ITEM_ID,
        )
        self.n_users_total = int(art["n_users_total"])
        self.register_buffer("user_fold_map", art["user_fold_map"])
        self.register_buffer("tail_sample_probs", art["tail_sample_probs"])
        self.register_buffer("w_full_nbrs", art["w_full_nbrs"])
        self.register_buffer("w_full_vals", art["w_full_vals"])
        self.register_buffer("w_oof_nbrs", art["w_oof_nbrs"])
        self.register_buffer("w_oof_vals", art["w_oof_vals"])
        self.register_buffer("pos_ids_base", torch.arange(self.max_seq_length, dtype=torch.long).unsqueeze(0))

        spec_init = art["spec_scae_svd"]
        if extra_tokens > 0:
            pad_extra = torch.empty((extra_tokens, emb_dim), dtype=torch.float32).normal_(mean=0.0, std=0.02)
            spec_full = torch.cat([spec_init, pad_extra], dim=0)
        else:
            spec_full = spec_init

        total_tokens = self.n_items + extra_tokens
        if self.scae_anchored:
            self.register_buffer("frozen_anchor", spec_full.clone())
            self.id_res = nn.Embedding(total_tokens, emb_dim, padding_idx=0)
            nn.init.zeros_(self.id_res.weight)
        else:
            self.item_embedding = nn.Embedding(total_tokens, emb_dim, padding_idx=0)
            with torch.no_grad():
                self.item_embedding.weight.copy_(spec_full)

        # Reparameterized cosine temperature & strictly 0-init learned history gate (works natively with RecBole Adam)
        self.tau_raw = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.hist_pres_raw = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.hist_user_lin = nn.Linear(emb_dim, 1)
        nn.init.zeros_(self.hist_user_lin.weight)
        nn.init.zeros_(self.hist_user_lin.bias)
        self.scae_ce_loss = nn.CrossEntropyLoss()

    def get_all_emb(self):
        return (self.frozen_anchor + self.id_res.weight) if self.scae_anchored else self.item_embedding.weight

    def get_real_item_emb(self):
        return self.get_all_emb()[: self.n_items]

    @torch.no_grad()
    def _score_scae_sparse(self, item_seq, item_seq_len, fold_ids=None):
        B, L = item_seq.shape
        device = item_seq.device
        valid = item_seq > 0
        dist = (item_seq_len.unsqueeze(1) - 1 - self.pos_ids_base[:, :L]).clamp(min=0).float()
        w = (self.scae_gamma_ev ** dist) * valid.float()
        w = w / (w.sum(dim=1, keepdim=True) + 1e-12)

        if fold_ids is not None:
            f_exp = fold_ids.unsqueeze(1).expand(B, L)
            nbrs = self.w_oof_nbrs[f_exp, item_seq]
            vals = self.w_oof_vals[f_exp, item_seq]
        else:
            nbrs = self.w_full_nbrs[item_seq]
            vals = self.w_full_vals[item_seq]

        out = torch.zeros((B, self.n_items), device=device, dtype=torch.float32)
        out.scatter_add_(1, nbrs.reshape(B, -1), (w.unsqueeze(-1) * vals).reshape(B, -1))
        out[:, 0] = 0.0
        z, _ = znorm_scores(out)
        z[:, 0] = -1e9
        return z

    def _compute_neural_and_gate(self, item_seq, item_seq_len):
        B = item_seq.size(0)
        device = item_seq.device
        u = self._encode_user_state(item_seq, item_seq_len)
        item_emb = self.get_real_item_emb()
        logit_scale = (12.0 + 16.0 * self.tau_raw).clamp(min=1.0, max=40.0)
        raw_neural = logit_scale * (F.normalize(u, dim=-1) @ F.normalize(item_emb, dim=-1).t())
        raw_neural[:, 0] = -1e4

        valid = (item_seq > 0) & (item_seq < self.n_items)
        safe_seq = item_seq.clamp(0, self.n_items - 1)
        pres = torch.zeros((B, self.n_items), device=device, dtype=raw_neural.dtype)
        pres.scatter_(1, safe_seq, valid.float())
        pres[:, 0] = 0.0
        if self.scae_use_gate:
            g_pres = 30.0 * self.hist_pres_raw + self.hist_user_lin(u)
        else:
            g_pres = torch.zeros((B, 1), device=device, dtype=raw_neural.dtype)
        return raw_neural, g_pres, pres

    def _scae_next_item_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        pos_items = interaction[self.POS_ITEM_ID]
        device = item_seq.device

        raw_neural, g_pres, pres = self._compute_neural_and_gate(item_seq, item_seq_len)
        logits = raw_neural + g_pres * pres
        loss = self.scae_ce_loss(logits, pos_items)

        # 1. Strictly Out-Of-Fold Seq-SCAE Top-K Self-Distillation on real training sequences
        if self.scae_kd_weight > 0.0 and self.USER_ID in interaction:
            uids = interaction[self.USER_ID].long().clamp(0, self.n_users_total - 1)
            fold_ids = self.user_fold_map[uids] if self.scae_use_oof else None
            with torch.no_grad():
                z_oof = self._score_scae_sparse(item_seq, item_seq_len, fold_ids=fold_ids)
                k_use = min(self.scae_kd_topk, self.n_items - 1)
                vals_k, idx_k = torch.topk(z_oof, k=k_use, dim=1, largest=True, sorted=True)
                tp = F.softmax(vals_k / self.scae_kd_temp, dim=1)
            log_p = F.log_softmax(raw_neural, dim=-1)
            loss_kd = -(tp * torch.gather(log_p, 1, idx_k)).sum(dim=-1).mean()
            loss = loss + self.scae_kd_weight * loss_kd

        # 2. Full-Catalog 2-Item Coherent OOF Tail-Chain Distillation (ZERO extra user interactions / inference cost!)
        if self.scae_tail_weight > 0.0 and item_seq.size(0) >= 8:
            if self.scae_use_oof:
                n_folds = self.w_oof_nbrs.size(0)
                fk = int(torch.randint(0, n_folds, (1,), device=device).item())
                t_nbrs = self.w_oof_nbrs[fk]
                t_vals = self.w_oof_vals[fk]
            else:
                t_nbrs = self.w_full_nbrs
                t_vals = self.w_full_vals
            B_p = min(self.scae_tail_batch, item_seq.size(0))
            it1 = torch.multinomial(self.tail_sample_probs, B_p, replacement=True) + 1  # [B_p] in 1..N-1
            if self.scae_tail_mode == "1item":
                p_seq = it1.unsqueeze(1)
                p_len = torch.ones(B_p, dtype=torch.long, device=device)
                with torch.no_grad():
                    out_sc = torch.zeros((B_p, self.n_items), device=device)
                    out_sc.scatter_add_(1, t_nbrs[it1], t_vals[it1])
                    out_sc[:, 0] = 0.0
                    z_c, _ = znorm_scores(out_sc)
                    z_c[:, 0] = -1e9
                    vk, ik = torch.topk(z_c, k=64, dim=1, largest=True, sorted=True)
                    p_tp = F.softmax(vk / self.scae_kd_temp, dim=1)
            else:
                top5 = t_nbrs[it1, :5]
                pick = torch.randint(0, 5, (B_p, 1), device=device)
                it2 = torch.gather(top5, 1, pick).squeeze(1)
                it2 = torch.where(it2 > 0, it2, it1)
                p_seq = torch.stack([it1, it2], dim=1)
                p_len = torch.full((B_p,), 2, dtype=torch.long, device=device)
                with torch.no_grad():
                    w1 = self.scae_gamma_ev / (1.0 + self.scae_gamma_ev)
                    w2 = 1.0 / (1.0 + self.scae_gamma_ev)
                    out_sc = torch.zeros((B_p, self.n_items), device=device)
                    out_sc.scatter_add_(1, t_nbrs[it1], w1 * t_vals[it1])
                    out_sc.scatter_add_(1, t_nbrs[it2], w2 * t_vals[it2])
                    out_sc[:, 0] = 0.0
                    z_c, _ = znorm_scores(out_sc)
                    z_c[:, 0] = -1e9
                    vk, ik = torch.topk(z_c, k=64, dim=1, largest=True, sorted=True)
                    p_tp = F.softmax(vk / self.scae_kd_temp, dim=1)

            p_raw, _, _ = self._compute_neural_and_gate(p_seq, p_len)
            p_logp = F.log_softmax(p_raw, dim=-1)
            loss_tp = -(p_tp * torch.gather(p_logp, 1, ik)).sum(dim=-1).mean()
            loss = loss + self.scae_tail_weight * loss_tp

        # 3. Gentle anchor residual L2 regularization
        if self.scae_anchored and self.scae_id_l2 > 0.0:
            loss = loss + self.scae_id_l2 * (self.id_res.weight.pow(2).sum() / float(self.n_items))
        return loss

    def _scae_full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        raw_neural, g_pres, pres = self._compute_neural_and_gate(item_seq, item_seq_len)

        if self.dual_alpha <= 0.0:
            return raw_neural + g_pres * pres

        # Repeat-safe Z-Score calibrated Dual-Spectrum fusion (g_pres / raw_sd preserves exact repeat log-odds!)
        z_neural, raw_sd = znorm_scores(raw_neural)
        z_scae = self._score_scae_sparse(item_seq, item_seq_len, fold_ids=None)
        scores = (1.0 - self.dual_alpha) * z_neural + self.dual_alpha * z_scae + (g_pres / raw_sd) * pres
        scores[:, 0] = -1e4
        return scores
