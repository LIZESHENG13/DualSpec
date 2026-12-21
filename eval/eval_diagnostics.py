"""Unified Diagnostic & Sensitivity Evaluation for DualSpec.

Evaluates trained ACE, DualSpec-Lite, and DualSpec checkpoints on a dataset:
  - Per-user paired t-tests (RAW and NoHist) + validation-calibrated ACE+Gate control
  - Top-10 tail catalog exposure, catalog coverage@10, and Gini coefficient
  - Repeat vs. Discovery subgroup decomposition with 95% confidence intervals (for Yelp)
  - Direct teacher spectral truncation (Beh-only, Top-128, Residual 129..3072, Full 3072)
  - Pairwise recency (SeqRules) and separate behavioral/semantic expert controls
  - Inference fusion weight (alpha) and neighbor budget (B) sweeps
  - CUDA-synchronized serving latency benchmark

Usage:
    python eval/eval_diagnostics.py --dataset toys \
        --ace_ckpt saved/ACE_SASRec-xxx.pth \
        --lite_ckpt saved/DualSpec_SASRec-lite.pth \
        --full_ckpt saved/DualSpec_SASRec-full.pth \
        --alpha_main 0.18 --gpu_id 0
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
from scipy import stats
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(REPO_ROOT)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from recbole.quick_start import load_data_and_model
from recbole.utils import get_model
from recbole.model.sequential_recommender.scae_core import _build_fold_sparse_xy, znorm_scores


def _patch_torch_load(device):
    orig = torch.load
    def _safe(*a, **kw):
        kw.setdefault("weights_only", False)
        kw["map_location"] = device
        obj = orig(*a, **kw)
        if isinstance(obj, dict) and "config" in obj and hasattr(obj["config"], "__setitem__"):
            obj["config"]["device"] = device
            obj["config"]["gpu_id"] = device.index if device.type == "cuda" else 0
        return obj
    torch.load = _safe


def compute_metrics_arrays(scores, tgts):
    s = scores.clone()
    s[:, 0] = -1e9
    top20 = torch.topk(s, 20, dim=1).indices
    match = (top20 == tgts.unsqueeze(1))
    dcg_w = 1.0 / torch.log2(torch.arange(20, device=scores.device, dtype=torch.float32) + 2.0)
    r20 = match.any(dim=1).float().cpu().numpy()
    n20 = (match.float() * dcg_w.unsqueeze(0)).sum(dim=1).cpu().numpy()
    r10 = match[:, :10].any(dim=1).float().cpu().numpy()
    n10 = (match[:, :10].float() * dcg_w[:10].unsqueeze(0)).sum(dim=1).cpu().numpy()
    return r10, n10, r20, n20, top20[:, :10].cpu().numpy()


def summarize(r10, n10, r20, n20, is_tail=None):
    res = {
        "R@10": round(float(r10.mean()), 4),
        "N@10": round(float(n10.mean()), 4),
        "R@20": round(float(r20.mean()), 4),
        "N@20": round(float(n20.mean()), 4),
    }
    if is_tail is not None:
        tm = is_tail.astype(bool)
        res["Tail_N@10"] = round(float(n10[tm].mean()), 4) if tm.any() else 0.0
        res["Head_N@10"] = round(float(n10[~tm].mean()), 4) if (~tm).any() else 0.0
    return res


def exposure_stats(top10_arr, n_items, tail_item_mask):
    flat = top10_arr.ravel()
    counts = np.bincount(flat, minlength=n_items)[1:]
    x = np.sort(counts.astype(np.float64))
    n, s = len(x), x.sum()
    gini = float((2.0 * np.sum(np.arange(1, n + 1) * x) / (n * s)) - (n + 1.0) / n) if s > 0 else 0.0
    return {
        "tail_exposure_pct": round(float(tail_item_mask[flat].mean() * 100.0), 2),
        "catalog_cov10_pct": round(float((counts > 0).mean() * 100.0), 2),
        "gini": round(gini, 4),
    }


def collect_split(dl, device):
    ss, ls, ts = [], [], []
    for batch in dl:
        inter = batch[0] if isinstance(batch, (tuple, list)) else batch
        ss.append(inter["item_id_list"].cpu().long())
        ls.append(inter["item_length"].cpu().long())
        ts.append(inter["item_id"].cpu().long())
    return torch.cat(ss, 0).to(device), torch.cat(ls, 0).to(device), torch.cat(ts, 0).to(device)


@torch.no_grad()
def score_sparse_topB(model, seqs, lens, top_b):
    Bsz, L = seqs.shape
    valid = seqs > 0
    dist = (lens.unsqueeze(1) - 1 - model.pos_ids_base[:, :L]).clamp(min=0).float()
    w = (model.scae_gamma_ev ** dist) * valid.float()
    w = w / (w.sum(dim=1, keepdim=True) + 1e-12)
    out = torch.zeros((Bsz, model.n_items), device=seqs.device, dtype=torch.float32)
    out.scatter_add_(1, model.w_full_nbrs[seqs, :top_b].reshape(Bsz, -1), (w.unsqueeze(-1) * model.w_full_vals[seqs, :top_b]).reshape(Bsz, -1))
    out[:, 0] = 0.0
    z, _ = znorm_scores(out)
    z[:, 0] = -1e9
    return z


@torch.no_grad()
def solve_dense_W(G_xx_g, G_xy_g, G_sem_g, eta, lam, top_b=128):
    A = G_xx_g + eta * G_sem_g
    A.diagonal().add_(lam)
    P = torch.linalg.inv(A)
    W0 = P @ (G_xy_g + eta * G_sem_g)
    W = W0 - P * (W0.diagonal() / P.diagonal().clamp(min=1e-12)).unsqueeze(0)
    W.fill_diagonal_(0.0)
    vals, idx = torch.topk(W.clamp(min=0.0), k=top_b, dim=1, largest=True, sorted=True)
    return idx.long().cpu(), vals.float().cpu()


@torch.no_grad()
def eval_teacher_table(nbrs_0, vals, seqs, lens, tgts, is_tail, gamma=0.70, mask_hist=False):
    device = seqs.device
    n_items = nbrs_0.size(0) + 1
    nb_g = torch.zeros((n_items, nbrs_0.size(1)), device=device, dtype=torch.long)
    vl_g = torch.zeros((n_items, vals.size(1)), device=device, dtype=torch.float32)
    nb_g[1:] = (nbrs_0 + 1).to(device)
    vl_g[1:] = vals.to(device)
    pos = torch.arange(seqs.size(1), device=device).unsqueeze(0)
    w = (gamma ** (lens.unsqueeze(1) - 1 - pos).clamp(min=0).float()) * (seqs > 0).float()
    w = w / (w.sum(dim=1, keepdim=True) + 1e-12)
    r10s, n10s, r20s, n20s = [], [], [], []
    for s in range(0, seqs.size(0), 1024):
        e = min(s + 1024, seqs.size(0))
        sb = seqs[s:e]
        out = torch.zeros((e - s, n_items), device=device, dtype=torch.float32)
        out.scatter_add_(1, nb_g[sb].reshape(e - s, -1), (w[s:e].unsqueeze(-1) * vl_g[sb]).reshape(e - s, -1))
        out[:, 0] = 0.0
        z, _ = znorm_scores(out)
        z[:, 0] = -1e9
        if mask_hist:
            hm = torch.zeros((e - s, n_items), device=device, dtype=torch.bool)
            hm.scatter_(1, sb.clamp(0, n_items - 1), (sb > 0))
            hm[:, 0] = True
            z = z.masked_fill(hm, -1e9)
        r10, n10, r20, n20, _ = compute_metrics_arrays(z, tgts[s:e])
        r10s.append(r10); n10s.append(n10); r20s.append(r20); n20s.append(n20)
    return summarize(np.concatenate(r10s), np.concatenate(n10s), np.concatenate(r20s), np.concatenate(n20s), is_tail)


def benchmark_sync_latency(m_ace, m_lite, m_full, seqs, lens, device):
    res = {}
    for bs in [1, 64, 1024]:
        fake = {m_full.ITEM_SEQ: seqs[:bs], m_full.ITEM_SEQ_LEN: lens[:bs]}
        def _run(fn):
            with torch.no_grad():
                for _ in range(50):
                    _ = fn()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ts = []
                for _ in range(300):
                    t0 = time.perf_counter()
                    _ = fn()
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    ts.append((time.perf_counter() - t0) * 1000.0)
            arr = np.array(ts)
            return {"batch_ms_mean": round(float(arr.mean()), 4), "batch_ms_std": round(float(arr.std()), 4), "per_user_ms": round(float(arr.mean() / bs), 5)}
        res[f"B={bs}"] = {
            "ACE": _run(lambda: m_ace.full_sort_predict(fake)),
            "DualSpec_Lite": _run(lambda: m_lite.full_sort_predict(fake)),
            "DualSpec": _run(lambda: m_full.full_sort_predict(fake)),
        }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, required=True)
    ap.add_argument("--ace_ckpt", type=str, required=True)
    ap.add_argument("--lite_ckpt", type=str, required=True)
    ap.add_argument("--full_ckpt", type=str, required=True)
    ap.add_argument("--alpha_main", type=float, default=0.18)
    ap.add_argument("--gpu_id", type=int, default=0)
    ap.add_argument("--run_spectral", action="store_true")
    ap.add_argument("--run_latency", action="store_true")
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    _patch_torch_load(device)

    config, m_ace, dataset, train_data, valid_data, test_data = load_data_and_model(args.ace_ckpt)
    m_ace.eval()

    def _load(path):
        ck = torch.load(path)
        cfg = ck["config"]
        cfg["device"] = device
        m = get_model(cfg["model"])(cfg, train_data._dataset).to(device)
        m.load_state_dict(ck["state_dict"], strict=False)
        m.eval()
        return m

    m_lite = _load(args.lite_ckpt)
    m_full = _load(args.full_ckpt)
    n_items = m_full.n_items

    va_seq, va_len, va_tgt = collect_split(valid_data, device)
    te_seq, te_len, te_tgt = collect_split(test_data, device)

    # Exact ACE 20%/80% popularity partition
    _, item_pop = train_data._dataset.get_user_item_pop()
    head_items = set(np.argsort(item_pop)[-int(len(item_pop) * 0.2):].tolist())
    tail_item_mask = np.ones(n_items, dtype=bool)
    tail_item_mask[0] = False
    for hi in head_items:
        if 0 <= hi < n_items:
            tail_item_mask[hi] = False
    is_tail_te = tail_item_mask[te_tgt.cpu().numpy()]

    def _scores(seqs, lens):
        sa_l, sl_l, sf_l, st_l, hm_l = [], [], [], [], []
        with torch.no_grad():
            for st in range(0, seqs.size(0), 1024):
                en = min(st + 1024, seqs.size(0))
                sb, lb = seqs[st:en], lens[st:en]
                fake = {m_full.ITEM_SEQ: sb, m_full.ITEM_SEQ_LEN: lb}
                sa_l.append(m_ace.full_sort_predict(fake).cpu())
                sl_l.append(m_lite.full_sort_predict(fake).cpu())
                sf_l.append(m_full.full_sort_predict(fake).cpu())
                st_l.append(m_full._score_scae_sparse(sb, lb, fold_ids=None).cpu())
                hm = torch.zeros((en - st, n_items), device=device, dtype=torch.bool)
                hm.scatter_(1, sb.clamp(0, n_items - 1), (sb > 0))
                hm[:, 0] = True
                hm_l.append(hm.cpu())
        return torch.cat(sa_l), torch.cat(sl_l), torch.cat(sf_l), torch.cat(st_l), torch.cat(hm_l)

    va_ace, _, _, _, va_hm = _scores(va_seq, va_len)
    te_ace, te_lite, te_full, te_t, te_hm = _scores(te_seq, te_len)

    # Tune matched ACE seen-item gate on validation set
    best_g, best_vn10 = 0.0, -1.0
    for g in [0.0, -0.5, -1.0, -2.0, -3.0, -5.0, -8.0, -12.0, -20.0, -1e6, 0.5, 1.0, 2.0]:
        sc = va_ace.to(device) + g * va_hm.to(device).float()
        sc[:, 0] = -1e9
        _, n10v, _, _, _ = compute_metrics_arrays(sc, va_tgt)
        if float(n10v.mean()) > best_vn10:
            best_vn10, best_g = float(n10v.mean()), g
    te_ace_g = te_ace.clone()
    te_ace_g[te_hm] += best_g

    out = {"dataset": args.dataset, "ace_val_best_gate": best_g, "raw": {}, "nohist": {}, "exposure_raw": {}, "paired_ttest": {}}
    raw_arrays = {}
    for name, sc in [("ACE", te_ace), ("ACE+Gate", te_ace_g), ("DualSpec-T", te_t), ("DualSpec-Lite", te_lite), ("DualSpec", te_full)]:
        sg = sc.to(device)
        r10, n10, r20, n20, t10 = compute_metrics_arrays(sg, te_tgt)
        raw_arrays[name] = (r10, n10, r20, n20)
        out["raw"][name] = summarize(r10, n10, r20, n20, is_tail_te)
        out["exposure_raw"][name] = exposure_stats(t10, n_items, tail_item_mask)
        r10h, n10h, r20h, n20h, _ = compute_metrics_arrays(sg.masked_fill(te_hm.to(device), -1e9), te_tgt)
        out["nohist"][name] = summarize(r10h, n10h, r20h, n20h, is_tail_te)

    # Paired t-tests vs ACE (one-tailed)
    for name in ["DualSpec-Lite", "DualSpec"]:
        t_stat, p_two = stats.ttest_rel(raw_arrays[name][1], raw_arrays["ACE"][1])
        p_one = p_two / 2.0 if t_stat > 0 else 1.0 - p_two / 2.0
        out["paired_ttest"][f"{name}_vs_ACE_N10"] = {"t_stat": round(float(t_stat), 3), "p_one": float(p_one)}

    # Repeat vs Discovery decomposition (if any repeat targets exist)
    is_rep = te_hm[torch.arange(len(te_tgt)), te_tgt.cpu()].numpy().astype(bool)
    if is_rep.any():
        out["repeat_discovery"] = {"n_repeat": int(is_rep.sum()), "n_discovery": int((~is_rep).sum())}
        for name in ["ACE", "DualSpec-T", "DualSpec-Lite", "DualSpec"]:
            n10 = raw_arrays[name][1]
            def _ci(a):
                return {"mean": round(float(a.mean()), 4), "ci95": round(float(1.96 * a.std(ddof=1) / np.sqrt(len(a))), 4)}
            out["repeat_discovery"][name] = {"repeat_N10": _ci(n10[is_rep]), "discovery_N10": _ci(n10[~is_rep])}

    # Direct spectral truncation controls
    if args.run_spectral:
        n_real = n_items - 1
        enc = str(config["text_encoder"])
        id_map = json.load(open(f"./dataset/{args.dataset}/id_map.json"))["item2id"]
        feat = pickle.load(open(f"./dataset/{args.dataset}/{enc}.pkl", "rb"))
        mf = np.zeros((n_items, feat.shape[1]), dtype=np.float64)
        for i, tok in enumerate(train_data._dataset.field2id_token["item_id"]):
            if tok != "[PAD]":
                mf[i] = feat[int(id_map[tok]) - 1]
        Fc = mf[1:] - mf[1:].mean(axis=0, keepdims=True)
        Fn = (Fc / (np.linalg.norm(Fc, axis=1, keepdims=True) + 1e-12)).astype(np.float32)

        inter = train_data._dataset.inter_feat
        ub = {}
        for u, s, l, t in zip(inter["user_id"].numpy(), inter["item_id_list"].numpy(), inter["item_length"].numpy(), inter["item_id"].numpy()):
            ui, li = int(u), int(l)
            if ui not in ub or li > ub[ui][0]:
                ub[ui] = (li, [int(x) for x in s[:li]] + [int(t)])
        Xh, Yn = _build_fold_sparse_xy({u: v[1] for u, v in ub.items()}, sorted(ub.keys()), n_real, gamma_tr=0.8)
        Xh_sq = Xh.copy(); Xh_sq.data = Xh_sq.data ** 2
        d_mean = float(np.asarray(Xh_sq.sum(axis=0)).mean())
        eta, lam = 0.25 * d_mean, 20.0 * d_mean
        G_xx_g = torch.from_numpy((Xh.T @ Xh).toarray()).to(device)
        G_xy_g = torch.from_numpy((Xh.T @ Yn).toarray()).to(device)
        U_f, S_f, _ = np.linalg.svd(Fn.astype(np.float64), full_matrices=False)
        spec_out = {}
        ib, vb = solve_dense_W(G_xx_g, G_xy_g, torch.zeros_like(G_xx_g), 0.0, lam)
        spec_out["beh_only_0d"] = eval_teacher_table(ib, vb, te_seq, te_len, te_tgt, is_tail_te)
        for tag, sel in [("top_128", np.arange(0, 128)), ("residual_after_128", np.arange(128, len(S_f))), ("full_3072", np.arange(0, len(S_f)))]:
            Fp = U_f[:, sel] * S_f[sel]
            Fpn = (Fp / (np.linalg.norm(Fp, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
            Fg = torch.from_numpy(Fpn).to(device)
            ix, vx = solve_dense_W(G_xx_g, G_xy_g, Fg @ Fg.t(), eta, lam)
            del Fg; torch.cuda.empty_cache()
            spec_out[tag] = eval_teacher_table(ix, vx, te_seq, te_len, te_tgt, is_tail_te)
        out["spectral_truncation_teacher"] = spec_out

    if args.run_latency:
        out["sync_latency"] = benchmark_sync_latency(m_ace, m_lite, m_full, te_seq, te_len, device)

    out_path = args.output or f"results/diagnostics_{args.dataset}.json"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
