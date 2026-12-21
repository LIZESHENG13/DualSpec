"""Scalability & Solver Fidelity Benchmark (Table 4 in DualSpec).

Compares Exact Dense inversion against Matrix-Free Streaming Woodbury-PCG
(`scae_solver.solve_seq_scae_woodbury_pcg`) on:
  1. Real catalogs (Toys, Yelp): Test RAW N@10, full-catalog Top-128 neighbor overlap,
     mean normalized top-128 coefficient error, wall-clock time, and peak GPU VRAM.
  2. Synthetic 100,000-item, 1,000,000-prefix stress test (r=512).

Usage:
    python eval/benchmark_scalability.py --gpu_id 0 --datasets toys yelp --run_100k
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(REPO_ROOT)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from recbole.config import Config
from recbole.data import create_dataset, data_preparation_head_tail
from recbole.model.sequential_recommender.scae_core import _build_fold_sparse_xy, znorm_scores
from recbole.utils import init_seed
from scae_solver import solve_seq_scae_woodbury_pcg


@torch.no_grad()
def eval_sparse_teacher(nbrs_0based, vals, seqs, lens, tgts, gamma=0.70, mask_hist=False):
    device = seqs.device
    n_items = nbrs_0based.size(0) + 1
    nb_g = torch.zeros((n_items, nbrs_0based.size(1)), device=device, dtype=torch.long)
    vl_g = torch.zeros((n_items, vals.size(1)), device=device, dtype=torch.float32)
    nb_g[1:] = (nbrs_0based + 1).to(device)
    vl_g[1:] = vals.to(device)

    N, L = seqs.shape
    pos = torch.arange(L, device=device).unsqueeze(0)
    valid = seqs > 0
    dist = (lens.unsqueeze(1) - 1 - pos).clamp(min=0).float()
    w = (gamma ** dist) * valid.float()
    w = w / (w.sum(dim=1, keepdim=True) + 1e-12)

    r10s, n10s, r20s = [], [], []
    ranks_w = 1.0 / torch.log2(torch.arange(20, device=device, dtype=torch.float32) + 2.0)
    for s in range(0, N, 1024):
        e = min(s + 1024, N)
        seq_b, w_b, tgt_b = seqs[s:e], w[s:e], tgts[s:e]
        out = torch.zeros((e - s, n_items), device=device, dtype=torch.float32)
        out.scatter_add_(1, nb_g[seq_b].reshape(e - s, -1), (w_b.unsqueeze(-1) * vl_g[seq_b]).reshape(e - s, -1))
        out[:, 0] = 0.0
        z, _ = znorm_scores(out)
        z[:, 0] = -1e9
        if mask_hist:
            hm = torch.zeros((e - s, n_items), device=device, dtype=torch.bool)
            hm.scatter_(1, seq_b.clamp(0, n_items - 1), (seq_b > 0))
            hm[:, 0] = True
            z = z.masked_fill(hm, -1e9)
        top20 = torch.topk(z, 20, dim=1).indices
        match = (top20 == tgt_b.unsqueeze(1))
        r10s.append(match[:, :10].any(dim=1).float())
        n10s.append((match[:, :10].float() * ranks_w[:10].unsqueeze(0)).sum(dim=1))
        r20s.append(match.any(dim=1).float())
    return {
        "R@10": round(float(torch.cat(r10s).mean().item()), 4),
        "N@10": round(float(torch.cat(n10s).mean().item()), 4),
        "R@20": round(float(torch.cat(r20s).mean().item()), 4),
    }


def _collect_split(dl, device):
    ss, ls, ts = [], [], []
    for batch in dl:
        inter = batch[0] if isinstance(batch, (tuple, list)) else batch
        ss.append(inter["item_id_list"].cpu().long())
        ls.append(inter["item_length"].cpu().long())
        ts.append(inter["item_id"].cpu().long())
    return torch.cat(ss, 0).to(device), torch.cat(ls, 0).to(device), torch.cat(ts, 0).to(device)


def benchmark_real_dataset(ds_name, device, gpu_id=0, text_encoder="openai_text_embedding_3_large"):
    cfg = Config(
        model="ACE_SASRec",
        dataset=ds_name,
        config_dict={
            "gpu_id": gpu_id,
            "aug": False,
            "hidden_size": 128,
            "text_encoder": text_encoder,
            "show_progress": False,
            "seed": 212,
        },
    )
    init_seed(212, True)
    dataset = create_dataset(cfg)
    train_data, valid_data, test_data, _, _ = data_preparation_head_tail(cfg, dataset)
    n_items = dataset.item_num
    n_real = n_items - 1

    id_map = json.load(open(f"./dataset/{ds_name}/id_map.json", "r"))["item2id"]
    loaded_feat = pickle.load(open(f"./dataset/{ds_name}/{text_encoder}.pkl", "rb"))
    mapped_feat = np.zeros((n_items, loaded_feat.shape[1]), dtype=np.float64)
    for i, tok in enumerate(dataset.field2id_token["item_id"]):
        if tok != "[PAD]":
            mapped_feat[i] = loaded_feat[int(id_map[tok]) - 1]
    Fc = mapped_feat[1:] - mapped_feat[1:].mean(axis=0, keepdims=True)
    Fn = (Fc / (np.linalg.norm(Fc, axis=1, keepdims=True) + 1e-12)).astype(np.float32)

    inter = train_data._dataset.inter_feat
    user_best = {}
    for u, seq, l, tgt in zip(
        inter["user_id"].numpy(),
        inter["item_id_list"].numpy(),
        inter["item_length"].numpy(),
        inter["item_id"].numpy(),
    ):
        ui, li = int(u), int(l)
        if (ui not in user_best) or (li > user_best[ui][0]):
            user_best[ui] = (li, [int(x) for x in seq[:li]] + [int(tgt)])
    user_seqs = {u: v[1] for u, v in user_best.items()}
    Xh, Yn = _build_fold_sparse_xy(user_seqs, sorted(user_seqs.keys()), n_real, gamma_tr=0.8)

    Xh_sq = Xh.copy()
    Xh_sq.data = Xh_sq.data ** 2
    d_mean = float(np.asarray(Xh_sq.sum(axis=0)).mean())
    eta, lam = 0.25 * d_mean, 20.0 * d_mean

    va_seq, va_len, va_tgt = _collect_split(valid_data, device)
    te_seq, te_len, te_tgt = _collect_split(test_data, device)

    print(f"\n=== {ds_name.upper()} (I={n_real}, eta={eta:.2f}, lam={lam:.1f}) ===", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    G_xx = torch.from_numpy((Xh.T @ Xh).toarray()).to(device)
    G_xy = torch.from_numpy((Xh.T @ Yn).toarray()).to(device)
    Fn_g = torch.from_numpy(Fn).to(device)
    G_sem = Fn_g @ Fn_g.t()
    A = G_xx + eta * G_sem
    A.diagonal().add_(lam)
    P = torch.linalg.inv(A)
    W0 = P @ (G_xy + eta * G_sem)
    W = W0 - P * (W0.diagonal() / P.diagonal().clamp(min=1e-12)).unsqueeze(0)
    W.fill_diagonal_(0.0)
    v_ex, i_ex = torch.topk(W.clamp(min=0.0), k=128, dim=1, largest=True, sorted=True)
    i_ex, v_ex = i_ex.cpu(), v_ex.cpu()
    t_dense = time.time() - t0
    mem_dense = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    del G_xx, G_xy, Fn_g, G_sem, A, P, W0, W
    torch.cuda.empty_cache()

    dense_te = eval_sparse_teacher(i_ex, v_ex, te_seq, te_len, te_tgt, mask_hist=False)
    dense_va = eval_sparse_teacher(i_ex, v_ex, va_seq, va_len, va_tgt, mask_hist=True)
    print(f"  [Dense       ] {t_dense:5.2f}s | {mem_dense:7.1f} MB | TestRAW N@10={dense_te['N@10']:.4f} | ValNH N@10={dense_va['N@10']:.4f}")

    res = {
        "dataset": ds_name,
        "items": n_real,
        "dense": {"time_s": round(t_dense, 2), "vram_mb": round(mem_dense, 1), "test_raw": dense_te, "val_nohist": dense_va},
        "pcg": [],
    }
    ex_np = i_ex.numpy()
    for sr in [None, 512]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        i_wp, v_wp, st = solve_seq_scae_woodbury_pcg(
            Xh, Yn, Fn, eta=eta, lam=lam, top_b=128, device=device, block_size=512, cg_iters=10, sem_rank=sr
        )
        mem_wp = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        wp_np = i_wp.numpy()
        ov128 = float(np.mean([len(set(ex_np[r]) & set(wp_np[r])) / 128.0 for r in range(n_real)]))
        rel_err = float((v_ex - v_wp).abs().mean().item() / (v_ex.abs().mean().item() + 1e-12))
        te_m = eval_sparse_teacher(i_wp, v_wp, te_seq, te_len, te_tgt, mask_hist=False)
        va_m = eval_sparse_teacher(i_wp, v_wp, va_seq, va_len, va_tgt, mask_hist=True)
        rank_label = sr or Fn.shape[1]
        print(f"  [PCG r={rank_label:4d}] {st['total_s']:5.2f}s | {mem_wp:7.1f} MB | TestRAW N@10={te_m['N@10']:.4f} | Ov@128={ov128:.4f} | Err={rel_err:.5f}")
        res["pcg"].append({
            "sem_rank": rank_label, "cg_iters": 10, "time_s": st["total_s"], "vram_mb": round(mem_wp, 1),
            "top128_overlap": round(ov128, 4), "rel_err": round(rel_err, 5), "test_raw": te_m, "val_nohist": va_m,
        })
    return res


def benchmark_100k_stress(device):
    print("\n=== SYNTHETIC STRESS TEST: I=100,000, 1M PREFIXES, r=512 ===", flush=True)
    rng = np.random.RandomState(212)
    I, N_pref = 100_000, 1_000_000
    probs = (np.arange(1, I + 1, dtype=np.float64) ** -0.8)
    probs /= probs.sum()
    p_rows = np.repeat(np.arange(N_pref, dtype=np.int32), 5)
    p_cols = rng.choice(I, size=N_pref * 5, p=probs).astype(np.int32)
    p_vals = np.tile(np.array([0.41, 0.51, 0.64, 0.80, 1.00], dtype=np.float32), N_pref)
    Xh = sp.csr_matrix((p_vals, (p_rows, p_cols)), shape=(N_pref, I))
    Yn = sp.csr_matrix((np.ones(N_pref, dtype=np.float32), (np.arange(N_pref, dtype=np.int32), rng.choice(I, size=N_pref, p=probs).astype(np.int32))), shape=(N_pref, I))
    Fn = rng.randn(I, 512).astype(np.float32)
    Fn /= (np.linalg.norm(Fn, axis=1, keepdims=True) + 1e-12)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    _, _, st = solve_seq_scae_woodbury_pcg(Xh, Yn, Fn, eta=5.0, lam=250.0, top_b=128, device=device, block_size=256, cg_iters=8, sem_rank=512)
    mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    print(f"  [100K PCG r=512] time={st['total_s']:.2f}s | peak_VRAM={mem_mb:.1f} MB (Dense requires >120 GB)", flush=True)
    return {"items": I, "prefixes": N_pref, "sem_rank": 512, "time_s": st["total_s"], "vram_mb": round(mem_mb, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--datasets", nargs="+", default=["toys", "yelp"])
    parser.add_argument("--run_100k", action="store_true")
    parser.add_argument("--output", type=str, default="results/scalability_benchmark.json")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    out = {}
    for ds in args.datasets:
        out[ds] = benchmark_real_dataset(ds, device, gpu_id=args.gpu_id)
    if args.run_100k:
        out["synthetic_100k"] = benchmark_100k_stress(device)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
