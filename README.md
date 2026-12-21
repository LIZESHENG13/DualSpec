# DualSpec: Joint Spectral Inversion and Distillation for LLM-enhanced Sequential Recommendation

Official PyTorch / RecBole implementation of **DualSpec**, a framework that estimates directed item-to-item relations jointly from sequential interaction histories and full-rank frozen LLM embeddings *before* dimensionality reduction, then transfers those context-dependent rankings into a compact sequential recommender.

- **`DualSpec-T`**: Closed-form zero-diagonal linear teacher solving recency-weighted next-item prediction and full-rank text reconstruction with shared coefficients, scaled to large catalogs via matrix-free streaming **Woodbury-PCG**.
- **`DualSpec-Lite`**: Standalone compact neural student (`SASRec` / `GRU4Rec` / `BERT4Rec`) trained via $K$-fold out-of-fold ranking distillation and catalog-covering synthetic 2-item histories. **Zero teacher neighbor table at inference.**
- **`DualSpec`**: Full deployment combining the distilled student with optional sparse top-$B$ teacher scores via repeat-safe Z-score calibrated fusion.

---

## Key Results (Full-Catalog Evaluation, 128-d SASRec, `text-embedding-3-large`)

| Model | Beauty R@10 / N@10 | Toys R@10 / N@10 | Yelp R@10 / N@10 | Sports R@10 / N@10 |
| :--- | :---: | :---: | :---: | :---: |
| SASRec (ID-only) | 0.0498 / 0.0255 | 0.0465 / 0.0253 | 0.0368 / 0.0256 | 0.0238 / 0.0119 |
| AlphaFuse | 0.0864 / 0.0422 | 0.0931 / 0.0442 | 0.0604 / 0.0359 | 0.0523 / 0.0240 |
| ACE | 0.0886 / 0.0433 | 0.0977 / 0.0468 | 0.0610 / 0.0384 | 0.0535 / 0.0244 |
| **DualSpec-Lite** *(no serving table)* | 0.1188 / 0.0716 | 0.1349 / 0.0840 | 0.0692 / **0.0391** | 0.0715 / 0.0422 |
| **DualSpec** | **0.1260** / **0.0743** | **0.1435** / **0.0887** | **0.0705** / 0.0371 | **0.0778** / **0.0455** |

Across three independent training seeds (`212, 42, 2024`), `DualSpec-Lite` and `DualSpec` exhibit $\text{std} \le 0.0005$ on NDCG@10 across all four datasets.

---

## Repository Structure

```text
DualSpec/
├── run_recbole.py                                         # Main training & evaluation entry point
├── scae_solver.py                                         # Matrix-free streaming Woodbury-PCG solver
├── recbole/
│   ├── model/sequential_recommender/
│   │   ├── scae_core.py                                   # Backbone-agnostic DualSpec core (teacher, OOF KD, tail-chain, gate, fusion)
│   │   ├── dualspec_sasrec.py / scae_sasrec.py            # DualSpec on SASRec
│   │   ├── dualspec_gru4rec.py / scae_gru4rec.py          # DualSpec on GRU4Rec
│   │   ├── dualspec_bert4rec.py / scae_bert4rec.py        # DualSpec on BERT4Rec
│   │   └── ace_*.py, alphafuse_*.py, alpharec_*.py, ...   # LLM-enhanced sequential baselines
│   └── properties/model/DualSpec_*.yaml                   # Default hyperparameters
├── scripts/
│   ├── run_main.sh                                        # Main 4-dataset comparison (Table 1)
│   ├── run_ablations.sh                                   # Transfer, ablations, spectral truncation & separate-expert controls (Table 2)
│   ├── run_backbones.sh                                   # Cross-backbone GRU4Rec & BERT4Rec (Table 3)
│   ├── run_multiseed.sh                                   # 3-seed stability suite (seeds 212, 42, 2024)
│   └── run_encoders.sh                                    # Cross-encoder study (SBERT, Ada-002, 3-Large, NV-Embed-v2)
└── eval/
    ├── benchmark_scalability.py                           # Dense vs. Woodbury-PCG & 100K catalog benchmark (Table 4)
    └── eval_diagnostics.py                                # Paired t-tests, NoHist, ACE+Gate, Yelp repeat/discovery, exposure & latency
```

---

## Installation

```bash
conda create -n dualspec python=3.11 -y
conda activate dualspec
pip install -r requirements.txt
```

## Dataset Preparation

We follow the exact 5-core datasets (`beauty`, `toys`, `sports`, `yelp`) and precomputed LLM embeddings released by [ACE](https://github.com/DCheol/ACE) (RecBole format). Place or symlink each dataset under `./dataset/<name>/`:

```text
dataset/
└── toys/
    ├── toys.inter
    ├── toys.item
    ├── id_map.json
    └── openai_text_embedding_3_large.pkl   # (optional: sbert.pkl, openai_text_embedding_ada_002.pkl, nvembv2.pkl)
```

---

## Quick Start & Reproducing Paper Results

### 1. Train DualSpec-Lite and DualSpec (Single Run)

```bash
# DualSpec-Lite (standalone student, zero neighbor table at inference)
python run_recbole.py \
    --model=DualSpec_SASRec --dataset=toys --gpu_id=0 \
    --learning_rate=0.0005 --reg_weight=50 --hidden_size=128 --scale=0.1 \
    --aug=False --text_encoder=openai_text_embedding_3_large \
    --dual_alpha=0.0 --epochs=80 --seed=212

# Full DualSpec (student + sparse top-128 teacher fusion)
python run_recbole.py \
    --model=DualSpec_SASRec --dataset=toys --gpu_id=0 \
    --learning_rate=0.0005 --reg_weight=50 --hidden_size=128 --scale=0.1 \
    --aug=False --text_encoder=openai_text_embedding_3_large \
    --dual_alpha=0.18 --epochs=80 --seed=212
```

> **Note:** On Yelp (which contains $6.65\%$ repeat test targets), use `--dual_alpha=0.0` for best NDCG (`DualSpec-Lite`) or `--dual_alpha=0.04` for highest Recall (`DualSpec`).

### 2. Reproduce All Paper Tables & Controls

```bash
# Table 1: All four datasets (Beauty, Toys, Sports, Yelp)
bash scripts/run_main.sh 0

# Table 2: Knowledge transfer, component ablations, spectral truncation & separate-expert controls
bash scripts/run_ablations.sh 0 toys
bash scripts/run_ablations.sh 0 beauty

# Table 3: Cross-backbone generalization (GRU4Rec & BERT4Rec)
bash scripts/run_backbones.sh 0

# Table 4: Dense vs. Woodbury-PCG solver fidelity, Top-128 overlap, and 100K synthetic stress test
python eval/benchmark_scalability.py --gpu_id 0 --datasets toys yelp --run_100k

# Multi-seed stability (seeds 212, 42, 2024) & Cross-encoder generalization
bash scripts/run_multiseed.sh 0
bash scripts/run_encoders.sh 0
```

### 3. Diagnostic Evaluation (NoHist, ACE+Gate, Exposure, Repeat/Discovery, Synchronized Latency)

```bash
python eval/eval_diagnostics.py \
    --dataset toys --gpu_id 0 --alpha_main 0.18 \
    --ace_ckpt saved/<ACE_CKPT>.pth \
    --lite_ckpt saved/<LITE_CKPT>.pth \
    --full_ckpt saved/<FULL_CKPT>.pth \
    --run_spectral --run_latency
```

---

## Key Command-Line Flags

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--dual_alpha` | `0.18` | Serving fusion weight $\alpha$ (`0.0` = standalone `DualSpec-Lite`; `0.18` Amazon; `0.04` Yelp) |
| `--scae_c_eta` | `0.25` | Scale-invariant semantic reconstruction weight $c_\eta$ (`0.0` = behavioral teacher only) |
| `--scae_c_lam` | `20.0` | Scale-invariant ridge penalty $c_\lambda$ |
| `--scae_svd_alpha` | `0.40` | Guided feature propagation weight $\rho$ (`0.0` = pure text SVD anchor) |
| `--scae_use_oof` | `True` | Use 5-fold out-of-fold cross-fitted teachers for real-history distillation |
| `--scae_use_gate` | `True` | Enable zero-initialized repeat-safe seen-item calibration gate |
| `--scae_tail_weight` | `2.0` | Weight $\lambda_{\rm tail}$ for synthetic 2-item catalog-covering chains |
| `--scae_tail_sampling` | `inv_sqrt` | Seed distribution (`inv_sqrt` or `uniform`) |
| `--scae_sem_mode` | `full` | Teacher semantic spectrum control (`full`, `top128`, `residual128`, `sep_blend`) |
| `--scae_solver_mode` | `auto` | Teacher solver (`auto`: dense for $I \le 25\text{K}$, Woodbury-PCG for $I > 25\text{K}$; `pcg512`: force rank-512 PCG) |

---

## Acknowledgments

This repository builds upon [RecBole](https://github.com/RUCAIBox/RecBole) and the experimental pipeline and baseline implementations from [ACE](https://github.com/DCheol/ACE).

## License

This project is released under the [MIT License](LICENSE).
