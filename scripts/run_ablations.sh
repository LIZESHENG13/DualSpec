#!/usr/bin/env bash
# Reproduce Table 2: Knowledge transfer, component ablations, spectral truncation & separate-expert controls
set -e

GPU_ID=${1:-0}
DS=${2:-toys}
COMMON="--model=DualSpec_SASRec --dataset=${DS} --gpu_id=${GPU_ID} --learning_rate=0.0005 --reg_weight=50 --hidden_size=128 --scale=0.1 --aug=False --text_encoder=openai_text_embedding_3_large --epochs=80 --seed=212 --show_progress=False"

echo "=== Knowledge Transfer (Lite variants) ==="
# Guided initialization only (no distillation)
python run_recbole.py $COMMON --dual_alpha=0.0 --scae_kd_weight=0.0 --scae_tail_weight=0.0
# Distillation with pure text initialization (rho=0)
python run_recbole.py $COMMON --dual_alpha=0.0 --scae_svd_alpha=0.0

echo "=== Component Ablations on DualSpec ==="
# w/o semantic term (c_eta=0)
python run_recbole.py $COMMON --dual_alpha=0.18 --scae_c_eta=0.0
# w/o history gate (g=0)
python run_recbole.py $COMMON --dual_alpha=0.18 --scae_use_gate=False
# w/o synthetic pairs (lambda_tail=0)
python run_recbole.py $COMMON --dual_alpha=0.18 --scae_tail_weight=0.0
# Equal-budget uniform synthetic seeds
python run_recbole.py $COMMON --dual_alpha=0.18 --scae_tail_sampling=uniform
# w/o OOF cross-fitting
python run_recbole.py $COMMON --dual_alpha=0.18 --scae_use_oof=False

echo "=== Teacher Spectral Truncation & Separate-Expert Controls (fixed text anchor, rho=0) ==="
python run_recbole.py $COMMON --dual_alpha=0.18 --scae_svd_alpha=0.0 --scae_sem_mode=top128
python run_recbole.py $COMMON --dual_alpha=0.18 --scae_svd_alpha=0.0 --scae_sem_mode=residual128
python run_recbole.py $COMMON --dual_alpha=0.18 --scae_svd_alpha=0.0 --scae_sem_mode=sep_blend --scae_sep_beta=0.6
python run_recbole.py $COMMON --dual_alpha=0.18 --scae_svd_alpha=0.0
