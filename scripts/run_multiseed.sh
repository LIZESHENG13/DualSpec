#!/usr/bin/env bash
# Reproduce 3-seed stability across Beauty, Toys, Sports, and Yelp (seeds: 212, 42, 2024)
set -e

GPU_ID=${1:-0}
BASE="--gpu_id=${GPU_ID} --reg_weight=50 --hidden_size=128 --scale=0.1 --aug=False --text_encoder=openai_text_embedding_3_large --epochs=80 --show_progress=False"

for SEED in 212 42 2024; do
  for DS in beauty toys sports yelp; do
    ALPHA=$([ "$DS" = "yelp" ] && echo "0.04" || echo "0.18")
    ACE_LR=$([ "$DS" = "sports" ] && echo "0.0001" || echo "0.0005")
    echo "=== ${DS} | seed=${SEED} ==="
    python run_recbole.py $BASE --model=ACE_SASRec --dataset=${DS} --learning_rate=${ACE_LR} --seed=${SEED}
    python run_recbole.py $BASE --model=DualSpec_SASRec --dataset=${DS} --learning_rate=0.0005 --dual_alpha=0.0 --seed=${SEED}
    python run_recbole.py $BASE --model=DualSpec_SASRec --dataset=${DS} --learning_rate=0.0005 --dual_alpha=${ALPHA} --seed=${SEED}
  done
done
