#!/usr/bin/env bash
# Reproduce Table 1: Main full-catalog results (128-d SASRec, text-embedding-3-large, seed 212)
set -e

GPU_ID=${1:-0}
COMMON="--model=DualSpec_SASRec --gpu_id=${GPU_ID} --learning_rate=0.0005 --reg_weight=50 --hidden_size=128 --scale=0.1 --aug=False --text_encoder=openai_text_embedding_3_large --epochs=80 --seed=212 --show_progress=False"

for DS in beauty toys sports; do
  echo "=== ${DS}: DualSpec-Lite (alpha=0.0) ==="
  python run_recbole.py $COMMON --dataset=${DS} --dual_alpha=0.0
  echo "=== ${DS}: DualSpec (alpha=0.18) ==="
  python run_recbole.py $COMMON --dataset=${DS} --dual_alpha=0.18
done

echo "=== yelp: DualSpec-Lite (alpha=0.0) ==="
python run_recbole.py $COMMON --dataset=yelp --dual_alpha=0.0
echo "=== yelp: DualSpec (alpha=0.04) ==="
python run_recbole.py $COMMON --dataset=yelp --dual_alpha=0.04
