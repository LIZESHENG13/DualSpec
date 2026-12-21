#!/usr/bin/env bash
# Reproduce Table 3: Cross-backbone generalization (GRU4Rec and BERT4Rec on Beauty and Yelp)
set -e

GPU_ID=${1:-0}
BASE="--gpu_id=${GPU_ID} --learning_rate=0.0005 --reg_weight=50 --hidden_size=128 --scale=0.1 --aug=False --text_encoder=openai_text_embedding_3_large --epochs=80 --seed=212 --show_progress=False"

for DS in beauty yelp; do
  ALPHA=$([ "$DS" = "yelp" ] && echo "0.04" || echo "0.18")
  echo "=== GRU4Rec on ${DS} ==="
  python run_recbole.py $BASE --model=DualSpec_GRU4Rec --dataset=${DS} --embedding_size=128 --dual_alpha=0.0
  python run_recbole.py $BASE --model=DualSpec_GRU4Rec --dataset=${DS} --embedding_size=128 --dual_alpha=${ALPHA}

  echo "=== BERT4Rec on ${DS} ==="
  python run_recbole.py $BASE --model=DualSpec_BERT4Rec --dataset=${DS} --dual_alpha=0.0
  python run_recbole.py $BASE --model=DualSpec_BERT4Rec --dataset=${DS} --dual_alpha=${ALPHA}
done
