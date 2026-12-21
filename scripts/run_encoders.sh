#!/usr/bin/env bash
# Reproduce Figure 6(a)-(b): Cross-encoder generalization on Beauty & Toys (384-d to 4,096-d)
set -e

GPU_ID=${1:-0}
BASE="--gpu_id=${GPU_ID} --learning_rate=0.0005 --reg_weight=50 --hidden_size=128 --scale=0.1 --aug=False --epochs=80 --seed=212 --show_progress=False"

for ENC in sbert openai_text_embedding_ada_002 openai_text_embedding_3_large nvembv2; do
  echo "=== Beauty | encoder=${ENC} ==="
  python run_recbole.py $BASE --model=ACE_SASRec --dataset=beauty --text_encoder=${ENC}
  python run_recbole.py $BASE --model=DualSpec_SASRec --dataset=beauty --text_encoder=${ENC} --dual_alpha=0.0
  python run_recbole.py $BASE --model=DualSpec_SASRec --dataset=beauty --text_encoder=${ENC} --dual_alpha=0.18
done

echo "=== Toys | encoder=nvembv2 ==="
python run_recbole.py $BASE --model=ACE_SASRec --dataset=toys --text_encoder=nvembv2
python run_recbole.py $BASE --model=DualSpec_SASRec --dataset=toys --text_encoder=nvembv2 --dual_alpha=0.0
python run_recbole.py $BASE --model=DualSpec_SASRec --dataset=toys --text_encoder=nvembv2 --dual_alpha=0.18
