#!/bin/bash
# Stage 1 - SFT + weight mixing.
#   SFT : object-mask-weighted flow-matching imitation of the ground-truth clips (98 scenes), from the public LoRA.
#         lr 1e-5, alpha 5, 120 steps x 4 samples, 1 GPU (~40 GB, ~45 min on an A100).
#   mix : LoRA = public + 0.7 * (SFT - public)   (w chosen on dev among 0.3 / 0.5 / 0.7 / 1.0)
source "$(dirname "$0")/common.sh"
CUDA_VISIBLE_DEVICES=${GPUS%%,*} python $PHYSRVG_CODE/fastvideo/train_sft_fast.py --data $W/data/train.jsonl --out $W/sweep/SFT \
  --lr 1e-5 --alpha 5 --steps 120 --accum 4 --save_steps 40,80,120
python $SRC/lincomb_lora.py $W/sweep/sft_mix 0.3:$PUBLIC_LORA 0.7:$W/sweep/SFT/checkpoint-120
echo "stage 1 done -> $W/sweep/sft_mix"
