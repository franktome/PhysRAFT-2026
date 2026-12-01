#!/bin/bash
# Stage 2 - RAFT (reward-ranked fine-tuning), two rounds. Each round:
#   generate N videos per train scene with the evaluation sampler -> reward = -TO_pen (both objects, missing = 200 px)
#   -> keep scenes whose worst-best gap >= 15 px -> SFT on the best video of each kept scene, starting from the current model.
# Round 1: 4 candidates from the stage-1 model (seeds 101-104); SFT 40 steps.
# Round 2: 3 candidates from the round-1 model (seeds 221-223) + 2 from the public model (seeds 301-302); SFT 30 steps;
#          final = round1 + 0.5 * (round2 - round1).
source "$(dirname "$0")/common.sh"; S=$REPO/finetune/scripts; G0=${GPUS%%,*}
sft() { CUDA_VISIBLE_DEVICES=$G0 python $PHYSRVG_CODE/fastvideo/train_sft_fast.py --data $W/data/$1.jsonl --out $W/sweep/$2 --lr 1e-5 --alpha 5 --steps $3 --accum 4 --save_steps $3 --init $4; }
# ---- round 1
bash $S/generate.sh cand_r1 $W/sweep/sft_mix train "101 102 103 104"
python $SRC/build_raft.py raft1 'eval/train_seed*/cand_r1' 15
sft raft1 RAFT1 40 $W/sweep/sft_mix
R1=$W/sweep/RAFT1/checkpoint-40
# ---- round 2
bash $S/generate.sh cand_r2 $R1 train "221 222 223"
bash $S/generate.sh cand_pub $PUBLIC_LORA train "301 302"
python $SRC/build_raft.py raft2 'eval/train_seed*/cand_r2|eval/train_seed*/cand_pub' 15
sft raft2 RAFT2 30 $R1
python $SRC/lincomb_lora.py $W/sweep/raft2_mix 0.5:$R1 0.5:$W/sweep/RAFT2/checkpoint-30
echo "stage 2 done -> $W/sweep/raft2_mix   (round 1: $R1)"
