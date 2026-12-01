#!/bin/bash
# Stage 3 - GRPO without signal amplification, from the RAFT model. 4 GPUs = 4 scenes per update (one per benchmark), 2 updates.
#   reward v6 : trajectory + velocity + mask IoU + shape / area / overlap / split / sudden-change terms
#   no amplification : SGD (update proportional to the gradient), advantage = (R - mean) / max(std, 0.2), groups with std < 0.03 skipped
# Needs ~55 GB per GPU. Usage: GPUS=0,1,2,3 bash 03_grpo.sh [init_lora]     Out: ckpt/grpo-<date>/ckpt/checkpoint-2-0
source "$(dirname "$0")/common.sh"; INIT=${1:-$W/sweep/raft2_mix}; M=$PHYSRVG_MODELS; NP=$(echo $GPUS | tr ',' '\n' | wc -l)
cd $PHYSRVG_CODE
CUDA_VISIBLE_DEVICES=$GPUS torchrun --nnodes=1 --nproc_per_node=$NP --master_port=${PORT:-29671} fastvideo/train_wan_rl.py \
  --reward_type position --reward_version 6 --vel_lambda 0 --optim sgd --adv_std_floor 0.2 --adv_min_std 0.03 --text_encoder_bf16 \
  --reward_model_path $M/sam2.1-hiera-large --model_id $M/Wan2.2-TI2V-5B-Diffusers \
  --resume_from_checkpoint $M/dit/diffusion_pytorch_model.safetensors --resume_from_lora_checkpoint $INIT \
  --data_json_path $W/data/train.jsonl --data_repeat 1 --exp_name grpo --output_dir $W/ckpt --seed 42 --sampler_seed 42 \
  --guidance_scale 5 --fps 15 --train_batch_size 1 --timestep_fraction 1.0 --gradient_checkpointing --learning_rate 20 \
  --weight_decay 0.0001 --lr_warmup_steps 0 --dataloader_num_workers 2 --train_epoch 1 --max_train_steps 2 --ckpt_steps 1,2 \
  --max_grad_norm 1.0 --height 480 --width 832 --num_frames 49 --eta 1.0 --num_generations 4 --sampling_steps 8 --bestofn 4 \
  --collision_loss_weight --gradient_accumulation_steps 4 --start_max 1 --use_lora --checkpointing_steps 100000 --checkpoints_total_limit 100
echo "stage 3 done -> $(ls -d $W/ckpt/grpo-*/ckpt/checkpoint-2-0 | tail -1)"
