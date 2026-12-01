#!/bin/bash
# Depth-Anything-3 depth + camera for the 5 observed frames of every scene (needed by the MuJoCo floor-plane simulation).
# Usage: DA3_CKPT=/path/or/hf-id bash 01_depth.sh [splits...]      Out: da3/<sid>.npz
source "$(dirname "$0")/common.sh"
CUDA_VISIBLE_DEVICES=${GPUS%%,*} python $SRC/da3_scenes.py ${@:-dev test test20}
