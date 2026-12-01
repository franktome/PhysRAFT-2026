#!/bin/bash
# Download the baseline (public PhysRVG: Wan2.2-TI2V-5B + PhysRVG DiT + LoRA) and the SAM2 tracker, about 44 GB.
# Usage: bash env/download_models.sh [target_dir]   (default: <repo>/models; set PHYSRVG_MODELS if you put it elsewhere)
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd); DST=${1:-$REPO/models}
huggingface-cli download HappyP4nda/PhysRVG --local-dir "$DST"
ls "$DST"   # expected: dit/  lora/  sam2.1-hiera-large/  Wan2.2-TI2V-5B-Diffusers/
