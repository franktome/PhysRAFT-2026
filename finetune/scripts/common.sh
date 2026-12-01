# Shared settings (sourced by every script). Override by exporting the variables before calling a script.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export FINETUNE_WORK=${FINETUNE_WORK:-$REPO/finetune}          # data/, eval/, sweep/, ckpt/ are written here
export PHYSRVG_MODELS=${PHYSRVG_MODELS:-$REPO/models}          # dit/ lora/ sam2.1-hiera-large/ Wan2.2-TI2V-5B-Diffusers/
export PHYSRVG_CODE=${PHYSRVG_CODE:-$REPO/third_party/PhysRVG} # patched official code (third_party/setup_physrvg.sh)
export PYTHONPATH=$PHYSRVG_CODE TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPUS=${GPUS:-0}                                                # comma-separated GPU ids, e.g. GPUS=0,1,2,3
PUBLIC_LORA=$PHYSRVG_MODELS/lora/checkpoint                    # the baseline LoRA
SRC=$REPO/finetune/src; W=$FINETUNE_WORK
mkdir -p $W/{data,eval,sweep,ckpt,logs}; cd $W
