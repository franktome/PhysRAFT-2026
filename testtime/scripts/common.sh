# Shared settings for the test-time method (sourced by every script).
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export TESTTIME_WORK=${TESTTIME_WORK:-$REPO/testtime}           # pool/, da3/, results/ are written here
export PHYSRVG_MODELS=${PHYSRVG_MODELS:-$REPO/models}
export PHYSRVG_CODE=${PHYSRVG_CODE:-$REPO/third_party/PhysRVG}
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPUS=${GPUS:-0}; SRC=$REPO/testtime/src; W=$TESTTIME_WORK
mkdir -p $W/{pool,da3,results,logs}
# scenes and split lists are shared with the fine-tuning method (finetune/scripts/00_build_scenes.sh)
[ -e $W/data ] || ln -s ${FINETUNE_WORK:-$REPO/finetune}/data $W/data
cd $W
