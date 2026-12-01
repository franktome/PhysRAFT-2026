#!/bin/bash
# Full evaluation of one LoRA on a split: generation (generate.sh) + summary + official PhysRVG metrics + extra metrics + seed average.
# Usage: bash evaluate.sh <tag> <lora_dir> <split> ["<seeds>"]     baseline:  bash evaluate.sh public $PHYSRVG_MODELS/lora/checkpoint test20
source "$(dirname "$0")/common.sh"; TAG=$1; LORA=$2; SPLIT=$3; SEEDS=${4:-"42 3407 7"}
bash $REPO/finetune/scripts/generate.sh $TAG $LORA $SPLIT "$SEEDS"
for sd in $SEEDS; do
  python $SRC/resum.py $SPLIT $sd $TAG $LORA
  python $SRC/official_metrics.py eval/${SPLIT}_seed$sd > /dev/null
  python $SRC/extra_metrics.py eval/${SPLIT}_seed$sd $TAG > /dev/null
done
python $SRC/agg.py $SPLIT $(echo $SEEDS | tr ' ' ',')        # prints the table, writes eval/agg_<split>_<seeds>.json
