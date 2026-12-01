#!/bin/bash
# Generate + track + score every scene of a split with one LoRA, scenes sharded over $GPUS, one seed after another.
# Usage: bash generate.sh <tag> <lora_dir> <split> "<seeds>"      e.g.  GPUS=0,1,2,3 bash generate.sh public $PUBLIC_LORA test20 "42 3407 7"
# Out: eval/<split>_seed<seed>/<tag>/<sid>/{gen.mp4, gen_mask_1.mp4, gen_mask_2.mp4, metrics.json}
source "$(dirname "$0")/common.sh"; TAG=$1; LORA=$2; SPLIT=$3; SEEDS=$4
IFS=',' read -ra G <<< "$GPUS"; N=${#G[@]}
for i in "${!G[@]}"; do
  ONLY=$(python - <<PY
import json; s=[json.loads(l)['sid'] for l in open('data/$SPLIT.jsonl')]; print(','.join(s[$i::$N]))
PY
)
  [ -z "$ONLY" ] && continue
  ( for sd in $SEEDS; do CUDA_VISIBLE_DEVICES=${G[$i]} python $SRC/eval_models.py --tag $TAG --lora $LORA --split $SPLIT --seed $sd --only $ONLY >> logs/gen_${TAG}_${SPLIT}_gpu${G[$i]}.log 2>&1; done ) &
done; wait
echo "generated: $TAG $SPLIT seeds $SEEDS"
