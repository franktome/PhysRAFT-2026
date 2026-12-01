#!/bin/bash
# Run one or more configs on a split, one worker per GPU (workers share the job list through atomic claims; finished samples are skipped).
# Usage: GPUS=0,1,2,3 bash 02_run.sh <cfgs> <split> [seeds]     e.g.  bash 02_run.sh base,engine_s60 test20 0
#   base = public PhysRVG, engine_s60 = physics-engine guidance (~40 GB), safe_rl = + anchored test-time RL (~50 GB, several minutes per scene)
# Out: pool/<split>/<cfg>/<sid>/s<seed>/{gen.mp4, gen_mask_1.mp4, gen_mask_2.mp4, rec.json}
source "$(dirname "$0")/common.sh"; CFGS=$1; SPLIT=$2; SEEDS=${3:-0}
for g in $(echo $GPUS | tr ',' ' '); do
  CUDA_VISIBLE_DEVICES=$g python -u $SRC/gen_pool.py --split $SPLIT --cfgs $CFGS --seeds $SEEDS >> logs/worker_${SPLIT}_gpu$g.log 2>&1 &
done; wait
[ "$SPLIT" = test20 ] && for c in $(echo $CFGS | tr ',' ' '); do python $SRC/test20_metrics.py $c; done
