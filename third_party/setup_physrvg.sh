#!/bin/bash
# Fetch the official PhysRVG code at the commit we built on and apply our changes.
#   patch   : reward.py (verifiable rewards v2-v6, velocity / shape / collision terms), train_wan_rl.py (reward versions, SGD option,
#             advantage floor, balanced sampler, checkpoint steps), pipeline_wan_v2v.py (object-mask-weighted SFT loss)
#   new file: fastvideo/train_sft_fast.py (single-GPU mask-weighted SFT used for the SFT and RAFT stages)
set -e
HERE=$(cd "$(dirname "$0")" && pwd); DST=$HERE/PhysRVG; COMMIT=dc5b5a5fc2721dd2ede5b1ea597e01f87db80041
if [ ! -d "$DST/.git" ]; then git clone https://github.com/ant-research/PhysRVG.git "$DST"; fi
cd "$DST"; git checkout -q $COMMIT
git apply --check "$HERE/physrvg_patch/physrvg_dc5b5a5.patch" 2>/dev/null && git apply "$HERE/physrvg_patch/physrvg_dc5b5a5.patch" || echo "patch already applied (or the tree was modified) - skipping"
cp "$HERE/physrvg_patch/train_sft_fast.py" fastvideo/train_sft_fast.py
echo "PhysRVG ready at $DST"
