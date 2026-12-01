#!/bin/bash
# One-time setup: conda env + packages + patched PhysRVG code. Usage: bash env/setup_env.sh [env_name]
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd); NAME=${1:-physrvg}
conda create -y -n $NAME python=3.10
PIP="conda run -n $NAME pip"
$PIP install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
$PIP install -r $REPO/env/requirements.txt
bash $REPO/third_party/setup_physrvg.sh
echo "done. Next: conda activate $NAME && bash env/download_models.sh"
echo "(test-time method only) pip install -r env/requirements-testtime.txt"
