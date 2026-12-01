#!/bin/bash
# Interactive demo: upload a video, pick 5 input frames, click the objects -> engine_s60 next to the PhysRVG baseline.
# Usage: bash demo.sh [UI_PORT] [SERVER_PORT]      (inference server on 127.0.0.1, gradio UI on 0.0.0.0; optional login: "user pass" in testtime/.app_auth)
source "$(dirname "$0")/common.sh"; UI=${1:-7871}; SRV=${2:-7872}; mkdir -p viz/gradio_tmp
CUDA_VISIBLE_DEVICES=${GPUS%%,*} python -u $SRC/demo_server.py --port $SRV > logs/demo_server.log 2>&1 &
GRADIO_TEMP_DIR=$W/viz/gradio_tmp python -u $SRC/demo_app.py --port $UI --host 0.0.0.0 --server http://127.0.0.1:$SRV > logs/demo_app.log 2>&1 &
echo "UI: http://<host>:$UI   (logs in $W/logs)"; wait
