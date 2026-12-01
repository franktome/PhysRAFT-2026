#!/bin/bash
# Rebuild all scenes (clips + SAM2 ground-truth masks) from the benchmarks. Usage: DATASETS=/path/to/benchmarks bash 00_build_scenes.sh
source "$(dirname "$0")/common.sh"; : ${DATASETS:?set DATASETS to the folder holding ComPhy/ DynSuperCLEVR/ PhysBench/ PhysionPP/}
CUDA_VISIBLE_DEVICES=${GPUS%%,*} python $SRC/build_scenes.py train dev test test20
