# Physics-aware video generation on top of PhysRVG

Two ways to make [PhysRVG](https://github.com/ant-research/PhysRVG) (Wan2.2-TI2V-5B + PhysRVG DiT + LoRA) follow rigid-body
physics more closely when it continues a video: the model sees the first 5 frames and generates the next 44 (49 frames, 480x832).

| | Method | What changes | Folder |
|---|---|---|---|
| **A** | **Fine-tuning**: SFT → RAFT (2 rounds) → GRPO | the LoRA weights, trained once | [`finetune/`](finetune) |
| **B** | **Test-time**: physics-engine guidance (+ optional per-sample RL) | nothing is trained in advance; each sample is guided at inference | [`testtime/`](testtime) |

Both start from the same public PhysRVG checkpoint (the **baseline**), use the same scenes, and are scored with the same metrics.

## Results

80 held-out scenes (20 per benchmark, never used for training), 49 frames. TO_pen = mean centroid error of the two tracked
objects in pixels, with 200 px for frames where the generated object is missing (lower is better).

| | TO_pen ↓ | official TO ↓ | official IoU ↑ | IoU ↑ |
|---|---|---|---|---|
| Baseline (public PhysRVG) | 73.5 | 70.3 | 0.343 | 0.312 |
| **A. Fine-tuned (SFT → RAFT → GRPO)** | **57.4** | **52.5** | **0.384** | **0.346** |
| **B. Test-time guidance (`engine_s60`)**, 1 seed | 56.9 | 55.5 | 0.387 | 0.369 |

Baseline and A are the mean of seeds 42 / 3407 / 7; B was run with one seed (the baseline with one seed is 74.0 TO_pen). Per benchmark (TO_pen, baseline → fine-tuned): PhysBench 107.5 → 50.6, Physion++ 62.2 → 53.3,
ComPhy 71.1 → 71.9, DynSuperCLEVR 53.2 → 53.8. The gain comes from PhysBench and Physion++; ComPhy and DynSuperCLEVR do not improve.
Colour drift of the objects is slightly higher after fine-tuning (ΔE 9.1 → 11.8).

## Demo on real videos

Outputs of the interactive demo (`testtime/scripts/demo.sh`) on uploaded videos. The model sees the first 5 frames.

| Origin | | PhysRVG baseline |
|---|---|---|
| <img src="assets/demo/ex1_origin.gif" width="270"> | <img src="assets/demo/ex1_simulator.gif" width="270"><br>Simulator pseudo-video (not a model output) | <img src="assets/demo/ex1_baseline.gif" width="270"> |
| <img src="assets/demo/ex2_origin.gif" width="270"> | <img src="assets/demo/ex2_guided.gif" width="270"><br>Test-time guidance (`engine_s60`) | <img src="assets/demo/ex2_baseline.gif" width="270"> |
| <img src="assets/demo/ex3_origin.gif" width="270"> | <img src="assets/demo/ex3_guided.gif" width="270"><br>Test-time guidance (`engine_s60`) | <img src="assets/demo/ex3_baseline.gif" width="270"> |
| <img src="assets/demo/ex4_origin.gif" width="270"> | <img src="assets/demo/ex4_guided.gif" width="270"><br>Test-time guidance (`engine_s60`) | <img src="assets/demo/ex4_baseline.gif" width="270"> |

## Repository layout

```
env/                 environment setup, requirements, model download
third_party/         script + patch that turn the official PhysRVG code into the version used here
finetune/            method A
  splits/            scene lists (which benchmark file, which frames, which two objects) for train / dev / test / test20
  src/               scene building, generation + scoring, metrics, RAFT selection, LoRA mixing
  scripts/           00_build_scenes → 01_sft → 02_raft → 03_grpo, plus generate.sh / evaluate.sh
testtime/            method B
  src/               physics simulators, guided sampler, test-time RL, depth, demo
  scripts/           01_depth → 02_run, demo.sh
```

Model weights, benchmarks and everything the scripts produce are not in the repository (see `.gitignore`).

## Setup (both methods)

Tested with Python 3.10, PyTorch 2.6.0 (CUDA 12.4), A100 80 GB GPUs.

```bash
git clone https://github.com/franktome/PhysRAFT-2026.git && cd PhysRAFT-2026
bash env/setup_env.sh physrvg        # conda env + packages + official PhysRVG code with our patch (third_party/PhysRVG)
conda activate physrvg
bash env/download_models.sh          # baseline: ~44 GB into ./models (dit, lora, sam2.1-hiera-large, Wan2.2-TI2V-5B-Diffusers)
```

**Benchmarks** are not included. Download them yourself and put them under one folder:

```
$DATASETS/
├── ComPhy/target/video_XXXXX_XXXXX/*.mp4
├── DynSuperCLEVR/videos/frames/super_clevr_N/rgba_%05d.png
├── PhysBench/media/*.mp4
└── PhysionPP/testdata_v1/mass_collision_pp-copy{0,1}/<config>/*_img.mp4
```

Then rebuild our exact scenes (clips + SAM2 ground-truth masks of the two tracked objects):

```bash
DATASETS=/path/to/benchmarks bash finetune/scripts/00_build_scenes.sh
```

This reads `finetune/splits/*.jsonl` and writes `finetune/data/scenes/<scene>/` and `finetune/data/{train,dev,test,test20}.jsonl`.

| Split | Scenes | ComPhy / DynSuperCLEVR / PhysBench / Physion++ | Use |
|---|---|---|---|
| `train` | 98 | 25 / 32 / 32 / 9 | training |
| `dev` | 16 | 4 / 4 / 4 / 4 | model selection |
| `test` | 16 | 4 / 4 / 4 / 4 | intermediate evaluation |
| `test20` | 80 | 20 / 20 / 20 / 20 | final evaluation (`test` + `dev` + 48 new scenes; none overlap with `train`) |

Paths can be changed with environment variables: `PHYSRVG_MODELS` (default `./models`), `PHYSRVG_CODE`
(default `./third_party/PhysRVG`), `FINETUNE_WORK` / `TESTTIME_WORK` (where outputs go; default `./finetune`, `./testtime`).
`GPUS=0,1,2,3` selects the GPUs for the scripts that run in parallel.

### Trained weights

The final LoRA of method A (SFT → RAFT → GRPO, 1.3 GB) is on Hugging Face. It is used in place of the public PhysRVG LoRA:

```bash
huggingface-cli download franktome/PhysRVG-RAFT-LoRA --local-dir models/raft_lora
GPUS=0,1,2,3 bash finetune/scripts/evaluate.sh ours models/raft_lora test20
```

Method B trains nothing and uses the baseline weights as they are.

### Evaluate the baseline

```bash
GPUS=0,1,2,3 bash finetune/scripts/evaluate.sh public models/lora/checkpoint test20
```

This generates every scene with seeds 42 / 3407 / 7, tracks the objects with SAM2 and prints the metric table
(`finetune/eval/agg_test20_42-3407-7.json`). One scene takes about 25 s on an A100; the model needs about 40 GB.

## Method A: fine-tuning (SFT → RAFT → GRPO)

```bash
bash finetune/scripts/01_sft.sh                  # 1 GPU, ~45 min
GPUS=0,1,2,3 bash finetune/scripts/02_raft.sh    # generation uses all GPUS, training 1 GPU
GPUS=0,1,2,3 bash finetune/scripts/03_grpo.sh    # 4 GPUs, ~55 GB each
GPUS=0,1,2,3 bash finetune/scripts/evaluate.sh ours "$(ls -d finetune/ckpt/grpo-*/ckpt/checkpoint-2-0 | tail -1)" test20
```

| Stage | What it does | Main settings | Output |
|---|---|---|---|
| **1. SFT + mixing** | Imitates the ground-truth clips with a flow-matching loss that weights the object region `1 + α` (α = 5). Then keeps 70% of the change: `public + 0.7 · (SFT − public)`. | AdamW, lr 1e-5, 120 steps × 4 samples | `sweep/sft_mix` |
| **2. RAFT round 1** | The model generates 4 videos per training scene with the evaluation sampler. Reward = −TO_pen. Scenes whose best and worst video differ by less than 15 px are dropped; the best video of each remaining scene becomes an SFT target. | 40 steps, lr 1e-5 | `sweep/RAFT1/checkpoint-40` |
| **2. RAFT round 2** | Same, with 3 videos from the round-1 model plus 2 from the public model as candidates. Final = `round1 + 0.5 · (round2 − round1)`. | 30 steps, lr 1e-5 | `sweep/raft2_mix` |
| **3. GRPO** | Policy-gradient step that does not amplify weak signals: SGD instead of Adam, advantage `(R − mean) / max(std, 0.2)`, groups with reward std < 0.03 skipped. Reward has 8 terms (trajectory, velocity, mask IoU, shape, area, overlap, split, sudden change). | 2 updates, 4 scenes per update | `ckpt/grpo-*/ckpt/checkpoint-2-0` |

Notes:

- RAFT ([Dong et al., 2023](https://arxiv.org/abs/2304.06767)) is reward-ranked fine-tuning: the policy's own samples are ranked by
  the reward and the best ones are learned with the supervised loss. It gave most of the improvement (dev TO_pen 56.2 → 54.3 → 51.9).
- The GRPO stage changes the LoRA by about 0.002% and leaves the metrics unchanged within noise. Plain GRPO with Adam made the model
  worse in our runs: the gradient is tiny and noisy, and Adam turns it into full-size steps.
- The step counts and mixing weights in the scripts are the ones we selected on `dev`. To redo the selection, evaluate the
  intermediate checkpoints with `evaluate.sh <tag> <lora> dev`.
- LoRA mixing is exact: `finetune/src/lincomb_lora.py OUT c1:dir1 c2:dir2 ...` concatenates the ranks, so the mixed adapter has
  rank 64 after stage 1 and 128 after stage 2.

### Metrics

| Script | Metrics |
|---|---|
| `eval_models.py` | TO, TO_pen, IoU, coverage, velocity error (both objects, frames 6–49) |
| `official_metrics.py` | TO and IoU as defined in the official PhysRVG code (object 1 only) |
| `extra_metrics.py` | overlap error (objects merging), area error, colour difference |
| `collision_eval.py` | collision reproduction rate: a ground-truth collision is reproduced with the same type, within ±4 frames, within one object diameter |
| `collision_occurrence.py` | collision occurrence rate: the generated video contains a collision at all (does not check type, time or position; best of 3 seeds) |

## Method B: test-time physics guidance

Nothing is trained in advance. For each sample:

1. SAM2 tracks the two objects on the 5 observed frames.
2. A physics engine simulates the future from those frames only: **pymunk** (2D) for side-view scenes, **MuJoCo** (3D) on the floor
   plane estimated by Depth-Anything-3 for the others.
3. The simulated tracks are rendered as a pseudo-video and blended into the latents around the objects during the first 60% of the
   denoising steps (`engine_s60`). After that the model denoises freely.
4. Optional (`safe_rl`): a few steps of per-sample RL on the LoRA with the simulator as the reward, keeping the best candidate.

```bash
pip install -r env/requirements-testtime.txt     # pymunk, mujoco, gradio; see the file for Depth-Anything-3
DA3_CKPT=/path/to/DA3-LARGE-1.1 bash testtime/scripts/01_depth.sh           # depth + camera for the floor-plane scenes
GPUS=0,1,2,3 bash testtime/scripts/02_run.sh base,engine_s60 test20         # baseline and guided generation, 1 seed
GPUS=0,1,2,3 bash testtime/scripts/02_run.sh safe_rl test20                 # optional: + test-time RL (~50 GB, minutes per scene)
```

Outputs go to `testtime/pool/<split>/<config>/<scene>/s<seed>/` (`gen.mp4`, masks, `rec.json` with the metrics); for `test20` a
summary is written to `testtime/results/test20_<config>.json`. The scenes come from `finetune/data` (run
`finetune/scripts/00_build_scenes.sh` first). Configs are in `testtime/src/configs.py`.

Interactive demo (upload a video, choose 5 frames, click the objects):

```bash
bash testtime/scripts/demo.sh 7871 7872          # gradio UI on port 7871
```

## Code this repository builds on

- [PhysRVG](https://github.com/ant-research/PhysRVG) (Ant Group). `third_party/setup_physrvg.sh` clones the official repository at
  commit `dc5b5a5` and applies `third_party/physrvg_patch/` (new reward versions, GRPO options, mask-weighted SFT loss, and
  `train_sft_fast.py`). The official code is not redistributed here.
- [Wan2.2](https://github.com/Wan-Video/Wan2.2), [SAM 2](https://github.com/facebookresearch/sam2),
  [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [MuJoCo](https://mujoco.org), [pymunk](https://www.pymunk.org).
- Benchmarks: ComPhy, DynSuperCLEVR, PhysBench, Physion++.

## Acknowledgements

This work was supported by Institute of Information & communications Technology Planning & Evaluation (IITP) grant funded by the Korea government(MSIT) (No.RS-2021-II211381, Development of Causal AI through Video Understanding and Reinforcement Learning, and Its Applications to Real Environments).
