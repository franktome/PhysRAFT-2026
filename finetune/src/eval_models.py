"""Evaluate one model (public PhysRVG DiT + a LoRA dir) on a fixed scene list (dev or test).
Generation = official inference settings (bf16 pipeline, 16 steps, guidance_scale=5 with do_cfg=False, official negative prompt,
480x832, 49 frames, input = the scene clip's real first 5 frames via WanV2V5BInferDataset(start_max=1)), seed fixed per call.
Masks for generated videos: same SAM2 helper as the reward, prompted with the GT frame-0 centroid of each supervised object.
Metrics over future frames t = 5..48 (both supervised objects, averaged):
  TO            : mean centroid L2 (px) over frames where GT is visible AND the generated object is detected (paper-style trajectory offset)
  TO_penalized  : same but generated-missing frames count 200 px; denominator = GT-visible frames (fixed per scene)
  IoU           : mean mask IoU over GT-visible frames (missing -> 0)
  coverage      : fraction of GT-visible future frames where the generated object is detected
  vel_err       : mean |v_gen - v_gt| (px/s) of 2-frame displacement vectors after 3-frame smoothing (aux; same as the reward term)
Usage: CUDA_VISIBLE_DEVICES=g python eval_models.py --tag name --lora DIR --split dev [--seed 42]"""
import argparse, json, os, sys, time, math
E = os.environ.get('FINETUNE_WORK') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.environ.get('PHYSRVG_CODE', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'third_party', 'PhysRVG')))
import numpy as np, torch, imageio
from accelerate.utils import set_seed
from diffusers import AutoencoderKLWan
from diffusers.utils import export_to_video
from peft import PeftModel
from safetensors.torch import load_file
from fastvideo.dataset.latent_rl_datasets import WanV2V5BInferDataset
from fastvideo.models.wan_v2v.pipeline_wan_v2v import WanImageToVideoPipeline
from fastvideo.models.wan_v2v.model_wan_v2v import WanTransformer3DModel
from fastvideo.reward.reward import export_mask_from_mp4, get_trajectory_from_mask, velocity_error, MISSING_PENALTY_PX
from transformers import Sam2VideoModel, Sam2VideoProcessor
NEG = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
M = os.environ.get('PHYSRVG_MODELS', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'models'))
ap = argparse.ArgumentParser(); ap.add_argument('--tag', required=True); ap.add_argument('--lora', required=True); ap.add_argument('--split', required=True)
ap.add_argument('--seed', type=int, default=42); ap.add_argument('--only', default=None); a = ap.parse_args()
dev = torch.device('cuda:0')
scenes = [json.loads(l) for l in open(f'{E}/data/{a.split}.jsonl')]
if a.only: scenes = [s for s in scenes if s['sid'] in a.only.split(',')]
out = f'{E}/eval/{a.split}_seed{a.seed}/{a.tag}'; os.makedirs(out, exist_ok=True)
t0 = time.time()
vae = AutoencoderKLWan.from_pretrained(f'{M}/Wan2.2-TI2V-5B-Diffusers', subfolder='vae', torch_dtype=torch.float32)
tr = WanTransformer3DModel.from_pretrained(f'{M}/Wan2.2-TI2V-5B-Diffusers', subfolder='transformer', torch_dtype=torch.bfloat16)
pipe = WanImageToVideoPipeline.from_pretrained(f'{M}/Wan2.2-TI2V-5B-Diffusers', transformer=tr, vae=vae, torch_dtype=torch.bfloat16)
r = pipe.transformer.load_state_dict(load_file(f'{M}/dit/diffusion_pytorch_model.safetensors')); assert not r.missing_keys and not r.unexpected_keys
pipe.transformer = PeftModel.from_pretrained(pipe.transformer, a.lora); pipe.transformer.set_adapter('default'); pipe.to(dev)
sam = Sam2VideoModel.from_pretrained(f'{M}/sam2.1-hiera-large').to(dev, dtype=torch.bfloat16); proc = Sam2VideoProcessor.from_pretrained(f'{M}/sam2.1-hiera-large')
load_s = time.time() - t0
def masks(path):
    return np.stack([np.asarray(f)[..., 0] > 127 for f in imageio.get_reader(path)])
def metrics(gt_tr, s_tr, gt_m, s_m, fps):
    d, dp, iou, cov, nv = [], [], [], 0, 0
    for t in range(5, 49):
        g, s = gt_tr[t], s_tr[t]
        if g[0] == -1: continue
        nv += 1; inter = (gt_m[t] & s_m[t]).sum(); uni = (gt_m[t] | s_m[t]).sum(); iou.append(inter / uni if uni else 0.0)
        if s[0] == -1: dp.append(MISSING_PENALTY_PX); continue
        e = math.hypot(s[0] - g[0], s[1] - g[1]); d.append(e); dp.append(e); cov += 1
    v, _ = velocity_error(gt_tr, s_tr, fps)
    return dict(TO=float(np.mean(d)) if d else None, TO_penalized=float(np.mean(dp)) if dp else None, IoU=float(np.mean(iou)) if iou else None,
                coverage=cov / nv if nv else None, vel_err=v, n_gt_visible=nv)
rows = []; gen_times = []
for s in scenes:
    sd = f"{out}/{s['sid']}"; os.makedirs(sd, exist_ok=True); mf = f'{sd}/metrics.json'
    if os.path.exists(mf): rows.append(json.load(open(mf))); continue
    ds = WanV2V5BInferDataset(video_path=s['path'], height=480, width=832, num_frames=5, start_max=1)
    set_seed(a.seed); text, video, _ = ds[0]
    torch.cuda.synchronize(); t1 = time.time()
    with torch.no_grad():
        fr = pipe(video=video, device=dev, prompt=text, negative_prompt=NEG, height=480, width=832, num_frames=49, num_inference_steps=16, guidance_scale=5, do_cfg=False)[0][0]
    torch.cuda.synchronize(); g_s = time.time() - t1; gen_times.append(g_s)
    assert fr.shape[0] == 49
    export_to_video(fr, f'{sd}/gen.mp4', fps=s['fps'])
    t2 = time.time(); per = []
    for j in (1, 2):
        gt_mask_path = os.path.join(os.path.dirname(s['path']), f'mask_object_{j}.mp4'); gt_tr = get_trajectory_from_mask(gt_mask_path)
        export_mask_from_mp4(sam, proc, f'{sd}/gen.mp4', gt_tr[0], f'{sd}/gen_mask_{j}.mp4', dev)
        s_tr = get_trajectory_from_mask(f'{sd}/gen_mask_{j}.mp4')
        per.append(metrics(gt_tr, s_tr, masks(gt_mask_path), masks(f'{sd}/gen_mask_{j}.mp4'), s['fps']))
    agg = {k: (float(np.mean([p[k] for p in per if p[k] is not None])) if any(p[k] is not None for p in per) else None) for k in ['TO', 'TO_penalized', 'IoU', 'coverage', 'vel_err']}
    rec = dict(sid=s['sid'], dataset=s['dataset'], tag=a.tag, lora=a.lora, seed=a.seed, gen_s=round(g_s, 1), sam_s=round(time.time() - t2, 1), per_object=per, **agg)
    json.dump(rec, open(mf, 'w'), indent=1); rows.append(rec)
    print(json.dumps({k: rec[k] for k in ['sid', 'TO', 'TO_penalized', 'IoU', 'coverage', 'vel_err', 'gen_s', 'sam_s']}), flush=True)
summ = {}
for dname in sorted(set(r['dataset'] for r in rows)):
    R = [r for r in rows if r['dataset'] == dname]
    summ[dname] = {k: float(np.mean([r[k] for r in R if r[k] is not None])) if any(r[k] is not None for r in R) else None for k in ['TO', 'TO_penalized', 'IoU', 'coverage', 'vel_err']}
    summ[dname]['n'] = len(R); summ[dname]['n_TO_defined'] = sum(r['TO'] is not None for r in R)
summ['macro'] = {k: float(np.mean([summ[d][k] for d in summ if summ[d][k] is not None])) for k in ['TO', 'TO_penalized', 'IoU', 'coverage', 'vel_err']}
json.dump(dict(tag=a.tag, lora=a.lora, split=a.split, seed=a.seed, n=len(rows), load_s=round(load_s, 1), total_s=round(time.time() - t0, 1), summary=summ), open(f'{out}/summary.json', 'w'), indent=1)
print('SUMMARY', json.dumps(summ['macro']), 'total_s', round(time.time() - t0, 1))
