"""Fast object-mask-weighted imitation (MDcycle mimicry loss only, no rollouts) on top of the public PhysRVG (DiT + LoRA, LoRA trainable).
Single GPU, no FSDP. One optimizer step = `accum` samples, cycling datasets in balanced order. Saves LoRA at --save_steps.
Usage: CUDA_VISIBLE_DEVICES=g python train_sft_fast.py --data train.jsonl --out DIR --lr 1e-5 --alpha 2 --steps 40 --save_steps 20,40"""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, imageio
from PIL import Image
from accelerate.utils import set_seed
from diffusers import AutoencoderKLWan
from peft import PeftModel
from safetensors.torch import load_file
from fastvideo.models.wan_v2v.pipeline_wan_v2v import WanImageToVideoPipeline
from fastvideo.models.wan_v2v.model_wan_v2v import WanTransformer3DModel
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_wan_rl import mask_latent_weight
M = os.environ.get('PHYSRVG_MODELS', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), 'models'))
ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True); ap.add_argument('--lr', type=float, default=1e-5)
ap.add_argument('--alpha', type=float, default=2.0); ap.add_argument('--steps', type=int, default=40); ap.add_argument('--accum', type=int, default=4); ap.add_argument('--save_steps', default='20,40')
ap.add_argument('--seed', type=int, default=42); ap.add_argument('--init', default=None); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); set_seed(a.seed); dev = torch.device('cuda:0'); log = open(f'{a.out}/steps.jsonl', 'a')
json.dump(vars(a), open(f'{a.out}/config.json', 'w'), indent=1)
t0 = time.time()
vae = AutoencoderKLWan.from_pretrained(f'{M}/Wan2.2-TI2V-5B-Diffusers', subfolder='vae', torch_dtype=torch.float32)
tr = WanTransformer3DModel.from_pretrained(f'{M}/Wan2.2-TI2V-5B-Diffusers', subfolder='transformer', torch_dtype=torch.float32)
pipe = WanImageToVideoPipeline.from_pretrained(f'{M}/Wan2.2-TI2V-5B-Diffusers', transformer=tr, vae=vae, torch_dtype=torch.float32)
pipe.text_encoder.to(torch.bfloat16); pipe.vae.to(dev); pipe.text_encoder.to(dev)
r = pipe.transformer.load_state_dict(load_file(f'{M}/dit/diffusion_pytorch_model.safetensors')); assert not r.missing_keys
pipe.transformer.enable_gradient_checkpointing()
pipe.transformer = PeftModel.from_pretrained(pipe.transformer, a.init or f'{M}/lora/checkpoint', is_trainable=True); pipe.transformer.set_adapter('default')
pipe.transformer.to(dev); pipe.transformer.train()
params = [p for p in pipe.transformer.parameters() if p.requires_grad]
assert sum(p.numel() for p in params) % 80609280 == 0, sum(p.numel() for p in params)
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=1e-4, eps=1e-8)
rows = [json.loads(l) for l in open(a.data)]; by = {}
for r_ in rows: by.setdefault(r_['dataset'], []).append(r_)
dsets = sorted(by); rng = random.Random(a.seed); perm = {d: rng.sample(by[d], len(by[d])) for d in dsets}; ptr = {d: 0 for d in dsets}
def nxt(d):
    if ptr[d] >= len(perm[d]): perm[d] = rng.sample(by[d], len(by[d])); ptr[d] = 0
    ptr[d] += 1; return perm[d][ptr[d] - 1]
def load(r_):
    d = os.path.dirname(r_['path'])
    v = [Image.fromarray(np.asarray(f)) for f in imageio.get_reader(r_['path'])]
    m1 = [Image.fromarray(np.asarray(f)) for f in imageio.get_reader(f'{d}/mask_object_1.mp4')]; m2 = [Image.fromarray(np.asarray(f)) for f in imageio.get_reader(f'{d}/mask_object_2.mp4')]
    return v[:49], m1[:49], m2[:49]
def save(step):
    d = f'{a.out}/checkpoint-{step}'; pipe.transformer.save_pretrained(d); return d
print(f'loaded in {time.time()-t0:.1f}s', flush=True)
save_steps = set(int(x) for x in a.save_steps.split(','))
if 0 in save_steps: save(0)
k = 0
for step in range(1, a.steps + 1):
    torch.cuda.synchronize(); ts = time.time(); losses = []; scenes = []
    opt.zero_grad(set_to_none=True)
    for j in range(a.accum):
        r_ = nxt(dsets[k % len(dsets)]); k += 1; v, m1, m2 = load(r_)
        pipe._sft_loss_weight = mask_latent_weight(m1, m2, a.alpha, pipe.vae_scale_factor_temporal, pipe.vae_scale_factor_spatial) if a.alpha > 0 else None
        pipe.scheduler.set_timesteps(1000, dev); tid = torch.randint(0, 1000, (1,)); t = pipe.scheduler.timesteps[tid].to(dev)
        loss = pipe.forward_loss(video=v, timestep=t, device=dev, prompt=r_['caption'], height=480, width=832, num_frames=49)
        (loss / a.accum).backward(); losses.append(float(loss)); scenes.append(r_['sid'])
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    torch.cuda.synchronize(); dt = time.time() - ts
    log.write(json.dumps(dict(step=step, loss=float(np.mean(losses)), losses=losses, grad_norm=float(gn), step_s=round(dt, 2), scenes=scenes, peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20))) + '\n'); log.flush()
    if step in save_steps: save(step)
print('done', time.time() - t0, flush=True)
