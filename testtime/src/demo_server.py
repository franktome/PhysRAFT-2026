"""Inference backend for the interactive demo (demo_app.py): PhysRVG (public DiT + LoRA) + physics-engine guidance (= engine_s60).
Loads the models once and serves a small JSON API on localhost; GPU work runs one job at a time in a worker thread.
A job directory holds frames5.npz (uint8 (5,480,832,3), the 5 conditioning frames) and optionally gt.npz (later real frames).
  POST /segment {job, points}            SAM2 masks of the clicked objects on the 5 frames -> masks.npz, masks.png
  POST /run     {job, points, fps, regime, mu, stop, steps, seed, prompt, baseline}  -> queued; writes status.json and the outputs
  POST /status  {job}                     -> status.json
Outputs: ours.mp4, baseline.mp4 (official sampler, no guidance), pseudo.mp4 (simulated tracks rendered from frame 4), tracks.png,
compare.mp4 (GT | baseline | ours), info.json.
Usage: CUDA_VISIBLE_DEVICES=<uuid> env/simvenv/bin/python code/demo_server.py [--port 7872]"""
import argparse, json, os, sys, time, threading, queue, traceback, types
E = os.environ.get('TESTTIME_WORK') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.environ.get('PHYSRVG_CODE', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'third_party', 'PhysRVG'))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np, torch, imageio, cv2
from PIL import Image
from accelerate.utils import set_seed
from diffusers import AutoencoderKLWan
from peft import PeftModel
from safetensors.torch import load_file
from fastvideo.models.wan_v2v.pipeline_wan_v2v import WanImageToVideoPipeline
from fastvideo.models.wan_v2v.model_wan_v2v import WanTransformer3DModel
from transformers import Sam2VideoModel, Sam2VideoProcessor
from configs import NEG
import kfguide, sim2d, physim
M = os.environ.get('PHYSRVG_MODELS', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'models'))
DA3_CK = os.environ.get('DA3_CKPT', 'depth-anything/DA3-LARGE-1.1')   # local checkpoint dir or Hugging Face id
H_GUIDE = 44                       # guided horizon (frames 5..48), as in engine_s60
COLORS = [(255, 80, 80), (80, 160, 255), (90, 220, 120), (255, 200, 60)]
dev = torch.device('cuda:0'); GPU = threading.Lock(); SAM = threading.Lock(); JOBS = queue.Queue(); MODELS = {}  # SAM: mask preview need not wait for a running generation

def load_models():
    t0 = time.time()
    vae = AutoencoderKLWan.from_pretrained(f'{M}/Wan2.2-TI2V-5B-Diffusers', subfolder='vae', torch_dtype=torch.float32)
    tr = WanTransformer3DModel.from_pretrained(f'{M}/Wan2.2-TI2V-5B-Diffusers', subfolder='transformer', torch_dtype=torch.bfloat16)
    pipe = WanImageToVideoPipeline.from_pretrained(f'{M}/Wan2.2-TI2V-5B-Diffusers', transformer=tr, vae=vae, torch_dtype=torch.bfloat16)
    r = pipe.transformer.load_state_dict(load_file(f'{M}/dit/diffusion_pytorch_model.safetensors')); assert not r.missing_keys and not r.unexpected_keys
    pipe.transformer = PeftModel.from_pretrained(pipe.transformer, f'{M}/lora/checkpoint'); pipe.transformer.set_adapter('default'); pipe.to(dev)
    MODELS['pipe'] = pipe
    MODELS['sam'] = Sam2VideoModel.from_pretrained(f'{M}/sam2.1-hiera-large').to(dev, dtype=torch.bfloat16)
    MODELS['proc'] = Sam2VideoProcessor.from_pretrained(f'{M}/sam2.1-hiera-large')
    print(f'models loaded in {time.time() - t0:.0f}s', flush=True)

def da3_depth(frames5):
    """Depth-Anything-3 on the 5 frames (as da3_scenes.py): depth (5,480,832) and K at 832x480. Loaded on first use (floor scenes only)."""
    if 'da3' not in MODELS:
        ex = types.ModuleType('depth_anything_3.utils.export'); ex.export = lambda *a, **k: None; sys.modules['depth_anything_3.utils.export'] = ex
        from depth_anything_3.api import DepthAnything3
        MODELS['da3'] = DepthAnything3.from_pretrained(DA3_CK).to(dev).eval()
    with torch.inference_mode():
        pred = MODELS['da3'].inference([np.asarray(f) for f in frames5], process_res=504)
    d = np.asarray(pred.depth, np.float32); h, w = d.shape[1:]
    K = np.asarray(pred.intrinsics, np.float64)[0].copy(); K[0] *= 832 / w; K[1] *= 480 / h
    return dict(depth=np.stack([cv2.resize(x, (832, 480), interpolation=cv2.INTER_LINEAR) for x in d]), K=K)

def write_mp4(frames, path, fps):
    """H.264 yuv420p (plays in browsers); frames uint8 or float in [0,1]"""
    wr = imageio.get_writer(path, fps=max(1, round(fps)), codec='libx264', quality=7, pixelformat='yuv420p', macro_block_size=16, ffmpeg_params=['-movflags', '+faststart'])
    for f in frames:
        f = np.asarray(f); wr.append_data(f if f.dtype == np.uint8 else (np.clip(f, 0, 1) * 255).astype(np.uint8))
    wr.close()

def to_u8(frames): return [f if f.dtype == np.uint8 else (np.clip(f, 0, 1) * 255).astype(np.uint8) for f in map(np.asarray, frames)]

def masks_for(job, points):
    frames = np.load(f'{job}/frames5.npz')['frames']; video = [Image.fromarray(f) for f in frames]
    with SAM: om = [kfguide.observed_masks(MODELS['sam'], MODELS['proc'], video, [int(p[0]), int(p[1])], dev) for p in points]
    np.savez_compressed(f'{job}/masks.npz', masks=np.stack(om))
    tiles = []
    for t in range(5):
        im = frames[t].astype(np.float32)
        for k, m in enumerate(om): im[m[t]] = 0.45 * im[m[t]] + 0.55 * np.array(COLORS[k % 4])
        im = im.astype(np.uint8)
        for k, p in enumerate(points): cv2.circle(im, (int(p[0]), int(p[1])), 7, (255, 255, 255), -1); cv2.circle(im, (int(p[0]), int(p[1])), 5, COLORS[k % 4], -1)
        cv2.putText(im, f'input {t}', (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA); tiles.append(cv2.resize(im, (416, 240)))
    tiles.append(np.zeros_like(tiles[0]))
    sheet = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0)
    imageio.imwrite(f'{job}/masks.png', sheet)
    return om, frames, video

def tracks_image(frame4, om, tracks, preds):
    im = frame4.copy()
    for k, (m, tr) in enumerate(zip(om, tracks)):
        c = COLORS[k % 4]
        cnt, _ = cv2.findContours(m[-1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cnt, -1, c, 2)
        if tr is None: continue
        tr = np.asarray(tr, float)
        obs = tr[:5].astype(int); fut = tr[4:].astype(int)
        cv2.polylines(im, [fut.reshape(-1, 1, 2)], False, c, 2, cv2.LINE_AA)
        for p in obs: cv2.circle(im, tuple(p), 4, (255, 255, 255), -1)
        cv2.circle(im, tuple(fut[-1]), 6, c, -1)
        if preds[k] is None: cv2.putText(im, 'static', tuple(obs[-1] + [8, -8]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2, cv2.LINE_AA)
    return im

def run_job(job, a):
    st = dict(state='running', step='SAM2 물체 마스크', t0=time.time()); json.dump(st, open(f'{job}/status.json', 'w'))
    def step(s): st['step'] = s; json.dump(st, open(f'{job}/status.json', 'w')); print(job, s, flush=True)
    pipe = MODELS['pipe']; fps = float(a['fps']); regime = a['regime']; T = {}
    t = time.time(); om, frames, video = masks_for(job, a['points']); T['sam2'] = time.time() - t
    fr5 = list(frames); info = {}
    t = time.time()
    if regime == 'agents':
        step('칼만 운동 시뮬레이션'); tr, extras, info = sim2d.simulate(fr5, om, gravity=False, e_pair=0.0)
    elif regime == 'floor':
        step('DA3 깊이 추정'); da3 = da3_depth(video); T['da3'] = time.time() - t; t = time.time()
        step('MuJoCo 3D 시뮬레이션'); tr, extras, info = physim.simulate(fr5, om, fps, 'floor', da3, mu_fixed=float(a['mu']))
    else:
        step('pymunk 2D 시뮬레이션'); tr, extras, info = physim.simulate(fr5, om, fps, 'side', None)
    T['sim'] = time.time() - t
    keep = lambda x: x is not None and np.abs(np.asarray(x)[5:5 + H_GUIDE] - np.asarray(x)[4]).max() > 3
    preds = [np.asarray(x)[5:5 + H_GUIDE] if keep(x) else None for x in tr]
    gom = list(om) + [np.repeat(m[None], 5, 0) for m, _ in extras]; gpreds = preds + [np.asarray(x)[5:5 + H_GUIDE] if keep(x) else None for _, x in extras]
    imageio.imwrite(f'{job}/tracks.png', tracks_image(frames[4], om, tr, preds))
    ref = kfguide.pseudo_video(video, gom, gpreds); write_mp4(ref, f'{job}/pseudo.mp4', fps)
    lm = kfguide.latent_mask(gom, gpreds, H_GUIDE, (1, 48, 13, 30, 52), 24, swept=True)
    step('물리 가이드 생성 (engine_s60)'); t = time.time(); set_seed(int(a['seed']))
    with torch.no_grad():
        ours = kfguide.generate(pipe, video, a['prompt'], NEG, dev, ref, lm, steps=int(a['steps']), stop_frac=float(a['stop']), gs=5.0, do_cfg=False)
    T['ours'] = time.time() - t; ours = to_u8(ours); write_mp4(ours, f'{job}/ours.mp4', fps)
    cols = [ours]; labels = ['ours (engine guide)']
    if a.get('baseline'):
        step('PhysRVG 원본 생성 (비교용)'); t = time.time(); set_seed(int(a['seed']))
        with torch.no_grad():
            base = pipe(video=video, device=dev, prompt=a['prompt'], negative_prompt=NEG, height=480, width=832, num_frames=49,
                        num_inference_steps=int(a['steps']), guidance_scale=5, do_cfg=False)[0][0]
        T['baseline'] = time.time() - t; base = to_u8(base); write_mp4(base, f'{job}/baseline.mp4', fps)
        cols.insert(0, base); labels.insert(0, 'PhysRVG baseline')
    gt = np.load(f'{job}/gt.npz')['frames'] if os.path.exists(f'{job}/gt.npz') else None
    if gt is not None: cols.insert(0, list(gt)); labels.insert(0, 'GT')
    cmp = []
    for i in range(49):
        row = []
        for c, lab in zip(cols, labels):
            f = cv2.resize(np.asarray(c[min(i, len(c) - 1)]), (416, 240)).copy()
            cv2.rectangle(f, (0, 0), (416, 22), (20, 20, 20), -1); cv2.putText(f, lab, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            tag = 'INPUT' if i < 5 else (f't={i}' if not (lab == 'GT' and i >= len(c)) else 'no GT'); cv2.putText(f, tag, (340, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 220, 255) if i < 5 else (200, 200, 200), 1, cv2.LINE_AA)
            row.append(f)
        cmp.append(np.concatenate(row, 1))
    write_mp4(cmp, f'{job}/compare.mp4', fps)
    info = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in info.items() if not isinstance(v, np.ndarray)}
    json.dump(dict(args=a, sim_info=info, guided=[p is not None for p in preds], n_extra_bodies=len(extras), times={k: round(v, 1) for k, v in T.items()}),
              open(f'{job}/info.json', 'w'), indent=1, ensure_ascii=False)
    st.update(state='done', step='완료', t1=time.time()); json.dump(st, open(f'{job}/status.json', 'w'))

def worker():
    while True:
        job, a = JOBS.get()
        try:
            with GPU: run_job(job, a)
        except Exception as e:
            traceback.print_exc(); torch.cuda.empty_cache()
            json.dump(dict(state='error', error=f'{type(e).__name__}: {e}'), open(f'{job}/status.json', 'w'), ensure_ascii=False)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode(); self.send_response(code); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        a = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}'); job = a.get('job', '')
        if not job.startswith(f'{E}/viz/demo_jobs/') or not os.path.isdir(job): return self._send(dict(error='bad job dir'), 400)
        try:
            if self.path == '/segment':
                om, _, _ = masks_for(job, a['points'])
                return self._send(dict(overlay=f'{job}/masks.png', areas=[int(m[0].sum()) for m in om]))
            if self.path == '/run':
                json.dump(dict(state='queued', ahead=JOBS.qsize() + (1 if GPU.locked() else 0)), open(f'{job}/status.json', 'w')); JOBS.put((job, a))
                return self._send(dict(queued=True))
            if self.path == '/status':
                p = f'{job}/status.json'; return self._send(json.load(open(p)) if os.path.exists(p) else dict(state='none'))
        except Exception as e:
            traceback.print_exc(); return self._send(dict(error=f'{type(e).__name__}: {e}'), 500)
        self._send(dict(error='unknown endpoint'), 404)
    def do_GET(self):
        self._send(dict(ok='pipe' in MODELS, busy=GPU.locked(), queued=JOBS.qsize()))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=7872); a = ap.parse_args()
    load_models(); threading.Thread(target=worker, daemon=True).start()
    print(f'demo server on 127.0.0.1:{a.port}', flush=True); ThreadingHTTPServer(('127.0.0.1', a.port), H).serve_forever()
