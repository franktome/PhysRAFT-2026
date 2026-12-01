"""Generate a pool of PhysRVG samples (public DiT + LoRA, no training) under several inference-time configs and seeds,
track the two supervised objects with SAM2 and score them with the same metrics as finetune/src/eval_models.py.
Jobs are claimed with atomic mkdir, so several workers (one per GPU) can share one job list; finished samples are skipped.
Per sample: pool/<split>/<cfg>/<sid>/s<seed>/{gen.mp4, gen_mask_{1,2}.mp4, rec.json}
Usage: CUDA_VISIBLE_DEVICES=<uuid> python gen_pool.py --split dev --cfgs base,cfg5 --seeds 0-7 [--only sid,...]"""
import argparse, json, os, sys, time, math, socket
E = os.environ.get('TESTTIME_WORK') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.environ.get('PHYSRVG_CODE', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'third_party', 'PhysRVG'))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
from configs import CFGS, NEG
import kfguide, sim2d, physim, ttgrpo
M = os.environ.get('PHYSRVG_MODELS', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'models'))

def parse_seeds(s):
    out = []
    for p in s.split(','):
        a, _, b = p.partition('-'); out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out

def read_masks(path):
    return np.stack([np.asarray(f)[..., 0] > 127 for f in imageio.get_reader(path)])

def gt_metrics(gt_tr, s_tr, gt_m, s_m, fps):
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

K = ['TO', 'TO_penalized', 'IoU', 'coverage', 'vel_err']

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--split', required=True); ap.add_argument('--cfgs', required=True); ap.add_argument('--seeds', required=True)
    ap.add_argument('--only', default=None); a = ap.parse_args()
    dev = torch.device('cuda:0'); wid = f'{socket.gethostname()}:{os.getpid()}:{os.environ.get("CUDA_VISIBLE_DEVICES", "")[:12]}'
    scenes = [json.loads(l) for l in open(f'{E}/data/{a.split}.jsonl')]
    if a.only: scenes = [s for s in scenes if s['sid'] in a.only.split(',')]
    cfgs = a.cfgs.split(','); seeds = parse_seeds(a.seeds)
    for c in cfgs: assert c in CFGS, c
    # seed-major order: the first seeds of every scene/config finish first, so selectors can be inspected early
    jobs = [(c, s, sd) for sd in seeds for c in cfgs for s in scenes]
    t0 = time.time()
    vae = AutoencoderKLWan.from_pretrained(f'{M}/Wan2.2-TI2V-5B-Diffusers', subfolder='vae', torch_dtype=torch.float32)
    tr = WanTransformer3DModel.from_pretrained(f'{M}/Wan2.2-TI2V-5B-Diffusers', subfolder='transformer', torch_dtype=torch.bfloat16)
    pipe = WanImageToVideoPipeline.from_pretrained(f'{M}/Wan2.2-TI2V-5B-Diffusers', transformer=tr, vae=vae, torch_dtype=torch.bfloat16)
    r = pipe.transformer.load_state_dict(load_file(f'{M}/dit/diffusion_pytorch_model.safetensors')); assert not r.missing_keys and not r.unexpected_keys
    pipe.transformer.enable_gradient_checkpointing()  # only active when gradients are on (test-time GRPO)
    pipe.transformer = PeftModel.from_pretrained(pipe.transformer, f'{M}/lora/checkpoint'); pipe.transformer.set_adapter('default'); pipe.to(dev)
    sam = Sam2VideoModel.from_pretrained(f'{M}/sam2.1-hiera-large').to(dev, dtype=torch.bfloat16); proc = Sam2VideoProcessor.from_pretrained(f'{M}/sam2.1-hiera-large')
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    base_lora = {k: v.detach().clone() for k, v in get_peft_model_state_dict(pipe.transformer).items()}  # restored after each TTRL sample
    print(f'[{wid}] loaded in {time.time() - t0:.1f}s; {len(jobs)} jobs', flush=True)
    for c, s, sd in jobs:
        od = f"{E}/pool/{a.split}/{c}/{s['sid']}/s{sd}"
        if os.path.exists(f'{od}/rec.json'): continue
        os.makedirs(os.path.dirname(od), exist_ok=True)
        try: os.mkdir(f'{od}.claim')
        except FileExistsError: continue
        open(f'{od}.claim/who', 'w').write(wid); os.makedirs(od, exist_ok=True)
        cfg = CFGS[c]
        ds = WanV2V5BInferDataset(video_path=s['path'], height=480, width=832, num_frames=5, start_max=1)
        set_seed(sd); text, video, _ = ds[0]
        if cfg.get('prompt'): text = cfg['prompt']
        ttrl_ckpt = None
        if 'ttrl' in cfg:  # per-sample LoRA adapted by test-time RL (ttrl.py); official sampling otherwise
            import glob as _g
            hits = sorted(_g.glob(f"{E}/ttrl/{a.split}/{cfg['ttrl']['tag']}/{s['sid']}/run/*/ckpt/checkpoint-{cfg['ttrl']['step']}-0/adapter_model.safetensors"))
            if not hits:  # not trained yet: release the claim, a later pass picks it up
                os.rmdir(od); os.remove(f'{od}.claim/who'); os.rmdir(f'{od}.claim'); continue
            ttrl_ckpt = hits[-1]; r_ = set_peft_model_state_dict(pipe.transformer, load_file(ttrl_ckpt))
            assert not getattr(r_, 'unexpected_keys', None), r_.unexpected_keys[:3]
        if 'lora_from' in cfg:  # LoRA adapted on this sample by another config's job (saved next to its result)
            lp_ = f"{E}/pool/{a.split}/{cfg['lora_from']}/{s['sid']}/s{sd}/lora.safetensors"
            if not os.path.exists(lp_):
                os.rmdir(od); os.remove(f'{od}.claim/who'); os.rmdir(f'{od}.claim'); continue
            ttrl_ckpt = lp_; set_peft_model_state_dict(pipe.transformer, load_file(lp_))
        torch.cuda.synchronize(); t1 = time.time(); guide_info = None
        if 'guide' in cfg:  # KF-guided generation (kfguide.py); observed tracks from SAM2 on the 5 input frames
            g = dict(cfg['guide']); g.update(g.pop('per_dataset', {}).get(s['dataset'], {})); pts = [get_trajectory_from_mask(os.path.join(os.path.dirname(s['path']), f'mask_object_{j}.mp4'))[0] for j in (1, 2)]
            om = [kfguide.observed_masks(sam, proc, video, p, dev) for p in pts]
            if g.get('src') == 'gt':  # DIAGNOSTIC ONLY (uses the GT future): how well does guidance make the model follow a given track?
                preds = [kfguide.gt_future(os.path.join(os.path.dirname(s['path']), f'mask_object_{j}.mp4'), g['h']) for j in (1, 2)]
            elif g.get('src') == 'sim':  # simulate-then-render: 2D rigid-body simulation from the observed frames only (sim2d.py)
                tr, extras, sim_info = sim2d.simulate([np.asarray(f) for f in video], om, gravity=g.get('gravity', False),
                                                      **{k: g[k] for k in ('e_pair', 'decel', 'hit_fr') if k in g})
                # bodies the simulation leaves (almost) in place are not guided: the model keeps them
                keep = lambda t: t is not None and np.abs(t[5:5 + g['h']] - t[4]).max() > 3
                preds = [t[5:5 + g['h']] if keep(t) else None for t in tr]
                if g.get('extras', True):
                    om = om + [np.repeat(m[None], 5, 0) for m, _ in extras]; preds = preds + [t[5:5 + g['h']] if keep(t) else None for _, t in extras]
            elif g.get('src') == 'engine':  # physics engines (physim.py): pymunk side view / MuJoCo floor plane / sim2d for self-propelled agents
                fr5 = [np.asarray(f) for f in video]; ekw = dict(g.get('engine_kw', {}))
                if g['regime'] == 'agents':
                    tr, extras, sim_info = sim2d.simulate(fr5, om, gravity=False, **ekw)
                else:
                    da3 = dict(np.load(f"{E}/da3/{s['sid']}.npz")) if g['regime'] == 'floor' else None
                    tr, extras, sim_info = physim.simulate(fr5, om, s['fps'], g['regime'], da3, **ekw)
                eng_tracks, eng_masks4 = list(tr), [m[4] for m in om]  # the two evaluated objects (reward of guided-exploration GRPO)
                keep = lambda t: t is not None and np.abs(t[5:5 + g['h']] - t[4]).max() > 3
                preds = [t[5:5 + g['h']] if keep(t) else None for t in tr]
                om = om + [np.repeat(m[None], 5, 0) for m, _ in extras]; preds = preds + [t[5:5 + g['h']] if keep(t) else None for _, t in extras]
            else:
                preds = kfguide.kf_tracks(om, g['h'])
            ref = kfguide.pseudo_video(video, om, preds)
            lat_shape = (1, 48, 13, 30, 52); lm = kfguide.latent_mask(om, [p for p in preds], g['h'], lat_shape, g.get('dil', 24), swept=g.get('swept', False))
            grpo_log = None
            if 'grpo' in g:  # physics-guided test-time GRPO on the LoRA, then the final guided sample with the adapted LoRA
                grpo_log = ttgrpo.adapt(pipe, video, text, NEG, dev, ref, lm, sd, **g['grpo']); ttrl_ckpt = 'grpo'
            final_free = False
            if 'gegrpo' in g:  # guided-exploration GRPO (no SFT term); the adapted LoRA is saved for the '+guide' variant
                ge = dict(g['gegrpo']); final_free = ge.pop('final', 'guided') == 'free'
                try: grpo_log = ttgrpo.adapt_ge(pipe, video, text, NEG, dev, ref, lm, sd, eng_tracks, eng_masks4, **ge); ttrl_ckpt = 'gegrpo'
                except torch.OutOfMemoryError:  # shared GPU: undo the partial adaptation, release the claim, retry later
                    set_peft_model_state_dict(pipe.transformer, base_lora); pipe.transformer.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                    print(f'[{wid}] OOM in adapt on {c}/{s["sid"]}/s{sd}; released', flush=True); os.rmdir(od); os.remove(f'{od}.claim/who'); os.rmdir(f'{od}.claim'); time.sleep(30); continue
                from safetensors.torch import save_file
                save_file({k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(pipe.transformer).items()}, f'{od}/lora.safetensors')
            safe_fr = None
            if 'safe' in g:  # anchored monotone test-time RL (ttgrpo.adapt_safe); anchor = this very guided sample (= engine_s60 output)
                set_seed(sd); anchor = None if g['safe'].get('v2') else kfguide.generate(pipe, video, text, NEG, dev, ref, lm, steps=cfg.get('steps', 16), stop_frac=g['stop'], gs=cfg.get('gs', 5), do_cfg=cfg.get('do_cfg', False))
                def score_fn(frs):
                    # reward: TO_penalized-style distance (missing = 200 px) of the SAM2 tracks (prompted at frame 0, an input frame) to the ENGINE
                    # tracks -- no GT future. gt_TO_pen is logged for analysis only and never used for a decision.
                    tmp = f'{od}/_cand.mp4'; export_to_video(list(frs), tmp, fps=s['fps']); d, gtp = [], []
                    for j, tr in zip((1, 2), eng_tracks):
                        gp = os.path.join(os.path.dirname(s['path']), f'mask_object_{j}.mp4'); gtr = get_trajectory_from_mask(gp)
                        export_mask_from_mp4(sam, proc, tmp, gtr[0], f'{od}/_cand_m.mp4', dev); st = get_trajectory_from_mask(f'{od}/_cand_m.mp4')
                        rt = np.asarray(tr, float) if tr is not None else np.repeat(np.asarray(kfguide.centroid(eng_masks4[j - 1]), float)[None], 49, 0)
                        for t in range(5, 49):
                            q = rt[min(t, len(rt) - 1)]; d.append(200.0 if st[t][0] == -1 else min(200.0, math.hypot(st[t][0] - q[0], st[t][1] - q[1])))
                        gtp.append(gt_metrics(gtr, st, read_masks(gp), read_masks(f'{od}/_cand_m.mp4'), s['fps'])['TO_penalized'])
                    return -float(np.mean(d)), dict(pseudo=round(float(np.mean(d)), 2), gt_TO_pen=round(float(np.mean([x for x in gtp if x is not None] or [0])), 2))
                try:
                    sk = {k: v for k, v in g['safe'].items() if k != 'v2'}; set_seed(sd)  # v2: _setup's prepare_latents draws the seed noise = the anchor's
                    if g['safe'].get('v2'): safe_fr, grpo_log = ttgrpo.adapt_safe2(pipe, video, text, NEG, dev, ref, lm, sd, score_fn, **sk)
                    else: safe_fr, grpo_log = ttgrpo.adapt_safe(pipe, video, text, NEG, dev, ref, lm, sd, score_fn, anchor, **sk)
                    ttrl_ckpt = 'safe'
                except torch.OutOfMemoryError:
                    set_peft_model_state_dict(pipe.transformer, base_lora); pipe.transformer.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                    print(f'[{wid}] OOM in adapt on {c}/{s["sid"]}/s{sd}; released', flush=True)
                    for f_ in os.listdir(od): os.remove(f'{od}/{f_}')
                    os.rmdir(od); os.remove(f'{od}.claim/who'); os.rmdir(f'{od}.claim'); time.sleep(30); continue
            set_seed(sd)
            if safe_fr is not None:
                fr = safe_fr
            elif final_free:  # official sampling, no guidance: measures what the policy itself learned
                with torch.no_grad():
                    fr = pipe(video=video, device=dev, prompt=text, negative_prompt=NEG, height=480, width=832, num_frames=49,
                              num_inference_steps=cfg.get('steps', 16), guidance_scale=cfg.get('gs', 5), do_cfg=cfg.get('do_cfg', False))[0][0]
            else:
                fr = kfguide.generate(pipe, video, text, NEG, dev, ref, lm, steps=cfg.get('steps', 16), stop_frac=g['stop'], gs=cfg.get('gs', 5), do_cfg=cfg.get('do_cfg', False))
            guide_info = dict(grpo=grpo_log, params={k: v for k, v in g.items() if k != 'per_dataset'}, guided=[p is not None for p in preds], horizon_used=[0 if p is None else len(p) for p in preds], mask_frac=float(lm.mean()))
            export_to_video([f / 255.0 for f in ref], f'{od}/pseudo.mp4', fps=s['fps'])
        try:
            if guide_info is not None: raise StopIteration
            with torch.no_grad():
                fr = pipe(video=video, device=dev, prompt=text, negative_prompt=NEG, height=480, width=832, num_frames=49,
                          num_inference_steps=cfg.get('steps', 16), guidance_scale=cfg.get('gs', 5), do_cfg=cfg.get('do_cfg', False))[0][0]
        except StopIteration:
            pass
        except torch.OutOfMemoryError:  # shared GPU: release the claim and move on; a later pass picks the job up again
            print(f'[{wid}] OOM on {c}/{s["sid"]}/s{sd}; released', flush=True); torch.cuda.empty_cache(); os.rmdir(od); os.remove(f'{od}.claim/who'); os.rmdir(f'{od}.claim'); time.sleep(30); continue
        torch.cuda.synchronize(); g_s = time.time() - t1
        if ttrl_ckpt:
            set_peft_model_state_dict(pipe.transformer, base_lora)
            if guide_info is None: guide_info = dict(ttrl_ckpt=ttrl_ckpt)
        assert fr.shape[0] == 49
        export_to_video(fr, f'{od}/gen.mp4', fps=s['fps'])
        t2 = time.time(); per, gen_tr, gen_area, gm = [], [], [], []
        for j in (1, 2):
            gp = os.path.join(os.path.dirname(s['path']), f'mask_object_{j}.mp4'); gt_tr = get_trajectory_from_mask(gp)
            export_mask_from_mp4(sam, proc, f'{od}/gen.mp4', gt_tr[0], f'{od}/gen_mask_{j}.mp4', dev)
            s_tr = get_trajectory_from_mask(f'{od}/gen_mask_{j}.mp4'); sm = read_masks(f'{od}/gen_mask_{j}.mp4')
            per.append(gt_metrics(gt_tr, s_tr, read_masks(gp), sm, s['fps'])); gen_tr.append(s_tr); gen_area.append(sm.reshape(len(sm), -1).sum(1).tolist()); gm.append(sm)
        overlap = [float((gm[0][t] & gm[1][t]).sum() / max(1, min(gm[0][t].sum(), gm[1][t].sum()))) for t in range(49)]
        agg = {k: (float(np.mean([p[k] for p in per if p[k] is not None])) if any(p[k] is not None for p in per) else None) for k in K}
        rec = dict(sid=s['sid'], dataset=s['dataset'], cfg=c, cfg_args=cfg, seed=sd, prompt=text, gen_s=round(g_s, 1), sam_s=round(time.time() - t2, 1),
                   worker=wid, guide=guide_info, per_object=per, gen_traj=gen_tr, gen_area=gen_area, pair_overlap=overlap, **agg)
        json.dump(rec, open(f'{od}/rec.json.tmp', 'w')); os.replace(f'{od}/rec.json.tmp', f'{od}/rec.json')
        print(json.dumps({k: rec[k] for k in ['cfg', 'sid', 'seed', 'TO', 'IoU', 'coverage', 'gen_s', 'sam_s']}), flush=True)
    print(f'[{wid}] done {time.time() - t0:.0f}s', flush=True)

if __name__ == '__main__':
    main()
