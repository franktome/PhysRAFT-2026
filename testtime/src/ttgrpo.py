"""Physics-guided test-time GRPO (per sample, no GT future).
Policy  : PhysRVG (public DiT + LoRA); only the LoRA is updated, starting from the public LoRA for every sample.
Rollouts: K videos from the physics-guided sampler on PhysRVG's RL schedule (8 flow steps, Euler): the first n_guided steps share one
          prefix (latents around the objects replaced by the noised pseudo-video of the simulated tracks), then the branches split at
          the SDE steps right after the guidance ends -- where the model decides on its own whether the objects keep following the
          physics (or fall back to slow motion, ghosts, pass-through) -- and finish deterministically.
Reward  : agreement of each rollout's final latent with the simulated pseudo-video latent inside the objects' swept regions
          (positions of the simulated bodies over time), computed in latent space: no VAE decode, no SAM2.
Update  : PhysRVG's GRPO objective (group-normalised advantage x clipped likelihood ratio of the SDE steps), log-probs from
          fastvideo.sample.wanv2v_pipeline_with_logprob (sde_step_with_logprob / wanv2v_train_onestep_with_logprob).
The adapted LoRA is then used for the final physics-guided sample (kfguide.generate); the caller restores the public LoRA afterwards."""
import time, types
import numpy as np, torch
from PIL import Image
from fastvideo.models.wan_v2v.pipeline_wan_v2v import retrieve_latents
from fastvideo.sample.wanv2v_pipeline_with_logprob import sde_step_with_logprob, wanv2v_train_onestep_with_logprob

@torch.no_grad()
def _setup(pipe, frames5, prompt, neg, dev, ref_frames, n_frames=49):
    tdt = pipe.vae.dtype
    pe, _ = pipe.encode_prompt(prompt=prompt, negative_prompt=neg, do_classifier_free_guidance=False, num_videos_per_prompt=1, device=dev)
    vid = pipe.video_processor.preprocess(frames5, height=480, width=832).to(dev, tdt).unsqueeze(0).permute(0, 2, 1, 3, 4)
    latents, cond, cmask, _ = pipe.prepare_latents(vid, 1, pipe.vae.config.z_dim, 480, 832, n_frames, torch.float32, dev, None, None, None)
    ref = pipe.video_processor.preprocess([Image.fromarray(f) for f in ref_frames], height=480, width=832).to(dev, tdt).unsqueeze(0).permute(0, 2, 1, 3, 4)
    z = retrieve_latents(pipe.vae.encode(ref), sample_mode='argmax').float()
    mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev); std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
    return pe.to(tdt), latents, cond, cmask, (z - mean) * std

def _forward(pipe, lat, cond, cmask, t, pe):
    B = lat.shape[0]; inp = ((1 - cmask) * cond + cmask * lat).to(pipe.vae.dtype)
    tt = (cmask[0][0][:, ::2, ::2] * t).flatten().unsqueeze(0).expand(B, -1)
    with torch.autocast('cuda', torch.bfloat16):
        return pipe.transformer(hidden_states=inp, timestep=tt, encoder_hidden_states=pe.expand(B, -1, -1), encoder_hidden_states_image=None,
                                attention_kwargs=None, return_dict=False)[0].float()

@torch.no_grad()
def rollouts(pipe, pe, noise0, cond, cmask, z, lm, K, steps, n_guided, sde_idxs, eta):
    sch = pipe.scheduler; sch.set_timesteps(steps, device=noise0.device); ts, sig = sch.timesteps, sch.sigmas.to(noise0.device).float()
    lat = noise0.clone(); rec = []
    for i, t in enumerate(ts):
        v = _forward(pipe, lat, cond, cmask, t, pe)
        if i in sde_idxs:
            if lat.shape[0] == 1: lat, v = lat.expand(K, -1, -1, -1, -1).clone(), v.expand(K, -1, -1, -1, -1)
            prev, _, lp = sde_step_with_logprob(sch, t, v, lat, eta, None, True, True); rec.append((i, lat.clone(), prev.clone(), lp.clone())); lat = prev
        else:
            lat = lat + (sig[i + 1] - sig[i]) * v
        if i < n_guided:
            zt = (1 - sig[i + 1]) * z + sig[i + 1] * noise0; lat = lm * zt + (1 - lm) * lat
    return lat, rec, ts

def adapt(pipe, frames5, prompt, neg, dev, ref_frames, lmask, seed, updates=2, K=4, steps=8, n_guided=5, sde_idxs=(5, 6), lr=3e-5, clip=1e-3, eta=1.0):
    t0 = time.time(); pe, noise_init, cond, cmask, z = _setup(pipe, frames5, prompt, neg, dev, ref_frames)
    lm = lmask.to(dev).float(); w = lm.expand_as(z); wsum = w.sum().clamp(min=1.0)
    params = [p for n, p in pipe.transformer.named_parameters() if 'lora_' in n]
    for p in params: p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4); args = types.SimpleNamespace(eta=eta); log = []
    pipe._guidance_scale = 1.0  # the log-prob step reads pipe.do_classifier_free_guidance; no CFG here
    pipe.transformer.train()
    try:
        for u in range(updates):
            g = torch.Generator(device=dev).manual_seed(seed * 1000 + u); noise0 = torch.randn(noise_init.shape, generator=g, device=dev)
            pipe.transformer.eval(); x0, rec, ts = rollouts(pipe, pe, noise0, cond, cmask, z, lm, K, steps, n_guided, sde_idxs, eta); pipe.transformer.train()
            r = -(((x0 - z) ** 2) * w).sum(dim=(1, 2, 3, 4)) / wsum          # reward per rollout (higher = closer to the simulated motion)
            adv = ((r - r.mean()) / (r.std() + 1e-6)).clamp(-5, 5)
            for k in range(K):
                for (i, xt, xp, lp_old) in rec:
                    lp = wanv2v_train_onestep_with_logprob(pipe, args, timestep=ts[i], latents=xt[k:k + 1], prev_latents=xp[k:k + 1], condition=cond,
                                                           prompt_embeds=pe, negative_prompt_embeds=None, device=dev, do_cfg=False)
                    ratio = torch.exp(lp - lp_old[k:k + 1])
                    loss = torch.maximum(-adv[k] * ratio, -adv[k] * ratio.clamp(1 - clip, 1 + clip)).mean() / (K * len(rec))
                    loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0)); opt.step(); opt.zero_grad(set_to_none=True)
            log.append(dict(update=u + 1, reward=r.tolist(), grad_norm=gn, t=round(time.time() - t0, 1)))
    finally:
        for p in params: p.requires_grad_(False); p.grad = None
        pipe.transformer.eval(); torch.cuda.empty_cache()
    return dict(updates=log, adapt_s=round(time.time() - t0, 1))

# ------------------------------------------------------------------ guided-exploration GRPO (no SFT term)
# The group mixes physics-guided rollouts (the engine track injected into the latents, as in the guided sampler) with the model's own
# unguided rollouts. All rollouts are scored by the same trajectory reward against the engine track; the clipped-ratio GRPO update then
# moves the policy towards whatever transitions earned above-average reward. For a guided rollout the recorded "action" x_{t-1} is the
# latent after the physics replacement, and its log-prob is evaluated under the policy's own Gaussian transition, so the gradient pulls the
# policy mean towards the physics-consistent transition only when that rollout actually scored better than the group.

def _decode(pipe, lat):
    mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(lat.device); std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1).to(lat.device)
    v = pipe.vae.decode((lat / std + mean).to(pipe.vae.dtype), return_dict=False)[0]
    return (pipe.video_processor.postprocess_video(v, output_type='np')[0] * 255).clip(0, 255).astype(np.uint8)

def _track(frames, tmpl, p4, R=48, thr=0.45):
    """normalised cross-correlation tracker: object patch from the observed frame 4, searched around its last position each frame"""
    import cv2
    th, tw = tmpl.shape[:2]; p = np.array(p4, float); out, miss = [p.copy()], 0
    for t in range(5, len(frames)):
        x0, y0 = int(max(0, p[0] - tw / 2 - R)), int(max(0, p[1] - th / 2 - R)); x1, y1 = int(min(frames.shape[2], p[0] + tw / 2 + R)), int(min(frames.shape[1], p[1] + th / 2 + R))
        win = frames[t, y0:y1, x0:x1]
        if win.shape[0] < th or win.shape[1] < tw: miss += 1; out.append(p.copy()); continue
        res = cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED); _, mv, _, ml = cv2.minMaxLoc(res)
        if mv < thr: miss += 1
        else: p = np.array([x0 + ml[0] + tw / 2, y0 + ml[1] + th / 2])
        out.append(p.copy())
    return np.array(out), miss / max(1, len(frames) - 5)

def traj_reward(frames, frame4, masks4, tracks, miss_pen=100.0):
    """-(mean distance to the engine track over frames 5..48, capped at 200 px) - miss_pen x missing fraction, averaged over objects"""
    rs = []
    for m, tr in zip(masks4, tracks):
        if tr is None or m.sum() < 10: continue
        ys, xs = np.nonzero(m); tmpl = frame4[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        if min(tmpl.shape[:2]) < 6: continue
        est, miss = _track(frames, tmpl, (xs.min() + (xs.max() - xs.min() + 1) / 2, ys.min() + (ys.max() - ys.min() + 1) / 2))
        d = np.minimum(np.linalg.norm(est[1:] - np.asarray(tr)[5:5 + len(est) - 1], axis=1), 200.0)
        rs.append(-(d.mean() + miss_pen * miss))
    return float(np.mean(rs)) if rs else 0.0

@torch.no_grad()
def _rollout_one(pipe, pe, noise0, cond, cmask, z, lm, steps, guided, n_guided, sde_idxs, eta, keep_all=0):
    sch = pipe.scheduler; sch.set_timesteps(steps, device=noise0.device); ts, sig = sch.timesteps, sch.sigmas.to(noise0.device).float()
    lat = noise0.clone(); rec = []
    for i, t in enumerate(ts):
        v = _forward(pipe, lat, cond, cmask, t, pe)
        if i in sde_idxs: nxt, _, _ = sde_step_with_logprob(sch, t, v, lat, eta, None, True, True)
        else: nxt = lat + (sig[i + 1] - sig[i]) * v
        if guided and i < n_guided:
            zt = (1 - sig[i + 1]) * z + sig[i + 1] * noise0; nxt = lm * zt + (1 - lm) * nxt
        if i in sde_idxs:  # log-prob of the transition actually taken (after any physics replacement) under the current policy
            _, _, lp = sde_step_with_logprob(sch, t, v, lat, eta, nxt, True, True); rec.append((i, lat.clone(), nxt.clone(), lp.clone()))
        elif keep_all and i < keep_all:
            rec.append((i, lat.clone(), nxt.clone(), None))
        lat = nxt
    return (1 - cmask) * cond + cmask * lat, rec, ts  # condition frames = the input itself (as in kfguide.generate) before decoding

def adapt_ge(pipe, frames5, prompt, neg, dev, ref_frames, lmask, seed, tracks, masks4, updates=3, K=4, n_guide_roll=2, steps=8, n_guided=5,
             sde_idxs=(1, 2), lr=1e-4, clip=0.02, eta=1.0, rule='grpo', beta=0.5, n_train=2, obj_w=4.0):
    """rule='grpo': clipped likelihood-ratio policy gradient on the SDE steps.
    rule='awr' : advantage-weighted regression (Peng et al. 2019) -- each rollout's denoising transitions (the motion-setting steps
                 0..n_guided-1) are regressed with weight softmax(advantage / beta); low-variance, still reward-maximising (KL-regularised
                 RL solution), and the targets are the group's own rollouts ranked by the physics reward, not a fixed video."""
    t0 = time.time(); pe, noise_init, cond, cmask, z = _setup(pipe, frames5, prompt, neg, dev, ref_frames)
    lm = lmask.to(dev).float(); frame4 = np.asarray(frames5[-1])
    params = [p for n, p in pipe.transformer.named_parameters() if 'lora_' in n]
    for p in params: p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4); args = types.SimpleNamespace(eta=eta); log = []
    pipe._guidance_scale = 1.0
    try:
        for u in range(updates):
            pipe.transformer.eval(); R, recs, kinds = [], [], []
            for k in range(K):
                g = torch.Generator(device=dev).manual_seed(seed * 1000 + u * 10 + k); noise0 = torch.randn(noise_init.shape, generator=g, device=dev)
                guided = k < n_guide_roll
                x0, rec, ts = _rollout_one(pipe, pe, noise0, cond, cmask, z, lm, steps, guided, n_guided, sde_idxs if rule == 'grpo' else (),
                                           eta, keep_all=n_guided if rule == 'awr' else 0)
                with torch.no_grad(): fr = _decode(pipe, x0)
                R.append(traj_reward(fr, frame4, masks4, tracks)); recs.append(rec); kinds.append('guided' if guided else 'free')
            pipe.transformer.train()
            r = torch.tensor(R, device=dev); adv = ((r - r.mean()) / (r.std() + 1e-6)).clamp(-5, 5)
            if rule == 'awr':
                wk = torch.softmax(adv / beta, 0); sig = pipe.scheduler.sigmas.to(dev).float()
                W = (1.0 + obj_w * lm) * cmask                                   # object regions weigh more; condition frames excluded
                rng = np.random.default_rng(seed * 100 + u)
                for k in range(K):
                    for j in rng.choice(len(recs[k]), min(n_train, len(recs[k])), replace=False):
                        i, xt, xp, _ = recs[k][j]
                        vt = (xp - xt) / (sig[i + 1] - sig[i])                  # velocity that produced this transition
                        v = _forward(pipe, xt, cond, cmask, ts[i], pe)
                        loss = wk[k] * ((v - vt) ** 2 * W).sum() / W.sum() / min(n_train, len(recs[k])); loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0)); opt.step(); opt.zero_grad(set_to_none=True)
                log.append(dict(update=u + 1, reward=R, kinds=kinds, weights=wk.tolist(), grad_norm=gn, t=round(time.time() - t0, 1))); continue
            for k in range(K):
                for (i, xt, xp, lp_old) in recs[k]:
                    lp = wanv2v_train_onestep_with_logprob(pipe, args, timestep=ts[i], latents=xt, prev_latents=xp, condition=cond,
                                                           prompt_embeds=pe, negative_prompt_embeds=None, device=dev, do_cfg=False)
                    ratio = torch.exp(lp - lp_old)
                    loss = torch.maximum(-adv[k] * ratio, -adv[k] * ratio.clamp(1 - clip, 1 + clip)).mean() / (K * len(recs[k]))
                    loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0)); opt.step(); opt.zero_grad(set_to_none=True)
            log.append(dict(update=u + 1, reward=R, kinds=kinds, grad_norm=gn, t=round(time.time() - t0, 1)))
    finally:
        for p in params: p.requires_grad_(False); p.grad = None
        pipe.transformer.eval(); torch.cuda.empty_cache()
    return dict(updates=log, adapt_s=round(time.time() - t0, 1))

# ------------------------------------------------------------------ anchored monotone test-time RL (safe AWR)
# Anchor = the engine-guided sample itself (engine_s60 output). Rollouts come from the same guided sampler as the final output (on-policy:
# guidance in the first stop*steps steps, the model alone afterwards), so what is learned is what the final sampler uses. Only rollouts that
# beat the anchor's reward get positive AWR weight (no improvement -> no update), and the returned video is the best-scoring sample seen,
# the anchor included: the output's reward can never fall below the anchor's.

@torch.no_grad()
def _decode01(pipe, lat):
    mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(lat.device); std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1).to(lat.device)
    v = pipe.vae.decode((lat / std + mean).to(pipe.vae.dtype), return_dict=False)[0]
    return pipe.video_processor.postprocess_video(v, output_type='np')[0]

def adapt_safe(pipe, frames5, prompt, neg, dev, ref_frames, lmask, seed, score_fn, anchor, rounds=3, K=3, steps=16, stop=0.6, lr=5e-5,
               beta=5.0, n_train=4, obj_w=4.0, margin=0.0):
    """score_fn(frames01) -> (reward, info); anchor = frames01 of the guided sample. Returns (best frames01, log)."""
    t0 = time.time(); pe, noise_init, cond, cmask, z = _setup(pipe, frames5, prompt, neg, dev, ref_frames)
    lm = lmask.to(dev).float(); n_guided = int(round(stop * steps))
    params = [p for n, p in pipe.transformer.named_parameters() if 'lora_' in n]
    for p in params: p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4); log = []
    r0, info0 = score_fn(anchor); best = dict(r=r0, fr=anchor, src='anchor')
    W = (1.0 + obj_w * lm) * cmask
    try:
        for u in range(rounds):
            pipe.transformer.eval(); R, recs, infos = [], [], []
            for k in range(K):
                g = torch.Generator(device=dev).manual_seed(seed * 1000 + u * 10 + k + 1); noise0 = torch.randn(noise_init.shape, generator=g, device=dev)
                x0, rec, ts = _rollout_one(pipe, pe, noise0, cond, cmask, z, lm, steps, True, n_guided, (), 1.0, keep_all=steps)
                fr = _decode01(pipe, x0); r, info = score_fn(fr); R.append(r); recs.append(rec); infos.append(info)
                if r > best['r']: best = dict(r=r, fr=fr, src=f'u{u + 1}k{k}')
            # advantage over the anchor, positive part only: the policy is moved only towards samples that improved on it
            A = np.maximum(np.array(R) - r0, 0.0); pos = A > 0
            entry = dict(round=u + 1, reward=R, r_anchor=r0, info=infos, n_better=int(pos.sum()), t=round(time.time() - t0, 1))
            if pos.any() and lr > 0:
                wk = np.where(pos, np.exp((A - A.max()) / beta), 0.0); wk = wk / wk.sum(); entry['weights'] = wk.tolist()
                pipe.transformer.train(); sig = pipe.scheduler.sigmas.to(dev).float(); rng = np.random.default_rng(seed * 100 + u)
                for k in np.nonzero(pos)[0]:
                    for j in rng.choice(len(recs[k]), min(n_train, len(recs[k])), replace=False):
                        i, xt, xp, _ = recs[k][j]
                        vt = (xp - xt) / (sig[i + 1] - sig[i]); v = _forward(pipe, xt, cond, cmask, ts[i], pe)
                        loss = float(wk[k]) * ((v - vt) ** 2 * W).sum() / W.sum() / n_train; loss.backward()
                entry['grad_norm'] = float(torch.nn.utils.clip_grad_norm_(params, 1.0)); opt.step(); opt.zero_grad(set_to_none=True)
            log.append(entry); del recs; torch.cuda.empty_cache()
    finally:
        for p in params: p.requires_grad_(False); p.grad = None
        pipe.transformer.eval(); torch.cuda.empty_cache()
    if best['r'] < r0 + margin: best = dict(r=r0, fr=anchor, src='anchor')
    return best['fr'], dict(rounds=log, r_anchor=r0, anchor_info=info0, r_best=best['r'], picked=best['src'], adapt_s=round(time.time() - t0, 1))

# ------------------------------------------------------------------ safe RL v2: fully on-policy (the final UniPC guided sampler) + reward-weighted
# flow matching. Rollouts are drawn with exactly the sampler that produces the output (kfguide.generate's loop), so the anchor is one of
# them (seed noise) and every candidate is a valid final output. The update regresses the policy's velocity towards the clean latents of
# the rollouts that beat the anchor (flow-matching target eps - x0 at random noise levels), weighted by exp(advantage / beta).

@torch.no_grad()
def _guided_unipc(pipe, pe, noise0, cond, cmask, z, lm, steps, n_guided):
    sch = pipe.scheduler; sch.set_timesteps(steps, device=noise0.device); ts = sch.timesteps; lat = noise0.clone()
    for i, t in enumerate(ts):
        v = _forward(pipe, lat, cond, cmask, t, pe)
        lat = sch.step(v, t, lat, return_dict=False)[0]
        if i < n_guided:
            s_next = sch.sigmas[i + 1].to(lat.device).float(); lat = lm * ((1 - s_next) * z + s_next * noise0) + (1 - lm) * lat
    return (1 - cmask) * cond + cmask * lat

def adapt_safe2(pipe, frames5, prompt, neg, dev, ref_frames, lmask, seed, score_fn, rounds=3, K=3, steps=16, stop=0.6, lr=5e-5,
                beta=5.0, n_train=4, obj_w=4.0, margin=0.0, switch='outlier', kappa=2.0, tau=15.0):
    """switch='outlier': the output leaves the anchor only when the anchor is an outlier among the candidates drawn from the same sampler
    (its engine distance > kappa x their median and > tau px, i.e. the anchor itself failed, e.g. lost an object); when the anchor agrees with
    the candidates' consensus it is kept even if one candidate sits closer to the engine track (the track itself may be wrong). switch='any':
    best reward wins. anchor = the seed's guided sample (same noise as kfguide.generate after set_seed(seed)). Returns (best frames01, log)."""
    t0 = time.time(); pe, noise_init, cond, cmask, z = _setup(pipe, frames5, prompt, neg, dev, ref_frames)
    lm = lmask.to(dev).float(); n_guided = int(round(stop * steps))
    params = [p for n, p in pipe.transformer.named_parameters() if 'lora_' in n]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4) if lr > 0 else None; log = []
    pipe.transformer.eval(); x_a = _guided_unipc(pipe, pe, noise_init, cond, cmask, z, lm, steps, n_guided); fa = _decode01(pipe, x_a)
    r0, info0 = score_fn(fa); best = dict(r=r0, fr=fa, src='anchor')
    allR = []; W = (1.0 + obj_w * lm) * cmask; pipe.scheduler.set_timesteps(steps, device=dev); ts, sig = pipe.scheduler.timesteps, pipe.scheduler.sigmas.to(dev).float()
    try:
        for u in range(rounds):
            pipe.transformer.eval(); R, X, infos = [], [], []
            for k in range(K):
                g = torch.Generator(device=dev).manual_seed(seed * 1000 + u * 10 + k + 1); n0 = torch.randn(noise_init.shape, generator=g, device=dev)
                x0 = _guided_unipc(pipe, pe, n0, cond, cmask, z, lm, steps, n_guided); fr = _decode01(pipe, x0); r, info = score_fn(fr)
                R.append(r); X.append(x0); infos.append(info); allR.append(r)
                if r > best['r']: best = dict(r=r, fr=fr, src=f'u{u + 1}k{k}')
            A = np.maximum(np.array(R) - r0, 0.0); pos = A > 0
            entry = dict(round=u + 1, reward=R, r_anchor=r0, info=infos, n_better=int(pos.sum()), t=round(time.time() - t0, 1))
            if pos.any() and opt is not None:
                wk = np.where(pos, np.exp((A - A.max()) / beta), 0.0); wk = wk / wk.sum(); entry['weights'] = wk.tolist()
                for p in params: p.requires_grad_(True)
                pipe.transformer.train(); rng = np.random.default_rng(seed * 100 + u)
                for k in np.nonzero(pos)[0]:
                    for i in rng.choice(steps, n_train, replace=False):
                        eps = torch.randn(X[k].shape, generator=torch.Generator(device=dev).manual_seed(int(rng.integers(1 << 30))), device=dev)
                        xt = (1 - sig[i]) * X[k] + sig[i] * eps; v = _forward(pipe, xt, cond, cmask, ts[i], pe)
                        loss = float(wk[k]) * ((v - (eps - X[k])) ** 2 * W).sum() / W.sum() / n_train; loss.backward()
                entry['grad_norm'] = float(torch.nn.utils.clip_grad_norm_(params, 1.0)); opt.step(); opt.zero_grad(set_to_none=True)
                for p in params: p.requires_grad_(False)
            log.append(entry); del X; torch.cuda.empty_cache()
    finally:
        for p in params: p.requires_grad_(False); p.grad = None
        pipe.transformer.eval(); torch.cuda.empty_cache()
    picked_any = best['src']; med = float(np.median([-x for x in allR])) if allR else 0.0
    keep = best['r'] < r0 + margin or (switch == 'outlier' and not (-r0 > kappa * med and -r0 > tau))
    if keep: best = dict(r=r0, fr=fa, src='anchor')
    return best['fr'], dict(rounds=log, r_anchor=r0, anchor_info=info0, r_best=best['r'], picked=best['src'], picked_any=picked_any, cand_median=med,
                            switch=switch, adapt_s=round(time.time() - t0, 1))
