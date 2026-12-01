"""KF-guided generation (training-free): a short-horizon Kalman prediction from the observed frames is rendered as a pseudo-video
(object sprites from frame 4 moved along the predicted track over an inpainted background), VAE-encoded, and blended into the
latents around the objects during the first denoising steps only (RePaint-style replacement with the same initial noise).
Afterwards the model denoises freely, so collisions / responses beyond the KF horizon come from PhysRVG itself.
Nothing from the GT future is used: observed tracks come from SAM2 on the 5 conditioning frames, prompted at frame 0."""
import os, tempfile
import numpy as np, torch, cv2
from diffusers.utils import export_to_video
from fastvideo.reward.reward import export_mask_from_mp4, get_trajectory_from_mask
from kalman import predict

def observed_masks(sam, proc, frames5, point, dev):
    """SAM2 masks (5,H,W bool) of one object on the 5 conditioning frames (PIL, already cropped to 832x480)"""
    with tempfile.TemporaryDirectory() as td:
        export_to_video([np.asarray(f) / 255.0 for f in frames5], f'{td}/in.mp4', fps=15)  # export_to_video expects floats in [0,1]
        ms = export_mask_from_mp4(sam, proc, f'{td}/in.mp4', point, f'{td}/m.mp4', dev)
    return np.stack([np.asarray(m.convert('L')) > 127 for m in ms])

def centroid(m):
    yx = np.argwhere(m); return yx.mean(0)[::-1] if len(yx) >= 10 else None

def kf_tracks(obs_masks, horizon, min_speed=0.5):
    """per object: predicted centroids for frames 5..5+horizon-1. None (= not guided) if the object is not visible in all observed
    frames or is at rest at frame 4 (its reaction to a later hit is left to the model). Each prediction is cut at the first frame
    where the moved frame-4 mask would touch another object's frame-4 mask, so the contact and response come from the model."""
    out = []
    for i, M in enumerate(obs_masks):
        c = [centroid(m) for m in M]
        if any(x is None for x in c) or np.linalg.norm(c[-1] - c[-2]) < min_speed: out.append(None); continue
        P = predict(np.array(c), horizon)[0]; m4 = M[-1].astype(np.uint8); H, W = m4.shape
        others = np.zeros_like(m4)
        for j, M2 in enumerate(obs_masks):
            if j != i: others |= cv2.dilate(M2[-1].astype(np.uint8), np.ones((9, 9), np.uint8))
        cut = len(P)
        for k, p in enumerate(P):
            A = np.float32([[1, 0, p[0] - c[-1][0]], [0, 1, p[1] - c[-1][1]]])
            if (cv2.warpAffine(m4, A, (W, H)) & others).any(): cut = k; break
        out.append(P[:cut] if cut >= 2 else None)
    return out

def gt_future(mask_path, horizon):
    """GT centroids for frames 5..4+horizon from a GT mask video (missing frames hold the previous position). Diagnostic only."""
    tr = get_trajectory_from_mask(mask_path); out, last = [], None
    for t in range(5, 5 + horizon):
        p = tr[t] if t < len(tr) and tr[t][0] != -1 else last
        if p is None: return None
        out.append(np.array(p, float)); last = p
    return np.array(out)

def pseudo_video(frames5, obs_masks, preds, n_frames=49):
    """frames 0..4 = input; t>=5: frame 4 with the objects inpainted, each object's frame-4 sprite pasted at its predicted centroid
    (held at the last prediction after the horizon)"""
    f4 = np.asarray(frames5[-1]).copy(); H, W = f4.shape[:2]
    hole = np.zeros((H, W), np.uint8)
    for M in obs_masks: hole |= cv2.dilate(M[-1].astype(np.uint8), np.ones((7, 7), np.uint8))
    bg = cv2.inpaint(f4, hole, 5, cv2.INPAINT_TELEA)
    out = [np.asarray(f) for f in frames5]
    for t in range(5, n_frames):
        im = bg.copy()
        for M, P in zip(obs_masks, preds):
            m4 = M[-1]
            if P is None: im[m4] = f4[m4]; continue
            c4 = centroid(m4); p = P[min(t - 5, len(P) - 1)]; dx, dy = int(round(p[0] - c4[0])), int(round(p[1] - c4[1]))
            ys, xs = np.nonzero(m4); ys2, xs2 = ys + dy, xs + dx; ok = (ys2 >= 0) & (ys2 < H) & (xs2 >= 0) & (xs2 < W)
            im[ys2[ok], xs2[ok]] = f4[ys[ok], xs[ok]]
        out.append(im)
    return out

def latent_mask(obs_masks, preds, horizon, lat_shape, dilate_px=24, swept=False):
    """(1,1,T,h,w) float mask: object neighbourhood (observed + predicted positions) on the latent frames covering frames 5..4+horizon"""
    _, _, T, h, w = lat_shape; H, W = obs_masks[0].shape[1:]; m = np.zeros((T, h, w), np.float32)
    last_px = 4 + horizon; lat_frames = [k for k in range(2, T) if 4 * (k - 1) + 1 <= last_px]  # latent k covers pixel frames 4k-3..4k
    for k in lat_frames:
        acc = np.zeros((H, W), np.uint8)
        for M, P in zip(obs_masks, preds):
            if P is None: continue
            m4 = M[-1].astype(np.uint8); c4 = centroid(M[-1])
            # swept=True: everything the object passed through since frame 4 (where the model's own, lagging copy would appear -> ghosts)
            for t in (range(5, 4 * k + 1) if swept else range(4 * k - 3, 4 * k + 1)):
                if t < 5 or t - 5 >= len(P): continue
                p = P[t - 5]; A = np.float32([[1, 0, p[0] - c4[0]], [0, 1, p[1] - c4[1]]]); acc |= cv2.warpAffine(m4, A, (W, H))
            acc |= m4
        acc = cv2.dilate(acc, np.ones((dilate_px, dilate_px), np.uint8))
        m[k] = cv2.resize(acc.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.05
    return torch.from_numpy(m)[None, None]

@torch.no_grad()
def generate(pipe, frames5, prompt, neg, dev, ref_frames, lmask, steps=16, stop_frac=0.4, n_frames=49, gs=5.0, do_cfg=False):
    """official sampling loop (expand_timesteps branch; CFG with the official negative prompt if do_cfg)
    + masked latent replacement for steps with i < stop_frac*steps"""
    tdt = pipe.vae.dtype
    pe, ne = pipe.encode_prompt(prompt=prompt, negative_prompt=neg, do_classifier_free_guidance=do_cfg, num_videos_per_prompt=1, device=dev)
    pe = pe.to(tdt); ne = ne.to(tdt) if ne is not None else None
    pipe.scheduler.set_timesteps(steps, device=dev); ts = pipe.scheduler.timesteps
    vid = pipe.video_processor.preprocess(frames5, height=480, width=832).to(dev, tdt).unsqueeze(0).permute(0, 2, 1, 3, 4)
    latents, cond, cmask, _ = pipe.prepare_latents(vid, 1, pipe.vae.config.z_dim, 480, 832, n_frames, torch.float32, dev, None, None, None)
    noise0 = latents.clone()
    # reference latents of the pseudo-video, normalised exactly like the condition latents
    ref = pipe.video_processor.preprocess([__import__('PIL').Image.fromarray(f) for f in ref_frames], height=480, width=832).to(dev, tdt).unsqueeze(0).permute(0, 2, 1, 3, 4)
    from fastvideo.models.wan_v2v.pipeline_wan_v2v import retrieve_latents
    z = retrieve_latents(pipe.vae.encode(ref), sample_mode='argmax').float()
    mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev); std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
    z = (z - mean) * std
    lm = lmask.to(dev).float(); n_guided = int(round(stop_frac * steps))
    for i, t in enumerate(ts):
        inp = ((1 - cmask) * cond + cmask * latents).to(tdt)
        tt = (cmask[0][0][:, ::2, ::2] * t).flatten().unsqueeze(0)
        with torch.autocast('cuda', torch.bfloat16):
            npred = pipe.transformer(hidden_states=inp, timestep=tt, encoder_hidden_states=pe, encoder_hidden_states_image=None, attention_kwargs=None, return_dict=False)[0]
            if do_cfg:
                nu = pipe.transformer(hidden_states=inp, timestep=tt, encoder_hidden_states=ne, encoder_hidden_states_image=None, attention_kwargs=None, return_dict=False)[0]
                npred = nu + gs * (npred - nu)
        latents = pipe.scheduler.step(npred, t, latents, return_dict=False)[0]
        if i < n_guided:
            s_next = pipe.scheduler.sigmas[i + 1].to(dev).float()
            zt = (1 - s_next) * z + s_next * noise0
            latents = lm * zt + (1 - lm) * latents
    latents = (1 - cmask) * cond + cmask * latents
    x = latents.to(pipe.vae.dtype) / std.to(pipe.vae.dtype) + mean.to(pipe.vae.dtype)
    video = pipe.vae.decode(x, return_dict=False)[0]
    return pipe.video_processor.postprocess_video(video, output_type='np')[0]
