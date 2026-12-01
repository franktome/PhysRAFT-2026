"""Physics-engine backends for simulate-then-render (inputs: the 5 observed frames only; same interface as sim2d.simulate).
  side view (PhysBench)  : pymunk (Chipmunk2D). Static structure from sim2d.parse_scene -> contour segments; balls -> circle bodies
                           with mass, moment of inertia, friction, restitution (rolling and bouncing come from the engine).
  floor plane (others)   : MuJoCo, in 3D. Depth-Anything-3 (da3/<sid>.npz, frame 4) gives the camera and, via RANSAC, the floor plane.
                           Each object is lifted from its mask: ground contact = ray through the mask's bottom-centre hitting the floor,
                           height/width from the mask extent at that depth, sphere if round else box; objects not resting on the floor
                           (depth clearly in front of the floor point below them) are 'flying' (gravity compensated). Initial velocity
                           = KF (with motion onset) on the per-frame 3D positions. Uniform density (masses are not observable).
                           Simulated 3D centres are projected back with the camera; a constant offset aligns frame 4 with the observed
                           2D centroid.
Returns (tracks of the tracked objects, extras [(mask, track)], info); tracks are (49,2) pixel centroids, frames 0..4 observed."""
import numpy as np, cv2
from sim2d import prepare, _round
from kalman import predict, onset

# ---------------------------------------------------------------- pymunk (side view)
def sim_pymunk(frames, obj_masks, fps, n_frames=49, sub=20, elasticity=0.45, friction=0.6, g_prior=0.6):
    import pymunk
    obstacles, bodies, g, _ = prepare(frames, obj_masks, gravity=True, g_prior=g_prior)
    space = pymunk.Space(); space.gravity = (0.0, g * fps * fps)  # image y points down; px/s^2
    n, lab = cv2.connectedComponents(obstacles.astype(np.uint8), 8)
    for i in range(1, n):
        cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            c = cv2.approxPolyDP(c, 1.5, True)[:, 0].astype(float)
            for a, b in zip(c, np.roll(c, -1, 0)):
                sg = pymunk.Segment(space.static_body, tuple(a), tuple(b), 1.5); sg.elasticity = elasticity; sg.friction = friction; space.add(sg)
    handles = []
    for b in bodies:
        if b is None or b['fixed']: handles.append(None); continue
        m = b['r'] ** 2; bd = pymunk.Body(m, pymunk.moment_for_circle(m, 0, b['r']))
        bd.position = tuple(b['p']); v = b['v'] * fps
        if b.get('extra') is not None and not b['at_rest']: v = np.array([0., g * 4.0 * fps])
        bd.velocity = tuple(v); sh = pymunk.Circle(bd, b['r'] * 0.95); sh.elasticity = elasticity; sh.friction = friction
        space.add(bd, sh); handles.append(bd)
    tracks = [None if b is None else [tuple(x) for x in b['obs']] for b in bodies]
    dt = 1.0 / (fps * sub)
    for t in range(5, n_frames):
        for _ in range(sub): space.step(dt)
        for k, (b, h) in enumerate(zip(bodies, handles)):
            if b is None: continue
            tracks[k].append(tuple(b['obs'][-1]) if h is None else (h.position.x, h.position.y))
    return _out(tracks, bodies, obj_masks, dict(engine='pymunk', g_px_f2=g))

# ---------------------------------------------------------------- MuJoCo (floor plane, 3D)
def _rays(K, uv):
    uv = np.atleast_2d(uv).astype(float); return np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))], 1)

def _floor_plane(depth, K, bg_mask, iters=400, seed=0):
    ys, xs = np.nonzero(bg_mask); rng = np.random.default_rng(seed)
    sel = rng.choice(len(ys), min(20000, len(ys)), replace=False); uv = np.stack([xs[sel], ys[sel]], 1)
    P = _rays(K, uv) * depth[ys[sel], xs[sel]][:, None]; thr = 0.01 * np.median(P[:, 2]); best = (0, None)
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]; nrm = np.cross(b - a, c - a); nn = np.linalg.norm(nrm)
        if nn < 1e-9: continue
        nrm /= nn; inl = np.abs((P - a) @ nrm) < thr
        if inl.sum() > best[0]: best = (inl.sum(), inl)
    Q = P[best[1]]; cen = Q.mean(0); nrm = np.linalg.svd(Q - cen)[2][-1]
    if nrm @ (-cen) < 0: nrm = -nrm  # normal points to the camera side (= up for a floor seen from above)
    return nrm, cen, float(best[0] / len(P))

def _hit_plane(ray, nrm, cen):
    t = (nrm @ cen) / (nrm @ ray); return ray * t

def sim_mujoco(frames, obj_masks, da3, fps, n_frames=49, sub=10, mu_rest=0.3, obj_height_m=0.5, flying_ratio=0.8, allow_flying=False, mu_fixed=None):
    import mujoco
    obstacles, bodies, _, _ = prepare(frames, obj_masks, gravity=False)
    depth, K = da3['depth'][4], da3['K']; H, W = depth.shape
    allm = np.zeros((H, W), np.uint8)
    for b in bodies:
        if b is not None: allm |= cv2.dilate(b['mask'].astype(np.uint8), np.ones((15, 15), np.uint8))
    nrm, cen, inl = _floor_plane(depth, K, allm == 0)
    ex = np.array([1., 0, 0]) - nrm[0] * nrm; ex /= np.linalg.norm(ex); ey = np.cross(nrm, ex); R = np.stack([ex, ey, nrm])  # world <- camera
    to_w = lambda p: R @ (p - cen); to_c = lambda q: R.T @ q + cen
    def lift(mask):
        ys, xs = np.nonzero(mask)
        if len(ys) < 10: return None
        yb = ys.max(); bot = xs[ys >= yb - max(2, int(0.05 * (yb - ys.min())))].mean()
        G = _hit_plane(_rays(K, [bot, yb])[0], nrm, cen)                 # ground contact (camera coords)
        dobj = np.median(depth[ys, xs]); dfloor = G[2]
        top = _rays(K, [xs[ys == ys.min()].mean(), ys.min()])[0]
        # height: point on the top ray closest to the vertical line through G
        A = np.stack([top, -nrm], 1); s, h = np.linalg.lstsq(A, G, rcond=None)[0]; h = abs(h)
        wpx = xs.max() - xs.min(); w = wpx * dfloor / K[0, 0]
        # resting objects: the depth of their bottom rows matches the floor plane at those pixels; flying ones are clearly in front
        bsel = ys >= yb - max(2, int(0.1 * (yb - ys.min()))); ub = np.stack([xs[bsel], ys[bsel]], 1)
        Pf = np.array([_hit_plane(r_, nrm, cen)[2] for r_ in _rays(K, ub)]); flying = allow_flying and np.median(depth[ys[bsel], xs[bsel]] / Pf) < flying_ratio
        if flying:  # not resting on the floor: lift from the object's own depth
            c = _rays(K, [xs.mean(), ys.mean()])[0] * dobj; return dict(c=to_w(c), h=max(h, 1e-3), w=w, flying=True)
        return dict(c=to_w(G) + np.array([0, 0, h / 2]), h=max(h, 1e-3), w=max(w, 1e-3), flying=False)
    objs = []
    for b in bodies:
        if b is None: objs.append(None); continue
        L = [lift(m) for m in b.get('masks', np.repeat(b['mask'][None], 5, 0))]  # resting non-ball objects are dynamic bodies here
        if any(x is None for x in L): objs.append(None); continue
        C = np.array([x['c'] for x in L]); L4 = L[-1]
        st = onset(C[:, :2]); vxy = (predict(C[:, :2], 2)[0][0] - C[-1, :2]) if len(C) - st >= 2 else np.zeros(2)
        moving = np.linalg.norm(b['obs'][-1] - b['obs'][-2]) >= 0.5 or np.linalg.norm(b['obs'][-1] - b['obs'][0]) >= 2
        if not moving: vxy = np.zeros(2)
        vz = (C[-1, 2] - C[-2, 2]) if L4['flying'] and moving else 0.0
        # friction from the observed deceleration (px/f^2 along the motion, KF) -> world units; self-propelled / rolling things get ~0
        bv, ba = b.get('v', np.zeros(2)), b.get('a', np.zeros(2))  # resting non-ball objects come from sim2d.prepare without a velocity
        sp = np.linalg.norm(bv); dec_px = max(0.0, -float(np.dot(ba, bv)) / sp) if moving and sp > 0.5 else None
        objs.append(dict(c=C[-1], v=np.array([vxy[0], vxy[1], vz]) * fps, h=L4['h'], w=L4['w'], flying=L4['flying'], round=_round(b['mask']),
                         dec_w=None if dec_px is None else dec_px * float(np.linalg.norm(vxy)) / max(sp, 1e-6) * fps * fps))
    # metric scale from an assumed typical object height (masses / gravity need units); friction from an observed deceleration if any
    hs = [o['h'] for o in objs if o is not None and not o['flying']]; scale = obj_height_m / np.median(hs) if hs else 1.0
    g = 9.81
    geoms = []
    for i, o in enumerate(objs):
        if o is None: continue
        c = o['c'] * scale; hh = max(o['h'] * scale / 2, 0.02); ww = max(o['w'] * scale / 2, 0.02)
        if not o['flying']: c[2] = hh
        gtype = f'type="sphere" size="{hh:.4f}"' if o['round'] else f'type="box" size="{ww:.4f} {ww:.4f} {hh:.4f}"'
        if mu_fixed is not None: mu, roll = mu_fixed, 0.002                 # one friction value for the scene
        elif o['dec_w'] is None: mu, roll = mu_rest, 0.002                  # at rest: Coulomb sliding once hit
        else:
            a_w = o['dec_w'] * scale; mu = float(np.clip(a_w / g, 0.0, 0.8)); roll = float(np.clip(a_w * hh / g, 0.0, 0.05))
        geoms.append(f'<body name="b{i}" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" gravcomp="{1 if o["flying"] else 0}"><freejoint name="j{i}"/>'
                     f'<geom {gtype} density="1000" friction="{mu:.4f} 0.0001 {roll:.5f}" condim="6"/></body>')
    xml = (f'<mujoco><option timestep="{1.0 / (fps * sub):.6f}" gravity="0 0 {-g}"/><worldbody>'
           f'<geom type="plane" size="1000 1000 0.1" friction="0 0 0" condim="6"/>{"".join(geoms)}</worldbody></mujoco>')
    model = mujoco.MjModel.from_xml_string(xml); data = mujoco.MjData(model)
    for i, o in enumerate(objs):
        if o is None: continue
        j = model.joint(f'j{i}'); data.qvel[j.dofadr[0]:j.dofadr[0] + 3] = o['v'] * scale
    def proj_w(x):
        q = to_c(x / scale); p = K @ q; return p[:2] / p[2]
    for i, o in enumerate(objs):  # rescale the lifted 3D velocity so its image projection matches the observed 2D velocity (cancels depth-scale error)
        if o is None or not np.any(o['v']): continue
        j = model.joint(f'j{i}'); v = data.qvel[j.dofadr[0]:j.dofadr[0] + 3].copy(); x = data.body(f'b{i}').xipos.copy() if False else model.body(f'b{i}').pos.copy()
        d2 = np.linalg.norm(proj_w(x + v / fps) - proj_w(x)); o2 = np.linalg.norm(bodies[i].get('v', np.zeros(2)))
        if d2 > 1e-6 and o2 > 0: data.qvel[j.dofadr[0]:j.dofadr[0] + 3] = v * float(np.clip(o2 / d2, 0.1, 10.0))
    mujoco.mj_forward(model, data)
    def proj(i):
        q = to_c(data.body(f'b{i}').xpos / scale); p = K @ q; return p[:2] / p[2]
    off = {i: np.asarray(bodies[i]['obs'][-1], float) - proj(i) for i, o in enumerate(objs) if o is not None}
    tracks = [None if b is None else [tuple(x) for x in b['obs']] for b in bodies]
    for t in range(5, n_frames):
        for _ in range(sub): mujoco.mj_step(model, data)
        for i, b in enumerate(bodies):
            if b is None: continue
            tracks[i].append(tuple(b['obs'][-1]) if objs[i] is None else tuple(proj(i) + off[i]))
    return _out(tracks, bodies, obj_masks, dict(engine='mujoco', floor_inlier_frac=inl, scale=float(scale), n_flying=sum(1 for o in objs if o and o['flying'])))

def _out(tracks, bodies, obj_masks, info):
    tracks = [None if tr is None else np.array(tr) for tr in tracks]; nt = len(obj_masks)
    for k, tr in enumerate(tracks):
        if tr is None: continue
        bad = ~np.isfinite(tr).all(1) | (np.abs(tr - [416, 240]) > [1500, 1500]).any(1)
        if bad.any(): tr[np.argmax(bad):] = tr[max(np.argmax(bad) - 1, 4)]; info['clamped'] = info.get('clamped', 0) + 1
    extras = [(b['extra'], tracks[k]) for k, b in enumerate(bodies) if k >= nt and b is not None]
    return tracks[:nt], extras, info

def simulate(frames, obj_masks, fps, regime, da3=None, **kw):
    return sim_pymunk(frames, obj_masks, fps, **kw) if regime == 'side' else sim_mujoco(frames, obj_masks, da3, fps, **kw)
