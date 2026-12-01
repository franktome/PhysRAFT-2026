"""Image-plane 2D rigid-body simulator for 'simulate-then-render'. Inputs come only from the observed frames 0..4:
  scene parsing (frame 4 vs the background colour):
    obstacles : static structure (ramps, pillars, floor), plus tracked objects that are at rest and not ball-like (e.g. a ramp)
    balls     : round, saturated blobs -- the tracked objects and any other ball in the scene (simulated too, so they do not freeze)
    ignored   : non-ball blobs smaller than 3 balls (shadows, thin pillars -- those sit at another depth in PhysBench)
  dynamics  : circles (radius from mask area); tracked objects start from the KF state at frame 4 (kalman.py, with motion onset);
              a ball at rest that is supported by structure stays at rest until hit; an unsupported one falls
  gravity   : on for side-view scenes (PhysBench); magnitude = KF vertical acceleration of a falling object, else a prior
  contacts  : distance transform of the obstacle mask (restitution e_wall, rolling friction mu_wall); circle-circle impulses
              conserving momentum (mass ~ r^3, restitution e_pair)
Returns the centroid tracks (frames 0..n-1; 0..4 = observed) of the tracked objects and of the extra balls (with their masks)."""
import numpy as np, cv2
from kalman import predict, onset

def _bg_colour(f4):
    q = (f4 // 16).reshape(-1, 3); key = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]; keys, cnt = np.unique(key, return_counts=True)
    return f4.reshape(-1, 3)[key == keys[np.argmax(cnt)]].mean(0)

def _round(comp):
    cs, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs: return False
    c = max(cs, key=cv2.contourArea); A = cv2.contourArea(c); P = cv2.arcLength(c, True); x, y, w, h = cv2.boundingRect(c)
    return P > 0 and 4 * np.pi * A / P ** 2 > 0.7 and 0.6 < w / max(h, 1) < 1.6

def parse_scene(frames, obj_masks, thr=45, dil=9, floor=False):
    f4 = frames[-1].astype(np.int16); f0 = frames[0].astype(np.int16); H, W = f4.shape[:2]
    bg = _bg_colour(f4); diff = np.abs(f4 - bg).sum(2) > thr; bright = f4.sum(2)
    hsv = cv2.cvtColor(frames[-1], cv2.COLOR_RGB2HSV); sat = hsv[..., 1]
    moving = np.abs(f4 - f0).sum(2) > 30
    objs = np.zeros((H, W), np.uint8)
    for M in obj_masks:
        for m in M: objs |= m.astype(np.uint8)
    objs = cv2.dilate(objs, np.ones((dil, dil), np.uint8)) > 0
    ball_area = max(max(int(M[-1].sum()) for M in obj_masks), 50); min_area = max(min(int(M[-1].sum()) for M in obj_masks), 50)
    cand = cv2.morphologyEx((diff & ~objs).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
    obstacles = np.zeros((H, W), bool); extras = []
    for i in range(1, n):
        comp = lab == i; area = stats[i, cv2.CC_STAT_AREA]
        if area < 30: continue
        if floor:  # floor-plane scene: no static structure; compact object-sized blobs away from the image border are bodies
            x, y, w, h = stats[i, :4]; solid = area / max(w * h, 1)
            if (0.3 * min_area < area < 2 * ball_area and solid > 0.45 and moving[comp].mean() < 0.3
                    and x > 2 and y > 2 and x + w < W - 2 and y + h < H - 2): extras.append(comp)
            continue
        is_ball = area < 4 * ball_area and _round(comp) and sat[comp].mean() > 60
        if is_ball: extras.append(comp); continue
        if moving[comp].mean() > 0.3: continue                      # something moving that is not a ball: leave it to the model
        # small non-ball blobs are shadows or thin pillars; in these side-view scenes pillars sit at another depth (balls pass them)
        if area < 3 * ball_area: continue
        obstacles |= comp
    return obstacles, extras

class Scene:
    def __init__(self, obstacles):
        self.H, self.W = obstacles.shape
        self.D = cv2.distanceTransform((~obstacles).astype(np.uint8), cv2.DIST_L2, 5)  # distance to the nearest obstacle pixel
        self.gy, self.gx = np.gradient(cv2.GaussianBlur(self.D, (5, 5), 0))
    def probe(self, p):
        x, y = int(np.clip(p[0], 0, self.W - 1)), int(np.clip(p[1], 0, self.H - 1))
        n = np.array([self.gx[y, x], self.gy[y, x]]); nn = np.linalg.norm(n)
        return self.D[y, x], (n / nn if nn > 1e-6 else np.array([0., -1.]))
    def supported(self, p, r):
        x, y = int(np.clip(p[0], 0, self.W - 1)), int(np.clip(p[1] + r + 3, 0, self.H - 1)); return self.D[y, x] < 3

def prepare(frames, obj_masks, gravity=True, g_prior=0.6, decel=True, hit_fr=0.0):
    """scene parsing + initial body states from the observed frames (shared by this simulator and the engine backends in physim.py)"""
    obstacles, extra_masks = parse_scene(frames, obj_masks, floor=not gravity)
    bodies = []  # tracked objects first (index-aligned with obj_masks), then extra balls
    for M in obj_masks:
        c = [np.argwhere(m).mean(0)[::-1] if m.sum() >= 10 else None for m in M]
        if any(x is None for x in c): bodies.append(None); continue
        c = np.array(c); seg = c[onset(c):]
        mu, _ = predict(c, 2)
        v = mu[0] - c[-1] if len(seg) >= 2 else np.zeros(2); a = mu[1] - 2 * mu[0] + c[-1]
        at_rest = np.linalg.norm(c[-1] - c[-2]) < 0.5 and np.linalg.norm(c[-1] - c[0]) < 2
        if at_rest: v = np.zeros(2)
        if at_rest and not _round(M[-1]):   # e.g. a ramp mistaken for an object: it is structure, not a body
            obstacles = obstacles | M[-1]; bodies.append(dict(fixed=True, obs=c, mask=M[-1])); continue
        r = np.sqrt(M[-1].sum() / np.pi)
        sp = np.linalg.norm(v); fr = 0.0
        if not gravity and decel and sp > 0.5: fr = float(np.clip(-np.dot(a, v) / sp, 0.0, 0.5 * sp / 10))  # sliding deceleration (px/f^2)
        bodies.append(dict(p=c[-1].astype(float), v=v.astype(float), a=a, r=r, m=r ** 3, obs=c, at_rest=at_rest, fixed=False, fr=fr, mask=M[-1], masks=M))
    for m in extra_masks:
        p = np.argwhere(m).mean(0)[::-1]; r = np.sqrt(m.sum() / np.pi)
        bodies.append(dict(p=p.astype(float), v=np.zeros(2), a=np.zeros(2), r=r, m=r ** 3, obs=np.repeat(p[None], 5, 0), at_rest=True, fixed=False, extra=m, fr=0.0, mask=m, masks=np.repeat(m[None], 5, 0)))
    sc = Scene(obstacles)
    g = 0.0
    if gravity:
        ays = [b['a'][1] for b in bodies if b and not b['fixed'] and b['v'][1] > 0.5 and b['a'][1] > 0.05]
        g = float(np.median(ays)) if ays else g_prior
    for b in bodies:  # balls at rest on structure stay put until hit; unsupported ones fall (already started at frame 0)
        if b and not b['fixed']: b['free'] = (not b['at_rest']) or not sc.supported(b['p'], b['r'])
        if b and not b['fixed'] and b.get('extra') is not None and b['free']: b['v'] = np.array([0., g * 4.0])
    for b in bodies:  # floor plane: a body that was at rest slides with Coulomb friction once hit (px/f^2)
        if b and not b['fixed'] and b['at_rest'] and not gravity: b['fr'] = hit_fr
    return obstacles, bodies, g, sc

def simulate(frames, obj_masks, n_frames=49, gravity=True, g_prior=0.6, e_wall=0.35, mu_wall=0.05, e_pair=0.6, sub=10, decel=True, hit_fr=0.0):
    """gravity=True: side-view scene (static structure + gravity). gravity=False: floor-plane scene (no structure, sliding friction
    estimated from the observed deceleration, every object-sized blob is a body)"""
    obstacles, bodies, g, sc = prepare(frames, obj_masks, gravity, g_prior, decel, hit_fr)
    dyn = [b for b in bodies if b and not b['fixed']]
    tracks = [None if b is None else [tuple(x) for x in b['obs']] for b in bodies]
    dt = 1.0 / sub
    for t in range(5, n_frames):
        for _ in range(sub):
            for b in dyn:
                if not b['free']: continue
                b['v'][1] += g * dt
                if b['fr'] > 0:
                    sp = np.linalg.norm(b['v']); b['v'] *= max(0.0, sp - b['fr'] * dt) / sp if sp > 0 else 0.0
                b['p'] += b['v'] * dt
                d, nrm = sc.probe(b['p'])
                if d < b['r']:
                    b['p'] += nrm * (b['r'] - d); vn = np.dot(b['v'], nrm)
                    if vn < 0: b['v'] = b['v'] - (1 + e_wall) * vn * nrm
                    b['v'] = b['v'] - mu_wall * dt * (b['v'] - np.dot(b['v'], nrm) * nrm)
            for i in range(len(dyn)):
                for j in range(i + 1, len(dyn)):
                    A, B = dyn[i], dyn[j]; dvec = B['p'] - A['p']; dist = np.linalg.norm(dvec)
                    if 0 < dist < A['r'] + B['r']:
                        nrm = dvec / dist; rel = np.dot(A['v'] - B['v'], nrm)
                        if rel > 0:
                            J = (1 + e_pair) * rel / (1 / A['m'] + 1 / B['m']); A['v'] -= J / A['m'] * nrm; B['v'] += J / B['m'] * nrm
                            A['free'] = B['free'] = True
                        ov = A['r'] + B['r'] - dist; A['p'] -= nrm * ov * B['m'] / (A['m'] + B['m']); B['p'] += nrm * ov * A['m'] / (A['m'] + B['m'])
        for k, b in enumerate(bodies):
            if b is None: continue
            tracks[k].append(tuple(b['obs'][-1]) if b['fixed'] else tuple(b['p']))
    tracks = [None if tr is None else np.array(tr) for tr in tracks]
    nt = len(obj_masks)
    extras = [(b['extra'], tracks[k]) for k, b in enumerate(bodies) if k >= nt]
    return tracks[:nt], extras, dict(g=g, obstacle_frac=float(obstacles.mean()), n_extra=len(extras), obstacles=obstacles)
