"""Collision-event extraction shared by metric and RAFT-collision selection : velocity-change events (|dv| >= max(3 px/frame, 0.5 |v|)) and first contact of the two 6px-dilated masks, frames 6-46."""
import numpy as np, imageio, cv2
TOL_T, MIN_GAP, T0, T1 = 4, 4, 5, 45; KER = np.ones((13, 13), np.uint8)
def masks(p): return [np.asarray(f)[..., 0] > 127 for f in imageio.get_reader(p)][:49]
def cen(m): ys, xs = np.nonzero(m); return np.array([xs.mean(), ys.mean()]) if len(xs) >= 10 else None
def smooth(tr):
    out = [None] * len(tr)
    for t in range(len(tr)):
        w = [tr[k] for k in range(max(0, t - 1), min(len(tr), t + 2)) if tr[k] is not None]
        if tr[t] is not None and w: out[t] = np.mean(w, 0)
    return out
def vel_events(tr):
    s = smooth(tr); v = [None] * len(s)
    for t in range(1, len(s)):
        if s[t] is not None and s[t - 1] is not None: v[t] = s[t] - s[t - 1]
    score = {}
    for t in range(max(T0, 2), min(T1, len(v) - 2) + 1):
        a, b = v[t - 1], v[t + 1]
        if a is None or b is None: continue
        dv = np.linalg.norm(b - a)
        if dv >= max(3.0, 0.5 * np.linalg.norm(a)): score[t] = dv
    ev = []
    for t in sorted(score, key=lambda k: -score[k]):
        if all(abs(t - u) >= MIN_GAP for u in ev): ev.append(t)
    return sorted(ev)
def contact_event(m1, m2):
    for t in range(T0, min(T1, len(m1) - 1, len(m2) - 1) + 1):
        if (cv2.dilate(m1[t].astype(np.uint8), KER) & cv2.dilate(m2[t].astype(np.uint8), KER)).any():
            if t == T0 and (cv2.dilate(m1[t - 1].astype(np.uint8), KER) & cv2.dilate(m2[t - 1].astype(np.uint8), KER)).any(): return None
            return t
    return None
def events(M):
    tr = [[cen(m) for m in M[j]] for j in (0, 1)]
    ev = [(t, ('v', j)) for j in (0, 1) for t in vel_events(tr[j])]
    c = contact_event(M[0], M[1])
    if c is not None: ev.append((c, ('c', None)))
    ev.sort(); merged = []
    for t, k in ev:
        if not merged or t - merged[-1][0] >= MIN_GAP: merged.append((t, k))
    return merged, tr, ev
def diam(GM): return [max(20.0, 2 * np.sqrt(np.mean([m.sum() for m in GM[j][T0:] if m.sum() > 0] or [0]) / np.pi)) for j in (0, 1)]
def reproduced(gev, gtr, D, str_, sall):
    def ok(t, k):
        if k[0] == 'c': hit = any(kk[0] == 'c' and abs(tt - t) <= TOL_T for tt, kk in sall); objs = (0, 1)
        else: hit = any(kk == k and abs(tt - t) <= TOL_T for tt, kk in sall); objs = (k[1],)
        if not hit: return False
        for j in objs:
            a, b = str_[j][t] if t < len(str_[j]) else None, gtr[j][t]
            if a is None or b is None or np.linalg.norm(a - b) > D[j]: return False
        return True
    return [ok(t, k) for t, k in gev[:3]]
