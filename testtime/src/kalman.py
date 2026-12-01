"""Constant-acceleration Kalman filter on 2D centroid tracks (per axis, state [p, v, a], white-jerk process noise).
Fitted on the observed frames 0..4 only; its short-horizon predictive distribution scores candidate futures (no GT used)."""
import numpy as np

def _FQ(q, model):
    if model == 'cv':  # white-acceleration model, state [p, v]
        return np.array([[1., 1.], [0., 1.]]), q * np.array([[1 / 4, 1 / 2], [1 / 2, 1.]]), np.diag([0., 100.])
    F = np.array([[1., 1., .5], [0., 1., 1.], [0., 0., 1.]])
    Q = q * np.array([[1 / 20, 1 / 8, 1 / 6], [1 / 8, 1 / 3, 1 / 2], [1 / 6, 1 / 2, 1.]])
    return F, Q, np.diag([0., 100., 10.])

def fit_predict(obs, horizon, q=0.05, r=1.5, model='ca'):
    """obs: (n,2) observed centroids (frames 0..n-1). Returns mean (horizon,2), var (horizon,2) for frames n..n+horizon-1,
    and the filter's innovation log-likelihood on the observed frames (used to weight the models)."""
    F, Q, P0 = _FQ(q, model); d = F.shape[0]; H = np.eye(d)[:1]; means, vars_, ll = [], [], 0.0
    for k in range(2):
        x = np.zeros(d); x[0] = obs[0, k]; P = P0.copy(); P[0, 0] = r ** 2
        for t in range(1, len(obs)):
            x = F @ x; P = F @ P @ F.T + Q
            S = float(H @ P @ H.T) + r ** 2; inn = obs[t, k] - float(H @ x); ll += -0.5 * (inn ** 2 / S + np.log(2 * np.pi * S))
            Kg = P @ H.T / S; x = x + (Kg * inn).ravel(); P = (np.eye(d) - Kg @ H) @ P
        m, v = [], []
        for _ in range(horizon):
            x = F @ x; P = F @ P @ F.T + Q; m.append(x[0]); v.append(P[0, 0] + r ** 2)
        means.append(m); vars_.append(v)
    return np.array(means).T, np.array(vars_).T, ll

def imm_predict(obs, horizon, q=0.05, r=1.5):
    """two-model (CV, CA) prediction weighted by each model's likelihood on the observed frames: a moment-matched Gaussian"""
    outs = [fit_predict(obs, horizon, q, r, m) for m in ('cv', 'ca')]
    lls = np.array([o[2] for o in outs]); w = np.exp(lls - lls.max()); w /= w.sum()
    mu = sum(wi * o[0] for wi, o in zip(w, outs)); var = sum(wi * (o[1] + (o[0] - mu) ** 2) for wi, o in zip(w, outs))
    return mu, var, w

def onset(obs, jump=4.0):
    """index after the last abrupt speed change in the observed frames (e.g. a ball launched at frame 3);
    the filter is fitted only on frames from there on, so the impulse is not extrapolated as sustained acceleration"""
    v = np.linalg.norm(np.diff(obs, axis=0), axis=1); start = 0
    for i in range(1, len(v)):
        if abs(v[i] - v[i - 1]) > jump and v[i - 1] < 1.0: start = i  # motion starts from rest at frame i
    return start

def predict(obs, horizon, q=0.05, r=1.5):
    """CA filter on the frames after the motion onset (CV when fewer than 3 such frames remain)"""
    obs = np.asarray(obs, float); st = onset(obs); seg = obs[st:]
    if len(seg) < 3: seg = obs[max(0, len(obs) - 2):]; return fit_predict(seg, horizon, q, r, 'cv')[:2]
    return fit_predict(seg, horizon, q, r, 'ca')[:2]

def nll(tracks, obs_tracks, horizon=8, miss_pen=50.0):
    """mean Gaussian NLL of tracks[o][5:5+h] under the KF fitted on obs_tracks[o][:5]; objects with missing observations are skipped"""
    tot, n = 0.0, 0
    for T, O in zip(tracks, obs_tracks):
        O = np.asarray(O, float)[:5]
        if (O[:, 0] < 0).any(): continue
        mu, var = predict(O, horizon)
        for i in range(horizon):
            p = np.asarray(T[5 + i], float)
            if p[0] < 0: tot += miss_pen
            else: tot += 0.5 * float(np.sum((p - mu[i]) ** 2 / var[i] + np.log(var[i])))
            n += 1
    return tot / max(n, 1)
