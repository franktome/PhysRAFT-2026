"""test20 table for one config: TO_pen / IoU / coverage / vel_err from rec.json (eval_models.py definitions, both objects) and the
official PhysRVG metrics (object_1 only; same definitions as finetune/src/official_metrics.py). Usage: python test20_metrics.py <cfg> [<dir with <sid>/{metrics.json|s0/rec.json}> <label>]"""
import json, os, sys, math
import numpy as np, imageio
E = os.environ.get('TESTTIME_WORK') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); cfg = sys.argv[1]; ext = sys.argv[2] if len(sys.argv) > 2 else None
def m(p): return [np.asarray(f)[..., 0] > 127 for f in imageio.get_reader(p)]
def c(x): ys, xs = np.nonzero(x); return [int(xs.mean()), int(ys.mean())] if len(xs) >= 10 else [-1, -1]
rows = []
for l in open(f'{E}/data/test20.jsonl'):
    s = json.loads(l); od = f'{ext}/{s["sid"]}' if ext else f'{E}/pool/test20/{cfg}/{s["sid"]}/s0'; r = json.load(open(f'{od}/metrics.json' if ext else f'{od}/rec.json'))
    G, P = m(os.path.join(os.path.dirname(s['path']), 'mask_object_1.mp4')), m(f'{od}/gen_mask_1.mp4'); n = min(len(G), len(P))
    iou = [((G[k] & P[k]).sum() / (G[k] | P[k]).sum()) if (G[k] | P[k]).sum() else 0.0 for k in range(n)]
    L = [math.hypot(c(P[k])[0] - c(G[k])[0], c(P[k])[1] - c(G[k])[1]) for k in range(5, n) if c(P[k])[0] != -1]
    rows.append(dict(sid=s['sid'], dataset=s['dataset'], origin=s['origin'], TO_pen=r['TO_penalized'], TO_off=float(np.mean(L)) if L else 50.0,
                     IoU_off=float(np.mean(iou)), IoU=r['IoU'], coverage=r['coverage'], vel_err=r['vel_err']))
K = ['TO_pen', 'TO_off', 'IoU_off', 'IoU', 'coverage', 'vel_err']
ds = ['ComPhy', 'DynSuperCLEVR', 'PhysBench', 'Physion++']
S = {d: {k: float(np.mean([x[k] for x in rows if x['dataset'] == d and x[k] is not None])) for k in K} for d in ds}
S['macro'] = {k: float(np.mean([S[d][k] for d in ds])) for k in K}
json.dump(dict(cfg=cfg, rows=rows, summary=S), open(f'{E}/results/test20_{cfg}.json', 'w'), indent=1)
names = {'TO_pen': 'TO_pen ↓', 'TO_off': '공식 TO ↓', 'IoU_off': '공식 IoU ↑', 'IoU': 'IoU ↑', 'coverage': 'coverage', 'vel_err': '속도 오차 ↓'}
print('| test20 (' + cfg + ') | ' + ' | '.join(ds + ['macro']) + ' |')
for k in K: print(f'| {names[k]} | ' + ' | '.join((f'{S[d][k]:.3f}' if k in ('IoU_off', 'IoU', 'coverage') else f'{S[d][k]:.1f}') for d in ds + ['macro']) + ' |')
print('n per dataset', {d: sum(x['dataset'] == d for x in rows) for d in ds})
