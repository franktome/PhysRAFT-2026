"""Post-hoc metrics with the OFFICIAL PhysRVG code definitions (fastvideo/reward/metric.py::calculate_iou_trajoffset), computed from the
saved masks of an evaluation directory (no regeneration):
  IoU_official : object_1 only, mean IoU over ALL 49 frames (observed frames 0-4 included), empty union -> 0
  TO_official  : object_1 only, official position_loss (collision weighting off, ignore_static off): frames 0-4 skipped,
                 frames where the generated object is missing are skipped, empty -> 50
(Our GT masks are already 49 frames at the clip fps, so the official 60-fps step=2 subsampling of GT masks is not applied.)
Usage: python official_metrics.py <eval_root e.g. eval/dev_seed42>"""
import json, os, sys, glob, math, numpy as np, imageio
E = os.environ.get('FINETUNE_WORK') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); root = sys.argv[1] if os.path.isabs(sys.argv[1]) else f'{E}/{sys.argv[1]}'
import re as _re; split = _re.search(r'/([A-Za-z0-9]+?)_seed[0-9]+', root).group(1); scenes = {json.loads(l)['sid']: json.loads(l) for l in open(f'{E}/data/{split}.jsonl')}
def m(path): return [np.asarray(f)[..., 0] > 127 for f in imageio.get_reader(path)]
def c(mask): ys, xs = np.nonzero(mask); return [int(xs.mean()), int(ys.mean())] if len(xs) >= 10 else [-1, -1]
for tagdir in sorted(glob.glob(f'{root}/*')):
    if not os.path.isdir(tagdir) or not os.path.exists(f'{tagdir}/summary.json'): continue
    rows = []
    for sid, s in scenes.items():
        g, p = os.path.join(os.path.dirname(s['path']), 'mask_object_1.mp4'), f'{tagdir}/{sid}/gen_mask_1.mp4'
        if not os.path.exists(p): continue
        G, P = m(g), m(p); n = min(len(G), len(P))
        ious = [((G[k] & P[k]).sum() / (G[k] | P[k]).sum()) if (G[k] | P[k]).sum() else 0.0 for k in range(n)]
        L = []
        for k in range(n):
            sc, gc = c(P[k]), c(G[k])
            if sc[0] == -1 or k <= 4: continue
            L.append(math.hypot(sc[0] - gc[0], sc[1] - gc[1]))
        rows.append(dict(sid=sid, dataset=s['dataset'], IoU_official=float(np.mean(ious)), TO_official=float(np.mean(L)) if L else 50.0))
    summ = {d: dict(IoU_official=float(np.mean([r['IoU_official'] for r in rows if r['dataset'] == d])), TO_official=float(np.mean([r['TO_official'] for r in rows if r['dataset'] == d])), n=sum(r['dataset'] == d for r in rows)) for d in sorted(set(r['dataset'] for r in rows))}
    summ['macro'] = {k: float(np.mean([summ[d][k] for d in summ])) for k in ['IoU_official', 'TO_official']}
    json.dump(dict(rows=rows, summary=summ), open(f'{tagdir}/official_metrics.json', 'w'), indent=1)
    print(os.path.basename(tagdir), json.dumps({d: {k: round(v, 3) for k, v in x.items()} for d, x in summ.items()}))
