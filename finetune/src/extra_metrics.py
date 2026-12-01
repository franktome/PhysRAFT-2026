"""Post-hoc diagnostics from saved eval outputs (no regeneration), future frames 5..48, both supervised objects:
  overlap_err : mean max(0, overlap_gen - overlap_GT - 0.1), overlap = |m1&m2|/min(|m1|,|m2|)   (pass-through / merging; 0 is best)
  area_err    : mean |log(area_gen/area_GT)| over frames where both masks exist, clipped at log 4      (merging / shrinking; 0 is best)
  color_dE    : mean CIELAB distance between mean colour inside the generated mask and inside the GT mask at the same frame
                (identity / appearance change; lower is better)
Usage: python extra_metrics.py eval/dev_seed42 [tag ...]"""
import json, os, sys, glob, math, numpy as np, imageio, cv2
E = os.environ.get('FINETUNE_WORK') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); root = f'{E}/{sys.argv[1]}'; want = sys.argv[2:]
import re as _re; split = _re.search(r'/([A-Za-z0-9]+?)_seed[0-9]+', root).group(1); scenes = [json.loads(l) for l in open(f'{E}/data/{split}.jsonl')]
def masks(p): return [np.asarray(f)[..., 0] > 127 for f in imageio.get_reader(p)]
def frames(p): return [cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2LAB).astype(np.float32) for f in imageio.get_reader(p)]
def ovr(a, b):
    m = min(a.sum(), b.sum()); return (a & b).sum() / m if m > 0 else None
out_all = {}
for td in sorted(glob.glob(f'{root}/*')):
    tag = os.path.basename(td)
    if not os.path.exists(f'{td}/summary.json') or (want and tag not in want): continue
    res = []
    for s in scenes:
        sd = f"{td}/{s['sid']}"; g = os.path.dirname(s['path'])
        if not os.path.exists(f'{sd}/gen_mask_1.mp4'): continue
        G1, G2, S1, S2 = masks(f'{g}/mask_object_1.mp4'), masks(f'{g}/mask_object_2.mp4'), masks(f'{sd}/gen_mask_1.mp4'), masks(f'{sd}/gen_mask_2.mp4')
        GV, SV = frames(s['path']), frames(f'{sd}/gen.mp4'); n = min(len(G1), len(S1), 49)
        ov, ar, ce = [], [], []
        for t in range(5, n):
            og, os_ = ovr(G1[t], G2[t]), ovr(S1[t], S2[t])
            if og is not None and os_ is not None: ov.append(max(0.0, os_ - og - 0.1))
            for gm, sm in ((G1[t], S1[t]), (G2[t], S2[t])):
                if gm.sum() >= 10 and sm.sum() >= 10:
                    ar.append(min(math.log(4), abs(math.log(sm.sum() / gm.sum()))))
                    ce.append(float(np.linalg.norm(SV[t][sm].mean(0) - GV[t][gm].mean(0))))
        res.append(dict(sid=s['sid'], dataset=s['dataset'], overlap_err=float(np.mean(ov)) if ov else 0.0, area_err=float(np.mean(ar)) if ar else None, color_dE=float(np.mean(ce)) if ce else None))
    summ = {}
    for d in sorted(set(r['dataset'] for r in res)):
        R = [r for r in res if r['dataset'] == d]
        summ[d] = {k: float(np.mean([r[k] for r in R if r[k] is not None])) for k in ['overlap_err', 'area_err', 'color_dE']}
    summ['macro'] = {k: float(np.mean([summ[d][k] for d in summ])) for k in ['overlap_err', 'area_err', 'color_dE']}
    json.dump(dict(rows=res, summary=summ), open(f'{td}/extra_metrics.json', 'w'), indent=1); out_all[tag] = summ['macro']
    print(tag.ljust(16), {k: round(v, 3) for k, v in summ['macro'].items()})
