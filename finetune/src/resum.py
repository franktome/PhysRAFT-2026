"""Recompute summary.json from per-scene metrics.json exactly as eval_models.py does (used after sharded --only runs).
Usage: python3 code/resum.py <split> <seed> <tag> <lora>"""
import json, os, sys, numpy as np
E = os.environ.get('FINETUNE_WORK') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); split, seed, tag, lora = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
scenes = [json.loads(l) for l in open(f'{E}/data/{split}.jsonl')]; out = f'{E}/eval/{split}_seed{seed}/{tag}'
rows = [json.load(open(f"{out}/{s['sid']}/metrics.json")) for s in scenes]
K = ['TO', 'TO_penalized', 'IoU', 'coverage', 'vel_err']; summ = {}
for dname in sorted(set(r['dataset'] for r in rows)):
    R = [r for r in rows if r['dataset'] == dname]
    summ[dname] = {k: float(np.mean([r[k] for r in R if r[k] is not None])) if any(r[k] is not None for r in R) else None for k in K}
    summ[dname]['n'] = len(R); summ[dname]['n_TO_defined'] = sum(r['TO'] is not None for r in R)
summ['macro'] = {k: float(np.mean([summ[d][k] for d in summ if summ[d][k] is not None])) for k in K}
json.dump(dict(tag=tag, lora=lora, split=split, seed=seed, n=len(rows), sharded=True, summary=summ), open(f'{out}/summary.json', 'w'), indent=1)
print(tag, split, seed, 'n', len(rows), json.dumps({k: round(v, 3) for k, v in summ['macro'].items()}))
