# Multi-seed aggregate: python3 code/agg.py <split> <seeds comma> [tags...]  -> mean over seeds where available (n = #seeds found)
import json, os, sys, statistics as st
split = sys.argv[1]; seeds = sys.argv[2].split(','); want = sys.argv[3:]
DS = ['ComPhy', 'DynSuperCLEVR', 'PhysBench', 'Physion++']
def load(t, s):
    R = f'eval/{split}_seed{s}/{t}'
    if not os.path.exists(f'{R}/summary.json'): return None
    m = json.load(open(f'{R}/summary.json'))['summary']; o = json.load(open(f'{R}/official_metrics.json'))['summary'] if os.path.exists(f'{R}/official_metrics.json') else {}
    x = json.load(open(f'{R}/extra_metrics.json')) if os.path.exists(f'{R}/extra_metrics.json') else {}
    x = x.get('summary', x).get('macro', {})
    r = dict(TOp=m['macro']['TO_penalized'], TO=m['macro']['TO'], IoU=m['macro']['IoU'], cov=m['macro']['coverage'], vel=m['macro']['vel_err'],
             oTO=o.get('macro', {}).get('TO_official', float('nan')), oIoU=o.get('macro', {}).get('IoU_official', float('nan')),
             ov=x.get('overlap_err', float('nan')), area=x.get('area_err', float('nan')), dE=x.get('color_dE', float('nan')))
    for d in DS: r[f'TOp_{d}'] = m.get(d, {}).get('TO_penalized', float('nan')); r[f'oTO_{d}'] = o.get(d, {}).get('TO_official', float('nan')); r[f'oIoU_{d}'] = o.get(d, {}).get('IoU_official', float('nan'))
    return r
tags = want or sorted({t for s in seeds for t in (os.listdir(f'eval/{split}_seed{s}') if os.path.isdir(f'eval/{split}_seed{s}') else [])})
cols = ['TOp', 'IoU', 'cov', 'vel', 'oTO', 'oIoU', 'ov', 'area', 'dE']
print(f"{'tag':26s} n  " + ' '.join(f'{c:>7s}' for c in cols))
out = {}
for t in tags:
    rs = [r for r in (load(t, s) for s in seeds) if r]
    if not rs: continue
    mean = {k: st.mean(r[k] for r in rs) for k in rs[0]}; out[t] = dict(n=len(rs), mean=mean)
    print(f"{t:26s} {len(rs)}  " + ' '.join(f'{mean[c]:7.3f}' if c in ('IoU', 'cov', 'oIoU', 'ov', 'area') else f'{mean[c]:7.1f}' for c in cols))
json.dump(out, open(f'eval/agg_{split}_{"-".join(seeds)}.json', 'w'), indent=1)
