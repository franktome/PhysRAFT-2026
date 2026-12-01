"""Re-score safe-RL runs under an output-switching rule using the logged candidates (each candidate's engine distance + its GT TO_pen,
the latter logged for analysis only). Usage: python safe_eval.py <split> <cfg>"""
import json, glob, sys, os
import numpy as np
E = os.environ.get('TESTTIME_WORK') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULES = {'any': lambda a, c: min(c)[0] < a,
         'outlier': lambda a, c: min(c)[0] < a and a > 2 * np.median([x for x, _ in c]) and a > 15}
def macro(rows):
    ds = sorted(set(d for d, _ in rows)); return float(np.mean([np.mean([v for d2, v in rows if d2 == d]) for d in ds])), {d: round(float(np.mean([v for d2, v in rows if d2 == d])), 1) for d in ds}
split, cfg = sys.argv[1], sys.argv[2]; D = []
for f in sorted(glob.glob(f'{E}/pool/{split}/{cfg}/*/s0/rec.json')):
    r = json.load(open(f)); g = r['guide']['grpo']; e = json.load(open(f.replace(f'/{cfg}/', '/engine_s60/')))
    D.append((r['sid'], r['dataset'], e['TO_penalized'], (g['anchor_info']['pseudo'], g['anchor_info']['gt_TO_pen']), [(i['pseudo'], i['gt_TO_pen']) for u in g['rounds'] for i in u['info']]))
print(f'{cfg} {split} n={len(D)}  engine_s60 macro {macro([(d, e) for _, d, e, _, _ in D])[0]:.2f}')
for name, rule in RULES.items():
    rows, ch = [], []
    for sid, d, e, (ap, ag), c in D:
        sw = rule(ap, c); v = min(c)[1] if sw else e; rows.append((d, v))
        if abs(v - e) > 1e-6: ch.append((sid[:22], round(e, 1), round(v, 1)))
    m, per = macro(rows)
    print(f'  rule={name:8s} macro {m:6.2f} {per}  better {sum(b < a - 1 for _, a, b in ch)} worse {sum(b > a + 1 for _, a, b in ch)}  changed {ch}')
