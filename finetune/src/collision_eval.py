"""Collision reproduction rate (strict): a ground-truth collision event counts as reproduced when the generated video has an event of
the same type within +-4 frames and the object is within one object diameter of its ground-truth position at that frame.
1st = the first GT event is reproduced; multi = the first three GT events are all reproduced (scenes with >= 2 GT events). Per video.
Usage: python collision_eval.py <split> <tag> [tag ...]   (seeds 42/3407/7) -> eval/collision_<split>.json (merged per tag)"""
import json, os, sys
from multiprocessing import Pool
E = os.environ.get('FINETUNE_WORK') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(E); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collision_lib as C
SPLIT, TAGS = sys.argv[1], sys.argv[2:]; SEEDS = (42, 3407, 7); DS = ['ComPhy', 'DynSuperCLEVR', 'PhysBench', 'Physion++']
scenes = [json.loads(l) for l in open(f'data/{SPLIT}.jsonl')]
def work(s):
    g = os.path.dirname(s['path']); GM = [C.masks(f'{g}/mask_object_{j}.mp4') for j in (1, 2)]
    gev, gtr, _ = C.events(GM)
    if not gev: return []
    D = C.diam(GM); rows = []
    for tag in TAGS:
        for sd in SEEDS:
            d = f'eval/{SPLIT}_seed{sd}/{tag}/{s["sid"]}'
            if not os.path.exists(f'{d}/gen_mask_2.mp4'): continue
            SM = [C.masks(f'{d}/gen_mask_{j}.mp4') for j in (1, 2)]; _, str_, sall = C.events(SM)
            rep = C.reproduced(gev, gtr, D, str_, sall)
            rows.append(dict(tag=tag, sid=s['sid'], dataset=s['dataset'], seed=sd, multi=len(gev) >= 2, first=rep[0], all=all(rep), origin=s.get('origin')))
    return rows
if __name__ == '__main__':
    with Pool(24) as p: rows = [r for rr in p.map(work, scenes) for r in rr]
    fn = f'eval/collision_{SPLIT}.json'; old = json.load(open(fn)) if os.path.exists(fn) else {}
    for tag in TAGS:
        R = [r for r in rows if r['tag'] == tag]
        def rate(key, cond):
            rr = [r for r in R if cond(r)]; return [round(100 * sum(r[key] for r in rr) / len(rr), 1), len(rr)] if rr else [None, 0]
        o = dict(single=rate('first', lambda r: True), multi=rate('all', lambda r: r['multi']),
                 single_new=rate('first', lambda r: r['origin'] == 'new'), multi_new=rate('all', lambda r: r['multi'] and r['origin'] == 'new'))
        for d in DS: o[f'single_{d}'] = rate('first', lambda r, d=d: r['dataset'] == d); o[f'multi_{d}'] = rate('all', lambda r, d=d: r['dataset'] == d and r['multi'])
        old[tag] = dict(rates=o, rows=R)
        print(f"{tag:20s} 1st {o['single'][0]}% (n={o['single'][1]})  multi {o['multi'][0]}% (n={o['multi'][1]})  | " + ' '.join(f"{d[:5]} {o['single_'+d][0]}/{o['multi_'+d][0]}" for d in DS))
    json.dump(old, open(fn, 'w'), indent=1)
