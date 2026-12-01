"""Collision-occurrence rate (loose, scene-level) - complements collision_eval.py (strict reproduction rate).
A generated video counts as a success when it contains at least one collision event (1st collision) / at least two distinct events
(multi collision) in frames 6-46, whatever their type, time or position; a scene succeeds if any of its seeds does.
Scenes: ground truth has >= 1 event (1st) / >= 2 events (multi). Event detection = collision_lib.py (same rules as collision_eval.py).
NOTE: this only measures whether a collision situation is generated at all. It does not check that the collision matches the ground
truth (type / time / position) - use collision_eval.py for that - and best-of-seeds makes it higher than the per-video rate (also printed).
Usage: python collision_occurrence.py <split> <tag> [tag ...]   (seeds 42/3407/7) -> eval/collision_occurrence_<split>.json"""
import json, os, sys
from multiprocessing import Pool
E = os.environ.get('FINETUNE_WORK') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(E); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collision_lib as C
SPLIT, TAGS = sys.argv[1], sys.argv[2:]; SEEDS = (42, 3407, 7)
scenes = [json.loads(l) for l in open(f'data/{SPLIT}.jsonl')]
def n_distinct(ev):
    m = []
    for t, _ in sorted(ev):
        if not m or t - m[-1] >= C.MIN_GAP: m.append(t)
    return len(m)
def work(s):
    g = os.path.dirname(s['path']); gev, _, _ = C.events([C.masks(f'{g}/mask_object_{j}.mp4') for j in (1, 2)])
    if not gev: return None
    out = dict(sid=s['sid'], dataset=s['dataset'], n_gt=len(gev))
    for tag in TAGS:
        out[tag] = [n_distinct(C.events([C.masks(f'eval/{SPLIT}_seed{sd}/{tag}/{s["sid"]}/gen_mask_{j}.mp4') for j in (1, 2)])[2]) for sd in SEEDS]
    return out
if __name__ == '__main__':
    with Pool(16) as p: rows = [r for r in p.map(work, scenes) if r]
    res = {}
    for tag in TAGS:
        r1 = rows; r2 = [r for r in rows if r['n_gt'] >= 2]; pct = lambda a, b: round(100 * a / b, 1) if b else None
        res[tag] = dict(first_scene=[pct(sum(max(r[tag]) >= 1 for r in r1), len(r1)), len(r1)], multi_scene=[pct(sum(max(r[tag]) >= 2 for r in r2), len(r2)), len(r2)],
                        first_video=pct(sum(n >= 1 for r in r1 for n in r[tag]), 3 * len(r1)), multi_video=pct(sum(n >= 2 for r in r2 for n in r[tag]), 3 * len(r2)))
        o = res[tag]; print(f"{tag:20s} 1st {o['first_scene'][0]}% of {o['first_scene'][1]} scenes (per video {o['first_video']}%) | multi {o['multi_scene'][0]}% of {o['multi_scene'][1]} scenes (per video {o['multi_video']}%)")
    json.dump(dict(rates=res, rows=rows), open(f'eval/collision_occurrence_{SPLIT}.json', 'w'), indent=1)
