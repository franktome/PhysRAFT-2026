"""Build a RAFT SFT set: for each train scene pick the best of N generated videos (lowest TO_penalized) if the worst-best gap >= GAP px.
Usage: python build_raft.py <round_name> <gen_glob(s), '|'-separated, e.g. 'eval/train_seed*/cand_r1'> [gap]
-> data/<round>/scenes/<sid>/{video.mp4,mask_object_1.mp4,mask_object_2.mp4} (symlinks) + data/<round>.jsonl + data/<round>_select.json"""
import json, os, sys, glob, statistics as st
E = os.environ.get('FINETUNE_WORK') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(E)
name, pat = sys.argv[1], sys.argv[2]; gap = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0
src = {json.loads(l)['sid']: json.loads(l) for l in open('data/train.jsonl')}
cands = {}
for d in [x for pp in pat.split('|') for x in glob.glob(f'{pp}/*/metrics.json')]:
    m = json.load(open(d)); sid = os.path.basename(os.path.dirname(d))
    if sid in src and m.get('TO_penalized') is not None: cands.setdefault(sid, []).append((m['TO_penalized'], m.get('IoU') or 0, os.path.abspath(os.path.dirname(d))))
rows, sel = [], {}
for sid, c in sorted(cands.items()):
    if len(c) < 2: continue
    c.sort(); best, worst = c[0], c[-1]
    sel[sid] = dict(n=len(c), best=best[0], worst=worst[0], median=st.median(x[0] for x in c), kept=worst[0] - best[0] >= gap, dataset=src[sid]['dataset'])
    if not sel[sid]['kept']: continue
    od = f'{E}/data/{name}/scenes/{sid}'; os.makedirs(od, exist_ok=True)
    for a, b in (('gen.mp4', 'video.mp4'), ('gen_mask_1.mp4', 'mask_object_1.mp4'), ('gen_mask_2.mp4', 'mask_object_2.mp4')):
        if os.path.lexists(f'{od}/{b}'): os.remove(f'{od}/{b}')
        os.symlink(f'{best[2]}/{a}', f'{od}/{b}')
    r = dict(src[sid]); r['path'] = f'{od}/video.mp4'; r['raft_src'] = best[2]; rows.append(r)
open(f'data/{name}.jsonl', 'w').write(''.join(json.dumps(r) + '\n' for r in rows)); json.dump(sel, open(f'data/{name}_select.json', 'w'), indent=1)
k = [v for v in sel.values() if v['kept']]
print(f'{name}: scenes with >=2 samples {len(sel)}, kept {len(k)} (gap>={gap}px); per-ds kept', {d: sum(v['dataset'] == d for v in k) for d in sorted(set(v['dataset'] for v in sel.values()))},
      f"| mean median TO_pen {st.mean(v['median'] for v in sel.values()):.1f} -> mean best {st.mean(v['best'] for v in sel.values()):.1f}")
