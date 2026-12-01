"""Rebuild the scenes of a split from the benchmark files: 49-frame 480x832 clip + SAM2 ground-truth masks of the two tracked objects.
Each line of finetune/splits/<split>.jsonl gives the benchmark file (relative to $DATASETS), the frame sampling (start, step) and one
frame-0 point per object; SAM2 (the tracker also used for generated videos) is prompted with those points.
Out: data/scenes/<sid>/{video.mp4, mask_object_1.mp4, mask_object_2.mp4, meta.json} and data/<split>.jsonl (the list every other script reads).
Usage: DATASETS=/path/to/benchmarks CUDA_VISIBLE_DEVICES=0 python build_scenes.py train dev test test20"""
import json, os, sys
import numpy as np, imageio, torch, torchvision
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
E = os.environ.get('FINETUNE_WORK') or os.path.dirname(HERE)
sys.path.insert(0, os.environ.get('PHYSRVG_CODE', os.path.join(REPO, 'third_party', 'PhysRVG')))
from fastvideo.reward.reward import export_mask_from_mp4
from transformers import Sam2VideoModel, Sam2VideoProcessor
M = os.environ.get('PHYSRVG_MODELS', os.path.join(REPO, 'models')); D = os.environ['DATASETS']
H, W, NF = 480, 832, 49; CAPTION = 'The video shows rigid body motion.'

def cover_crop(img):
    """Resize so the frame covers 832x480, then centre-crop (same as the PhysRVG inference preprocessing)."""
    w, h = img.size; s = max(W / w, H / h)
    img = torchvision.transforms.functional.resize(img, (round(h * s), round(w * s)), interpolation=torchvision.transforms.InterpolationMode.BILINEAR)
    return torchvision.transforms.functional.center_crop(img, (H, W))

def read_clip(c):
    idx = [c['start'] + k * c['step'] for k in range(NF)]; src = os.path.join(D, c['source'])
    if c['kind'] == 'png': raw = [np.array(Image.open(src.replace('%05d', f'{i:05d}')).convert('RGB')) for i in idx]
    else:
        raw = []
        for i, f in enumerate(imageio.get_reader(src)):
            if i in idx: raw.append(np.asarray(f))
            if len(raw) == NF: break
    assert len(raw) == NF, (c['sid'], len(raw))
    return idx, [np.array(cover_crop(Image.fromarray(f))) for f in raw]

if __name__ == '__main__':
    dev = torch.device('cuda:0')
    sam = Sam2VideoModel.from_pretrained(f'{M}/sam2.1-hiera-large').to(dev, dtype=torch.bfloat16)
    proc = Sam2VideoProcessor.from_pretrained(f'{M}/sam2.1-hiera-large')
    os.makedirs(f'{E}/data/scenes', exist_ok=True)
    for split in sys.argv[1:]:
        rows = []
        for l in open(f'{os.path.dirname(HERE)}/splits/{split}.jsonl'):
            c = json.loads(l); d = f"{E}/data/scenes/{c['sid']}"
            if not os.path.exists(f'{d}/meta.json'):
                os.makedirs(d, exist_ok=True); idx, frames = read_clip(c)
                imageio.mimwrite(f'{d}/video.mp4', frames, fps=c['fps'], codec='libx264', quality=10, macro_block_size=16)
                for j, p in enumerate(c['points']): export_mask_from_mp4(sam, proc, f'{d}/video.mp4', p, f'{d}/mask_object_{j+1}.mp4', dev)
                json.dump(dict(c, frame_indices=idx, caption=CAPTION, path=f'{d}/video.mp4'), open(f'{d}/meta.json', 'w'), indent=1)
                print('built', split, c['sid'], flush=True)
            rows.append(dict(path=f'{d}/video.mp4', caption=CAPTION, dataset=c['dataset'], fps=c['fps'], sid=c['sid'], scene_id=c['scene_id'],
                             source=c['source'], split=split, **({'origin': c['origin']} if 'origin' in c else {})))
        open(f'{E}/data/{split}.jsonl', 'w').write(''.join(json.dumps(r) + '\n' for r in rows)); print(split, len(rows), 'scenes ->', f'{E}/data/{split}.jsonl')
