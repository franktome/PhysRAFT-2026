"""Depth-Anything-3 on the 5 observed frames of each scene (no GT future): per-frame depth + estimated intrinsics/extrinsics,
resized to the 832x480 model frame. Out: da3/<sid>.npz {depth (5,480,832) float32, K (3,3) at 832x480, ext (5,3,4)}.
Needs the Depth-Anything-3 package (see env/requirements-testtime.txt). Usage: CUDA_VISIBLE_DEVICES=<uuid> python da3_scenes.py dev test"""
import json, os, sys
import numpy as np, cv2, torch
import types; _ex = types.ModuleType('depth_anything_3.utils.export'); _ex.export = lambda *a, **k: None
sys.modules['depth_anything_3.utils.export'] = _ex  # export (ply/gs/video writers) needs extra packages and is not used
from depth_anything_3.api import DepthAnything3
E = os.environ.get('TESTTIME_WORK') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK = os.environ.get('DA3_CKPT', 'depth-anything/DA3-LARGE-1.1')   # local checkpoint dir or Hugging Face id
os.makedirs(f'{E}/da3', exist_ok=True)
model = DepthAnything3.from_pretrained(CK).to('cuda').eval()
for split in sys.argv[1:]:
    for l in open(f'{E}/data/{split}.jsonl'):
        s = json.loads(l); out = f"{E}/da3/{s['sid']}.npz"
        if os.path.exists(out): continue
        cap = cv2.VideoCapture(s['path']); frames = [cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB) for _ in range(5)]; cap.release()
        with torch.inference_mode():
            pred = model.inference(frames, process_res=504)
        d = np.asarray(pred.depth, np.float32); h, w = d.shape[1:]
        K = np.asarray(pred.intrinsics, np.float64)[0].copy(); K[0] *= 832 / w; K[1] *= 480 / h
        depth = np.stack([cv2.resize(x, (832, 480), interpolation=cv2.INTER_LINEAR) for x in d])
        np.savez_compressed(out, depth=depth, K=K, ext=np.asarray(pred.extrinsics, np.float32), proc_hw=(h, w))
        print(s['sid'], depth.shape, 'K', np.round(K[[0, 1, 0, 1], [0, 1, 2, 2]], 1), 'depth range', float(depth.min()), float(depth.max()), flush=True)
