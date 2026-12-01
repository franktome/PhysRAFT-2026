# Exact linear combination of LoRA adapters: delta = sum_i c_i * (alpha_i/r_i) * B_i A_i, written as one rank-concatenated adapter.
# Usage: lincomb_lora.py OUT c1:dir1 c2:dir2 ...   (all inputs must share target modules; output alpha/r = 1, scales folded into B)
import sys, json, os, torch
from safetensors.torch import load_file, save_file
out = sys.argv[1]; terms = [(float(t.split(':', 1)[0]), t.split(':', 1)[1]) for t in sys.argv[2:]]
Ls = [(c, load_file(f'{d}/adapter_model.safetensors'), json.load(open(f'{d}/adapter_config.json'))) for c, d in terms]
keys = sorted(Ls[0][1]); assert all(sorted(L) == keys for _, L, _ in Ls)
o = {}
for k in keys:
    if 'lora_A' in k: o[k] = torch.cat([L[k] for _, L, _ in Ls], 0)
    elif 'lora_B' in k: o[k] = torch.cat([c * (cfg['lora_alpha'] / cfg['r']) * L[k] for c, L, cfg in Ls], 1)
R = sum(cfg['r'] for _, _, cfg in Ls)
os.makedirs(out, exist_ok=True); save_file(o, f'{out}/adapter_model.safetensors')
cfg = dict(Ls[0][2]); cfg['r'] = R; cfg['lora_alpha'] = R; json.dump(cfg, open(f'{out}/adapter_config.json', 'w'), indent=1)
json.dump(dict(terms=terms), open(f'{out}/lincomb.json', 'w'), indent=1); print('ok rank', R, out)
