"""WiSE-FT weight interpolation for GR00T N1.7: out = (1-alpha)*base + alpha*finetuned, written as a checkpoint dir
that the serving image loads (configs/stats copied from the fine-tuned checkpoint; DROID stats are identical in both).
Usage: wise_merge.py <base snapshot dir> <finetuned ckpt dir> <out dir> <alpha>"""
import json, os, shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

base, ft, out, alpha = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
SKIP = {'optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'training_args.bin', 'trainer_state.json'}
os.makedirs(out, exist_ok=True)
for f in os.listdir(ft):
    if f in SKIP or f.endswith('.safetensors') or f == 'model.safetensors.index.json': continue
    s = os.path.join(ft, f)
    (shutil.copytree(s, os.path.join(out, f), dirs_exist_ok=True) if os.path.isdir(s) else shutil.copy(s, out))

def tensors(d):
    wm = json.load(open(os.path.join(d, 'model.safetensors.index.json')))['weight_map']
    files = {}
    for k, f in wm.items(): files.setdefault(f, []).append(k)
    return wm, files

bwm, _ = tensors(base)
fwm, ffiles = tensors(ft)
bhandles = {}
def bget(k):
    f = bwm[k]
    if f not in bhandles: bhandles[f] = safe_open(os.path.join(base, f), 'pt')
    return bhandles[f].get_tensor(k)

changed, total, maxrel = 0, 0, 0.0
for f, keys in ffiles.items():
    outt = {}
    with safe_open(os.path.join(ft, f), 'pt') as h:
        for k in keys:
            t = h.get_tensor(k); total += 1
            if k in bwm:
                b = bget(k)
                if b.shape != t.shape: raise SystemExit(f'shape mismatch {k} {b.shape} {t.shape}')
                d = (t.float() - b.float())
                if d.abs().max() > 0:
                    changed += 1
                    maxrel = max(maxrel, (d.norm() / (b.float().norm() + 1e-12)).item())
                    t = (b.float() + alpha * d).to(t.dtype)
            outt[k] = t.contiguous()
    save_file(outt, os.path.join(out, f), metadata={'format': 'pt'})
    print('wrote', f, len(outt), flush=True)
shutil.copy(os.path.join(ft, 'model.safetensors.index.json'), out)
print(f'alpha={alpha}: {changed}/{total} tensors differ from base (max relative change {maxrel:.4f})')
