# -*- coding: utf-8 -*-
"""Score every cached stereo pair directory with the pretrained iSQoE metric.

For each pairs/<scene>__<variant> directory (cached 640-px virtual stereo pairs),
each view's L/R PNGs are passed to the Apple iSQoE 1.1 checkpoint (released code,
not retrained) and the predicted perceptual score is averaged over the views.

Output: results/jsonl/isqoe_pairs.jsonl, one line per pair directory:
  pair, scene, variant, seed, n_views, isqoe_mean, isqoe_std, per_view (list)
"""
import os
import sys
import json
import glob
import time

os.environ.setdefault('XFORMERS_DISABLED', '1')
sys.path.insert(0, r'E:\WorkBuddyEnv\external\ml-isqoe-main')

import torch
from PIL import Image
from torchvision import transforms
from isqoe.pretrained_models.feature_extractor import DINOv2
from isqoe.lightning_model import LightningPerceptualModel
from collections import OrderedDict

PAIRS = r'E:\WorkBuddyEnv\runs_3dgs\pairs'
OUT = r'C:\Users\孙\WorkBuddy\2026-12-28-18-01-54\igc_gs\results\jsonl\isqoe_pairs.jsonl'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

pre = transforms.Compose([
    transforms.Resize((720, 1280), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
    transforms.ToTensor(),
])

m = LightningPerceptualModel(feature_extractor=DINOv2(xatten='concat', xatten_layers=[2, 5, 8, 11]),
                             dataset_dir='./dataset/scope', use_lora=True, lora_r=8, lora_alpha=32, lora_dropout=0.1)
ck = torch.load(r'E:\WorkBuddyEnv\external\ml-isqoe-main\checkpoint\isqoe_1_1.ckpt', map_location=DEV, weights_only=True)
if isinstance(ck, OrderedDict):
    m.load_state_dict(ck, strict=True)
else:
    m.load_state_dict(ck['state_dict'], strict=True)
m.to(DEV)
m.requires_grad_(False)
m.eval()


def done_keys():
    s = set()
    if os.path.exists(OUT):
        for line in open(OUT, encoding='utf-8'):
            if line.strip():
                s.add(json.loads(line)['pair'])
    return s


def parse_name(name):
    scene, rest = name.split('__', 1)
    seed = 0
    variant = rest
    if rest.endswith('_s1') or rest.endswith('_s2'):
        variant, sd = rest.rsplit('_s', 1)
        seed = int(sd)
    return scene, variant, seed


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = done_keys()
    dirs = sorted(d for d in os.listdir(PAIRS) if os.path.isdir(os.path.join(PAIRS, d)))
    print('total dirs', len(dirs), 'done', len(done), 'device', DEV, flush=True)
    for name in dirs:
        if name in done:
            continue
        d = os.path.join(PAIRS, name)
        meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
        scores = []
        with torch.no_grad():
            for vw in meta['views']:
                i = vw['idx']
                L = pre(Image.open(os.path.join(d, '%03d_L.png' % i)).convert('RGB'))[None, ...].to(DEV)
                R = pre(Image.open(os.path.join(d, '%03d_R.png' % i)).convert('RGB'))[None, ...].to(DEV)
                s = m.stereo_perceptual_model(L, R).item()
                scores.append(round(s, 5))
        scene, variant, seed = parse_name(name)
        mean = sum(scores) / len(scores)
        var = sum((x - mean) ** 2 for x in scores) / max(1, len(scores) - 1)
        row = {'pair': name, 'scene': scene, 'variant': variant, 'seed': seed,
               'n_views': len(scores), 'isqoe_mean': round(mean, 5),
               'isqoe_std': round(var ** 0.5, 5), 'per_view': scores}
        with open(OUT, 'a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')
        print('[%s] %s n=%d mean=%.4f' % (time.strftime('%H:%M:%S'), name, len(scores), mean), flush=True)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
