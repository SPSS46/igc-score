# -*- coding: utf-8 -*-
"""D2: 机制分层分析（仅用已有真实 128 行，无需 GPU）。

按场景描述量（遮挡误差、视差误差、纹理丰富度、场景类型）分层，
考察后验剪枝变体的 IGC 收益与 PSNR 代价如何随场景属性共同变化。
输出 results/分层机制分析.md 与 results/stratified_analysis.json
"""
import json, os, sys, collections
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROWS = os.path.join(ROOT, 'runs', 'real_prune_suite', 'results.jsonl')
DS = os.environ.get('IGC_DATA', 'datasets')
OUT_MD = os.path.join(ROOT, 'results', '分层机制分析.md')
OUT_JSON = os.path.join(ROOT, 'results', 'stratified_analysis.json')

SCENE_FOLDER = {
    'garden': 'images_4', 'bicycle': 'images_4', 'stump': 'images_4',
    'train': 'images', 'truck': 'images', 'drjohnson': 'images', 'playroom': 'images',
    'bonsai': 'images_2', 'counter': 'images_2', 'kitchen': 'images_2', 'room': 'images_2',
    'fern': 'images_8', 'flower': 'images_8', 'fortress': 'images_8', 'horns': 'images_8',
}
SCENE_TYPE = {
    'garden': 'outdoor', 'bicycle': 'outdoor', 'stump': 'outdoor',
    'train': 'outdoor', 'truck': 'outdoor', 'bonsai': 'indoor',
    'counter': 'indoor', 'kitchen': 'indoor', 'room': 'indoor',
    'drjohnson': 'indoor', 'playroom': 'indoor',
    'fern': 'indoor', 'flower': 'indoor', 'fortress': 'indoor', 'horns': 'indoor',
}


def load_rows():
    rows = []
    for l in open(ROWS, encoding='utf-8'):
        if l.strip():
            r = json.loads(l)
            if r.get('seed', 0) == 0:
                rows.append(r)
    return rows


def scene_texture(scene):
    """GT 测试图像的 Laplacian 方差均值，作为纹理丰富度代理。"""
    try:
        import cv2
    except Exception:
        return None
    d = os.path.join(DS, scene, SCENE_FOLDER.get(scene, 'images'))
    if not os.path.isdir(d):
        return None
    files = sorted(f for f in os.listdir(d) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    if not files:
        return None
    # 均匀抽样最多 12 张，统一缩到短边 512
    sel = [files[i] for i in np.linspace(0, len(files) - 1, min(12, len(files))).astype(int)]
    vals = []
    for f in sel:
        im = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        s = 512.0 / min(im.shape[:2])
        if abs(s - 1.0) > 1e-3:
            im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        vals.append(float(cv2.Laplacian(im, cv2.CV_64F).var()))
    return float(np.mean(vals)) if vals else None


def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return float('nan')
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    rows = load_rows()
    base = {r['scene']: r for r in rows if r['variant'] == 'base'}
    scenes = sorted(base)
    # 场景描述量
    desc = {}
    for s in scenes:
        b = base[s]
        desc[s] = {
            'occ': b.get('E_occ'),
            'disp': b.get('E_disp'),
            'igc_base': b.get('igc_score'),
            'psnr_base': b.get('psnr'),
            'texture': scene_texture(s),
            'type': SCENE_TYPE.get(s, '?'),
        }
    # 每个变体逐场景 Δ
    var_rows = collections.defaultdict(dict)
    for r in rows:
        v = r['variant']
        if v == 'base':
            continue
        b = base[r['scene']]
        var_rows[v][r['scene']] = {
            'dpsnr': r['psnr'] - b['psnr'],
            'drop': (b['igc_score'] - r['igc_score']) / max(b['igc_score'], 1e-9) * 100.0,
        }
    out = {'n_rows_seed0': len(rows), 'n_scenes': len(scenes), 'desc': desc, 'variants': {}}

    lines = []
    lines.append('# 分层机制分析（D2）\n')
    lines.append('数据：`runs/real_prune_suite/results.jsonl` 中 seed=0 的 %d 行，%d 个场景（%d 个公开数据集）。\n' % (
        len(rows), len(scenes), len(set(r.get('public_dataset', '') for r in rows if r['variant'] == 'base'))))
    lines.append('指标：ΔPSNR = 变体 − 基线（dB）；IGC 降幅 = (基线 IGC − 变体 IGC)/基线 IGC × 100%。\n')
    lines.append('\n## 1. 场景描述量与基线水平\n')
    lines.append('| 场景 | 类型 | 基线 PSNR | 基线 IGC | E_occ | E_disp | 纹理(Laplacian 方差) |')
    lines.append('|---|---|---|---|---|---|---|')
    for s in scenes:
        d = desc[s]
        lines.append('| %s | %s | %.2f | %.4f | %.4f | %.4f | %s |' % (
            s, d['type'], d['psnr_base'], d['igc_base'], d['occ'], d['disp'],
            ('%.1f' % d['texture']) if d['texture'] else 'n/a'))
    lines.append('\n注：E_occ 为遮挡区视差误差，E_disp 为非遮挡区视差误差，二者均来自基线模型在同一评测协议下的三分量分解。\n')

    # 分层：按中位数二分（仅对 occ/disp/texture）
    keys = ['occ', 'disp', 'texture']
    lines.append('\n## 2. 关键变体在不同分层的权衡（均值）\n')
    for v in ['igc_p02', 'igc_p05', 'igc_p10', 'igc_p10_ft500', 'float_p10', 'opacity_p10', 'random_p10']:
        if v not in var_rows:
            continue
        vr = var_rows[v]
        lines.append('\n### %s\n' % v)
        lines.append('| 分层变量 | 层 | n | 平均 ΔPSNR (dB) | 平均 IGC 降幅 (%) |')
        lines.append('|---|---|---|---|---|')
        for k in keys:
            vals = [(s, desc[s][k]) for s in scenes if desc[s][k] is not None]
            if len(vals) < 4:
                continue
            med = float(np.median([x[1] for x in vals]))
            hi = [s for s, x in vals if x >= med]
            lo = [s for s, x in vals if x < med]
            for name, grp in [('高', hi), ('低', lo)]:
                dp = np.mean([vr[s]['dpsnr'] for s in grp if s in vr])
                dr = np.mean([vr[s]['drop'] for s in grp if s in vr])
                lines.append('| %s | %s (≥/＜%.4g) | %d | %+.2f | %+.1f |' % (k, name, med, len(grp), dp, dr))
        # 相关性
        cors = {}
        for k in keys:
            xs, ys1, ys2 = [], [], []
            for s in scenes:
                if desc[s][k] is None or s not in vr:
                    continue
                xs.append(desc[s][k]); ys1.append(vr[s]['dpsnr']); ys2.append(vr[s]['drop'])
            cors[k] = (spearman(xs, ys1), spearman(xs, ys2))
        out['variants'][v] = {'corr': {k: {'dpsnr': c[0], 'drop': c[1]} for k, c in cors.items()},
                              'per_scene': vr}
        lines.append('\nSpearman ρ（跨场景，n=%d）：' % len(scenes))
        for k, (c1, c2) in cors.items():
            lines.append('- %s vs ΔPSNR: ρ=%+.2f；vs IGC 降幅: ρ=%+.2f' % (k, c1, c2))
        lines.append('')

    # 3. 场景类型分层
    lines.append('\n## 3. 室内 / 室外分层\n')
    lines.append('| 变体 | 室外 n | 室外 ΔPSNR | 室外 IGC 降幅 | 室内 n | 室内 ΔPSNR | 室内 IGC 降幅 |')
    lines.append('|---|---|---|---|---|---|---|')
    for v in ['igc_p02', 'igc_p05', 'igc_p10', 'igc_p10_ft500', 'float_p10', 'opacity_p10', 'random_p10']:
        if v not in var_rows:
            continue
        vr = var_rows[v]
        o = [s for s in scenes if SCENE_TYPE.get(s) == 'outdoor' and s in vr]
        i = [s for s in scenes if SCENE_TYPE.get(s) == 'indoor' and s in vr]
        lines.append('| %s | %d | %+.2f | %+.1f | %d | %+.2f | %+.1f |' % (
            v, len(o), np.mean([vr[s]['dpsnr'] for s in o]), np.mean([vr[s]['drop'] for s in o]),
            len(i), np.mean([vr[s]['dpsnr'] for s in i]), np.mean([vr[s]['drop'] for s in i])))
    lines.append('')

    json.dump(out, open(OUT_JSON, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    open(OUT_MD, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('\n'.join(lines[:40]))
    print('written', OUT_MD, OUT_JSON)


if __name__ == '__main__':
    main()
