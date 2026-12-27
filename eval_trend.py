"""评估训练过程全部检查点并画 PSNR / SSIM / LPIPS 随 epoch 的趋势图。

用法（等训练跑完再执行）：
  python eval_trend.py                 # 评估 weights/epoch_*.pth + 官方权重
  python eval_trend.py --plot-only     # 只根据已有 CSV 重画图

流程与官方 measure.py 完全一致：
  对每个检查点 → 出图到 .tmp_trend/<epoch>/I/ → 调 measure.metrics() 算指标
  结果写 results/epoch_trend.csv，图写 results/epoch_trend.png
"""
import os
import sys
import glob
import csv
import time

_ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ.setdefault('MIOPEN_USER_DB_PATH', os.path.join(_ROOT, '.miopen_db'))
os.environ.setdefault('MIOPEN_CUSTOM_CACHE_DIR', os.path.join(_ROOT, '.miopen_db'))
os.environ.setdefault('MIOPEN_FIND_MODE', 'FAST')
os.environ.setdefault('TORCH_HOME', os.path.join(_ROOT, '.torch_cache'))
_t = os.path.join(_ROOT, '.tmp_hip')
os.makedirs(_t, exist_ok=True)
os.environ['TEMP'] = _t
os.environ['TMP'] = _t
sys.path.insert(0, _ROOT)

import argparse
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from net.net import net

RAW = os.path.join(_ROOT, '.dataset/PairLIE-testing-dataset/LOL-test/raw')
REF = os.path.join(_ROOT, '.dataset/PairLIE-testing-dataset/LOL-test/reference') + os.sep
PAPER = {'PSNR': 19.51, 'SSIM': 0.736, 'LPIPS': 0.248}
CSV = os.path.join(_ROOT, 'results', 'epoch_trend.csv')
PNG = os.path.join(_ROOT, 'results', 'epoch_trend.png')


def checkpoint_list():
    """返回 [(epoch 标签, 权重路径)]，官方权重用 0 号点做参考。"""
    items = []
    for f in glob.glob(os.path.join(_ROOT, 'weights', 'epoch_*.pth')):
        base = os.path.basename(f)
        ep = int(''.join(c for c in base if c.isdigit()))
        items.append((ep, f))
    items.sort(key=lambda t: t[0])
    official = os.path.join(_ROOT, 'weights', 'PairLIE.pth')
    if os.path.exists(official):
        items.append((0, official))     # epoch=0 代表官方预训练权重
    return items


def eval_one(weights, out_dir):
    """出图到 out_dir，返回 (psnr, ssim, lpips)。"""
    from measure import metrics
    files = sorted(glob.glob(os.path.join(RAW, '*.png')))
    model = net().cuda()
    model.load_state_dict(torch.load(weights, map_location=lambda s, l: s))
    model.eval()
    os.makedirs(os.path.join(out_dir, 'I'), exist_ok=True)
    with torch.no_grad():
        for f in files:
            x = transforms.ToTensor()(Image.open(f).convert('RGB')).unsqueeze(0).cuda()
            L, R, X = model(x)
            I = torch.pow(L, 0.14) * R
            img = transforms.ToPILImage()(I.squeeze(0).clamp(0, 1))
            img.save(os.path.join(out_dir, 'I', os.path.basename(f)))
    del model
    torch.cuda.empty_cache()
    psnr, ssim, lpips_v = metrics(os.path.join(out_dir, 'I', '*.png'), REF)
    return float(psnr), float(ssim), float(lpips_v.item())


def run_eval():
    rows = []
    if os.path.exists(CSV):
        with open(CSV, newline='', encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
    done = {int(r['epoch']) for r in rows}

    for ep, w in checkpoint_list():
        if ep in done:
            print('[skip] epoch %d 已有结果' % ep, flush=True)
            continue
        t0 = time.time()
        print('\n==> 评估 epoch %d (%s)' % (ep, os.path.basename(w)), flush=True)
        out_dir = os.path.join(_ROOT, '.tmp_trend', 'ep_%d' % ep)
        psnr, ssim, lp = eval_one(w, out_dir)
        print('    PSNR=%.4f  SSIM=%.4f  LPIPS=%.4f  (%.0fs)'
              % (psnr, ssim, lp, time.time() - t0), flush=True)
        rows.append({'epoch': ep, 'weights': os.path.basename(w),
                     'PSNR': '%.4f' % psnr, 'SSIM': '%.4f' % ssim, 'LPIPS': '%.4f' % lp})
        rows.sort(key=lambda r: int(r['epoch']))
        with open(CSV, 'w', newline='', encoding='utf-8-sig') as f:
            wr = csv.DictWriter(f, fieldnames=['epoch', 'weights', 'PSNR', 'SSIM', 'LPIPS'])
            wr.writeheader()
            wr.writerows(rows)
        del out_dir
    return rows


def plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ep = [int(r['epoch']) for r in rows]
    psnr = [float(r['PSNR']) for r in rows]
    ssim = [float(r['SSIM']) for r in rows]
    lpips = [float(r['LPIPS']) for r in rows]

    # 官方权重（epoch=0）画成水平虚线，作为"目标"参考
    off = next((r for r in rows if int(r['epoch']) == 0), None)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    specs = [('PSNR (dB)', psnr, PAPER['PSNR'], True),
             ('SSIM', ssim, PAPER['SSIM'], True),
             ('LPIPS', lpips, PAPER['LPIPS'], False)]

    for ax, (name, ys, ref, higher_better) in zip(axes, specs):
        # 只画自训曲线，官方权重单独作为参考线
        xs = [e for e in ep if e > 0]
        yy = [y for e, y in zip(ep, ys) if e > 0]
        ax.plot(xs, yy, '-o', ms=3, lw=1.6, color='#1f77b4', label='self-trained')
        ax.axhline(ref, color='#d62728', ls='--', lw=1.2,
                   label='paper %.3f' % ref)
        if off:
            ax.axhline(float(off[name.split()[0]]), color='#2ca02c', ls=':', lw=1.2,
                       label='official %.3f' % float(off[name.split()[0]]))
        ax.set_xlabel('epoch')
        ax.set_title(name)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)

    fig.suptitle('PairLIE training progress on LOL (PSNR / SSIM / LPIPS)', fontsize=13)
    fig.tight_layout()
    fig.savefig(PNG, dpi=130)
    print('\n[plot] %s' % PNG)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--plot-only', action='store_true')
    a = ap.parse_args()
    if not a.plot_only:
        run_eval()
    if os.path.exists(CSV):
        with open(CSV, newline='', encoding='utf-8-sig') as f:
            plot(list(csv.DictReader(f)))
    else:
        print('没有结果，先跑评估')
