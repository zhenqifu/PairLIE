"""生成消融实验的定性对比图与定量柱状图。

输出：
  results/compare_grid.png     同一张测试图在 baseline/selftrain/no_c/no_tv/no_p/no_pnet 下的输出对比
  results/ablation_bars.png    PSNR / SSIM / LPIPS 三指标柱状图（含论文参考线）
"""
import os
import csv
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

_ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(_ROOT, ".dataset/PairLIE-testing-dataset/LOL-test/raw")
REF = os.path.join(_ROOT, ".dataset/PairLIE-testing-dataset/LOL-test/reference")

# 配置 -> 输出目录，按展示顺序
CONFIGS = [
    ("input", None),
    ("reference", "REF"),
    ("baseline", "results/LOL/I"),
    ("selftrain", "results/selftrain/I"),
    ("no_c", "results/no_c/I"),
    ("no_tv", "results/no_tv/I"),
    ("no_p", "results/no_p/I"),
    ("no_pnet", "results/no_pnet/I"),
]


def load_metrics():
    rows = {}
    with open(os.path.join(_ROOT, "results", "metrics.csv"),
              newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            key = r["config"]
            # 只取最新一行（同一 config 可能有多条 epoch 记录）
            rows[key] = r
    return rows


def pick_image():
    """选一张最有代表性的图：no_p 输出最黑的那张（差异最大）。"""
    names = sorted(os.listdir(RAW))
    scores = []
    for n in names:
        p = os.path.join(_ROOT, "results", "no_p", "I", n)
        if os.path.exists(p):
            arr = np.array(Image.open(p).convert("RGB"))
            scores.append((arr.mean(), n))
    scores.sort()
    return scores[0][1]


def grid(img_name):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, (label, rel) in zip(axes.ravel(), CONFIGS):
        if rel is None:
            p = os.path.join(RAW, img_name)
        elif rel == "REF":
            p = os.path.join(REF, img_name)
        else:
            p = os.path.join(_ROOT, rel, img_name)
        if os.path.exists(p):
            ax.imshow(Image.open(p).convert("RGB"))
        ax.set_title(label, fontsize=12)
        ax.axis("off")
    plt.tight_layout()
    out = os.path.join(_ROOT, "results", "compare_grid.png")
    plt.savefig(out, dpi=130)
    plt.close()
    print("saved:", out)
    return out


def bars(metrics):
    order = [("baseline", "baseline\n(official)"), ("selftrain", "selftrain"),
             ("no_c", "no_c\n(Setting A)"), ("no_tv", "no_tv"),
             ("no_p", "no_p\n(literal)"), ("no_pnet", "no_pnet\n(Setting B*)")]
    labels, psnr, ssim, lpips = [], [], [], []
    for key, lab in order:
        r = metrics.get(key)
        if r is None:
            continue
        labels.append(lab)
        psnr.append(float(r["PSNR"]))
        ssim.append(float(r["SSIM"]))
        lpips.append(float(r["LPIPS"]))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = ["#4C72B0", "#55A868", "#DD8452", "#C44E52", "#8172B3", "#937860"]
    for ax, vals, title, ref in zip(
            axes,
            [psnr, ssim, lpips],
            ["PSNR (dB) higher is better", "SSIM higher is better",
             "LPIPS lower is better"],
            [19.51, 0.736, 0.248]):
        b = ax.bar(range(len(vals)), vals, color=colors[:len(vals)])
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(title, fontsize=12)
        ax.axhline(ref, color="red", linestyle="--", linewidth=1.2)
        ax.text(0.99, ref, "paper %.2f" % ref, ha="right", va="bottom",
                color="red", fontsize=9, transform=ax.get_yaxis_transform())
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(),
                    "%.3f" % v, ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    out = os.path.join(_ROOT, "results", "ablation_bars.png")
    plt.savefig(out, dpi=130)
    plt.close()
    print("saved:", out)
    return out


def main():
    m = load_metrics()
    name = pick_image()
    print("picked image:", name)
    grid(name)
    bars(m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
