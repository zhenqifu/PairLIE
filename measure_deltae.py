"""计算 DeltaE2000（CIEDE2000 色差），按论文 PairLIE Table 1 口径。

论文 Table 1 的 DeltaE 列：值越小越好，官方论文中 LOL 10.80 / SICE 7.835。

实现：
  - sRGB(0-255) -> 线性 RGB -> XYZ(D65) -> Lab(D65) -> CIEDE2000
  - 逐像素计算后取平均（与 PSNR/SSIM 一致的“逐像素平均”口径）
  - 预测图按参考图尺寸 resize（与 measure.py 一致）

用法：
  python measure_deltae.py                    # 算全部已有结果目录
  python measure_deltae.py --dir results/LOL --ref .dataset/.../LOL-test/reference
  python measure_deltae.py --report           # 只看已有 CSV
"""
import os
import sys
import glob
import csv
import argparse

import numpy as np
import cv2
from PIL import Image

_ROOT = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(_ROOT, "results", "deltae.csv")

# 参考图目录
REF_DIRS = {
    "LOL": os.path.join(_ROOT, ".dataset/PairLIE-testing-dataset/LOL-test/reference"),
    "SICE": os.path.join(_ROOT, ".dataset/PairLIE-testing-dataset/SICE-test/label"),
}

# 已有结果目录 -> (config 名, 数据集)
RESULT_DIRS = [
    ("baseline", "LOL", "results/LOL/I"),
    ("selftrain", "LOL", "results/selftrain/I"),
    ("no_c", "LOL", "results/no_c/I"),
    ("no_tv", "LOL", "results/no_tv/I"),
    ("no_p", "LOL", "results/no_p/I"),
    ("no_pnet", "LOL", "results/no_pnet/I"),
    ("baseline", "SICE", "results/baseline/I"),
]


# ---------- 颜色转换 ----------
def srgb_to_linear(c):
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def rgb_to_lab(rgb):
    """rgb: (H,W,3) uint8 sRGB -> Lab float64"""
    lin = srgb_to_linear(rgb.astype(np.float64))
    # sRGB -> XYZ (D65)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = lin @ M.T
    # D65 白点
    Xn, Yn, Zn = 0.95047, 1.0, 1.08883
    f = lambda t: np.where(t > 216 / 24389,
                           np.cbrt(t),
                           t * 841 / 108 + 4 / 29)
    fx, fy, fz = f(xyz[..., 0] / Xn), f(xyz[..., 1] / Yn), f(xyz[..., 2] / Zn)
    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)
    return np.stack([L, a, b], axis=-1)


def ciede2000(lab1, lab2):
    """逐像素 CIEDE2000，lab1/lab2: (...,3)"""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.sqrt(a1 ** 2 + b1 ** 2)
    C2 = np.sqrt(a2 ** 2 + b2 ** 2)
    Cbar = (C1 + C2) / 2

    G = 0.5 * (1 - np.sqrt(Cbar ** 7 / (Cbar ** 7 + 25 ** 7 + 1e-12)))
    a1p = (1 + G) * a1
    a2p = (1 + G) * a2
    C1p = np.sqrt(a1p ** 2 + b1 ** 2)
    C2p = np.sqrt(a2p ** 2 + b2 ** 2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    # 色相为 0 的特殊处理
    h1p = np.where((np.abs(a1p) < 1e-9) & (np.abs(b1) < 1e-9), 0, h1p)
    h2p = np.where((np.abs(a2p) < 1e-9) & (np.abs(b2) < 1e-9), 0, h2p)

    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = np.where(C1p * C2p == 0, 0,
                   np.where(np.abs(h2p - h1p) <= 180, h2p - h1p,
                            np.where(h2p - h1p > 180, h2p - h1p - 360,
                                     h2p - h1p + 360)))
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2))

    Lbar = (L1 + L2) / 2
    Cbarp = (C1p + C2p) / 2
    hbarp = np.where(C1p * C2p == 0, h1p + h2p,
                     np.where(np.abs(h1p - h2p) <= 180, (h1p + h2p) / 2,
                              np.where(h1p + h2p < 360, (h1p + h2p + 360) / 2,
                                       (h1p + h2p - 360) / 2)))

    T = (1
         - 0.17 * np.cos(np.radians(hbarp - 30))
         + 0.24 * np.cos(np.radians(2 * hbarp))
         + 0.32 * np.cos(np.radians(3 * hbarp + 6))
         - 0.20 * np.cos(np.radians(4 * hbarp - 63)))
    dtheta = 30 * np.exp(-(((hbarp - 275) / 25) ** 2))
    RC = 2 * np.sqrt(Cbarp ** 7 / (Cbarp ** 7 + 25 ** 7 + 1e-12))
    SL = 1 + (0.015 * (Lbar - 50) ** 2) / np.sqrt(20 + (Lbar - 50) ** 2)
    SC = 1 + 0.045 * Cbarp
    SH = 1 + 0.015 * Cbarp * T
    RT = -np.sin(np.radians(2 * dtheta)) * RC

    dE = np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2
                 + RT * (dCp / SC) * (dHp / SH))
    return dE


def deltae_one(pred_path, ref_path):
    im1 = Image.open(pred_path).convert("RGB")
    im2 = Image.open(ref_path).convert("RGB")
    (h, w) = im2.size
    im1 = im1.resize((h, w))
    a = np.array(im1)
    b = np.array(im2)
    lab1 = rgb_to_lab(a)
    lab2 = rgb_to_lab(b)
    dE = ciede2000(lab1, lab2)
    return float(dE.mean())


def deltae_lol(pred_dir, ref_dir):
    files = sorted(glob.glob(os.path.join(pred_dir, "*.png")))
    vals = []
    for f in files:
        name = os.path.basename(f)
        rp = os.path.join(ref_dir, name)
        if not os.path.exists(rp):
            print("[warn] 缺参考: %s" % rp)
            continue
        vals.append(deltae_one(f, rp))
    return float(np.mean(vals)), len(vals)


def deltae_sice(pred_dir, ref_dir):
    """SICE：150 预测 -> 50 参考，按序列平均后整体平均。"""
    seqs = {}
    for f in sorted(glob.glob(os.path.join(pred_dir, "*.JPG"))):
        key = os.path.basename(f).split("_")[0]
        seqs.setdefault(key, []).append(f)
    per_seq = []
    for key, items in sorted(seqs.items()):
        rp = os.path.join(ref_dir, key + ".JPG")
        if not os.path.exists(rp):
            print("[warn] 缺参考: %s" % rp)
            continue
        per_seq.append(np.mean([deltae_one(f, rp) for f in items]))
    return float(np.mean(per_seq)), len(per_seq)


def append_csv(rows):
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    new = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "config", "dataset", "DeltaE"])
        for r in rows:
            w.writerow(r)
    print("[record] %s" % CSV_PATH)


def report():
    if not os.path.exists(CSV_PATH):
        print("还没有结果：%s" % CSV_PATH)
        return
    with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            print("%-10s %-5s DeltaE=%s" % (r["config"], r["dataset"], r["DeltaE"]))


def main():
    ap = argparse.ArgumentParser(description="DeltaE2000 测量")
    ap.add_argument("--dir", default=None, help="单个结果目录（含 I/ 子目录）")
    ap.add_argument("--ref", default=None, help="参考图目录")
    ap.add_argument("--dataset", default=None, choices=["LOL", "SICE"])
    ap.add_argument("--config", default=None, help="配置名（配合 --dir 使用）")
    ap.add_argument("--report", action="store_true", help="只看已有结果")
    args = ap.parse_args()

    if args.report:
        report()
        return 0

    rows = []
    if args.dir:
        ds = args.dataset
        ref = args.ref or REF_DIRS[ds]
        cfg = args.config or os.path.basename(os.path.dirname(args.dir))
        if ds == "SICE":
            v, n = deltae_sice(os.path.join(args.dir, "I"), ref)
        else:
            v, n = deltae_lol(os.path.join(args.dir, "I"), ref)
        print("%-10s %-5s DeltaE=%.4f  (n=%d)" % (cfg, ds, v, n))
        rows.append(["", cfg, ds, "%.4f" % v])
    else:
        for cfg, ds, rel in RESULT_DIRS:
            pred_dir = os.path.join(_ROOT, rel)
            if not os.path.isdir(pred_dir):
                print("[skip] %s 不存在" % pred_dir)
                continue
            ref = REF_DIRS[ds]
            if ds == "SICE":
                v, n = deltae_sice(pred_dir, ref)
            else:
                v, n = deltae_lol(pred_dir, ref)
            print("%-10s %-5s DeltaE=%.4f  (n=%d)" % (cfg, ds, v, n))
            rows.append(["", cfg, ds, "%.4f" % v])

    if rows:
        append_csv(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
