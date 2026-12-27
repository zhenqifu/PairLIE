"""PairLIE 实验运行器：批量跑 eval.py + 指标，结果写入 CSV。

为什么需要它：
  - measure.py 的 im_dir / label_dir 是硬编码的（measure.py:101-102），
    每换一个实验都要手动改代码，容易出错也难追溯。
  - 消融实验有 4 个配置（none / no_p / no_c / no_tv），需要统一记录。

用法：
  # 1) 只跑复现验证（用官方预训练权重）
  python run_experiments.py --config baseline

  # 2) 跑某个消融权重
  python run_experiments.py --config no_p --weights weights/no_p_epoch_100.pth

  # 3) 一次跑多个配置（按 config 名找 weights/{name}_epoch_*.pth，或用 --weights 逐个指定）
  python run_experiments.py --config baseline --config no_p

  # 4) 只看已有结果
  python run_experiments.py --report

约定：
  - 每个配置的输出目录是 results/{config}/，不覆盖彼此
  - 指标结果追加到 results/metrics.csv，同一 config 重复跑会追加新行（带时间戳）
"""

import os
import sys
import csv
import re
import time
import argparse
import subprocess
import datetime
import glob

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "results", "metrics.csv")
CSV_FIELDS = ["time", "config", "dataset", "epoch", "weights",
              "PSNR", "SSIM", "LPIPS", "paper_PSNR", "dPSNR"]

# 论文报告值（CVPR 2023, Table 1）
PAPER = {
    "LOL":  {"PSNR": 19.51, "SSIM": 0.736, "LPIPS": 0.248},
    "SICE": {"PSNR": 21.32, "SSIM": 0.840, "LPIPS": 0.216},
}

DATASETS = {
    "LOL": {
        "raw": ".dataset/PairLIE-testing-dataset/LOL-test/raw",
        "ref": ".dataset/PairLIE-testing-dataset/LOL-test/reference",
        "ext": "*.png",
        "gamma": "0.14",   # eval.py:48 注释：LOL 用 0.14
    },
    "SICE": {
        "raw": ".dataset/PairLIE-testing-dataset/SICE-test/image",
        "ref": ".dataset/PairLIE-testing-dataset/SICE-test/label",
        "ext": "*.JPG",
        "gamma": "0.2",
    },
}


def run(cmd, cwd=HERE):
    print("\n$ " + " ".join(cmd))
    sys.stdout.flush()
    t0 = time.time()
    p = subprocess.run(cmd, cwd=cwd)
    print("[%.1fs] exit=%d" % (time.time() - t0, p.returncode))
    return p.returncode


def do_eval(weights, dataset, out_dir, gamma=None, no_pnet=False):
    ds = DATASETS[dataset]
    cmd = [
        PY, "eval.py",
        "--model", weights,
        "--data_test", ds["raw"],
        "--output_folder", out_dir + "/",
    ]
    if gamma is not None:
        cmd += ["--gamma", str(gamma)]
    if no_pnet:
        cmd += ["--no_pnet"]
    return run(cmd)


def do_measure(dataset, out_dir):
    """直接复用 measure.py 里的 metrics()，避免硬编码路径。"""
    ds = DATASETS[dataset]
    im_dir = os.path.join(HERE, out_dir, "I", ds["ext"])
    # measure.py 内部用 label_dir + name 直接拼接，必须带尾部斜杠
    label_dir = os.path.join(HERE, ds["ref"]) + os.sep

    pred_dir = os.path.join(HERE, out_dir, "I")
    n_pred = len(glob.glob(im_dir))
    n_ref = len(glob.glob(os.path.join(label_dir, "*")))
    if n_pred == 0:
        print("[skip] 预测目录为空或不存在: %s" % pred_dir)
        return None
    if n_pred != n_ref:
        print("[warn] 预测 %d 张 vs 参考 %d 张，数量不一致（SICE 允许）" % (n_pred, n_ref))
    else:
        print("[check] 预测 %d 张 == 参考 %d 张" % (n_pred, n_ref))

    # 延迟导入：measure.py 顶层会设置 CUDA_VISIBLE_DEVICES，放在 import 时执行更贴近原脚本行为
    sys.path.insert(0, HERE)
    from measure import metrics

    print("\n===> metrics: im_dir=%s label_dir=%s" % (im_dir, label_dir))
    if dataset == "SICE":
        psnr, ssim, lpips_v = metrics_sice(im_dir, label_dir)
    else:
        psnr, ssim, lpips_v = metrics(im_dir, label_dir)
    # metrics() 返回 LPIPS 张量，metrics_sice() 返回 float，两者都要兼容
    lpips_v = lpips_v.item() if hasattr(lpips_v, 'item') else float(lpips_v)
    psnr, ssim = float(psnr), float(ssim)
    print("===> Avg.PSNR: %.4f dB" % psnr)
    print("===> Avg.SSIM: %.4f" % ssim)
    print("===> Avg.LPIPS: %.4f" % lpips_v)
    return psnr, ssim, lpips_v


def metrics_sice(im_dir, label_dir):
    """SICE 专用：预测文件名形如 10_1.JPG，参考图名为 10.JPG。

    measure.py 里对 SICE 的处理是注释掉的（`name = name.split('_')[0] + '.JPG'`），
    这里实现同一套逻辑：50 个序列，每个序列取平均后整体平均。
    """
    import numpy as np
    import torch
    import cv2
    import lpips as lpips_mod
    from PIL import Image
    from measure import calculate_psnr, calculate_ssim

    loss_fn = lpips_mod.LPIPS(net='alex')
    loss_fn.cuda()
    loss_fn.eval()

    seqs = {}
    for item in sorted(glob.glob(im_dir)):
        base = os.path.basename(item)
        key = base.split('_')[0]          # 10_1.JPG -> 10
        seqs.setdefault(key, []).append(item)

    def load_rgb(path):
        """等价于 lpips.load_image 的 RGB uint8 读取。

        lpips.load_image 只识别小写扩展名（jpg/png/bmp/jpeg），SICE 的
        参考图是大写 .JPG，会落到 else 分支调用未导入的 plt 而报 NameError，
        所以这里自己用 cv2 读并转成 RGB。
        """
        return cv2.imread(path)[:, :, ::-1]

    avg_psnr = avg_ssim = avg_lpips = 0.0
    for key, items in sorted(seqs.items()):
        ref_path = label_dir + key + '.JPG'
        if not os.path.exists(ref_path):
            print("[warn] 缺少参考图: %s" % ref_path)
            continue
        im2 = Image.open(ref_path).convert('RGB')
        (h, w) = im2.size
        ref_np = np.array(im2)
        ex_ref = lpips_mod.im2tensor(load_rgb(ref_path)).cuda()

        s_psnr = s_ssim = s_lp = 0.0
        for item in items:
            im1 = Image.open(item).convert('RGB').resize((h, w))
            arr = np.array(im1)
            s_psnr += calculate_psnr(arr, ref_np)
            s_ssim += calculate_ssim(arr, ref_np)
            ex_p0 = lpips_mod.im2tensor(
                cv2.resize(load_rgb(item), (h, w))).cuda()
            with torch.no_grad():
                s_lp += loss_fn.forward(ex_ref, ex_p0).item()
        n = len(items)
        avg_psnr += s_psnr / n
        avg_ssim += s_ssim / n
        avg_lpips += s_lp / n

    n_seq = len(seqs)
    return avg_psnr / n_seq, avg_ssim / n_seq, avg_lpips / n_seq


def _epoch_from_weights(weights):
    """从权重文件名反推 epoch：PairLIE.pth（官方权重）记 0，其余取 epoch_<N>。"""
    if not weights:
        return ""
    base = os.path.basename(str(weights).replace("\\", "/"))
    if base == "PairLIE.pth":
        return "0"
    m = re.search(r"epoch_(\d+)\.pth$", base)
    return m.group(1) if m else ""


def _migrate_csv():
    """C6: 旧 metrics.csv（9 列，无 epoch）就地迁移成 10 列，epoch 由 weights 反推。
    幂等：已有 epoch 列则直接返回。先备份 .bak，再原子替换。"""
    if not os.path.exists(CSV_PATH):
        return
    with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
        old_fields = list(rows[0].keys()) if rows else []
    if not rows or "epoch" in old_fields:
        return
    import shutil
    shutil.copyfile(CSV_PATH, CSV_PATH + ".bak")
    new_rows = []
    for r in rows:
        r = dict(r)
        r["epoch"] = _epoch_from_weights(r.get("weights", ""))
        new_rows.append({k: r.get(k, "") for k in CSV_FIELDS})
    tmp = CSV_PATH + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(new_rows)
    os.replace(tmp, CSV_PATH)
    print("[migrate] metrics.csv 已迁移：新增 epoch 列（%d 行），备份 %s.bak"
          % (len(new_rows), CSV_PATH))


def append_csv(row):
    """row 为 list 或 dict。dict 时按 CSV_FIELDS 写入（含 epoch 列）。"""
    _migrate_csv()
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    new = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(CSV_FIELDS)
        if isinstance(row, dict):
            w.writerow([row.get(k, "") for k in CSV_FIELDS])
        else:
            w.writerow(row)
    print("\n[record] %s" % CSV_PATH)


def report():
    if not os.path.exists(CSV_PATH):
        print("还没有结果：%s" % CSV_PATH)
        return
    with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("CSV 为空")
        return
    hdr = "%-10s %-6s %-5s %-9s %-8s %-8s %-8s %-9s %s"
    print(hdr % ("config", "data", "epoch", "PSNR", "SSIM", "LPIPS", "paper", "dPSNR", "weights"))
    print("-" * 98)
    for r in rows:
        print(hdr % (r.get("config", ""), r.get("dataset", ""), r.get("epoch", ""),
                     r["PSNR"], r["SSIM"], r["LPIPS"],
                     r["paper_PSNR"], r["dPSNR"], os.path.basename(r["weights"])))


def main():
    ap = argparse.ArgumentParser(description="PairLIE 实验运行器")
    ap.add_argument("--config", action="append", default=[],
                    help="配置名，可多次指定。baseline 用官方权重，其余按 weights/{name}_epoch_*.pth 查找")
    ap.add_argument("--weights", default=None, help="显式指定权重路径（只配合单个 --config）")
    ap.add_argument("--dataset", default="LOL", choices=list(DATASETS.keys()))
    ap.add_argument("--gamma", default=None,
                    help="覆盖 eval.py 的光照幂次（默认用 eval.py 内置值）")
    ap.add_argument("--report", action="store_true", help="只打印已有结果")
    ap.add_argument("--skip-eval", action="store_true", help="跳过出图，只算指标")
    args = ap.parse_args()

    # 未显式指定 gamma 时按数据集取默认值（LOL 0.14 / SICE 0.2），
    # 否则 SICE 会误用 eval.py 内置的 0.14。
    if args.gamma is None:
        args.gamma = DATASETS[args.dataset]["gamma"]

    if args.report:
        report()
        return 0

    if not args.config:
        ap.error("至少给一个 --config，或用 --report")

    for cfg in args.config:
        if args.weights:
            weights = args.weights
        elif cfg == "baseline":
            weights = os.path.join(HERE, "weights", "PairLIE.pth")
        else:
            wdir = os.path.join(HERE, "weights")
            cands = sorted(
                (f for f in os.listdir(wdir) if f.startswith(cfg + "_") and f.endswith(".pth")),
                key=lambda f: int("".join(c for c in f if c.isdigit()) or 0),
            )
            if not cands:
                print("[skip] %s: weights/ 下找不到 %s_epoch_*.pth" % (cfg, cfg))
                continue
            weights = os.path.join(wdir, cands[-1])

        if not os.path.exists(weights):
            print("[skip] %s: 权重不存在 %s" % (cfg, weights))
            continue

        out_dir = "results/" + cfg
        print("\n" + "=" * 60)
        print("CONFIG=%s  DATASET=%s  WEIGHTS=%s" % (cfg, args.dataset, weights))
        print("OUT=%s" % out_dir)
        print("=" * 60)

        if not args.skip_eval:
            if do_eval(weights, args.dataset, out_dir, args.gamma,
                       no_pnet=(cfg == "no_pnet")) != 0:
                print("[error] eval.py 失败，跳过该配置")
                continue

        m = do_measure_safe(args.dataset, out_dir)
        if m is None:
            continue
        psnr, ssim, lpips_v = m
        paper = PAPER[args.dataset]["PSNR"]
        append_csv({
            "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "config": cfg,
            "dataset": args.dataset,
            "epoch": _epoch_from_weights(weights),
            "weights": weights,
            "PSNR": "%.4f" % psnr,
            "SSIM": "%.4f" % ssim,
            "LPIPS": "%.4f" % lpips_v,
            "paper_PSNR": paper,
            "dPSNR": "%+.4f" % (psnr - paper),
        })

    print()
    report()
    return 0


def do_measure_safe(dataset, out_dir):
    try:
        return do_measure(dataset, out_dir)
    except Exception as e:
        print("[error] 指标计算失败: %s: %s" % (type(e).__name__, e))
        return None


if __name__ == "__main__":
    sys.exit(main())
