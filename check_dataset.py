"""PairLIE 数据集结构检查。

对照 dataset.py / eval.py / measure.py 的硬编码要求，逐项校验：
  - 训练集：目录名必须是 1..324 连续编号，每个目录至少 2 张图（需要成对采样）
  - 测试集 LOL：raw 与 reference 必须同名一一对应（measure.py 按文件名配对）
  - 测试集 SICE：image 里的 X_Y.JPG 要能映射到 label 里的 X.JPG
  - 测试集 MEF：单目录无参考图，只能出图不能算指标
  - 图片能否被 PIL 正常打开、通道数、尺寸
用法：
  python check_dataset.py                # 用默认根目录
  python check_dataset.py --root .dataset
  python check_dataset.py --root .dataset --quick   # 只查结构，不解码图片
"""

import os
import sys
import argparse

IMG_EXTS = [".png", ".jpg", ".bmp", ".JPG", ".jpeg"]

# 与 dataset.py:14-15 的 is_image_file 保持一致
def is_image_file(filename):
    return any(filename.endswith(ext) for ext in IMG_EXTS)


def check_image(path, quick):
    """返回 (ok, msg, size, mode)"""
    if quick:
        return True, "", None, None
    try:
        from PIL import Image
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            return True, "", im.size, im.mode
    except Exception as e:
        return False, "%s: %s" % (type(e).__name__, e), None, None


def check_train(root, quick, errors, warnings):
    train_dir = os.path.join(root, "PairLIE-training-dataset")
    print("\n[1] 训练集 %s" % train_dir)
    if not os.path.isdir(train_dir):
        errors.append("训练集目录不存在: %s" % train_dir)
        print("    [X] 目录不存在")
        return

    entries = os.listdir(train_dir)
    subdirs = sorted([d for d in entries if os.path.isdir(os.path.join(train_dir, d))])
    files = [f for f in entries if os.path.isfile(os.path.join(train_dir, f))]
    if files:
        warnings.append("训练集根目录下有 %d 个散落文件，会被忽略" % len(files))

    # dataset.py:53 硬编码 return 324
    expected = 324
    if len(subdirs) != expected:
        errors.append("子目录数量 %d，但 dataset.py:53 硬编码 return %d" % (len(subdirs), expected))
        print("    [X] 子目录 %d 个，期望 %d 个（dataset.py:53 硬编码）" % (len(subdirs), expected))
    else:
        print("    [OK] 子目录 %d 个，与 dataset.py:53 的 return 324 一致" % len(subdirs))

    non_numeric = [d for d in subdirs if not d.isdigit()]
    if non_numeric:
        errors.append("非数字目录名: %s" % non_numeric[:10])
        print("    [X] 非数字目录名（dataset.py:29 用 str(index+1) 拼路径）: %s" % non_numeric[:10])

    numeric = sorted(int(d) for d in subdirs if d.isdigit())
    if numeric:
        expected_nums = list(range(1, len(numeric) + 1))
        if numeric != expected_nums:
            missing = sorted(set(expected_nums) - set(numeric))[:10]
            extra = sorted(set(numeric) - set(expected_nums))[:10]
            errors.append("编号不连续，缺 %s，多 %s" % (missing, extra))
            print("    [X] 编号不连续（必须 1..N）: 缺 %s 多 %s" % (missing, extra))
        else:
            print("    [OK] 编号 1..%d 连续" % len(numeric))

    # 每个目录至少 2 张图（dataset.py:31-34 随机取两个不同下标）
    bad_dirs = []
    total_imgs = 0
    ext_stat = {}
    for d in subdirs:
        dp = os.path.join(train_dir, d)
        imgs = [f for f in os.listdir(dp) if is_image_file(f) and os.path.isfile(os.path.join(dp, f))]
        total_imgs += len(imgs)
        if len(imgs) < 2:
            bad_dirs.append((d, len(imgs)))
        for f in imgs:
            e = os.path.splitext(f)[1]
            ext_stat[e] = ext_stat.get(e, 0) + 1
    if bad_dirs:
        errors.append("以下目录图片少于 2 张（无法成对采样）: %s" % bad_dirs[:10])
        print("    [X] 图片少于 2 张的目录: %s" % bad_dirs[:10])
    else:
        print("    [OK] 所有目录均 >= 2 张图，可成对采样")

    print("    图片总数 %d，扩展名分布 %s" % (total_imgs, ext_stat))

    # 抽样解码 + 尺寸检查（RandomCrop 128x128 要求 >= 128）
    if not quick:
        sample_dirs = subdirs[:5] + subdirs[-2:]
        too_small = []
        broken = []
        for d in sample_dirs:
            dp = os.path.join(train_dir, d)
            for f in sorted(os.listdir(dp))[:3]:
                if not is_image_file(f):
                    continue
                p = os.path.join(dp, f)
                ok, msg, size, mode = check_image(p, False)
                if not ok:
                    broken.append((p, msg))
                elif size and (size[0] < 128 or size[1] < 128):
                    too_small.append((p, size))
        if broken:
            errors.append("抽样有 %d 张图片无法解码: %s" % (len(broken), broken[:3]))
            print("    [X] 无法解码的图片: %s" % broken[:3])
        elif too_small:
            warnings.append("抽样有图片小于 128x128，RandomCrop 会失败: %s" % too_small[:3])
            print("    [W] 有图片小于 128x128: %s" % too_small[:3])
        else:
            print("    [OK] 抽样 %d 张图片可正常解码且 >= 128x128" % (len(sample_dirs) * 3))


def check_lol(root, quick, errors, warnings):
    base = os.path.join(root, "PairLIE-testing-dataset", "LOL-test")
    print("\n[2] 测试集 LOL %s" % base)
    if not os.path.isdir(base):
        errors.append("LOL 测试集不存在: %s" % base)
        print("    [X] 目录不存在")
        return
    raw_dir = os.path.join(base, "raw")
    ref_dir = os.path.join(base, "reference")
    for d, name in ((raw_dir, "raw"), (ref_dir, "reference")):
        if not os.path.isdir(d):
            errors.append("LOL 缺少 %s 目录" % name)
            print("    [X] 缺少 %s 目录" % name)
            return

    raw = sorted(f for f in os.listdir(raw_dir) if is_image_file(f))
    ref = sorted(f for f in os.listdir(ref_dir) if is_image_file(f))
    print("    raw %d 张 / reference %d 张" % (len(raw), len(ref)))

    only_raw = sorted(set(raw) - set(ref))
    only_ref = sorted(set(ref) - set(raw))
    if only_raw:
        errors.append("raw 有但 reference 没有: %s" % only_raw[:10])
        print("    [X] raw 有但 reference 没有: %s" % only_raw[:10])
    if only_ref:
        warnings.append("reference 多出: %s" % only_ref[:10])
        print("    [W] reference 多出: %s" % only_ref[:10])
    if not only_raw and not only_ref:
        print("    [OK] raw 与 reference 文件名完全一一对应（measure.py 按文件名配对）")

    if not quick:
        mismatch = []
        broken = []
        for f in raw[:8]:
            ok1, m1, s1, _ = check_image(os.path.join(raw_dir, f), False)
            ok2, m2, s2, _ = check_image(os.path.join(ref_dir, f), False)
            if not ok1 or not ok2:
                broken.append((f, m1 or m2))
                continue
            if s1 != s2:
                mismatch.append((f, s1, s2))
        if broken:
            errors.append("LOL 有图片无法解码: %s" % broken[:3])
            print("    [X] 无法解码: %s" % broken[:3])
        else:
            # measure.py:76-77 会把预测 resize 到 reference 尺寸，所以尺寸不同不算错
            if mismatch:
                warnings.append("LOL 抽样 raw/reference 尺寸不同（measure.py 会 resize，不致命）: %s" % mismatch[:3])
                print("    [W] 尺寸不同（measure.py 会 resize，不致命）: %s" % mismatch[:3])
            print("    [OK] 抽样 %d 对图片可正常解码" % min(8, len(raw)))


def check_sice(root, quick, errors, warnings):
    base = os.path.join(root, "PairLIE-testing-dataset", "SICE-test")
    print("\n[3] 测试集 SICE %s" % base)
    if not os.path.isdir(base):
        warnings.append("SICE 测试集不存在（可选，不影响 LOL 复现）")
        print("    - 目录不存在（可选）")
        return
    img_dir = os.path.join(base, "image")
    lab_dir = os.path.join(base, "label")
    if not os.path.isdir(img_dir) or not os.path.isdir(lab_dir):
        warnings.append("SICE 缺少 image/ 或 label/ 目录（可选）")
        print("    - 缺少 image/ 或 label/（可选）")
        return
    imgs = sorted(f for f in os.listdir(img_dir) if is_image_file(f))
    labs = sorted(f for f in os.listdir(lab_dir) if is_image_file(f))
    print("    image %d 张 / label %d 张" % (len(imgs), len(labs)))
    # measure.py:73 的映射规则：name.split('_')[0] + '.JPG'
    unmatched = []
    for f in imgs:
        target = f.split("_")[0] + ".JPG"
        if target not in labs:
            unmatched.append((f, target))
    if unmatched:
        errors.append("SICE 有 %d 张 image 无法映射到 label: %s" % (len(unmatched), unmatched[:5]))
        print("    [X] %d 张 image 无法映射到 label: %s" % (len(unmatched), unmatched[:5]))
    else:
        print("    [OK] image 全部可按 X_Y.JPG -> X.JPG 映射到 label")


def check_mef(root, quick, errors, warnings):
    base = os.path.join(root, "PairLIE-testing-dataset", "MEF")
    print("\n[4] 测试集 MEF（无参考图）%s" % base)
    if not os.path.isdir(base):
        warnings.append("MEF 测试集不存在（可选）")
        print("    - 目录不存在（可选）")
        return
    imgs = [f for f in os.listdir(base) if is_image_file(f)]
    print("    %d 张图。注意：MEF 没有 reference，只能出图，measure.py 无法算指标" % len(imgs))


def check_paths(root, errors, warnings):
    """检查 eval.py / main.py / measure.py 的路径默认值是否指向真实存在的目录"""
    print("\n[5] 代码默认路径")
    expected_train = os.path.join(root, "PairLIE-training-dataset")
    expected_lol_raw = os.path.join(root, "PairLIE-testing-dataset", "LOL-test", "raw")
    expected_lol_ref = os.path.join(root, "PairLIE-testing-dataset", "LOL-test", "reference")
    for label, p in (
        ("训练集", expected_train),
        ("LOL raw", expected_lol_raw),
        ("LOL reference", expected_lol_ref),
    ):
        if os.path.isdir(p):
            print("    [OK] %s -> %s" % (label, p))
        else:
            errors.append("%s 路径不存在: %s" % (label, p))
            print("    [X] %s -> %s" % (label, p))
    print("    提示：main.py / eval.py 的 --data_train / --data_test 默认值需与此处一致")
    print("    提示：measure.py:101 im_dir 需与 eval.py 的 --output_folder 一致")


def main():
    ap = argparse.ArgumentParser(description="PairLIE 数据集结构检查")
    ap.add_argument("--root", default=".dataset", help="数据集根目录")
    ap.add_argument("--quick", action="store_true", help="只查结构，不解码图片")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    print("=" * 60)
    print("PairLIE 数据集检查")
    print("根目录: %s" % root)
    print("=" * 60)
    if not os.path.isdir(root):
        print("\n[致命] 根目录不存在: %s" % root)
        return 2

    errors, warnings = [], []
    check_train(root, args.quick, errors, warnings)
    check_lol(root, args.quick, errors, warnings)
    check_sice(root, args.quick, errors, warnings)
    check_mef(root, args.quick, errors, warnings)
    check_paths(root, errors, warnings)

    print("\n" + "=" * 60)
    if errors:
        print("结论: [X] 有 %d 个阻断问题" % len(errors))
        for e in errors:
            print("  - %s" % e)
    else:
        print("结论: [OK] 结构检查通过，可以跑 eval.py")
    if warnings:
        print("\n警告 %d 条（不阻断）:" % len(warnings))
        for w in warnings:
            print("  - %s" % w)
    print("=" * 60)
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
