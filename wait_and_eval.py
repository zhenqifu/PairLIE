"""等 400 epoch 主训练跑完后，自动评估全部检查点并画趋势图。

用法：
  python wait_and_eval.py          # 前台等待（会一直等到 epoch_400.pth 出现）
  python wait_and_eval.py --check  # 只检查当前状态，不等待

完成后产出：
  results/epoch_trend.csv   —— 每个检查点的 PSNR / SSIM / LPIPS
  results/epoch_trend.png   —— 三指标随 epoch 的趋势图
  results/metrics.csv       —— 追加一行 selftrain（epoch_400）与官方权重的对比
"""
import os
import sys
import glob
import time
import argparse

_ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
FINAL = os.path.join(_ROOT, 'weights', 'epoch_400.pth')


def main_training_running():
    """主训练进程（PID 14384）是否还在跑。"""
    import subprocess
    try:
        out = subprocess.run(
            ['powershell', '-NoProfile', '-Command',
             "(Get-Process -Id 14384 -ErrorAction SilentlyContinue | Measure-Object).Count"],
            capture_output=True, text=True, timeout=20)
        return out.stdout.strip() not in ('', '0')
    except Exception:
        return False


def wait_for_final(interval=30):
    print('等待 %s 出现 ...' % FINAL, flush=True)
    t0 = time.time()
    while not os.path.exists(FINAL):
        time.sleep(interval)
        print('  [%5.0fs] 还没到 epoch_400（最新检查点：%s）'
              % (time.time() - t0,
                 max((os.path.basename(f) for f in glob.glob(os.path.join(_ROOT, 'weights', 'epoch_*.pth'))),
                     key=lambda s: int(''.join(c for c in s if c.isdigit())))),
              flush=True)
    # 等主训练进程退出（避免最后还在写文件/占 GPU）
    while main_training_running():
        time.sleep(10)
    print('主训练已结束，开始评估全部检查点 ...', flush=True)


def run(cmd, cwd=_ROOT):
    import subprocess
    print('\n$ ' + ' '.join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=cwd)
    return p.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--skip-wait', action='store_true')
    a = ap.parse_args()

    if a.check:
        print('epoch_400.pth 存在：%s' % os.path.exists(FINAL))
        print('主训练进程仍在跑：%s' % main_training_running())
        print('检查点数：%d' % len(glob.glob(os.path.join(_ROOT, 'weights', 'epoch_*.pth'))))
        return

    if not a.skip_wait:
        wait_for_final()

    # 1) 全部检查点评估 + 趋势图
    rc = run([PY, 'eval_trend.py'])
    if rc != 0:
        print('[error] eval_trend.py 失败 rc=%d' % rc)
        return rc

    # 2) 自训 400 epoch 作为基线记入 metrics.csv
    import shutil
    dst = os.path.join(_ROOT, 'weights', 'selftrain_epoch_400.pth')
    if not os.path.exists(dst):
        shutil.copyfile(FINAL, dst)
    run([PY, 'run_experiments.py', '--config', 'selftrain'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
