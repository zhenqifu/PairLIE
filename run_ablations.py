"""并行跑三个消融实验（no_p / no_c / no_tv），每个 400 epoch。

用法：
  python run_ablations.py                # 直接启动三个并行训练
  python run_ablations.py --dry-run      # 只打印命令

说明：
  - 三个进程并行，各自独立读数据、独立优化器，互不影响（每个约 1.4 GB 显存）
  - 日志写到 logs/<name>.log，输出权重为 weights/<name>_epoch_*.pth
  - 训练完自动调用 run_experiments.py 出指标
  - 基线 = 自训 epoch_400（已由 wait_and_eval.py 复制为 weights/selftrain_epoch_400.pth）
"""
import os
import sys
import time
import argparse
import subprocess

_ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
LOGS = os.path.join(_ROOT, 'logs')
CONFIGS = ['no_p', 'no_c', 'no_tv']


def launch(name):
    log_path = os.path.join(LOGS, name + '.log')
    f = open(log_path, 'w', encoding='utf-8', errors='replace')
    cmd = [PY, 'main.py', '--ablate', name, '--exp_name', name,
           '--nEpochs', '400', '--snapshots', '20']
    print('$ ' + ' '.join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=_ROOT, stdout=f, stderr=subprocess.STDOUT)
    print('  -> pid %d, log %s' % (p.pid, log_path), flush=True)
    return p, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--configs', nargs='*', default=CONFIGS)
    a = ap.parse_args()

    os.makedirs(LOGS, exist_ok=True)
    if a.dry_run:
        for name in a.configs:
            print('$ %s main.py --ablate %s --exp_name %s --nEpochs 400 --snapshots 20'
                  % (PY, name, name))
        return

    procs = []
    t0 = time.time()
    for name in a.configs:
        p, f = launch(name)
        procs.append((name, p, f))

    print('\n三个训练已并行启动，等待全部完成 ...', flush=True)
    for name, p, f in procs:
        rc = p.wait()
        f.close()
        print('[%s] 完成 rc=%d（用时 %.1f 分钟）' % (name, rc, (time.time() - t0) / 60), flush=True)

    # 训练完自动评估
    for name in a.configs:
        wdir = os.path.join(_ROOT, 'weights')
        cands = sorted((x for x in os.listdir(wdir)
                        if x.startswith(name + '_') and x.endswith('.pth')),
                       key=lambda x: int(''.join(c for c in x if c.isdigit()) or 0))
        if cands:
            print('\n==> 评估 %s (%s)' % (name, cands[-1]), flush=True)
            subprocess.run([PY, 'run_experiments.py', '--config', name], cwd=_ROOT)
        else:
            print('[warn] %s 没有产出权重' % name)


if __name__ == '__main__':
    main()
