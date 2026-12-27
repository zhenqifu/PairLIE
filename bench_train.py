"""估算 main.py 训练耗时：只跑少量 iteration，不保存任何权重。

复刻 main.py 的完整训练步（数据加载 + 2 次前向 + 反向 + Adam），
跑 N 步后按 324 iter/epoch 外推到 400 epoch。
"""
import os
import time
import argparse

ap = argparse.ArgumentParser()
ap.add_argument('--iters', type=int, default=30)
ap.add_argument('--warmup', type=int, default=5)
args = ap.parse_args()

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from net.net import net
from data import get_training_set
from utils import C_loss, R_loss, P_loss

print('device: %s' % torch.cuda.get_device_name(0))
print('torch : %s' % torch.__version__)

train_set = get_training_set('.dataset/PairLIE-training-dataset/')
loader = DataLoader(dataset=train_set, num_workers=0, batch_size=1, shuffle=True)
print('dataset len: %d' % len(train_set))

model = net().cuda()
optimizer = optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-8)
model.train()

# 数据加载单独计时，判断瓶颈在 CPU 还是 GPU
t_load = 0.0
t_step = 0.0
n = 0
it = iter(loader)
for i in range(args.iters):
    t0 = time.perf_counter()
    im1, im2, file1, file2 = next(it)
    t1 = time.perf_counter()

    im1 = im1.cuda()
    im2 = im2.cuda()
    torch.cuda.synchronize()
    t2 = time.perf_counter()

    L1, R1, X1 = model(im1)
    L2, R2, X2 = model(im2)
    loss = C_loss(R1, R2) * 1 + R_loss(L1, R1, im1, X1) * 1 + P_loss(im1, X1) * 500
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    t3 = time.perf_counter()

    if i >= args.warmup:
        t_load += (t1 - t0)
        t_step += (t3 - t2)
        n += 1
    if i == args.warmup:
        print('first loss: %.6f' % loss.item())

print('\n--- 统计（去掉前 %d 步预热）---' % args.warmup)
print('有效步数      : %d' % n)
print('数据加载      : %.1f ms/iter' % (t_load / n * 1000))
print('GPU 训练步    : %.1f ms/iter' % (t_step / n * 1000))
total_ms = (t_load + t_step) / n * 1000
print('合计          : %.1f ms/iter' % total_ms)

per_epoch = total_ms / 1000 * 324
print('\n每 epoch (324 iter): %.1f s = %.2f min' % (per_epoch, per_epoch / 60))
for ep in (100, 400):
    h = per_epoch * ep / 3600
    print('%3d epoch 预计: %.2f 小时' % (ep, h))
