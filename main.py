import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
# MIOpen 默认会写 C:\\Users\\<user>\\.miopen；工作区内缓存目录更稳，避免权限/损坏导致原生崩溃。
_ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('MIOPEN_USER_DB_PATH', os.path.join(_ROOT, '.miopen_db'))
os.environ.setdefault('MIOPEN_CUSTOM_CACHE_DIR', os.path.join(_ROOT, '.miopen_db'))
os.environ.setdefault('MIOPEN_FIND_MODE', 'FAST')
os.environ.setdefault('TORCH_HOME', os.path.join(_ROOT, '.torch_cache'))
# 用户 Temp 目录里的 OneDrive 重解析点（0x80000023）会让 HIP 在 amdhip64_7.dll
# 内以 0xC0000005 原生崩溃。必须在 import torch 之前把 TEMP/TMP 指到干净目录。
_TEMP_DIR = os.path.join(_ROOT, '.tmp_hip')
os.makedirs(_TEMP_DIR, exist_ok=True)
os.environ['TEMP'] = _TEMP_DIR
os.environ['TMP'] = _TEMP_DIR
import torch
import argparse
import random
import shutil
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torch.optim.lr_scheduler as lrs
from torch.utils.data import DataLoader
from net.net import net
from data import get_training_set, get_eval_set
from utils import *

# ---------------------------------------------------------------------------
# C 类工程健壮性改动（2026-12-27）：
#   C1 训练中塌缩自动检测（每 20 iter 检查 R/X，告警 + 可选中止）
#   C2 --start_iter > 1 时自动加载对应检查点（旧行为是只改 epoch 编号）
#   C3 checkpoint 额外保存 optimizer/scheduler/epoch 到 train_state_*.pt，
#       --resume 优先用完整状态恢复
#   C4 顶层代码收进 main()，加 if __name__ == '__main__' 保护（Windows 多进程）
#   C5 --deterministic 开关（关闭 benchmark、开启确定性算子），默认保持原速度
#   C6 metrics.csv 的 epoch 列在 run_experiments.py 中迁移 + 追加
# ---------------------------------------------------------------------------

# 塌缩检测阈值。实测（见 .tmp_c_probe.py 结论）：no_p 塌缩在 ep20 时 R.mean≈0.065、
# ep60 后 R.mean≈0.00065；正常权重 R.mean≈0.70、R.max≈1.0、R.std≈0.24；
# no_pnet 正常配置 R.mean≈0.99 但 std≈0.002（残差接近常数，不是塌缩）。
# 因此用「R.mean 极低」作为塌缩信号，阈值取 0.05 可在 ep20 左右触发。
R_MEAN_WARN = 0.05
X_MEAN_WARN = 0.02
CHECK_EVERY = 20


def build_parser():
    parser = argparse.ArgumentParser(description='PairLIE')
    parser.add_argument('--batchSize', type=int, default=1, help='training batch size')
    parser.add_argument('--nEpochs', type=int, default=400, help='number of epochs to train for')
    parser.add_argument('--snapshots', type=int, default=20, help='Snapshots')
    parser.add_argument('--start_iter', type=int, default=1, help='Starting Epoch')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning Rate. Default=1e-4')
    parser.add_argument('--gpu_mode', type=bool, default=True)
    parser.add_argument('--threads', type=int, default=0, help='number of threads for data loader to use')
    parser.add_argument('--decay', type=int, default='100', help='learning rate decay type')
    parser.add_argument('--gamma', type=float, default=0.5, help='learning rate decay factor for step decay')
    parser.add_argument('--seed', type=int, default=123456789, help='random seed to use. Default=123')
    parser.add_argument('--data_train', type=str, default='.dataset/PairLIE-training-dataset/')
    parser.add_argument('--rgb_range', type=int, default=1, help='maximum value of RGB')
    parser.add_argument('--save_folder', default='weights/', help='Location to save checkpoint models')
    parser.add_argument('--ablate', type=str, default='none',
                        choices=['none', 'no_p', 'no_c', 'no_tv', 'no_prior', 'no_pnet'],
                        help='ablation: drop one loss term. '
                             'no_p=literal "without LP" (keeps free P-Net), '
                             'no_prior=paper Setting C (drop both L0 and TV), '
                             'no_pnet=remove the projection branch entirely so i=I')
    parser.add_argument('--exp_name', type=str, default='',
                        help='experiment name prefix for checkpoints')
    parser.add_argument('--output_folder', default='results/', help='Location to save checkpoint models')
    parser.add_argument('--resume', action='store_true',
                        help='resume from the latest checkpoint matching the exp_name prefix')
    parser.add_argument('--abort_on_collapse', action='store_true',
                        help='C1: abort training when collapse is detected (default: warn only)')
    parser.add_argument('--deterministic', action='store_true',
                        help='C5: disable cudnn benchmark and enable deterministic algorithms '
                             '(slower; for bit-exact comparison runs)')
    return parser


def seed_torch(seed=123456789):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def _check_collapse(L, R, X, epoch, iteration):
    """C1: 每 CHECK_EVERY 个 iter 检查 R/X 是否塌缩。返回 True 表示已塌缩。"""
    if iteration % CHECK_EVERY != 0:
        return False
    mr = R.mean().item()
    mx = X.mean().item()
    if mr < R_MEAN_WARN or mx < X_MEAN_WARN:
        print('[WARN] ep%d it%d mean(R)=%.4f mean(X)=%.4f 疑似塌缩（阈值 R<%.2f 或 X<%.2f）'
              % (epoch, iteration, mr, mx, R_MEAN_WARN, X_MEAN_WARN), flush=True)
        return True
    return False


def train():
    model.train()
    loss_print = 0
    for iteration, batch in enumerate(training_data_loader, 1):

        im1, im2, file1, file2 = batch[0], batch[1], batch[2], batch[3]
        im1 = im1.cuda()
        im2 = im2.cuda()
        if opt.ablate == 'no_pnet':
            # Setting B 假设 H1：去掉投影分支，直接 i = I（原图作为分解目标）。
            # P-Net 不参与计算；X 被钉在原图上，不存在 X→0 的自由平凡解。
            L1 = model.L_net(im1); R1 = model.R_net(im1); X1 = im1
            L2 = model.L_net(im2); R2 = model.R_net(im2); X2 = im2
        else:
            L1, R1, X1 = model(im1)
            L2, R2, X2 = model(im2)
        loss1 = C_loss(R1, R2)
        loss2 = R_loss(L1, R1, im1, X1,
                       use_tv=(opt.ablate not in ('no_tv', 'no_prior')),
                       use_l0=(opt.ablate != 'no_prior'))
        loss3 = P_loss(im1, X1)
        if opt.ablate == 'no_p':
            loss = loss1 * 1 + loss2 * 1
        elif opt.ablate == 'no_pnet':
            # X 已等于 im，loss3 恒为 0；保留 loss1 + loss2 与完整模型同权重
            loss = loss1 * 1 + loss2 * 1
        elif opt.ablate == 'no_c':
            loss = loss2 * 1 + loss3 * 500
        else:
            loss = loss1 * 1 + loss2 * 1 + loss3 * 500

        collapsed = _check_collapse(L1, R1, X1, epoch, iteration)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_print = loss_print + loss.item()
        if iteration % 10 == 0:
            print("===> Epoch[{}]({}/{}): Loss: {:.4f} || Learning rate: lr={}.".format(epoch,
                iteration, len(training_data_loader), loss_print, optimizer.param_groups[0]['lr']))
            loss_print = 0
        if collapsed and opt.abort_on_collapse:
            raise SystemExit('[ABORT] 塌缩已检测，训练中止（--abort_on_collapse）')


def checkpoint(epoch):
    prefix = (opt.exp_name + '_') if opt.exp_name else ''
    model_out_path = os.path.join(opt.save_folder, prefix + "epoch_{}.pth".format(epoch))
    torch.save(model.state_dict(), model_out_path)
    # C3: 完整训练状态单独存一份，供 --resume 精确恢复；
    # epoch_*.pth 保持纯 state_dict 格式，不破坏现有 eval/run_experiments 脚本。
    state_out_path = os.path.join(opt.save_folder, prefix + "train_state_epoch_{}.pt".format(epoch))
    torch.save({
        'epoch': epoch,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
    }, state_out_path)
    print('Checkpoint saved to {} (+ train state {})'.format(model_out_path, state_out_path))


def _find_latest_checkpoint(folder, prefix):
    import re, glob
    cands = []
    for p in glob.glob(os.path.join(folder, prefix + 'epoch_*.pth')):
        m = re.search(r'epoch_(\d+)\.pth$', os.path.basename(p))
        if m:
            cands.append((int(m.group(1)), p))
    if not cands:
        return None, None
    return max(cands)


def _find_train_state(folder, prefix, epoch):
    p = os.path.join(folder, prefix + 'train_state_epoch_{}.pt'.format(epoch))
    return p if os.path.exists(p) else None


def main():
    global opt, model, training_data_loader, optimizer, scheduler, epoch, start_epoch

    opt = build_parser().parse_args()
    seed_torch(opt.seed)
    # C5: 默认保持原速度（benchmark=True）；--deterministic 时关掉以保证可复现。
    cudnn.benchmark = not opt.deterministic
    if opt.deterministic:
        cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

    cuda = opt.gpu_mode
    if cuda and not torch.cuda.is_available():
        raise Exception("No GPU found, please run without --cuda")

    print('===> Loading datasets')
    train_set = get_training_set(opt.data_train)
    training_data_loader = DataLoader(dataset=train_set, num_workers=opt.threads, batch_size=opt.batchSize, shuffle=True)

    print('===> Building model ')
    model = net().cuda()
    print('===> Model ready', flush=True)
    optimizer = optim.Adam(model.parameters(), lr=opt.lr, betas=(0.9, 0.999), eps=1e-8)

    milestones = []
    for i in range(1, opt.nEpochs + 1):
        if i % opt.decay == 0:
            milestones.append(i)

    scheduler = lrs.MultiStepLR(optimizer, milestones, opt.gamma)

    start_epoch = opt.start_iter
    prefix = (opt.exp_name + '_') if opt.exp_name else ''
    # C2: --start_iter > 1 或 --resume 时必须真的加载权重，否则「续训」只是改编号。
    if opt.resume or opt.start_iter > 1:
        last_epoch, last_path = _find_latest_checkpoint(opt.save_folder, prefix)
        if last_path is None:
            raise FileNotFoundError(
                '--resume/--start_iter: no checkpoint found for prefix {!r} in {}'.format(prefix, opt.save_folder))
        state_path = _find_train_state(opt.save_folder, prefix, last_epoch)
        if state_path is not None:
            # C3: 完整状态恢复（model + optimizer + scheduler + epoch）
            state = torch.load(state_path, map_location='cpu')
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            start_epoch = int(state.get('epoch', last_epoch)) + 1
            print('===> Resumed full state from {} (epoch {}), continuing at epoch {}, lr={:.3e}'.format(
                state_path, last_epoch, start_epoch, optimizer.param_groups[0]['lr']), flush=True)
        else:
            # 旧格式 checkpoint（只有 state_dict）：恢复模型，按原逻辑重放 scheduler。
            sd = torch.load(last_path, map_location='cpu')
            model.load_state_dict(sd)
            start_epoch = last_epoch + 1
            for _ in range(last_epoch):
                scheduler.step()
            print('===> Resumed weights from {} (epoch {}), continuing at epoch {}, lr={:.3e} '
                  '(no optimizer state, scheduler replayed)'.format(
                      last_path, last_epoch, start_epoch, optimizer.param_groups[0]['lr']), flush=True)

    score_best = 0
    print('===> Start training', flush=True)
    for epoch in range(start_epoch, opt.nEpochs + 1):
        train()
        scheduler.step()
        if epoch % opt.snapshots == 0:
            checkpoint(epoch)


if __name__ == '__main__':
    main()
