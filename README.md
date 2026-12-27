# PairLIE 复现与消融审计（Fork）

> **本仓库是 [zhenqifu/PairLIE](https://github.com/zhenqifu/PairLIE)（CVPR 2023）的 fork。**
> 原仓库：<https://github.com/zhenqifu/PairLIE>
> 逐行改动对比：<https://github.com/zhenqifu/PairLIE/compare/main...Rapture12138:PairLIE-re:main>
>
> 原始论文：Fu et al., *Learning a Simple Low-Light Image Enhancer From Paired Low-Light Instances*, CVPR 2023

**这份 README 只写「代码 diff 看不出来的部分」**：改动动机、实验结论、踩过的坑。
逐行改动请直接看上面的 compare 页。

---

## 1. 一句话结论

完整模型成功复现（PSNR 19.43 / 论文 19.51，差 0.08 dB）。

在做消融时发现：**按字面删掉投影损失 `L_P` 会让目标函数出现零平凡解**，模型塌缩成全黑图（PSNR 6.68，epoch 60 后完全冻结）。论文 §4.7 的 Setting B 声称「删掉 `L_P` 仍稳定在 19.50」，与实测严重矛盾。我们定位了原因，并给出论文未报告的正确实现（去掉投影分支、`i = I`），复现得 19.30 / 0.723，与论文 19.50 / 0.724 吻合。

---

## 2. 复现结果

| 配置 | PSNR | SSIM | LPIPS | DeltaE | 论文 | 判定 |
|---|---|---|---|---|---|---|
| 官方权重 baseline（LOL） | 19.5139 | 0.7359 | 0.2477 | 10.80 | 19.51 / 0.736 / 0.248 / 10.80 | 基准，数字全对上 |
| **自训 400ep（LOL）** | **19.4338** | **0.7367** | 0.2546 | 10.99 | 19.51 / 0.736 / 0.248 | 复现成功（−0.08 dB） |
| 官方权重 baseline（SICE） | 21.3393 | 0.8434 | 0.2150 | 7.83 | 21.32 / 0.840 / 0.216 / 7.835 | 数字全对上 |

训练环境：AMD RX 7650 GRE（gfx1102）/ ROCm，400 epoch ≈ 64 分钟。
指标口径与官方 `measure.py` 完全一致（LOL 15 对，SICE 50 序列）。

**DeltaE 是本仓库新补的**：论文 Table 1 有这一列但官方代码没实现。手写 CIEDE2000，用 Sharma et al. (2005) 全部 34 组标准测试向量验证，34/34 通过（最大绝对误差 4.95e-05）。

---

## 3. 消融结果

| 配置 | 实现方式 | PSNR | SSIM | LPIPS | 论文 | 结论 |
|---|---|---|---|---|---|---|
| selftrain | 完整模型自训 400ep | 19.4338 | 0.7367 | 0.2546 | 19.51/0.736 | 基线 |
| **no_c** | 去掉 `C_loss` | **17.7423** | 0.5733 | 0.3756 | Setting A 17.70/0.567 | 与论文一致 |
| no_tv | 只去掉 `TV(L)` | 15.6017 | 0.6962 | 0.2957 | Setting C 14.69/0.684 | 口径不同（论文同时删两项） |
| **no_pnet** | 去掉投影分支，`i = I` | **19.2965** | 0.7231 | 0.2964 | Setting B 19.50/0.724 | 最接近论文口径 |
| no_p | 字面只删 `L_P`，保留自由 P-Net | 6.6841 | 0.0846 | 1.0196 | Setting B 19.50/0.724 | **结构性塌缩** |

---

## 4. 核心发现：删掉 `L_P` 为什么必然塌缩

P-Net 输出的投影图 `X` **只被 `L_P` 约束**，其余三项损失的目标全都是 `X`。删掉 `L_P` 后 `X` 成为自由变量，四步连锁：

```
① X 失去锚定           →  X → 0
② div 项 MSE(R, X/L.detach()) 把 R 拽向 0（L≈0.08，X/L 放大 12 倍）
③ rec 项 MSE(L·R, X) 自动满足（0 ≈ 0）
④ C_loss = MSE(R1, R2) 自动满足（两个 R 都是 0）
```

唯一不缩的是 `L`（有自己的锚 `max_rgb` + `TV`），留在 ≈0.084。最终 `I = L^0.14 · R → 0`，全黑。

**逐 epoch 验证**：ep20 = 7.19，ep40 = 6.86，**ep60 起固定 6.3798 / 0.0185 / 1.0196 再不动**。R 被压到 0 后训练完全失去梯度信号。这不是训练不足，是目标函数层面的退化解。

**论文的缺口**：§3.3 只讨论了 `i = I` 这个反方向平凡解，没有讨论 `i = 0`。而 `i = 0` 才是删掉 `L_P` 后真正发生的那个。官方仓库没有任何 `--ablate` 开关，7 条 Issues 无一条涉及 Setting B——**Table 2 的 Setting B 无法从公开代码直接验证**。

---

## 5. 对 Setting B 的三点假设

1. **H1（已被实验支持）**：论文 Setting B 实际是「去掉投影分支、直接用原图作为 `i`」（`i = I`），而非「保留 P-Net 但不给 `L_P`」。这样 Eq.(8) 的重建目标锚定原图，不存在零平凡解。`no_pnet` 50ep 即达 19.30/0.723。
2. **H2**：Setting B 可能冻结/去掉 P-Net 参数，或用预训练权重热启动；论文未写明。
3. **H3**：`no_p`（字面只删 `L_P`）是论文未报告的实现方式，产生论文未提及的退化解，**不能当作 Setting B 的复现**。

---

## 6. 相对原仓库的改动（为什么改）

> 逐行 diff 见 GitHub compare 页。这里只写动机。

### 6.1 为了做消融，必须加开关

原仓库没有消融能力，只能跑完整模型。加了两层开关：

- **`utils.py`**：`R_loss()` 新增 `use_tv` / `use_l0`。原本 `loss2 = MSE(L1, max_rgb1) + tv_loss(L1)` 写死，无法单独去掉其中一项。
- **`main.py`**：`--ablate {none,no_p,no_c,no_tv,no_prior,no_pnet}`。其中 `no_prior` 对应论文 Setting C（同时删 `L0` 和 `TV`），`no_pnet` 对应我们推断的 Setting B。

### 6.2 为了评估，必须修原仓库的两个 bug

- **`measure.py`**：`name = item.split('/')[-1]` 在 Windows 下拿不到文件名（`glob` 返回反斜杠路径），改为 `os.path.basename(item)`。不修的话指标计算直接崩。
- **`eval.py`**：`os.mkdir(output_folder + 'L/')` 在目录已存在时抛 `FileExistsError`，重跑必崩。改为 `os.makedirs(..., exist_ok=True)`。

### 6.3 为了跑通，必须做 ROCm 适配

- GPU 编号 `'3'` → `'0'`（`eval.py` / `measure.py`，原作者是多卡机器）。
- `eval.py` 的 `I = torch.pow(L, 0.2) * R` 硬编码，加 `--gamma` 参数（LOL 用 0.14，SICE 用 0.2）。
- 四个脚本开头统一注入环境变量：`MIOPEN_USER_DB_PATH` / `MIOPEN_CUSTOM_CACHE_DIR` / `MIOPEN_FIND_MODE` / `TORCH_HOME` / `TEMP`+`TMP`。
  - **`TEMP` 那两条是硬需求**：用户 Temp 目录里的 OneDrive 重解析点会让 HIP 在 `amdhip64_7.dll` 内以 `0xC0000005` 原生崩溃，必须在 `import torch` 之前重定向。

### 6.4 工程健壮性（C 类，防无效训练）

这 6 项是塌缩事故的教训——`no_p` 白跑了约 6 小时才发现。

| 项 | 问题 | 改法 |
|---|---|---|
| C1 | 塌缩无检测 | `_check_collapse()` 每 20 iter 查 `R.mean<0.05` 或 `X.mean<0.02`，告警；`--abort_on_collapse` 可中止 |
| C2 | `--start_iter` 只改编号不加载权重 | `--start_iter>1` 或 `--resume` 真的 `load_state_dict`，找不到检查点直接报错 |
| C3 | checkpoint 只存 model | 额外写 `train_state_epoch_{N}.pt`（model+optimizer+scheduler+epoch）；`epoch_*.pth` 保持纯 state_dict 以兼容旧脚本 |
| C4 | 无 `__main__` 保护 | 顶层代码收进 `main()`，`import main` 不再启动训练（Windows 多进程前提） |
| C5 | 固定随机性 | 加 `--deterministic`；默认保持原速度 |
| C6 | CSV 缺 epoch 列 | `metrics.csv` 增 `epoch` 列，含幂等迁移 + `.bak` 备份 |

**C1 阈值为什么是 0.05 而不是 0.01**：实测 `no_p` 在 ep20 时 `R.mean≈0.065`（PSNR 7.19），用 0.01 要等到 ep60 才触发，晚 40 个 epoch。同时要避开误杀——`no_pnet` 正常配置 `R.mean≈0.99` 但 `std≈0.002`（残差近常数，不是塌缩），所以只用 `R.mean` 判断。

### 6.5 新增的辅助脚本

| 脚本 | 用途 |
|---|---|
| `run_experiments.py` | 批量跑 eval + 指标 + 写 CSV，支持 LOL/SICE，一条命令出表 |
| `measure_deltae.py` | 手写 CIEDE2000（`colour` / `skimage` 都没装，不想引新依赖） |
| `eval_trend.py` | 全检查点批量评估 + 画 PSNR/SSIM/LPIPS 趋势图 |
| `make_compare.py` | 生成 8 格定性对比图 + 消融柱状图 |
| `check_dataset.py` | 数据集结构校验（对照三个硬编码路径要求逐项检查） |
| `run_ablations.py` | 并行跑三个消融，各自独立显存 |
| `wait_and_eval.py` | 等主训练完成后自动评估 |
| `bench_train.py` | 训练耗时估算 |

---

## 7. 快速开始

```bash
# 1) 数据集放到 .dataset/PairLIE-testing-dataset/ 和 .dataset/PairLIE-training-dataset/
#    结构要求见 check_dataset.py 的 docstring，或先跑：
python check_dataset.py

# 2) 复现验证（用官方权重）
python run_experiments.py --config baseline --dataset LOL
python run_experiments.py --config baseline --dataset SICE

# 3) 从头训练
python main.py --nEpochs 400 --snapshots 20

# 4) 消融（以 no_pnet 为例）
python main.py --ablate no_pnet --nEpochs 400 --exp_name no_pnet
python run_experiments.py --config no_pnet

# 5) 看已有结果
python run_experiments.py --report

# 6) DeltaE
python measure_deltae.py

# 7) 趋势图 / 对比图
python eval_trend.py
python make_compare.py
```

---

## 8. 环境

| 项 | 值 |
|---|---|
| GPU | AMD Radeon RX 7650 GRE（gfx1102, RDNA3, 7.98 GB） |
| PyTorch | `2.14.0+rocm10.2.0` |
| Python | 3.11.9 |
| 训练耗时 | 9.6–12.6 s/epoch，400 epoch ≈ 64 分钟 |

**注意**：系统级 ROCm 7.1（`C:\Program Files\AMD\ROCm\7.1`）会干扰 pip 包自带的 rocm-sdk，需要清掉 `HIP_PATH`。

---

## 9. 仓库内容

| 路径 | 说明 |
|---|---|
| `main.py` / `eval.py` / `measure.py` / `utils.py` | 改过的核心文件 |
| `net/net.py` / `data.py` / `dataset.py` | **未改动**，与官方完全一致 |
| `run_experiments.py` 等 8 个脚本 | 新增 |
| `results/metrics.csv` | 全部 17 次测量原始记录（含 epoch 列） |
| `results/deltae.csv` | DeltaE 结果 |
| `results/epoch_trend.{csv,png}` | 自训逐 epoch 趋势 |
| `results/compare_grid.png` | 8 格定性对比 |
| `results/ablation_bars.png` | 三指标柱状图 + 论文参考线 |
| `交接文档.md` | 环境搭建全过程与踩坑记录 |
| `成果总结.md` | 复现与消融的完整结论 |
| `遇到的困难.md` | 塌缩机理与论文核查记录 |
| `优化备忘录.md` | 后续可做的优化项（A 类涨点 / B 类提速） |

**未上传**：`.dataset/`（199 MB）、`.venv/`、`results/{各配置}/` 出图目录（87 MB）、中间检查点。权重只保留 `weights/PairLIE.pth` 与最终配置的 `epoch_400.pth`。

---

## 10. 引用

```bibtex
@inproceedings{fu2023learning,
  title={Learning a Simple Low-Light Image Enhancer From Paired Low-Light Instances},
  author={Fu, Zhenqi and Yang, Yan and Tu, Xiaotong and Huang, Yue and Ding, Xinghao and Ma, Kai-Kuang},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={22252--22261},
  year={2023}
}
```
