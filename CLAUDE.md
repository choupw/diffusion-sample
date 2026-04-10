# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

基于 PyTorch 的 DDPM/DDIM **条件扩散模型**，使用 MNIST 数据集（28x28 灰度图）。支持指定数字（0-9）生成图片，采用 Classifier-Free Guidance (CFG) 提升条件生成质量。项目所有文档、注释和 docstring 均使用**简体中文**。

## 依赖

PyTorch、torchvision、numpy、matplotlib。项目无 `requirements.txt`，依赖通过 Docker 镜像提供（`hub.hobot.cc/aitools/ai_toolchain_ubuntu_22_j6_gpu:v3.8.0_rc5`，需内网访问）。

## 常用命令

### 训练
```bash
python scripts/train.py                          # 默认: 5 epochs, lr=1e-3, batch=64
python scripts/train.py --epochs 10 --device cuda --checkpoint_path checkpoints
```
训练时自动使用 MNIST 标签，10% 概率随机丢弃标签（CFG 训练策略）。

### 推理（条件生成）
```bash
# 指定生成数字 7（DDPM）
python scripts/inference.py --method ddpm --checkpoint_path checkpoints/checkpoint_epoch_5.pt --digit 7 --num_samples 10 --output_dir generated_samples/digit_7

# 指定生成数字 3（DDIM，更快）
python scripts/inference.py --method ddim --checkpoint_path checkpoints/checkpoint_epoch_5.pt --digit 3 --num_samples 10 --output_dir generated_samples/digit_3

# 无条件生成（随机数字）
python scripts/inference.py --method ddpm --checkpoint_path checkpoints/checkpoint_epoch_5.pt --num_samples 10 --output_dir generated_samples/random

# 调整 CFG 强度（默认 3.0，建议 1.0-5.0）
python scripts/inference.py --method ddpm --checkpoint_path checkpoints/checkpoint_epoch_5.pt --digit 5 --cfg_scale 5.0 --num_samples 10 --output_dir generated_samples/
```
推理输出为 PNG 图片。

### 可视化
```bash
python visualization/diffusion_process.py     # 前向扩散过程（无需模型）
python visualization/reverse_process.py       # 反向生成过程（需要 test_results/checkpoints/checkpoint_epoch_1.pt）
python visualization/comparison.py            # DDPM vs DDIM 对比
python visualization/sampling_steps.py        # 逐步采样（需要 models/diffusion_model.pth）
```

### Docker 测试流水线
```bash
./scripts/run_tests.sh                        # 完整流水线: 训练 -> DDPM推理 -> DDIM推理 -> 可视化 -> 报告
./scripts/validate_artifacts.sh               # 验证生成的 checkpoints/图片/日志
./scripts/cleanup_tests.sh --all -y           # 清理 test_results/
```

### 文档站点
```bash
mkdocs serve    # 本地开发服务器
mkdocs build    # 构建静态站点
```

## 架构

```
src/
  unet.py             UNet 噪声预测网络（编码器-瓶颈层-解码器 + 跳跃连接 + 类别嵌入）
  diffusion_model.py  DiffusionModel: 前向加噪 q(x_t|x_0) + 反向去噪 reverse_step p(x_{t-1}|x_t)
  diffusion.py        DiffusionModel 的别名（向后兼容）
  sampling.py         DDPMSampler（T=1000步）和 DDIMSampler（可配置，默认50步），支持 CFG

scripts/
  train.py            训练循环，MSE 损失，使用标签 + CFG dropout
  inference.py        推理 CLI，支持 --digit 条件生成和 --cfg_scale

visualization/        前向/反向/对比可视化绘图脚本
```

**条件生成机制:** UNet 包含 `nn.Embedding(11, 256)` 类别嵌入层（0-9 为数字类别，10 为无条件标签）。类别嵌入与时间嵌入相加后注入瓶颈层（enc3）。

**CFG 工作原理:** 训练时 10% 概率将标签替换为无条件标签（索引 10）。推理时同时预测有条件和无条件噪声，通过 `eps = eps_uncond + scale * (eps_cond - eps_uncond)` 混合。

**Checkpoint 格式:** `.pt` 文件，包含 `{epoch, model_state_dict, optimizer_state_dict, loss}`。

## 约定

- 图像尺寸全局固定为 28x28（MNIST）。
- 线性 beta 调度：beta_start=0.0001, beta_end=0.02, T=1000。
- 测试结果输出至 `test_results/{checkpoints,logs,outputs,reports}/`。
- 推理输出为 PNG 图片（归一化自 [-1,1]）。
