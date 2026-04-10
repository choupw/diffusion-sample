# 扩散模型示例项目

## 概述
本项目提供一个条件扩散模型实现，支持指定数字（0-9）生成手写数字图片。包括训练、推理和可视化功能，支持 DDPM 和 DDIM 采样方法，并使用 Classifier-Free Guidance (CFG) 提升生成质量。

## 环境配置
1. 拉取Docker镜像(内网): `docker pull hub.hobot.cc/aitools/ai_toolchain_ubuntu_22_j6_gpu:v3.8.0_rc5`
2. 创建Docker运行脚本: `chmod +x run_docker.sh`

## 数据集
使用MNIST数据集。运行训练脚本前会自动下载。

## 使用说明
### 训练
```bash
python scripts/train.py
python scripts/train.py --epochs 10 --device cuda
```

### 推理
```bash
# 指定生成数字 7（DDPM采样）
python scripts/inference.py --method ddpm --checkpoint_path checkpoints/checkpoint_epoch_5.pt --digit 7 --num_samples 10 --output_dir generated_samples/digit_7

# 指定生成数字 3（DDIM采样，更快）
python scripts/inference.py --method ddim --checkpoint_path checkpoints/checkpoint_epoch_5.pt --digit 3 --num_samples 10 --output_dir generated_samples/digit_3

# 无条件生成（随机数字）
python scripts/inference.py --method ddpm --checkpoint_path checkpoints/checkpoint_epoch_5.pt --num_samples 10 --output_dir generated_samples/random

# 调整 CFG 强度（默认 3.0，建议 1.0-5.0）
python scripts/inference.py --method ddpm --checkpoint_path checkpoints/checkpoint_epoch_5.pt --digit 5 --cfg_scale 5.0 --num_samples 10 --output_dir generated_samples/
```

### 可视化
```bash
python visualization/diffusion_process.py
python visualization/reverse_process.py
```
