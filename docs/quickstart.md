# Docker 测试快速入门指南

## 简介

本指南帮助您快速在 Docker 环境中测试扩散模型项目的训练、推理和可视化功能。

## 前置条件

✅ Docker 已安装并运行  
✅ Docker 镜像可访问：`hub.hobot.cc/aitools/ai_toolchain_ubuntu_22_j6_gpu:v3.8.0_rc5`  
✅ 网络连接正常（用于下载数据集）

## 快速开始

### 1. 设置执行权限

```bash
chmod +x scripts/run_tests.sh
chmod +x scripts/validate_artifacts.sh
chmod +x scripts/cleanup_tests.sh
```

### 2. 配置测试参数（可选）

编辑 `test_config.conf` 文件来自定义测试参数：

```bash
# 训练配置
TRAINING_EPOCHS=5          # 训练轮次
INFERENCE_SAMPLES=10       # 推理样本数

# 超时配置
TRAINING_TIMEOUT=3600      # 训练超时（秒）
INFERENCE_TIMEOUT=1800     # 推理超时（秒）
```

### 3. 运行测试

```bash
# 直接运行
./scripts/run_tests.sh

# 或使用 Docker 脚本运行
./run_docker.sh "./scripts/run_tests.sh"
```

### 4. 验证结果

```bash
# 运行产物验证
./scripts/validate_artifacts.sh

# 查看测试报告
cat test_results/reports/test_report.md
```

## 测试流程

测试框架按以下顺序执行：

```
验证 Docker 环境
    ↓
检查 GPU 可用性
    ↓
执行训练（5 epochs）
    ↓
执行推理（DDPM, 10个样本）
    ↓
执行推理（DDIM, 10个样本）
    ↓
执行可视化脚本
    ↓
生成测试报告
```

## 查看结果

测试完成后，查看以下目录：

```bash
# 测试报告
cat test_results/reports/test_report.md

# 训练日志
cat test_results/logs/training.log

# 推理日志
cat test_results/logs/inference_ddpm.log
cat test_results/logs/inference_ddim.log

# 生成的图像
ls -lh test_results/outputs/

# 模型检查点
ls -lh test_results/checkpoints/
```

## 清理测试结果

```bash
# 清理所有测试结果
./scripts/cleanup_tests.sh

# 仅清理日志
./scripts/cleanup_tests.sh -l

# 仅清理输出图像
./scripts/cleanup_tests.sh -o

# 预览将要删除的文件
./scripts/cleanup_tests.sh -n
```

## 常见问题

### 问题：测试失败，显示 Docker 镜像未找到

**解决方案：**
```bash
# 登录到私有仓库
docker login hub.hobot.cc

# 拉取镜像
docker pull hub.hobot.cc/aitools/ai_toolchain_ubuntu_22_j6_gpu:v3.8.0_rc5
```

### 问题：训练一直显示"下载 MNIST 数据集"

**解决方案：**
- 确保网络连接正常
- MNIST 数据集较大（~50MB），首次下载可能需要几分钟
- 如果网络慢，可以手动下载并放置到 `data/` 目录

### 问题：GPU 未被使用

**检查：**
```bash
# 检查 nvidia-smi
nvidia-smi

# 测试 Docker GPU 访问
docker run --rm --gpus all nvidia/cuda:11.0.3-base-ubuntu20.04 nvidia-smi
```

### 问题：磁盘空间不足

**解决方案：**
```bash
# 清理旧的测试结果
./scripts/cleanup_tests.sh --all -y

# 清理 Docker 缓存
docker system prune -a --volumes
```

## 自定义测试

### 修改训练轮次

```bash
# 编辑配置文件
export TRAINING_EPOCHS=10
./scripts/run_tests.sh
```

### 修改推理方法

编辑 `scripts/run_tests.sh`，修改 `test_inference` 函数的调用：

```bash
# 仅测试 DDPM
test_inference ddpm $DEFAULT_SAMPLES

# 或自定义采样步数
# 需要修改 inference.py 参数
```

## 下一步

- 📖 阅读 [Docker 设置详情](docker_setup.md)
- 🔍 查看完整测试报告了解详细信息
- 🎨 探索生成的可视化输出
- ⚙️ 自定义 `test_config.conf` 调整测试参数

## 获取帮助

如果遇到问题，请查看：

1. 📋 详细日志文件：`test_results/logs/`
2. 📊 验证报告：`test_results/logs/validation_report.txt`
3. 🔧 故障排除指南：`docs/troubleshooting.md`
