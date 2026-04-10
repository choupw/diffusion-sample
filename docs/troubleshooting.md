# Docker 测试故障排除指南

## 目录

1. [Docker 环境问题](#docker-环境问题)
2. [训练问题](#训练问题)
3. [推理问题](#推理问题)
4. [可视化问题](#可视化问题)
5. [验证问题](#验证问题)
6. [性能问题](#性能问题)
7. [网络问题](#网络问题)

---

## Docker 环境问题

### 问题 1：Docker 命令需要 sudo 权限

**症状：**
```bash
$ docker ps
permission denied while trying to connect to the Docker daemon socket
```

**原因：** 当前用户不在 `docker` 组中

**解决方案：**
```bash
# 将用户添加到 docker 组
sudo usermod -aG docker $USER

# 重新登录或运行
newgrp docker

# 验证
groups $USER | grep docker
```

---

### 问题 2：无法拉取私有镜像

**症状：**
```bash
Error response from daemon: pull access denied for hub.hobot.cc/...
```

**原因：** 未登录到私有镜像仓库

**解决方案：**
```bash
# 登录到仓库
docker login hub.hobot.cc

# 如果有凭据文件
cat ~/.docker/config.json
```

**如果仍然失败：**
1. 检查网络连接：`ping hub.hobot.cc`
2. 验证凭据是否正确
3. 联系管理员获取访问权限

---

### 问题 3：Docker 容器无法访问 GPU

**症状：**
```bash
nvidia-smi: command not found
```

**原因：** NVIDIA 驱动或 nvidia-container-toolkit 未正确安装

**解决方案：**

1. 检查 NVIDIA 驱动：
```bash
nvidia-smi
```

2. 检查 nvidia-container-toolkit：
```bash
docker run --rm --gpus all nvidia/cuda:11.0.3-base-ubuntu20.04 nvidia-smi
```

3. 如果失败，重新安装：
```bash
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

---

### 问题 4：容器启动失败

**症状：**
```bash
docker: Error response from daemon:OCI runtime create failed
```

**常见原因：**

1. **磁盘空间不足**
```bash
df -h
docker system prune -a --volumes
```

2. **内存不足**
```bash
free -h
# 关闭其他程序或增加 swap
```

3. **端口冲突**
```bash
# 检查端口使用
sudo ss -tulnp | grep 8080
```

---

## 训练问题

### 问题 5：训练无法启动

**症状：**
```bash
python: can't open file 'scripts/train.py': [Errno 2] No such file or directory
```

**解决方案：**
```bash
# 检查文件是否存在
ls -lh scripts/train.py

# 检查文件权限
chmod +x scripts/train.py
```

---

### 问题 6：训练过程中断

**症状：**
- 训练在某个 epoch 后停止
- 日志显示错误或异常

**诊断：**
```bash
# 查看训练日志
cat test_results/logs/training.log

# 检查错误
grep -i "error\|exception" test_results/logs/training.log | tail -n 20
```

**常见原因和解决方案：**

1. **OOM (Out of Memory)**
   - 日志显示：`CUDA out of memory`
   - 解决方案：减小 batch size 减少模型参数
   ```bash
   # 编辑 test_config.conf
   TRAINING_BATCH_SIZE=64  # 从 128 减到 64
   ```

2. **数据集下载失败**
   - 日志显示：`DownloadError`, `ConnectionError`
   - 解决方案：检查网络连接或手动下载数据集

3. **检查点保存失败**
   - 日志显示：`Permission denied` 写入检查点目录
   - 解决方案：
   ```bash
   chmod 755 test_results/checkpoints
   ```

---

### 问题 7：训练无限期挂起

**症状：**
- 训练进度停滞不前
- CPU 使用率低

**诊断：**
```bash
# 检查进程
top | grep python

# 检查 Docker 容器状态
docker ps
```

**解决方案：**
1. 增加超时时间：`TRAINING_TIMEOUT=7200`
2. 检查是否是死锁（需要代码审查）
3. 重启测试

---

## 推理问题

### 问题 8：推理跳过（提示缺少检查点）

**症状：**
```bash
⚠ 训练检查点不存在，跳过推理
```

**解决方案：**
```bash
# 检查检查点目录
ls -lh test_results/checkpoints/

# 如果为空，重新运行训练
./scripts/run_tests.sh
```

---

### 问题 9：推理生成的图像为空

**症状：**
- 推理完成但图像全黑或全白
- 图像大小异常

**诊断：**
```bash
# 检查输出文件
ls -lh test_results/outputs/

# 尝试打开图像文件
file test_results/outputs/*.png
```

**可能原因：**
1. 模型检查点损坏 → 重新训练
2. 推理参数错误 → 检查 `INFERENCE_SAMPLES` 配置
3. CUDA 错误 → 降级到 CPU 模式

---

### 问题 10：DDIM 和 DDPM 生成相同结果

**症状：**
- 两种方法生成的图像完全相同

**解决方案：**
```bash
# 检查随机种子设置
# 确保每次推理使用不同的种子

# 编辑 inference.py 或测试脚本
# 添加或修改随机种子
import torch
torch.manual_seed(不同数值)
```

---

## 可视化问题

### 问题 11：可视化脚本找不到数据

**症状：**
```bash
⚠ 推理输出不存在，跳过可视化
```

**解决方案：**
```bash
# 检查推理输出
ls -lh test_results/outputs/

# 如果为空，运行推理
# 需要先完成训练和推理
```

---

### 问题 12：可视化图表显示异常

**症状：**
- 图表标签乱码
- 图表格式错误
- 图表内容缺失

**解决方案：**
```bash
# 检查 matplotlib 配置
# 在 Docker 容器中安装中文字体
docker run --rm ...
apt-get update && apt-get install -y fonts-wqy-zenhei
```

---

### 问题 13：某些可视化脚本失败

**症状：**
- `comparison.py` 失败但其他脚本成功
- 错误提示缺少依赖

**解决方案：**
```bash
# 检查日志
cat test_results/logs/comparison.log

# 确保所有可视化脚本可用
ls -lh visualization/

# 如果缺少脚本，从源代码检出
git checkout visualization/
```

---

## 验证问题

### 问题 14：验证报告显示大量错误

**症状：**
```bash
错误: 15
警告: 3
通过: 2
```

**解决方案：**

1. **检查日志中的严重错误**
```bash
grep "ERROR" test_results/logs/*.log
```

2. **检查产物完整性**
```bash
ls -lh test_results/checkpoints/
ls -lh test_results/outputs/
```

3. **重新运行验证**
```bash
./scripts/validate_artifacts.sh
```

---

### 问题 15：验证无法读取文件

**症状：**
```bash
✗ 图像文件过小: test_results/outputs/sample_0.png (0 bytes)
```

**原因：** 文件写入失败或生成过程中断

**解决方案：**
```bash
# 删除空文件并重新运行测试
find test_results/outputs/ -size 0 -delete

# 重新运行测试
./scripts/run_tests.sh
```

---

## 性能问题

### 问题 16：训练速度极慢

**症状：**
- 每个 epoch 需要数十分钟
- 总训练时间超过预期

**诊断：**
```bash
# 检查 GPU 利用率
nvidia-smi -l 1

# 检查 CPU 使用
top
```

**优化建议：**

1. **使用 GPU 加速**
   - 确保 GPU 可用
   - 检查 `nvidia-smi` 中 GPU 使用率

2. **增大 batch size**
```bash
# 编辑 test_config.conf
TRAINING_BATCH_SIZE=256  # 增大批次
```

3. **减少验证频率**
```bash
# 编辑训练脚本
# 减少 validation_steps
```

4. **使用混合精度训练**
```bash
# 支持 FP16 训练
# 需要修改训练脚本
```

---

### 问题 17：磁盘空间快速耗尽

**症状：**
- 训练过程中磁盘空间从 50% 上升到 95%
- 系统警告磁盘空间不足

**诊断：**
```bash
# 检查磁盘使用
df -h

# 查找大文件
du -h test_results/ | sort -h
```

**解决方案：**

1. **仅保留最新的检查点**
```bash
# 删除旧的检查点
ls -t test_results/checkpoints/*.pth | tail -n +2 | xargs rm
```

2. **减少检查点保存频率**
```bash
# 编辑训练脚本
# 减少 save_frequency 参数
```

3. **清理 Docker 缓存**
```bash
docker system prune -a --volumes
```

---

## 网络问题

### 问题 18：MNIST 数据集下载失败

**症状：**
```bash
ERROR: Download failed!
Connection refused
```

**解决方案：**

1. **检查网络连接**
```bash
ping github.com
curl -I https://github.com
```

2. **使用代理**
```bash
export HTTP_PROXY=http://proxy.example.com:8080
export HTTPS_PROXY=http://proxy.example.com:8080
./scripts/run_tests.sh
```

3. **手动下载数据集**
```bash
# 下载并在本地配置数据集路径
mkdir -p data/
# 手动下载 MNIST 数据集到 data/ 目录
```

4. **使用镜像源**
```bash
# 编辑 Python 代码或配置
# 使用国内镜像下载
```

---

### 问题 19：Docker 镜像下载缓慢

**症状：**
- `docker pull` 速度极慢
- 停留在下载进度条

**解决方案：**

1. **使用镜像加速**
```bash
# 编辑 /etc/docker/daemon.json
{
  "registry-mirrors": [
    "https://mirror.aliyuncs.com",
    "https://docker.mirrors.ustc.edu.cn"
  ]
}

# 重启 Docker
sudo systemctl restart docker
```

2. **分批下载**
```bash
# 如果是网络问题，重试多次
docker pull hub.hobot.cc/aitools/ai_toolchain_ubuntu_22_j6_gpu:v3.8.0_rc5
```

---

## 通用调试技巧

### 1. 查看详细日志

```bash
# 增加日志级别
export LOG_LEVEL=DEBUG
./scripts/run_tests.sh

# 实时跟踪日志
tail -f test_results/logs/training.log
```

### 2. 进入 Docker 容器调试

```bash
# 交互式启动容器
docker run -it --rm --gpus all \
  -v $(pwd):/workspace/diffusion_sample \
  -w /workspace/diffusion_sample \
  hub.hobot.cc/aitools/ai_toolchain_ubuntu_22_j6_gpu:v3.8.0_rc5 \
  /bin/bash

# 在容器内执行命令
python scripts/train.py --epochs 1
```

### 3. 检查环境变量

```bash
# 在 Docker 容器内
echo $PYTHONPATH
echo $DATASET_ROOT
nvidia-smi
python --version
pip list
```

### 4. 检查系统和资源

```bash
# CPU、内存、磁盘
top
df -h
free -h

# Docker 资源
docker stats

# GPU 资源
nvidia-smi
```

---

## 获取更多帮助

如果以上解决方案无法解决您的问题：

1. **查看完整日志**
   - 训练日志: `test_results/logs/training.log`
   - 推理日志: `test_results/logs/inference_*.log`
   - 状态日志: `test_results/logs/status.log`

2. **查看验证报告**
   - `test_results/logs/validation_report.txt`
   - `test_results/reports/test_report.md`

3. **搜索已知问题**
   - GitHub Issues
   - 项目文档

4. **联系支持**
   - 提供以下信息：
     * Docker 版本: `docker --version`
     * OS 版本: `cat /etc/os-release`
     * 完整的错误日志
     * 配置文件内容 (`test_config.conf`)
