# Docker 测试环境设置指南

## 系统要求

### 最低要求
- **操作系统**: Linux (Ubuntu 20.04+ 推荐)
- **Docker**: 版本 20.10 或更高
- **磁盘空间**: 至少 5GB 可用空间
- **内存**: 至少 4GB RAM
- **CPU**: 2 核或更多

### 推荐配置
- **操作系统**: Ubuntu 22.04 LTS
- **Docker**: 最新稳定版
- **磁盘空间**: 20GB 或更多（用于模型检查点和数据集缓存）
- **内存**: 8GB 或更多
- **CPU**: 4 核或更多
- **GPU**: NVIDIA GPU (可选，用于加速训练和推理)

## Docker 安装

### Ubuntu/Debian 系统

```bash
# 更新包索引
sudo apt-get update

# 安装必要的包
sudo apt-get install -y ca-certificates curl gnupg lsb-release

# 添加 Docker 官方 GPG 密钥
sudo mkdir -p /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg

# 设置 Docker 仓库
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu $(lsb_release -cs) stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

# 安装 Docker Engine
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
```

### 非 root 用户运行

```bash
# 将用户添加到 docker 组
sudo usermod -aG docker $USER

# 重新登录或运行
newgrp docker
```

### Docker 镜像访问配置

#### 私有镜像访问

由于使用的是内网镜像仓库，需要配置身份验证：

```bash
# 登录到私有 Docker 仓库
docker login hub.hobot.cc

# 输入用户名和密码
# Username: [你的用户名]
# Password: [你的密码]
```

**重要**: 这是私有镜像仓库，需要有效的凭据才能拉取镜像。

#### 镜像拉取

```bash
# 拉取测试所需的 Docker 镜像
docker pull hub.hobot.cc/aitools/ai_toolchain_ubuntu_22_j6_gpu:v3.8.0_rc5
```

## GPU 支持 (可选)

### NVIDIA GPU 驱动

```bash
# 安装 NVIDIA 驱动
sudo apt-get update
sudo apt-get install -y nvidia-driver-535

# 重启系统
sudo reboot
```

### NVIDIA Container Toolkit

```bash
# 配置 NVIDIA 仓库
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list

# 安装 nvidia-container-toolkit
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# 重启 Docker
sudo systemctl restart docker
```

### 验证 GPU 支持

```bash
# 检查 GPU
nvidia-smi

# 测试 Docker GPU 访问
docker run --rm --gpus all nvidia/cuda:11.0.3-base-ubuntu20.04 nvidia-smi
```

## 网络配置

### 数据集下载

训练需要下载 MNIST 数据集，确保网络连接正常：

```bash
# 测试网络连接
ping -c 3 github.com

# 测试数据集下载（在 Python 环境中）
python3 -c "import requests; print(requests.get('https://github.com').status_code)"
```

### 防火墙设置

如果使用防火墙，确保 Docker 可以访问网络：

```bash
# UFW 防火墙示例
sudo ufw allow from 172.17.0.0/16  # Docker 网段
sudo ufw reload
```

## 磁盘空间检查

```bash
# 检查可用磁盘空间
df -h

# 清理旧的 Docker 实例（如需要）
docker system prune -a
```

## 验证安装

运行以下命令验证所有组件已经正确安装：

```bash
#!/bin/bash
# 验证 Docker 环境

echo "Docker 版本:"
docker --version

echo ""
echo "Docker 运行测试:"
docker run --rm hello-world

echo ""
echo "检查 GPU (如果有):"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --short
    echo ""
    echo "Docker GPU 访问测试:"
    docker run --rm --gpus all nvidia/cuda:11.0.3-base-ubuntu20.04 nvidia-smi --short
else
    echo "NVIDIA GPU 不可用（将使用 CPU 模式）"
fi

echo ""
echo "验证镜像可用性:"
docker images | grep ai_toolchain_ubuntu_22_j6_gpu || echo "镜像未下载，运行: docker pull hub.hobot.cc/aitools/ai_toolchain_ubuntu_22_j6_gpu:v3.8.0_rc5"
```

## 故障排除

### 问题 1: Docker 命令需要 sudo

**解决方案**:
```bash
sudo usermod -aG docker $USER
newgrp docker
```

### 问题 2: 无法拉取私有镜像

**原因**: 身份验证失败或网络问题

**解决方案**:
1. 检查登录凭据: `docker logout hub.hobot.cc && docker login hub.hobot.cc`
2. 验证网络连接到镜像仓库
3. 联系管理员获取正确的凭据

### 问题 3: GPU 不可用

**原因**: NVIDIA 驱动或 nvidia-container-toolkit 未安装

**解决方案**:
1. 检查 `nvidia-smi` 是否工作
2. 重新安装 nvidia-container-toolkit
3. 重启 Docker 服务

### 问题 4: 磁盘空间不足

**解决方案**:
```bash
# 清理 Docker 缓存
docker system prune -a --volumes

# 清理旧的测试结果
rm -rf test_results/
```

### 问题 5: 权限错误

**原因**: 当前用户没有访问 Docker 的权限

**解决方案**:
```bash
# 确保用户在 docker 组中
groups $USER | grep docker

# 如果不在，添加到组
sudo usermod -aG docker $USER

# 重新登录
newgrp docker
```

## 下一步

Docker 环境设置完成后，运行测试：

```bash
# 赋予执行权限
chmod +x scripts/run_tests.sh

# 运行测试
./scripts/run_tests.sh

# 或者使用 Docker 脚本运行
./run_docker.sh "python scripts/run_tests.sh"
```

## 参考资源

- [Docker 官方文档](https://docs.docker.com/)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/overview.html)
- [项目 README](../README.md)
