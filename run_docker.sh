#!/bin/bash

# 检查NVIDIA GPU是否可用
if command -v nvidia-smi &> /dev/null; then
    GPU_FLAG="--gpus all"
else
    GPU_FLAG=""
    echo "警告: 未检测到NVIDIA GPU. 将在CPU模式下运行."
fi

# 运行Docker容器
cmd="$@"
docker run -it --rm \
  $GPU_FLAG \
  -v $(pwd):/workspace/diffusion_sample \
  -w /workspace/diffusion_sample \
  hub.hobot.cc/aitools/ai_toolchain_ubuntu_22_j6_gpu:v3.8.0_rc5 \
  /bin/bash -c "$cmd"
