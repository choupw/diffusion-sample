# -*- coding: utf-8 -*-
import os
import torch
import matplotlib.pyplot as plt
from src.diffusion_model import DiffusionModel
from src.unet import UNet

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 初始化模型
model = DiffusionModel()
unet = UNet()
model = model.to(device)
unet = unet.to(device)

# 加载预训练权重
checkpoint = torch.load('test_results/checkpoints/checkpoint_epoch_1.pt')
unet.load_state_dict(checkpoint['model_state_dict'])
unet.train(False)  # 设置为评估模式

# 生成纯噪声作为起始点
noise = torch.randn(1, 1, 28, 28).to(device)

# 创建输出目录
os.makedirs('visualization/outputs', exist_ok=True)

# 反向去噪过程可视化
timesteps = [999, 800, 600, 400, 1]
for i, t in enumerate(timesteps):
    predicted_noise = unet(noise, torch.tensor([t]).float().to(device))
    noise = model.reverse_step(noise, torch.tensor(t).to(device), predicted_noise)

    plt.figure(figsize=(5, 5))
    plt.imshow(noise.cpu().detach().numpy().squeeze(), cmap='gray', vmin=-1, vmax=1)
    plt.axis('off')
    plt.title(f'Step {t}')
    plt.savefig(f'visualization/outputs/reverse_step_{t}.png')
    plt.close()

print("反向过程可视化已保存到 visualization/outputs")
