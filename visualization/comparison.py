# -*- coding: utf-8 -*-
import torch
import matplotlib.pyplot as plt
from src.unet import UNet
from src.diffusion import Diffusion
from src.sampling import DDPMSampler, DDIMSampler

# 设备配置 - using CPU to avoid OOM
device = torch.device('cpu')

# 加载模型
model = UNet().to(device)
checkpoint = torch.load('checkpoints/checkpoint_epoch_5.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 初始化扩散过程和采样器
diffusion = Diffusion(timesteps=1000)
ddpm_sampler = DDPMSampler(model, diffusion)
ddim_sampler = DDIMSampler(model, diffusion)

# 生成DDPM和DDIM图像 - reduced batch size to avoid OOM
device_str = str(device).split(':')[0]  # Get device type ('cuda' or 'cpu')
ddpm_images = []
for _ in range(4):
    ddpm_images.append(ddpm_sampler.sample(1, image_size=28, device=device_str))
ddpm_images = torch.cat(ddpm_images, dim=0)

ddim_images = []
for _ in range(4):
    ddim_images.append(ddim_sampler.sample(1, image_size=28, steps=50, device=device_str))
ddim_images = torch.cat(ddim_images, dim=0)

# 可视化比较
fig, axes = plt.subplots(2, 4, figsize=(12, 6))

# 设置标题
axes[0, 1].set_title('DDPM采样结果', fontsize=14)
axes[1, 1].set_title('DDIM采样结果 (50步)', fontsize=14)

# 显示DDPM结果
for i in range(4):
    img = ddpm_images[i].squeeze().cpu().detach().numpy()
    axes[0, i].imshow(img, cmap='gray')
    axes[0, i].axis('off')

# 显示DDIM结果
for i in range(4):
    img = ddim_images[i].squeeze().cpu().detach().numpy()
    axes[1, i].imshow(img, cmap='gray')
    axes[1, i].axis('off')

# 添加整体标题
plt.suptitle('DDPM vs DDIM 采样结果比较', fontsize=16)
plt.tight_layout()
plt.savefig('ddpm_vs_ddim.png', bbox_inches='tight')
plt.close()
print("DDPM与DDIM结果对比图已保存为 ddpm_vs_ddim.png")
