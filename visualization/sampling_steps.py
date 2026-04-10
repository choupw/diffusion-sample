import torch
from src.unet import UNet
from src.diffusion import Diffusion
from src.sampling import DDPMSampler, DDIMSampler
import matplotlib.pyplot as plt
import os

# 创建保存图像的目录
os.makedirs("sampling_steps", exist_ok=True)

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 加载模型
model = UNet().to(device)
model.load_state_dict(torch.load('models/diffusion_model.pth'))
model.eval()

# 初始化扩散过程和采样器
diffusion = Diffusion(timesteps=1000)
ddpm_sampler = DDPMSampler(model, diffusion)
ddim_sampler = DDIMSampler(model, diffusion)

# 生成一个图像并记录中间步骤
def record_sampling_steps(sampler, method, num_steps=10):
    # 从噪声开始
    x = torch.randn((1, 1, 28, 28), device=device)
    
    # 记录初始噪声
    steps = [x.squeeze().cpu().detach().numpy()]
    
    # 逐步去噪
    if method == 'ddpm':
        for t in range(diffusion.timesteps-1, -1, -diffusion.timesteps//num_steps):
            # 预测噪声
            predicted_noise = model(x, torch.tensor([t], device=device))
            
            # 计算当前alpha和beta
            alpha = diffusion.alphas[t]
            alpha_bar = diffusion.alpha_bars[t]
            
            # 计算重参数化后的均值
            mean = (x - (1 - alpha) / torch.sqrt(1 - alpha_bar) * predicted_noise) / torch.sqrt(alpha)
            
            # 如果不是最后一步，添加噪声
            if t > 0:
                noise = torch.randn_like(x)
                x = mean + torch.sqrt(diffusion.betas[t]) * noise
            else:
                x = mean
            
            steps.append(x.squeeze().cpu().detach().numpy())
    
    elif method == 'ddim':
        step_interval = diffusion.timesteps // num_steps
        timesteps = torch.arange(diffusion.timesteps-1, -1, -step_interval, device=device)
        
        for t in timesteps:
            # 预测噪声
            predicted_noise = model(x, t)
            
            # 计算当前alpha和累积alpha
            alpha_bar_t = diffusion.alpha_bars[t]
            if t > 0:
                alpha_bar_prev = diffusion.alpha_bars[t - step_interval]
            else:
                alpha_bar_prev = 1.0
            
            # 计算预测的原始图像
            pred_x0 = (x - torch.sqrt(1 - alpha_bar_t) * predicted_noise) / torch.sqrt(alpha_bar_t)
            
            # 计算方向
            direction = torch.sqrt(1 - alpha_bar_prev) * predicted_noise
            
            # 更新x
            x = torch.sqrt(alpha_bar_prev) * pred_x0 + direction
            
            steps.append(x.squeeze().cpu().detach().numpy())
    
    return steps

# 记录DDPM和DDIM的采样步骤
ddpm_steps = record_sampling_steps(ddpm_sampler, 'ddpm')
ddim_steps = record_sampling_steps(ddim_sampler, 'ddim', num_steps=10)

# 可视化并保存步骤图像
def save_steps(steps, method):
    fig, axes = plt.subplots(1, len(steps), figsize=(20, 2))
    for i, img in enumerate(steps):
        axes[i].imshow(img, cmap='gray')
        axes[i].axis('off')
        axes[i].set_title(f'Step {i}')
    plt.savefig(f'sampling_steps/{method}_steps.png', bbox_inches='tight')
    plt.close()

save_steps(ddpm_steps, 'ddpm')
save_steps(ddim_steps, 'ddim')
print("采样步骤可视化已保存到 sampling_steps/ 目录")
