import torch


class Sampler:
    """
    采样器基类
    """
    def __init__(self, model, diffusion):
        self.model = model
        self.diffusion = diffusion

    def sample(self, num_images, image_size, labels=None, cfg_scale=3.0, device='cuda'):
        raise NotImplementedError


class DDPMSampler(Sampler):
    """
    DDPM采样器，支持 Classifier-Free Guidance (CFG)
    """
    def sample(self, num_images, image_size, labels=None, cfg_scale=3.0, device='cuda'):
        # 从噪声开始
        x = torch.randn((num_images, 1, image_size, image_size), device=device)

        # 准备无条件标签（用于 CFG）
        unconditional_labels = torch.full((num_images,), 10, dtype=torch.long, device=device)

        # 逐步去噪
        for t in range(self.diffusion.timesteps-1, -1, -1):
            t_tensor = torch.tensor([t], device=device)

            # 噪声预测（带 CFG）
            if labels is not None and cfg_scale > 1.0:
                noise_cond = self.model(x, t_tensor, labels)
                noise_uncond = self.model(x, t_tensor, unconditional_labels)
                predicted_noise = noise_uncond + cfg_scale * (noise_cond - noise_uncond)
            elif labels is not None:
                predicted_noise = self.model(x, t_tensor, labels)
            else:
                predicted_noise = self.model(x, t_tensor)

            # 计算当前alpha和beta
            alpha = self.diffusion.alphas[t]
            alpha_bar = self.diffusion.alpha_bars[t]

            # 计算重参数化后的均值
            mean = (x - (1 - alpha) / torch.sqrt(1 - alpha_bar) * predicted_noise) / torch.sqrt(alpha)

            # 如果不是最后一步，添加噪声
            if t > 0:
                noise = torch.randn_like(x)
                x = mean + torch.sqrt(self.diffusion.betas[t]) * noise
            else:
                x = mean

        return x


class DDIMSampler(Sampler):
    """
    DDIM采样器 (更快采样)，支持 Classifier-Free Guidance (CFG)
    """
    def sample(self, num_images, image_size, labels=None, cfg_scale=3.0, steps=50, device='cuda'):
        # 从噪声开始
        x = torch.randn((num_images, 1, image_size, image_size), device=device)

        # 准备无条件标签（用于 CFG）
        unconditional_labels = torch.full((num_images,), 10, dtype=torch.long, device=device)

        # 计算步长间隔
        step_interval = self.diffusion.timesteps // steps
        timesteps = torch.arange(self.diffusion.timesteps-1, -1, -step_interval, device=device)

        for t in timesteps:
            # 噪声预测（带 CFG）
            if labels is not None and cfg_scale > 1.0:
                noise_cond = self.model(x, t, labels)
                noise_uncond = self.model(x, t, unconditional_labels)
                predicted_noise = noise_uncond + cfg_scale * (noise_cond - noise_uncond)
            elif labels is not None:
                predicted_noise = self.model(x, t, labels)
            else:
                predicted_noise = self.model(x, t)

            # 计算当前alpha和累积alpha
            alpha_bar_t = self.diffusion.alpha_bars[t]
            if t > 0:
                alpha_bar_prev = self.diffusion.alpha_bars[t - step_interval]
            else:
                alpha_bar_prev = 1.0

            # 计算预测的原始图像
            pred_x0 = (x - torch.sqrt(1 - alpha_bar_t) * predicted_noise) / torch.sqrt(alpha_bar_t)

            # 计算方向
            direction = torch.sqrt(1 - alpha_bar_prev) * predicted_noise

            # 更新x
            x = torch.sqrt(alpha_bar_prev) * pred_x0 + direction

        return x
