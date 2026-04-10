import torch
import torch.nn as nn

class DiffusionModel(nn.Module):
    def __init__(self, timesteps=1000):
        super().__init__()
        self.timesteps = timesteps
        self.betas = self._linear_beta_schedule(timesteps)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alpha_bars = self.alphas_cumprod  # Alias for compatibility
        
    def _linear_beta_schedule(self, timesteps):
        beta_start = 0.0001
        beta_end = 0.02
        return torch.linspace(beta_start, beta_end, timesteps)
        
    def forward(self, x, t):
        """
        Forward diffusion process: q(x_t | x_{t-1})
        """
        # Move all tensors to the same device as input
        device = x.device
        t = t.to(device)
        
        sqrt_alphas_cumprod_t = torch.sqrt(self.alphas_cumprod.to(device)[t])
        sqrt_one_minus_alphas_cumprod_t = torch.sqrt(1.0 - self.alphas_cumprod.to(device)[t])
        
        # Reshape for broadcasting
        shape = (x.shape[0],) + (1,) * (len(x.shape) - 1)
        sqrt_alphas_cumprod_t = sqrt_alphas_cumprod_t.view(*shape)
        sqrt_one_minus_alphas_cumprod_t = sqrt_one_minus_alphas_cumprod_t.view(*shape)
        
        noise = torch.randn_like(x)
        noisy_x = sqrt_alphas_cumprod_t * x + sqrt_one_minus_alphas_cumprod_t * noise
        return noisy_x, noise
        
    def reverse_step(self, x, t, predicted_noise):
        """
        Reverse diffusion step: p(x_{t-1} | x_t)
        """
        # Move all tensors to the same device as input
        device = x.device
        t = t.to(device)
        
        alpha_t = self.alphas.to(device)[t]
        alpha_t_cumprod = self.alphas_cumprod.to(device)[t]
        beta_t = self.betas.to(device)[t]
        
        # Calculate coefficients
        coeff1 = 1 / torch.sqrt(alpha_t)
        coeff2 = beta_t / torch.sqrt(1 - alpha_t_cumprod)
        
        # Reshape for broadcasting
        shape = (x.shape[0],) + (1,) * (len(x.shape) - 1)
        coeff1 = coeff1.view(*shape)
        coeff2 = coeff2.view(*shape)
        
        # Reverse diffusion step
        x_prev = coeff1 * (x - coeff2 * predicted_noise)
        
        # Add noise for t > 1
        if t > 0:
            noise = torch.randn_like(x)
            sigma_t = torch.sqrt(beta_t)
            x_prev += sigma_t * noise
            
        return x_prev