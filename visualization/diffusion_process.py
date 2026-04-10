# -*- coding: utf-8 -*-
import numpy as np
import torch
import matplotlib.pyplot as plt
from src.diffusion_model import DiffusionModel

# Initialize diffusion model
model = DiffusionModel(timesteps=1000)

# Generate a sample image (simple gradient)
img = np.zeros((28, 28))
for i in range(28):
    img[i, :] = i / 27.0

# Convert to tensor
img_tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

# Visualize diffusion process
plt.figure(figsize=(15, 5))

# Plot original image
plt.subplot(1, 6, 1)
plt.imshow(img, cmap='gray', vmin=0, vmax=1)
plt.title('Original')
plt.axis('off')

# Plot diffusion at different timesteps
for i, t in enumerate([1, 200, 400, 600, 999]):
    noisy_img, _ = model.forward(img_tensor, torch.tensor([t]))
    plt.subplot(1, 6, i+2)
    plt.imshow(noisy_img.numpy().squeeze(), cmap='gray', vmin=0, vmax=1)
    plt.title(f't={t}')
    plt.axis('off')

plt.tight_layout()
plt.savefig('diffusion_process.png')
print("Diffusion process visualization saved to diffusion_process.png")
