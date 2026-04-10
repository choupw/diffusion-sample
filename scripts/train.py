#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import torch
import torchvision
from torch.utils.data import DataLoader
from torch.optim import Adam
from src.unet import UNet
from src.diffusion_model import DiffusionModel
import os

# 参数解析：定义训练配置选项
# - device: 训练设备 (自动选择GPU或CPU)
# - epochs: 训练轮数
# - checkpoint_path: 模型检查点保存路径
parser = argparse.ArgumentParser(description='训练扩散模型')
parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'], help='选择训练设备')
parser.add_argument('--epochs', type=int, default=5, help='训练轮数')
parser.add_argument('--checkpoint_path', type=str, default='checkpoints', help='检查点保存路径')
args = parser.parse_args()

# 设备配置：根据参数自动检测可用设备
# 优先使用CUDA(GPU)加速训练，否则使用CPU
if args.device == 'auto':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
elif args.device == 'cuda':
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
    
print("使用设备: {}".format(device))

# 准备MNIST数据集：下载并预处理手写数字数据集
# 1. 转换为Tensor格式
# 2. 归一化到[-1, 1]范围
transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize((0.5,), (0.5,))
])

train_dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=transform, download=True)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# 创建模型和扩散过程：
# 1. UNet模型：用于预测添加的噪声
# 2. DiffusionModel：管理扩散过程
# 3. Adam优化器：更新模型参数
model = UNet().to(device)
diffusion = DiffusionModel()
optimizer = Adam([param for param in model.parameters()], lr=1e-3)

# 创建检查点目录：确保保存模型的目录存在
os.makedirs(args.checkpoint_path, exist_ok=True)

# 训练循环：迭代指定轮数
for epoch in range(args.epochs):
    model.train()  # 设置模型为训练模式
    total_loss = 0  # 累计损失
    
    # 批次迭代：每次处理一批图像
    for images, labels in train_loader:
        images = images.to(device)  # 将数据移动到指定设备
        labels = labels.to(device)  # 将标签移动到指定设备

        # Classifier-Free Guidance：10% 概率丢弃标签（用无条件标签替换）
        labels = labels.clone()
        mask = torch.rand(labels.shape[0], device=device) < 0.1
        labels[mask] = 10  # 无条件标签索引

        # 随机选择时间步：为每张图像随机分配一个时间步
        # 时间步t决定噪声添加的程度
        t = torch.randint(0, diffusion.timesteps, (images.shape[0],)).to(device)
        
        # 前向扩散过程：根据时间步向图像添加噪声
        # 返回：加噪后的图像和添加的真实噪声
        noisy_images, noise = diffusion.forward(images, t)
        
        # 预测噪声：模型根据加噪图像、时间步和类别标签预测噪声
        predicted_noise = model(noisy_images, t, labels)
        
        # 计算损失：比较预测噪声和真实噪声
        # 使用均方误差(MSE)作为损失函数
        loss = torch.nn.functional.mse_loss(predicted_noise, noise)
        total_loss += loss.item()  # 累计批次损失
        
        # 反向传播：计算梯度并更新模型参数
        optimizer.zero_grad()  # 清空梯度
        loss.backward()        # 反向传播计算梯度
        optimizer.step()       # 更新参数
    
    # 计算并打印平均损失
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{args.epochs} - Loss: {avg_loss:.4f}")
    
    # 保存检查点：每个epoch结束后保存模型状态
    checkpoint_file = os.path.join(args.checkpoint_path, f"checkpoint_epoch_{epoch+1}.pt")
    torch.save({
        'epoch': epoch+1,                    # 当前epoch
        'model_state_dict': model.state_dict(),  # 模型参数
        'optimizer_state_dict': optimizer.state_dict(),  # 优化器状态
        'loss': avg_loss                     # 当前平均损失
    }, checkpoint_file)
    print(f"保存检查点: {checkpoint_file}")
