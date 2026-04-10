# -*- coding: utf-8 -*-
import argparse
import os
import torch
import torchvision.utils
from src.sampling import DDPMSampler, DDIMSampler
from src.diffusion_model import DiffusionModel
from src.unet import UNet

parser = argparse.ArgumentParser(description='扩散模型推理')
parser.add_argument('--method', type=str, choices=['ddpm', 'ddim'], default='ddpm', help='采样方法')
parser.add_argument('--num_samples', type=int, default=10, help='生成样本数量')
parser.add_argument('--checkpoint_path', type=str, required=True, help='检查点路径')
parser.add_argument('--digit', type=int, default=None, choices=range(10), help='指定生成的数字 (0-9)')
parser.add_argument('--cfg_scale', type=float, default=3.0, help='Classifier-Free Guidance 强度 (建议 1.0-5.0)')
parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'], help='选择推理设备')
parser.add_argument('--output_dir', type=str, required=True, help='输出目录')

args = parser.parse_args()

# 创建输出目录
os.makedirs(args.output_dir, exist_ok=True)

# 设备配置
if args.device == 'auto':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
elif args.device == 'cuda':
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
print(f"使用设备: {device}")

# 初始化模型
model = UNet().to(device)

# 加载模型
checkpoint = torch.load(args.checkpoint_path, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])

# 设置为评估模式
model.train(False)

# 初始化扩散模型和采样器
diffusion = DiffusionModel()

if args.method == 'ddpm':
    sampler = DDPMSampler(model, diffusion)
elif args.method == 'ddim':
    sampler = DDIMSampler(model, diffusion)

# 准备类别标签
labels = None
if args.digit is not None:
    labels = torch.tensor([args.digit] * args.num_samples, dtype=torch.long, device=device)
    print(f"条件生成：数字 {args.digit}，CFG 强度 {args.cfg_scale}")

# 生成样本
device_str = 'cuda' if device.type == 'cuda' else 'cpu'
if args.method == 'ddim':
    samples = sampler.sample(args.num_samples, image_size=28, labels=labels, cfg_scale=args.cfg_scale, device=device_str)
else:
    samples = sampler.sample(args.num_samples, image_size=28, labels=labels, cfg_scale=args.cfg_scale, device=device_str)

# 保存样本为 PNG 图片
for i, sample in enumerate(samples):
    torchvision.utils.save_image(
        sample, os.path.join(args.output_dir, f"sample_{i}.png"),
        normalize=True, value_range=(-1, 1)
    )

print(f"已生成 {args.num_samples} 个样本到 {args.output_dir}")
