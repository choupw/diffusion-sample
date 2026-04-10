# 扩散模型训练配方模板

本模板提供扩散模型的标准训练流程，可根据具体需求调整参数。适用于图像生成、轨迹预测等多种场景。

## 1. 基础配置

```yaml
# 数据配置
dataset:
  name: "MNIST"  # 数据集名称
  path: "./data"  # 数据路径
  image_size: 32  # 图像尺寸
  batch_size: 64  # 批次大小

# 模型配置
model:
  architecture: "UNet"  # 可选: UNet, ResNet-Diffusion
  channels: [32, 64, 128]  # 各层通道数
  attention_resolutions: [16]  # 注意力层分辨率

# 扩散过程
diffusion:
  timesteps: 1000  # 扩散步数
  schedule: "cosine"  # 噪声调度: linear/cosine/sqrt

# 训练配置
training:
  epochs: 100  # 训练轮数
  learning_rate: 1e-3  # 学习率
  checkpoint_dir: "checkpoints"  # 检查点目录
```

## 2. 超参数指南

### 关键参数调整
| 参数 | 推荐范围 | 影响 |
|------|----------|------|
| batch_size | 32-128 | 影响训练稳定性和速度 |
| learning_rate | 1e-4 to 1e-3 | 太大导致震荡，太小收敛慢 |
| timesteps | 500-2000 | 步数越多生成质量越高但越慢 |

### 场景优化
- **图像生成**:
  - 高分辨率: 使用channels=[64, 128, 256]
  - 复杂场景: 增加attention_resolutions
- **轨迹预测**:
  - 降低timesteps至500
  - 使用linear调度加速收敛

## 3. 训练命令

```bash
python train.py \
  --dataset ${dataset.name} \
  --image_size ${dataset.image_size} \
  --batch_size ${dataset.batch_size} \
  --timesteps ${diffusion.timesteps} \
  --schedule ${diffusion.schedule} \
  --epochs ${training.epochs} \
  --lr ${training.learning_rate}
```

## 4. 高级技巧

### 学习率调度
```python
# 余弦退火调度
def cosine_annealing(epoch, total_epochs, max_lr):
    return max_lr * 0.5 * (1 + math.cos(math.pi * epoch / total_epochs))
```

### 混合精度训练
```python
# 启用AMP加速
scaler = torch.cuda.amp.GradScaler()

with torch.cuda.amp.autocast():
    pred_noise = model(noisy_images, t)
    loss = loss_fn(pred_noise, noise)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

### 早停策略
```python
# 监控验证损失
if current_loss < best_loss:
    best_loss = current_loss
    patience = 0
else:
    patience += 1
    if patience > 10:  # 连续10轮未改进则停止
        break
```

## 5. 故障排除

| 问题 | 可能原因 | 解决方案 |
|------|----------|----------|
| 损失不下降 | 学习率太小 | 增加学习率或预热 |
| 生成图像模糊 | 训练不足 | 增加epochs或模型容量 |
| 训练不稳定 | 批次大小太大 | 减小批次大小 |
| 内存不足 | 模型太大 | 减小通道数或使用梯度累积 |