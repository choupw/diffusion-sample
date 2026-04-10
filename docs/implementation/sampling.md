# 扩散模型采样算法

## 1. DDPM (Denoising Diffusion Probabilistic Models)

### 算法原理
DDPM使用马尔可夫链进行逐步去噪：

$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}} \epsilon_\theta(x_t, t) \right) + \sigma_t z$$

其中 $z \sim \mathcal{N}(0, I)$ 是额外噪声。

### 特点
- 纯随机过程
- 高质量但速度慢
- 需要1000步左右生成样本

### 伪代码
```python
def ddpm_sample(model, x_T, T):
    x_t = x_T
    for t in range(T, 0, -1):
        z = torch.randn_like(x_t) if t > 1 else 0
        # 预测噪声
        epsilon_theta = model(x_t, t)
        # 计算均值
        mu = 1/sqrt(alpha_t) * (x_t - (1-alpha_t)/sqrt(1-alpha_bar_t)*epsilon_theta)
        # 生成下一步样本
        x_{t-1} = mu + sigma_t * z
    return x_0
```

## 2. DDIM (Denoising Diffusion Implicit Models)

### 算法原理
DDIM使用非马尔可夫过程加速采样：

$$x_{t-1} = \sqrt{\bar{\alpha}_{t-1}} \left( \frac{x_t - \sqrt{1 - \bar{\alpha}_t} \epsilon_\theta(x_t, t)}{\sqrt{\bar{\alpha}_t}} \right) + \sqrt{1 - \bar{\alpha}_{t-1} - \sigma_t^2} \cdot \epsilon_\theta(x_t, t)$$

### 特点
- 确定性过程（可设σ_t=0）
- 5-50步即可生成高质量样本
- 支持样本插值

### 伪代码
```python
def ddim_sample(model, x_T, T, steps=50):
    x_t = x_T
    step_size = T // steps
    for t in range(T, 0, -step_size):
        # 预测噪声
        epsilon_theta = model(x_t, t)
        # 预测原始数据
        x0_pred = (x_t - sqrt(1-alpha_bar_t)*epsilon_theta)/sqrt(alpha_bar_t)
        # 计算下一步样本
        x_{t-step} = sqrt(alpha_bar_{t-step}) * x0_pred + \
                     sqrt(1 - alpha_bar_{t-step} - sigma_t**2) * epsilon_theta
    return x_0
```

## 3. 算法比较

| 特性 | DDPM | DDIM |
|------|------|------|
| 采样速度 | 慢 (1000步) | 快 (20-50步) |
| 生成质量 | 高 | 高 (步数>20) |
| 随机性 | 高 | 可调节 |
| 应用场景 | 研究、高质量生成 | 生产环境、实时应用 |

## 4. 选择指南
- **质量优先**：使用DDPM 1000步
- **速度优先**：DDIM 50步
- **平衡方案**：DDIM 100步
- **可控生成**：DDIM（固定随机种子）