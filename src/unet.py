import torch
import torch.nn as nn


class UNet(nn.Module):
    """
    简单的U-Net架构实现，用于扩散模型
    支持时间步嵌入和类别条件嵌入（用于条件生成）
    """
    def __init__(self, in_channels=1, out_channels=1, num_classes=10):
        super().__init__()

        # 编码器
        self.enc1 = self._block(in_channels, 64)
        self.enc2 = self._block(64, 128)
        self.enc3 = self._block(128, 256)

        # 解码器
        self.dec3 = self._block(256 + 128, 128)  # 跳跃连接
        self.dec2 = self._block(128 + 64, 64)
        self.dec1 = self._block(64, out_channels)

        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        # 时间嵌入层
        self.time_embed = nn.Sequential(
            nn.Linear(1, 128),
            nn.ReLU(),
            nn.Linear(128, 256)
        )

        # 类别嵌入层（num_classes+1 包含无条件标签索引，用于 Classifier-Free Guidance）
        self.num_classes = num_classes
        self.class_embed = nn.Embedding(num_classes + 1, 256)

    def _block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, t, c=None):
        """
        前向传播
        参数:
            x: 输入图像 (B, C, H, W)
            t: 时间步 (B,) 或标量
            c: 类别标签 (B,)，取值 0-9 为数字类别，10 为无条件标签。None 表示无条件生成。
        """
        # 处理时间嵌入
        t = t.float()  # Convert to float
        t_embed = self.time_embed(t.view(-1, 1))
        t_embed = t_embed.view(t_embed.shape[0], t_embed.shape[1], 1, 1)

        # 处理类别嵌入
        if c is not None:
            c_embed = self.class_embed(c)
            c_embed = c_embed.view(c_embed.shape[0], c_embed.shape[1], 1, 1)
            t_embed = t_embed + c_embed  # 合并时间和类别条件

        # 编码器路径
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))

        # 添加条件嵌入到编码器输出
        enc3 = enc3 + t_embed

        # 解码器路径 (包含跳跃连接)
        dec3 = self.up(enc3)
        dec3 = torch.cat((dec3, enc2), dim=1)
        dec3 = self.dec3(dec3)

        dec2 = self.up(dec3)
        dec2 = torch.cat((dec2, enc1), dim=1)
        dec2 = self.dec2(dec2)

        dec1 = self.dec1(dec2)

        return dec1
