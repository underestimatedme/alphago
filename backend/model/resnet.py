"""
残差网络模块

实现 AlphaGo Zero 使用的残差块结构
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """
    卷积块: Conv -> BatchNorm -> ReLU

    AlphaGo Zero 的基础卷积单元
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = False
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=bias
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """
    残差块

    结构:
        x -> Conv -> BN -> ReLU -> Conv -> BN -> (+x) -> ReLU

    这是 AlphaGo Zero 论文中使用的标准残差块结构
    """

    def __init__(self, num_filters: int = 256):
        """
        Args:
            num_filters: 卷积核数量
        """
        super().__init__()

        self.conv1 = nn.Conv2d(
            num_filters, num_filters,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(num_filters)

        self.conv2 = nn.Conv2d(
            num_filters, num_filters,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(num_filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量 [batch, channels, height, width]

        Returns:
            输出张量，形状与输入相同
        """
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # 残差连接
        out = out + identity
        out = F.relu(out)

        return out


class ResidualTower(nn.Module):
    """
    残差塔

    由多个残差块堆叠而成，是 AlphaGo Zero 网络的主体部分
    """

    def __init__(self, num_blocks: int = 19, num_filters: int = 256):
        """
        Args:
            num_blocks: 残差块数量 (AlphaGo Zero 使用 19 或 39)
            num_filters: 卷积核数量
        """
        super().__init__()

        self.blocks = nn.ModuleList([
            ResidualBlock(num_filters) for _ in range(num_blocks)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量 [batch, channels, height, width]

        Returns:
            输出张量
        """
        for block in self.blocks:
            x = block(x)
        return x
