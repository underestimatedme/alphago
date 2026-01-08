"""
Policy Head 和 Value Head

AlphaGo Zero 网络的两个输出头:
- Policy Head: 输出每个位置的落子概率
- Value Head: 输出当前局面的胜率评估
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PolicyHead(nn.Module):
    """
    策略头 (Policy Head)

    输出每个位置的落子概率分布

    结构:
        Conv 1x1 -> BN -> ReLU -> Conv 1x1 -> Flatten -> Softmax

    输出大小: board_size * board_size + 1 (包含 PASS)
    """

    def __init__(
        self,
        in_channels: int = 256,
        board_size: int = 19,
        hidden_filters: int = 2
    ):
        """
        Args:
            in_channels: 输入通道数
            board_size: 棋盘大小
            hidden_filters: 中间层卷积核数量
        """
        super().__init__()

        self.board_size = board_size
        self.output_size = board_size * board_size + 1  # +1 for PASS

        # 1x1 卷积降维
        self.conv = nn.Conv2d(
            in_channels, hidden_filters,
            kernel_size=1, bias=False
        )
        self.bn = nn.BatchNorm2d(hidden_filters)

        # 全连接输出层
        self.fc = nn.Linear(hidden_filters * board_size * board_size, self.output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 残差塔输出 [batch, channels, board_size, board_size]

        Returns:
            策略概率 [batch, board_size*board_size + 1]
            注意：返回的是 log_softmax，训练时使用 NLLLoss
        """
        batch_size = x.size(0)

        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)

        x = x.view(batch_size, -1)
        x = self.fc(x)

        # 使用 log_softmax 以提高数值稳定性
        return F.log_softmax(x, dim=1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        预测模式（返回概率而非 log 概率）

        Args:
            x: 残差塔输出

        Returns:
            策略概率分布 [batch, board_size*board_size + 1]
        """
        return torch.exp(self.forward(x))


class ValueHead(nn.Module):
    """
    价值头 (Value Head)

    输出当前局面的胜率评估 (-1 到 +1)
    - +1: 当前玩家必胜
    - -1: 当前玩家必败
    - 0: 均势

    结构:
        Conv 1x1 -> BN -> ReLU -> Flatten -> FC -> ReLU -> FC -> Tanh
    """

    def __init__(
        self,
        in_channels: int = 256,
        board_size: int = 19,
        hidden_filters: int = 1,
        hidden_size: int = 256
    ):
        """
        Args:
            in_channels: 输入通道数
            board_size: 棋盘大小
            hidden_filters: 卷积层通道数
            hidden_size: 全连接隐藏层大小
        """
        super().__init__()

        self.board_size = board_size

        # 1x1 卷积降维
        self.conv = nn.Conv2d(
            in_channels, hidden_filters,
            kernel_size=1, bias=False
        )
        self.bn = nn.BatchNorm2d(hidden_filters)

        # 全连接层
        self.fc1 = nn.Linear(hidden_filters * board_size * board_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 残差塔输出 [batch, channels, board_size, board_size]

        Returns:
            价值评估 [batch, 1]，范围 [-1, +1]
        """
        batch_size = x.size(0)

        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)

        x = x.view(batch_size, -1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)

        # Tanh 将输出限制在 [-1, +1]
        return torch.tanh(x)


class DualHead(nn.Module):
    """
    双头输出模块

    组合 Policy Head 和 Value Head，共享残差塔特征
    """

    def __init__(
        self,
        in_channels: int = 256,
        board_size: int = 19,
        policy_filters: int = 2,
        value_filters: int = 1,
        value_hidden: int = 256
    ):
        """
        Args:
            in_channels: 输入通道数
            board_size: 棋盘大小
            policy_filters: 策略头卷积核数
            value_filters: 价值头卷积核数
            value_hidden: 价值头隐藏层大小
        """
        super().__init__()

        self.policy_head = PolicyHead(
            in_channels=in_channels,
            board_size=board_size,
            hidden_filters=policy_filters
        )

        self.value_head = ValueHead(
            in_channels=in_channels,
            board_size=board_size,
            hidden_filters=value_filters,
            hidden_size=value_hidden
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            x: 残差塔输出 [batch, channels, board_size, board_size]

        Returns:
            (policy_logits, value): 策略 log 概率和价值评估
        """
        policy = self.policy_head(x)
        value = self.value_head(x)
        return policy, value
