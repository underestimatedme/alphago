"""
AlphaGo Zero 神经网络

完整的网络架构，包括:
- 输入卷积层
- 残差塔
- Policy Head
- Value Head
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .resnet import ConvBlock, ResidualTower
from .heads import PolicyHead, ValueHead
from ..config.model_config import ModelConfig


class AlphaGoZeroNetwork(nn.Module):
    """
    AlphaGo Zero 神经网络

    架构:
        输入 (17 x 19 x 19)
            ↓
        Conv 3x3 -> BN -> ReLU (256 filters)
            ↓
        残差塔 (19 或 39 个残差块)
            ↓
        ┌───────────────┬───────────────┐
        ↓               ↓               ↓
    Policy Head     Value Head
        ↓               ↓
    (362,)          (1,)
    落子概率         胜率评估
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        """
        初始化网络

        Args:
            config: 模型配置，默认使用标准配置
        """
        super().__init__()

        self.config = config or ModelConfig()
        self.board_size = self.config.board_size

        # 输入卷积层
        self.input_conv = ConvBlock(
            in_channels=self.config.num_input_planes,
            out_channels=self.config.num_filters,
            kernel_size=3,
            padding=1
        )

        # 残差塔
        self.residual_tower = ResidualTower(
            num_blocks=self.config.num_residual_blocks,
            num_filters=self.config.num_filters
        )

        # Policy Head
        self.policy_head = PolicyHead(
            in_channels=self.config.num_filters,
            board_size=self.board_size,
            hidden_filters=self.config.policy_filters
        )

        # Value Head
        self.value_head = ValueHead(
            in_channels=self.config.num_filters,
            board_size=self.board_size,
            hidden_filters=self.config.value_filters,
            hidden_size=self.config.value_hidden_size
        )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """初始化网络权重"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(
        self,
        x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入特征 [batch, 17, board_size, board_size]

        Returns:
            (policy_logits, value):
                - policy_logits: log 概率 [batch, board_size^2 + 1]
                - value: 胜率评估 [batch, 1]
        """
        # 输入卷积
        x = self.input_conv(x)

        # 残差塔
        x = self.residual_tower(x)

        # 双头输出
        policy = self.policy_head(x)
        value = self.value_head(x)

        return policy, value

    def predict(
        self,
        x: torch.Tensor,
        temperature: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        预测模式

        Args:
            x: 输入特征
            temperature: 温度参数，控制探索程度
                - temperature=1.0: 正常概率
                - temperature→0: 贪婪选择
                - temperature>1: 更多探索

        Returns:
            (policy_probs, value): 概率分布和价值评估
        """
        self.eval()
        with torch.no_grad():
            log_probs, value = self.forward(x)

            if temperature != 1.0 and temperature > 0:
                # 温度调整：log_prob / T 等价于 logit / T 再 log_softmax
                # 需要先转回 logits (unnormalized)，应用温度，再 softmax
                # 简化处理：直接用 log_prob / T 然后归一化
                log_probs = log_probs / temperature
                # 重新归一化
                policy_probs = F.softmax(log_probs, dim=1)
            else:
                # temperature=1.0 时，log_softmax 的输出直接 exp 得到概率
                policy_probs = torch.exp(log_probs)

        return policy_probs, value

    def predict_single(
        self,
        state_features: np.ndarray,
        temperature: float = 1.0,
        device: Optional[torch.device] = None
    ) -> tuple[np.ndarray, float]:
        """
        对单个状态进行预测

        Args:
            state_features: numpy 数组 [17, board_size, board_size]
            temperature: 温度参数
            device: 计算设备

        Returns:
            (policy_probs, value): numpy 格式的预测结果
        """
        if device is None:
            device = next(self.parameters()).device

        # 转换为 tensor 并添加 batch 维度
        x = torch.from_numpy(state_features).float().unsqueeze(0).to(device)

        policy_probs, value = self.predict(x, temperature)

        return policy_probs.cpu().numpy()[0], value.cpu().item()

    def compute_loss(
        self,
        policy_logits: torch.Tensor,
        value_pred: torch.Tensor,
        target_policy: torch.Tensor,
        target_value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        计算损失

        AlphaGo Zero 损失函数:
            L = (z - v)^2 - π^T * log(p) + c||θ||^2

        其中:
            - z: 游戏结果 (+1/-1)
            - v: 价值预测
            - π: MCTS 搜索概率
            - p: 策略预测
            - c: L2 正则化系数

        Args:
            policy_logits: 策略 log 概率 [batch, num_actions]
            value_pred: 价值预测 [batch, 1]
            target_policy: 目标策略 (MCTS 概率) [batch, num_actions]
            target_value: 目标价值 (游戏结果) [batch, 1]

        Returns:
            (total_loss, policy_loss, value_loss)
        """
        # 价值损失 (MSE)
        value_loss = F.mse_loss(value_pred, target_value)

        # 策略损失 (交叉熵)
        # target_policy 是概率分布，policy_logits 是 log 概率
        policy_loss = -torch.sum(target_policy * policy_logits, dim=1).mean()

        # 总损失
        total_loss = value_loss + policy_loss

        return total_loss, policy_loss, value_loss

    def save(self, filepath: Union[str, Path], metadata: Optional[dict] = None):
        """
        保存模型

        Args:
            filepath: 保存路径
            metadata: 额外的元数据（如训练步数、损失等）
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'model_state_dict': self.state_dict(),
            'config': {
                'board_size': self.config.board_size,
                'num_input_planes': self.config.num_input_planes,
                'num_filters': self.config.num_filters,
                'num_residual_blocks': self.config.num_residual_blocks,
                'policy_filters': self.config.policy_filters,
                'value_filters': self.config.value_filters,
                'value_hidden_size': self.config.value_hidden_size,
            }
        }

        if metadata:
            checkpoint['metadata'] = metadata

        torch.save(checkpoint, filepath)

    @classmethod
    def load(
        cls,
        filepath: Union[str, Path],
        device: Optional[torch.device] = None
    ) -> tuple[AlphaGoZeroNetwork, dict]:
        """
        加载模型

        Args:
            filepath: 模型路径
            device: 加载到的设备

        Returns:
            (model, metadata): 加载的模型和元数据
        """
        if device is None:
            if torch.cuda.is_available():
                device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                device = torch.device('mps')  # Apple Silicon GPU
            else:
                device = torch.device('cpu')

        checkpoint = torch.load(filepath, map_location=device, weights_only=False)

        # 从配置创建模型
        config_dict = checkpoint['config']
        config = ModelConfig(
            board_size=config_dict['board_size'],
            num_input_planes=config_dict['num_input_planes'],
            num_filters=config_dict['num_filters'],
            num_residual_blocks=config_dict['num_residual_blocks'],
            policy_filters=config_dict['policy_filters'],
            value_filters=config_dict['value_filters'],
            value_hidden_size=config_dict['value_hidden_size'],
        )

        model = cls(config)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)

        metadata = checkpoint.get('metadata', {})

        return model, metadata

    def count_parameters(self) -> int:
        """统计模型参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def summary(self) -> str:
        """模型摘要"""
        lines = [
            "=" * 60,
            "AlphaGo Zero Network Summary",
            "=" * 60,
            f"Board Size: {self.board_size}x{self.board_size}",
            f"Input Planes: {self.config.num_input_planes}",
            f"Filters: {self.config.num_filters}",
            f"Residual Blocks: {self.config.num_residual_blocks}",
            f"Policy Output: {self.board_size * self.board_size + 1}",
            f"Value Output: 1",
            "-" * 60,
            f"Total Parameters: {self.count_parameters():,}",
            "=" * 60,
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"AlphaGoZeroNetwork("
            f"board_size={self.board_size}, "
            f"blocks={self.config.num_residual_blocks}, "
            f"filters={self.config.num_filters}, "
            f"params={self.count_parameters():,})"
        )


def create_network(
    board_size: int = 19,
    model_size: str = "medium",
    device: Optional[torch.device] = None
) -> AlphaGoZeroNetwork:
    """
    创建网络的便捷函数

    Args:
        board_size: 棋盘大小
        model_size: 模型规模 ("small", "medium", "large", "full")
        device: 计算设备

    Returns:
        初始化的网络
    """
    if model_size == "small":
        config = ModelConfig.small(board_size)
    elif model_size == "medium":
        config = ModelConfig.medium(board_size)
    elif model_size == "large":
        config = ModelConfig.large(board_size)
    elif model_size == "full":
        config = ModelConfig.full(board_size)
    else:
        raise ValueError(f"Unknown model size: {model_size}")

    model = AlphaGoZeroNetwork(config)

    if device is None:
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif torch.backends.mps.is_available():
            device = torch.device('mps')  # Apple Silicon GPU
        else:
            device = torch.device('cpu')

    model.to(device)
    return model
