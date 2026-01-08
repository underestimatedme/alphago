"""
模型配置

定义 AlphaGo Zero 神经网络的超参数
"""

from dataclasses import dataclass
from typing import Literal


@dataclass
class ModelConfig:
    """神经网络配置"""

    # 棋盘大小
    board_size: int = 19

    # 输入特征
    num_input_planes: int = 17  # 8 己方历史 + 8 对方历史 + 1 当前玩家
    num_history: int = 8  # 历史步数

    # 网络架构
    num_filters: int = 256  # 卷积核数量
    num_residual_blocks: int = 19  # 残差块数量 (原版 AlphaGo Zero 用 19 或 39)

    # Policy Head
    policy_filters: int = 2
    policy_output_size: int = 362  # 19*19 + 1 (pass)

    # Value Head
    value_filters: int = 1
    value_hidden_size: int = 256

    # 正则化
    l2_regularization: float = 1e-4

    @property
    def input_shape(self) -> tuple:
        """输入张量形状"""
        return (self.num_input_planes, self.board_size, self.board_size)

    @classmethod
    def small(cls, board_size: int = 9) -> "ModelConfig":
        """小型配置（用于快速实验）"""
        return cls(
            board_size=board_size,
            num_filters=64,
            num_residual_blocks=5,
            value_hidden_size=64,
            policy_output_size=board_size * board_size + 1,
        )

    @classmethod
    def medium(cls, board_size: int = 19) -> "ModelConfig":
        """中型配置"""
        return cls(
            board_size=board_size,
            num_filters=128,
            num_residual_blocks=10,
            value_hidden_size=128,
        )

    @classmethod
    def large(cls, board_size: int = 19) -> "ModelConfig":
        """大型配置（接近原版 AlphaGo Zero）"""
        return cls(
            board_size=board_size,
            num_filters=256,
            num_residual_blocks=19,
            value_hidden_size=256,
        )

    @classmethod
    def full(cls, board_size: int = 19) -> "ModelConfig":
        """完整配置（原版 AlphaGo Zero 40 blocks）"""
        return cls(
            board_size=board_size,
            num_filters=256,
            num_residual_blocks=39,
            value_hidden_size=256,
        )
