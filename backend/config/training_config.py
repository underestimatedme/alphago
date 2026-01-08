"""
训练配置

定义 AlphaGo Zero 训练的超参数
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrainingConfig:
    """训练配置"""

    # 基础设置
    board_size: int = 19
    komi: float = 7.5

    # MCTS 配置
    num_simulations: int = 800  # 每步 MCTS 模拟次数
    c_puct: float = 1.0  # UCB 探索常数
    dirichlet_alpha: float = 0.03  # Dirichlet 噪声参数 (19路用 0.03, 9路用 0.3)
    dirichlet_epsilon: float = 0.25  # 根节点噪声比例
    temperature: float = 1.0  # 温度参数（前30步用1.0，之后用接近0）
    temperature_threshold: int = 30  # 温度切换阈值

    # 自我对弈配置
    num_self_play_games: int = 25000  # 自我对弈局数
    num_parallel_games: int = 8  # 并行对弈数
    max_moves: int = 722  # 最大步数 (19*19*2 + 2)
    resign_threshold: float = -0.9  # 认输阈值

    # 经验回放配置
    replay_buffer_size: int = 500000  # 经验池大小
    min_replay_size: int = 10000  # 最小开始训练的样本数

    # 训练配置
    batch_size: int = 256
    learning_rate: float = 0.01
    lr_schedule: dict = field(default_factory=lambda: {
        0: 0.01,
        100000: 0.001,
        300000: 0.0001,
    })
    momentum: float = 0.9
    weight_decay: float = 1e-4
    num_epochs: int = 1  # 每次训练的 epoch 数
    training_steps: int = 700000  # 总训练步数

    # 评估配置
    eval_games: int = 400  # 评估对局数
    eval_threshold: float = 0.55  # 胜率阈值（超过则更新模型）

    # 检查点配置
    checkpoint_interval: int = 1000  # 保存检查点间隔
    checkpoint_dir: str = "models"

    # 日志配置
    log_interval: int = 100
    log_dir: str = "logs"

    # 设备配置
    device: str = "auto"  # "cuda", "mps", "cpu", or "auto" (自动检测)
    num_workers: int = 4  # 数据加载线程数

    @classmethod
    def fast(cls, board_size: int = 9) -> "TrainingConfig":
        """快速训练配置（用于测试）"""
        return cls(
            board_size=board_size,
            num_simulations=100,
            num_self_play_games=100,
            num_parallel_games=4,
            replay_buffer_size=10000,
            min_replay_size=500,
            batch_size=32,
            training_steps=1000,
            eval_games=20,
            checkpoint_interval=100,
            dirichlet_alpha=0.3,  # 9路棋盘用更大的值
            resign_threshold=-1.0,  # 禁用认输，训练初期不应认输
        )

    @classmethod
    def standard(cls, board_size: int = 19) -> "TrainingConfig":
        """标准训练配置"""
        return cls(board_size=board_size)

    @classmethod
    def full(cls, board_size: int = 19) -> "TrainingConfig":
        """完整训练配置（需要大量计算资源）"""
        return cls(
            board_size=board_size,
            num_simulations=1600,
            num_self_play_games=500000,
            num_parallel_games=64,
            replay_buffer_size=2000000,
            batch_size=2048,
            training_steps=3000000,
            eval_games=400,
        )
