"""
经验回放池

存储自我对弈产生的训练数据
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, List, Tuple, Iterator
from pathlib import Path
import numpy as np
import random
from collections import deque
import pickle
import gzip


@dataclass
class TrainingSample:
    """训练样本"""
    state: np.ndarray      # 状态特征 [num_planes, board_size, board_size]
    policy: np.ndarray     # MCTS 策略目标 [num_actions]
    value: float           # 游戏结果 (-1, 0, +1)

    def to_tuple(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """转换为元组"""
        return (self.state, self.policy, self.value)


@dataclass
class GameRecord:
    """完整对局记录"""
    board_size: int
    states: List[np.ndarray]     # 状态序列
    policies: List[np.ndarray]   # MCTS 策略序列
    winner: int                  # 1=黑赢, -1=白赢, 0=和棋

    def to_samples(self) -> List[TrainingSample]:
        """
        转换为训练样本

        根据胜者调整每步的价值标签
        """
        samples = []
        num_moves = len(self.states)

        for i, (state, policy) in enumerate(zip(self.states, self.policies)):
            # 黑棋视角: 偶数步是黑棋
            is_black = (i % 2 == 0)

            if self.winner == 0:
                value = 0.0
            elif is_black:
                value = float(self.winner)  # 黑赢=1, 白赢=-1
            else:
                value = -float(self.winner)  # 从白棋视角看

            samples.append(TrainingSample(
                state=state,
                policy=policy,
                value=value
            ))

        return samples

    def __len__(self) -> int:
        return len(self.states)


class ReplayBuffer:
    """
    经验回放池

    存储训练样本并支持随机采样
    使用固定大小的环形缓冲区，自动丢弃旧数据
    """

    def __init__(self, capacity: int = 500000):
        """
        初始化回放池

        Args:
            capacity: 最大容量
        """
        self.capacity = capacity
        self.buffer: deque[TrainingSample] = deque(maxlen=capacity)
        self._game_count = 0

    def __len__(self) -> int:
        return len(self.buffer)

    @property
    def game_count(self) -> int:
        """已添加的对局数"""
        return self._game_count

    def add_sample(self, sample: TrainingSample) -> None:
        """添加单个样本"""
        self.buffer.append(sample)

    def add_game(self, game: GameRecord) -> None:
        """
        添加一局完整对局

        Args:
            game: 对局记录
        """
        samples = game.to_samples()
        for sample in samples:
            self.buffer.append(sample)
        self._game_count += 1

    def add_samples(self, samples: List[TrainingSample]) -> None:
        """批量添加样本"""
        for sample in samples:
            self.buffer.append(sample)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        随机采样一个批次

        Args:
            batch_size: 批次大小

        Returns:
            (states, policies, values):
                - states: [batch, planes, board_size, board_size]
                - policies: [batch, num_actions]
                - values: [batch, 1]
        """
        if len(self.buffer) < batch_size:
            raise ValueError(
                f"Not enough samples in buffer: {len(self.buffer)} < {batch_size}"
            )

        samples = random.sample(list(self.buffer), batch_size)

        states = np.stack([s.state for s in samples])
        policies = np.stack([s.policy for s in samples])
        values = np.array([[s.value] for s in samples], dtype=np.float32)

        return states, policies, values

    def iterate_batches(
        self,
        batch_size: int,
        shuffle: bool = True
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        迭代所有数据（用于完整 epoch 训练）

        Args:
            batch_size: 批次大小
            shuffle: 是否打乱

        Yields:
            (states, policies, values) 批次
        """
        indices = list(range(len(self.buffer)))
        if shuffle:
            random.shuffle(indices)

        for i in range(0, len(indices), batch_size):
            batch_indices = indices[i:i + batch_size]
            if len(batch_indices) < batch_size:
                continue  # 跳过不完整的批次

            samples = [self.buffer[idx] for idx in batch_indices]
            states = np.stack([s.state for s in samples])
            policies = np.stack([s.policy for s in samples])
            values = np.array([[s.value] for s in samples], dtype=np.float32)

            yield states, policies, values

    def clear(self) -> None:
        """清空缓冲区"""
        self.buffer.clear()
        self._game_count = 0

    def save(self, filepath: str | Path) -> None:
        """
        保存到文件

        Args:
            filepath: 保存路径
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        data = {
            'capacity': self.capacity,
            'game_count': self._game_count,
            'samples': list(self.buffer)
        }

        with gzip.open(filepath, 'wb') as f:
            pickle.dump(data, f)

    @classmethod
    def load(cls, filepath: str | Path) -> ReplayBuffer:
        """
        从文件加载

        Args:
            filepath: 文件路径

        Returns:
            ReplayBuffer 实例
        """
        with gzip.open(filepath, 'rb') as f:
            data = pickle.load(f)

        buffer = cls(capacity=data['capacity'])
        buffer._game_count = data['game_count']
        for sample in data['samples']:
            buffer.buffer.append(sample)

        return buffer

    def get_statistics(self) -> dict:
        """获取统计信息"""
        if len(self.buffer) == 0:
            return {
                'size': 0,
                'capacity': self.capacity,
                'game_count': self._game_count,
            }

        values = [s.value for s in self.buffer]

        return {
            'size': len(self.buffer),
            'capacity': self.capacity,
            'game_count': self._game_count,
            'value_mean': np.mean(values),
            'value_std': np.std(values),
            'black_win_rate': sum(1 for v in values if v > 0) / len(values),
            'white_win_rate': sum(1 for v in values if v < 0) / len(values),
            'draw_rate': sum(1 for v in values if v == 0) / len(values),
        }


class PrioritizedReplayBuffer(ReplayBuffer):
    """
    优先经验回放池

    根据 TD 误差优先采样（可选功能）
    """

    def __init__(
        self,
        capacity: int = 500000,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 0.001
    ):
        """
        初始化优先回放池

        Args:
            capacity: 最大容量
            alpha: 优先级指数 (0=均匀, 1=完全优先)
            beta: 重要性采样指数
            beta_increment: beta 增长率
        """
        super().__init__(capacity)
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.priorities: deque[float] = deque(maxlen=capacity)
        self.max_priority = 1.0

    def add_sample(self, sample: TrainingSample, priority: Optional[float] = None) -> None:
        """添加样本，带优先级"""
        super().add_sample(sample)
        self.priorities.append(priority or self.max_priority)

    def sample(
        self,
        batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[int]]:
        """
        优先采样

        Returns:
            (states, policies, values, weights, indices)
        """
        if len(self.buffer) < batch_size:
            raise ValueError(f"Not enough samples: {len(self.buffer)} < {batch_size}")

        # 计算采样概率
        priorities = np.array(self.priorities)
        probs = priorities ** self.alpha
        probs /= probs.sum()

        # 采样
        indices = np.random.choice(len(self.buffer), batch_size, p=probs, replace=False)
        samples = [self.buffer[i] for i in indices]

        # 重要性权重
        self.beta = min(1.0, self.beta + self.beta_increment)
        weights = (len(self.buffer) * probs[indices]) ** (-self.beta)
        weights /= weights.max()

        states = np.stack([s.state for s in samples])
        policies = np.stack([s.policy for s in samples])
        values = np.array([[s.value] for s in samples], dtype=np.float32)

        return states, policies, values, weights.astype(np.float32), list(indices)

    def update_priorities(self, indices: List[int], priorities: List[float]) -> None:
        """更新优先级"""
        for idx, priority in zip(indices, priorities):
            if 0 <= idx < len(self.priorities):
                self.priorities[idx] = priority + 1e-6  # 避免零优先级
                self.max_priority = max(self.max_priority, priority)
