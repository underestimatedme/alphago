"""
神经网络评估器

用于 MCTS 中的状态评估
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Tuple, Optional
import numpy as np
import torch

from ..game.state import GameState
from ..model.network import AlphaGoZeroNetwork


class Evaluator(ABC):
    """评估器基类"""

    @abstractmethod
    def evaluate(self, state: GameState) -> Tuple[np.ndarray, float]:
        """
        评估游戏状态

        Args:
            state: 游戏状态

        Returns:
            (policy, value):
                - policy: 动作概率分布 [board_size^2 + 1]
                - value: 状态价值 [-1, +1]
        """
        pass


class NetworkEvaluator(Evaluator):
    """
    神经网络评估器

    使用 AlphaGo Zero 神经网络进行状态评估
    """

    def __init__(
        self,
        network: AlphaGoZeroNetwork,
        device: Optional[torch.device] = None,
        use_cache: bool = True,
        cache_size: int = 10000
    ):
        """
        初始化评估器

        Args:
            network: AlphaGo Zero 神经网络
            device: 计算设备
            use_cache: 是否使用缓存
            cache_size: 缓存大小
        """
        self.network = network
        self.device = device or next(network.parameters()).device
        self.network.eval()
        self.use_cache = use_cache
        self.cache_size = cache_size
        self._cache: dict[int, Tuple[np.ndarray, float]] = {}

    def clear_cache(self):
        """清空缓存"""
        self._cache.clear()

    def evaluate(self, state: GameState) -> Tuple[np.ndarray, float]:
        """
        使用神经网络评估状态

        Args:
            state: 游戏状态

        Returns:
            (policy, value)
        """
        # 检查缓存
        if self.use_cache:
            state_hash = state.board.hash
            if state_hash in self._cache:
                return self._cache[state_hash]

        # 获取特征
        features = state.to_feature_planes()

        # 预测
        policy, value = self.network.predict_single(features, device=self.device)

        # 存入缓存
        if self.use_cache:
            if len(self._cache) >= self.cache_size:
                # 简单策略：清空一半缓存
                keys = list(self._cache.keys())[:self.cache_size // 2]
                for k in keys:
                    del self._cache[k]
            self._cache[state_hash] = (policy, value)

        return policy, value

    def evaluate_batch(
        self,
        states: list[GameState]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        批量评估多个状态

        Args:
            states: 游戏状态列表

        Returns:
            (policies, values):
                - policies: [batch, num_actions]
                - values: [batch]
        """
        if not states:
            return np.array([]), np.array([])

        # 收集特征
        features = np.stack([s.to_feature_planes() for s in states])

        # 转换为 tensor
        x = torch.from_numpy(features).float().to(self.device)

        # 批量预测
        with torch.no_grad():
            policy_probs, values = self.network.predict(x)

        policies = policy_probs.cpu().numpy()
        values = values.cpu().numpy().flatten()

        return policies, values


class RandomEvaluator(Evaluator):
    """
    随机评估器

    用于测试和基准比较
    """

    def __init__(self, board_size: int = 19):
        self.board_size = board_size
        self.num_actions = board_size * board_size + 1

    def evaluate(self, state: GameState) -> Tuple[np.ndarray, float]:
        """
        随机评估

        Returns:
            均匀分布的策略和随机价值
        """
        # 获取合法动作
        legal_moves = state.get_legal_moves(include_pass=True)
        legal_indices = [state.to_action_index(m) for m in legal_moves]

        # 在合法动作上均匀分布
        policy = np.zeros(self.num_actions, dtype=np.float32)
        if legal_indices:
            prob = 1.0 / len(legal_indices)
            for idx in legal_indices:
                policy[idx] = prob

        # 随机价值
        value = np.random.uniform(-1, 1)

        return policy, value


class RolloutEvaluator(Evaluator):
    """
    随机 Rollout 评估器

    使用随机走子模拟到终局来评估状态
    """

    def __init__(
        self,
        board_size: int = 19,
        num_rollouts: int = 1,
        max_moves: int = 500
    ):
        self.board_size = board_size
        self.num_actions = board_size * board_size + 1
        self.num_rollouts = num_rollouts
        self.max_moves = max_moves

    def evaluate(self, state: GameState) -> Tuple[np.ndarray, float]:
        """
        使用随机 rollout 评估

        Returns:
            均匀策略和 rollout 平均价值
        """
        # 策略：在合法动作上均匀分布
        legal_moves = state.get_legal_moves(include_pass=True)
        legal_indices = [state.to_action_index(m) for m in legal_moves]

        policy = np.zeros(self.num_actions, dtype=np.float32)
        if legal_indices:
            prob = 1.0 / len(legal_indices)
            for idx in legal_indices:
                policy[idx] = prob

        # 价值：多次 rollout 的平均
        values = []
        current_player = state.current_player

        for _ in range(self.num_rollouts):
            value = self._rollout(state.copy(), current_player)
            values.append(value)

        avg_value = np.mean(values)

        return policy, avg_value

    def _rollout(self, state: GameState, original_player) -> float:
        """执行一次随机 rollout"""
        moves = 0

        while not state.is_game_over and moves < self.max_moves:
            legal_moves = state.get_legal_moves(include_pass=True)
            if not legal_moves:
                break

            # 随机选择动作
            move = np.random.choice(len(legal_moves))
            state.play(legal_moves[move])
            moves += 1

        # 计算结果
        if state.is_game_over and state.result:
            if state.result.winner == original_player:
                return 1.0
            elif state.result.winner is not None:
                return -1.0

        return 0.0
