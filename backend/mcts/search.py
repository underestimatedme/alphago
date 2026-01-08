"""
MCTS 搜索算法

实现 AlphaGo Zero 使用的蒙特卡洛树搜索
"""

from __future__ import annotations
from typing import Optional, Tuple, List
import numpy as np
from dataclasses import dataclass

from ..game.state import GameState
from ..game.board import Point
from .node import MCTSNode
from .evaluator import Evaluator, NetworkEvaluator


@dataclass
class MCTSConfig:
    """MCTS 配置"""
    num_simulations: int = 800  # 每步模拟次数
    c_puct: float = 1.0  # UCB 探索常数
    dirichlet_alpha: float = 0.03  # Dirichlet 噪声参数
    dirichlet_epsilon: float = 0.25  # 噪声混合比例
    temperature: float = 1.0  # 动作选择温度
    add_noise: bool = True  # 是否添加噪声


class MCTS:
    """
    蒙特卡洛树搜索

    AlphaGo Zero MCTS 算法:
    1. Selection: 从根节点按 UCB 选择到叶节点
    2. Expansion: 使用神经网络扩展叶节点
    3. Evaluation: 获取神经网络的价值评估
    4. Backpropagation: 更新路径上所有节点的统计信息
    """

    def __init__(
        self,
        evaluator: Evaluator,
        config: Optional[MCTSConfig] = None
    ):
        """
        初始化 MCTS

        Args:
            evaluator: 状态评估器
            config: MCTS 配置
        """
        self.evaluator = evaluator
        self.config = config or MCTSConfig()
        self.root: Optional[MCTSNode] = None

    def search(
        self,
        state: GameState,
        num_simulations: Optional[int] = None,
        add_noise: Optional[bool] = None
    ) -> MCTSNode:
        """
        执行 MCTS 搜索

        Args:
            state: 当前游戏状态
            num_simulations: 模拟次数（覆盖配置）
            add_noise: 是否添加噪声（覆盖配置）

        Returns:
            搜索后的根节点
        """
        num_simulations = num_simulations or self.config.num_simulations
        add_noise = add_noise if add_noise is not None else self.config.add_noise

        # 创建根节点
        self.root = MCTSNode(state=state.copy())

        # 扩展根节点
        policy, value = self.evaluator.evaluate(self.root.state)
        self.root.expand(policy)

        # 添加 Dirichlet 噪声增加探索
        if add_noise:
            self.root.add_dirichlet_noise(
                alpha=self.config.dirichlet_alpha,
                epsilon=self.config.dirichlet_epsilon
            )

        # 执行模拟
        for _ in range(num_simulations):
            self._simulate()

        return self.root

    def _simulate(self) -> None:
        """执行一次 MCTS 模拟"""
        node = self.root

        # 1. Selection: 选择到叶节点
        while node.is_expanded and not node.state.is_game_over:
            node = node.select_child(self.config.c_puct)

        # 2. Evaluation & Expansion
        if node.state.is_game_over:
            # 终局状态
            value = self._get_terminal_value(node)
        else:
            # 使用神经网络评估
            policy, value = self.evaluator.evaluate(node.state)

            # 扩展节点
            node.expand(policy)

        # 3. Backpropagation: 回传更新
        node.backpropagate(value)

    def _get_terminal_value(self, node: MCTSNode) -> float:
        """获取终局状态的价值"""
        result = node.state.result
        if result is None:
            return 0.0

        current_player = node.state.current_player.opponent  # 最后落子的玩家
        if result.winner == current_player:
            return 1.0
        elif result.winner is not None:
            return -1.0
        return 0.0

    def get_action_probs(
        self,
        temperature: Optional[float] = None
    ) -> Tuple[List[Optional[Point]], np.ndarray]:
        """
        获取动作概率分布

        Args:
            temperature: 温度参数（覆盖配置）

        Returns:
            (动作列表, 概率数组)
        """
        if self.root is None:
            raise ValueError("Must call search() first")

        temperature = temperature if temperature is not None else self.config.temperature
        return self.root.get_action_probs(temperature)

    def get_best_action(self) -> Optional[Point]:
        """
        获取最佳动作

        Returns:
            访问次数最多的动作
        """
        if self.root is None:
            raise ValueError("Must call search() first")

        return self.root.get_best_action()

    def get_policy_target(self) -> np.ndarray:
        """
        获取训练用的策略目标

        Returns:
            策略概率分布
        """
        if self.root is None:
            raise ValueError("Must call search() first")

        return self.root.to_policy_target(self.root.state.board_size)

    def advance_to_child(self, action: Optional[Point]) -> bool:
        """
        将根节点移动到指定的子节点

        用于复用搜索树

        Args:
            action: 选择的动作

        Returns:
            是否成功移动
        """
        if self.root is None or action not in self.root.children:
            return False

        # 移动到子节点
        self.root = self.root.children[action]
        self.root.parent = None

        return True

    def get_stats(self) -> dict:
        """获取搜索统计信息"""
        if self.root is None:
            return {}

        return {
            "root_visits": self.root.visit_count,
            "root_value": self.root.q_value,
            "num_children": len(self.root.children),
            "top_moves": self._get_top_moves(5)
        }

    def _get_top_moves(self, n: int) -> List[dict]:
        """获取访问次数最多的 n 个动作"""
        if self.root is None or not self.root.children:
            return []

        sorted_children = sorted(
            self.root.children.items(),
            key=lambda x: x[1].visit_count,
            reverse=True
        )[:n]

        return [
            {
                "action": str(action) if action else "PASS",
                "visits": child.visit_count,
                "q_value": child.q_value,
                "prior": child.prior
            }
            for action, child in sorted_children
        ]


class MCTSPlayer:
    """
    MCTS AI 玩家

    封装 MCTS 搜索，提供简单的 AI 接口
    """

    def __init__(
        self,
        evaluator: Evaluator,
        config: Optional[MCTSConfig] = None
    ):
        """
        初始化 AI 玩家

        Args:
            evaluator: 状态评估器
            config: MCTS 配置
        """
        self.mcts = MCTS(evaluator, config)
        self.config = config or MCTSConfig()

    def select_action(
        self,
        state: GameState,
        temperature: Optional[float] = None,
        return_probs: bool = False
    ) -> Optional[Point] | Tuple[Optional[Point], np.ndarray]:
        """
        选择动作

        Args:
            state: 游戏状态
            temperature: 温度参数
            return_probs: 是否返回概率分布

        Returns:
            选择的动作，或 (动作, 概率分布)
        """
        # 执行搜索
        self.mcts.search(state)

        # 获取动作概率
        temperature = temperature if temperature is not None else self.config.temperature
        actions, probs = self.mcts.get_action_probs(temperature)

        if not actions:
            action = None
        elif temperature == 0:
            # 贪婪选择
            action = actions[np.argmax(probs)]
        else:
            # 按概率采样
            idx = np.random.choice(len(actions), p=probs)
            action = actions[idx]

        if return_probs:
            policy = self.mcts.get_policy_target()
            return action, policy

        return action

    def get_action_with_info(
        self,
        state: GameState,
        temperature: Optional[float] = None
    ) -> dict:
        """
        选择动作并返回详细信息

        Args:
            state: 游戏状态
            temperature: 温度参数

        Returns:
            包含动作和搜索信息的字典
        """
        # 执行搜索
        self.mcts.search(state)

        # 获取最佳动作
        temperature = temperature if temperature is not None else self.config.temperature
        actions, probs = self.mcts.get_action_probs(temperature)

        if not actions:
            action = None
        elif temperature == 0:
            action = actions[np.argmax(probs)]
        else:
            idx = np.random.choice(len(actions), p=probs)
            action = actions[idx]

        # 收集信息
        stats = self.mcts.get_stats()

        return {
            "action": action,
            "policy": self.mcts.get_policy_target(),
            "value": self.mcts.root.q_value if self.mcts.root else 0.0,
            "visits": self.mcts.root.visit_count if self.mcts.root else 0,
            "top_moves": stats.get("top_moves", [])
        }

    @classmethod
    def from_network(
        cls,
        network,
        config: Optional[MCTSConfig] = None,
        device=None
    ) -> MCTSPlayer:
        """
        从神经网络创建 AI 玩家

        Args:
            network: AlphaGo Zero 神经网络
            config: MCTS 配置
            device: 计算设备

        Returns:
            MCTSPlayer 实例
        """
        evaluator = NetworkEvaluator(network, device)
        return cls(evaluator, config)
