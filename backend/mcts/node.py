"""
MCTS 搜索树节点

实现 AlphaGo Zero 使用的 MCTS 节点结构
"""

from __future__ import annotations
from typing import Optional, Dict, List, Tuple
import numpy as np
import math

from ..game.board import Point
from ..game.state import GameState


class MCTSNode:
    """
    蒙特卡洛树搜索节点

    每个节点代表一个游戏状态，存储:
    - 访问次数 N(s)
    - 总价值 W(s)
    - 先验概率 P(s,a)
    - 子节点
    """

    def __init__(
        self,
        state: GameState,
        parent: Optional[MCTSNode] = None,
        action: Optional[Point] = None,
        prior: float = 0.0
    ):
        """
        初始化节点

        Args:
            state: 游戏状态
            parent: 父节点
            action: 到达此节点的动作 (None 表示 PASS)
            prior: 先验概率 P(s,a)
        """
        self.state = state
        self.parent = parent
        self.action = action  # 导致此状态的动作
        self.prior = prior  # 先验概率 P(s,a)

        # 统计信息
        self.visit_count = 0  # N(s,a)
        self.value_sum = 0.0  # W(s,a) - 累计价值
        self.children: Dict[Optional[Point], MCTSNode] = {}  # 子节点

        # 是否已扩展
        self._expanded = False

    @property
    def is_expanded(self) -> bool:
        """是否已扩展"""
        return self._expanded

    @property
    def is_leaf(self) -> bool:
        """是否是叶节点"""
        return not self._expanded or len(self.children) == 0

    @property
    def is_root(self) -> bool:
        """是否是根节点"""
        return self.parent is None

    @property
    def q_value(self) -> float:
        """
        平均价值 Q(s,a) = W(s,a) / N(s,a)

        Returns:
            平均价值，未访问时返回 0
        """
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def ucb_score(self, c_puct: float = 1.0) -> float:
        """
        计算 UCB 分数

        AlphaGo Zero 使用的 PUCT 公式:
            UCB(s,a) = Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))

        Args:
            c_puct: 探索常数

        Returns:
            UCB 分数
        """
        if self.parent is None:
            return 0.0

        # 探索项
        exploration = c_puct * self.prior * math.sqrt(self.parent.visit_count) / (1 + self.visit_count)

        return self.q_value + exploration

    def select_child(self, c_puct: float = 1.0) -> MCTSNode:
        """
        选择 UCB 分数最高的子节点

        Args:
            c_puct: 探索常数

        Returns:
            UCB 分数最高的子节点
        """
        if not self.children:
            raise ValueError("No children to select from")

        return max(
            self.children.values(),
            key=lambda child: child.ucb_score(c_puct)
        )

    def expand(self, action_probs: np.ndarray) -> None:
        """
        扩展节点，创建所有合法动作的子节点

        Args:
            action_probs: 神经网络输出的动作概率 [board_size^2 + 1]
        """
        if self._expanded:
            return

        legal_moves = self.state.get_legal_moves(include_pass=True)

        for move in legal_moves:
            action_idx = self.state.to_action_index(move)
            prior = float(action_probs[action_idx])

            # 创建子状态
            child_state = self.state.copy()
            child_state.play(move)

            # 创建子节点
            child = MCTSNode(
                state=child_state,
                parent=self,
                action=move,
                prior=prior
            )
            self.children[move] = child

        self._expanded = True

    def backpropagate(self, value: float) -> None:
        """
        回传更新

        从当前节点向上更新所有祖先节点的统计信息

        Args:
            value: 评估值（从当前玩家视角）
        """
        node = self
        # 需要交替翻转价值，因为父子节点是不同玩家
        current_value = value

        while node is not None:
            node.visit_count += 1
            node.value_sum += current_value
            # 切换到对手视角
            current_value = -current_value
            node = node.parent

    def get_action_probs(
        self,
        temperature: float = 1.0
    ) -> Tuple[List[Optional[Point]], np.ndarray]:
        """
        根据访问次数获取动作概率分布

        Args:
            temperature: 温度参数
                - temperature=1.0: 概率与访问次数成正比
                - temperature→0: 选择访问次数最多的动作
                - temperature>1: 更均匀的分布

        Returns:
            (动作列表, 概率数组)
        """
        if not self.children:
            return [], np.array([])

        actions = list(self.children.keys())
        visits = np.array([self.children[a].visit_count for a in actions], dtype=np.float32)

        if temperature == 0:
            # 贪婪选择
            probs = np.zeros_like(visits)
            probs[np.argmax(visits)] = 1.0
        else:
            # 温度调整
            visits_temp = visits ** (1.0 / temperature)
            probs = visits_temp / visits_temp.sum()

        return actions, probs

    def get_best_action(self) -> Optional[Point]:
        """
        获取最佳动作（访问次数最多的）

        Returns:
            最佳动作
        """
        if not self.children:
            return None

        return max(
            self.children.keys(),
            key=lambda a: self.children[a].visit_count
        )

    def to_policy_target(self, board_size: int) -> np.ndarray:
        """
        转换为训练用的策略目标

        Args:
            board_size: 棋盘大小

        Returns:
            策略概率分布 [board_size^2 + 1]
        """
        num_actions = board_size * board_size + 1
        policy = np.zeros(num_actions, dtype=np.float32)

        total_visits = sum(child.visit_count for child in self.children.values())

        if total_visits > 0:
            for action, child in self.children.items():
                action_idx = self.state.to_action_index(action)
                policy[action_idx] = child.visit_count / total_visits

        return policy

    def add_dirichlet_noise(
        self,
        alpha: float = 0.03,
        epsilon: float = 0.25
    ) -> None:
        """
        给根节点添加 Dirichlet 噪声以增加探索

        AlphaGo Zero 使用:
            P(s,a) = (1-ε)p_a + ε*η_a
        其中 η ~ Dir(α)

        Args:
            alpha: Dirichlet 分布参数 (19路用0.03, 9路用0.3)
            epsilon: 噪声混合比例
        """
        if not self.children:
            return

        actions = list(self.children.keys())
        noise = np.random.dirichlet([alpha] * len(actions))

        for action, eta in zip(actions, noise):
            child = self.children[action]
            child.prior = (1 - epsilon) * child.prior + epsilon * eta

    def __repr__(self) -> str:
        return (
            f"MCTSNode(action={self.action}, "
            f"visits={self.visit_count}, "
            f"Q={self.q_value:.3f}, "
            f"P={self.prior:.3f})"
        )

    def tree_stats(self, depth: int = 0, max_depth: int = 3) -> str:
        """
        打印树的统计信息（调试用）

        Args:
            depth: 当前深度
            max_depth: 最大显示深度

        Returns:
            树的字符串表示
        """
        indent = "  " * depth
        action_str = "ROOT" if self.action is None and self.is_root else str(self.action)

        lines = [
            f"{indent}{action_str}: N={self.visit_count}, Q={self.q_value:.3f}, P={self.prior:.3f}"
        ]

        if depth < max_depth and self.children:
            # 只显示访问次数最多的几个子节点
            sorted_children = sorted(
                self.children.values(),
                key=lambda c: c.visit_count,
                reverse=True
            )[:5]

            for child in sorted_children:
                lines.append(child.tree_stats(depth + 1, max_depth))

        return "\n".join(lines)
