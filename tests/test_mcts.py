"""
MCTS 单元测试
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.game.state import GameState
from backend.game.board import Point
from backend.mcts.node import MCTSNode
from backend.mcts.evaluator import RandomEvaluator, NetworkEvaluator
from backend.mcts.search import MCTS, MCTSConfig, MCTSPlayer
from backend.model.network import AlphaGoZeroNetwork
from backend.config.model_config import ModelConfig


class TestMCTSNode:
    """测试 MCTS 节点"""

    @pytest.fixture
    def root_node(self):
        """创建根节点"""
        state = GameState(board_size=9)
        return MCTSNode(state=state)

    def test_create_node(self, root_node):
        """测试节点创建"""
        assert root_node.is_root
        assert root_node.is_leaf
        assert not root_node.is_expanded
        assert root_node.visit_count == 0
        assert root_node.q_value == 0.0

    def test_expand_node(self, root_node):
        """测试节点扩展"""
        # 创建一个假的策略
        num_actions = 9 * 9 + 1  # 82
        policy = np.ones(num_actions) / num_actions

        root_node.expand(policy)

        assert root_node.is_expanded
        assert not root_node.is_leaf
        assert len(root_node.children) > 0

    def test_ucb_score(self, root_node):
        """测试 UCB 分数计算"""
        # 扩展根节点
        num_actions = 82
        policy = np.ones(num_actions) / num_actions
        root_node.expand(policy)
        root_node.visit_count = 100

        # 子节点的 UCB 分数
        for child in root_node.children.values():
            score = child.ucb_score(c_puct=1.0)
            # 未访问的节点应该有较高的探索项
            assert score > 0

    def test_select_child(self, root_node):
        """测试子节点选择"""
        num_actions = 82
        policy = np.ones(num_actions) / num_actions
        root_node.expand(policy)
        root_node.visit_count = 100

        # 应该能选择一个子节点
        child = root_node.select_child(c_puct=1.0)
        assert child is not None
        assert child in root_node.children.values()

    def test_backpropagate(self, root_node):
        """测试回传更新"""
        num_actions = 82
        policy = np.ones(num_actions) / num_actions
        root_node.expand(policy)

        # 选择一个子节点
        child = list(root_node.children.values())[0]

        # 回传
        child.backpropagate(0.5)

        assert child.visit_count == 1
        assert child.value_sum == 0.5
        assert root_node.visit_count == 1
        # 父节点的价值应该是相反的（对手视角）
        assert root_node.value_sum == -0.5

    def test_get_action_probs(self, root_node):
        """测试获取动作概率"""
        num_actions = 82
        policy = np.ones(num_actions) / num_actions
        root_node.expand(policy)

        # 模拟一些访问
        children = list(root_node.children.values())
        children[0].visit_count = 10
        children[1].visit_count = 5
        children[2].visit_count = 3

        actions, probs = root_node.get_action_probs(temperature=1.0)

        assert len(actions) == len(probs)
        assert np.isclose(probs.sum(), 1.0)

    def test_get_action_probs_zero_temperature(self, root_node):
        """测试零温度的贪婪选择"""
        num_actions = 82
        policy = np.ones(num_actions) / num_actions
        root_node.expand(policy)

        children = list(root_node.children.values())
        children[0].visit_count = 10
        children[1].visit_count = 5

        actions, probs = root_node.get_action_probs(temperature=0)

        # 应该只有一个动作概率为 1
        assert np.sum(probs == 1.0) == 1
        # 访问次数最多的动作
        max_idx = np.argmax(probs)
        assert root_node.children[actions[max_idx]].visit_count == 10

    def test_add_dirichlet_noise(self, root_node):
        """测试 Dirichlet 噪声"""
        num_actions = 82
        policy = np.ones(num_actions) / num_actions
        root_node.expand(policy)

        # 记录原始先验
        original_priors = {
            action: child.prior
            for action, child in root_node.children.items()
        }

        # 添加噪声
        root_node.add_dirichlet_noise(alpha=0.3, epsilon=0.25)

        # 先验应该改变了
        for action, child in root_node.children.items():
            # 噪声会改变先验，但不应该完全不同
            assert child.prior != original_priors[action] or len(root_node.children) == 1

    def test_to_policy_target(self, root_node):
        """测试转换为策略目标"""
        num_actions = 82
        policy = np.ones(num_actions) / num_actions
        root_node.expand(policy)

        children = list(root_node.children.values())
        children[0].visit_count = 10
        children[1].visit_count = 10

        target = root_node.to_policy_target(board_size=9)

        assert target.shape == (82,)
        assert np.isclose(target.sum(), 1.0)


class TestRandomEvaluator:
    """测试随机评估器"""

    def test_evaluate(self):
        evaluator = RandomEvaluator(board_size=9)
        state = GameState(board_size=9)

        policy, value = evaluator.evaluate(state)

        assert policy.shape == (82,)
        assert np.isclose(policy.sum(), 1.0)
        assert -1 <= value <= 1

    def test_legal_moves_only(self):
        """测试只在合法动作上有概率"""
        evaluator = RandomEvaluator(board_size=9)
        state = GameState(board_size=9)

        # 落几步棋
        state.play(Point(4, 4))
        state.play(Point(4, 5))

        policy, _ = evaluator.evaluate(state)

        # 已落子位置应该没有概率（如果策略正确的话）
        legal_moves = state.get_legal_moves(include_pass=True)
        legal_indices = set(state.to_action_index(m) for m in legal_moves)

        for i in range(82):
            if i not in legal_indices:
                assert policy[i] == 0.0


class TestMCTS:
    """测试 MCTS 搜索"""

    @pytest.fixture
    def mcts(self):
        """创建 MCTS 实例"""
        evaluator = RandomEvaluator(board_size=9)
        config = MCTSConfig(
            num_simulations=50,
            c_puct=1.0,
            add_noise=False
        )
        return MCTS(evaluator, config)

    def test_search(self, mcts):
        """测试搜索"""
        state = GameState(board_size=9)
        root = mcts.search(state, num_simulations=50)

        assert root is not None
        assert root.visit_count > 0
        assert root.is_expanded

    def test_get_action_probs(self, mcts):
        """测试获取动作概率"""
        state = GameState(board_size=9)
        mcts.search(state, num_simulations=50)

        actions, probs = mcts.get_action_probs(temperature=1.0)

        assert len(actions) > 0
        assert len(actions) == len(probs)
        assert np.isclose(probs.sum(), 1.0)

    def test_get_best_action(self, mcts):
        """测试获取最佳动作"""
        state = GameState(board_size=9)
        mcts.search(state, num_simulations=50)

        action = mcts.get_best_action()

        # 动作应该是合法的
        legal_moves = state.get_legal_moves()
        assert action in legal_moves or action is None

    def test_get_policy_target(self, mcts):
        """测试获取策略目标"""
        state = GameState(board_size=9)
        mcts.search(state, num_simulations=50)

        policy = mcts.get_policy_target()

        assert policy.shape == (82,)
        assert np.isclose(policy.sum(), 1.0)

    def test_advance_to_child(self, mcts):
        """测试移动到子节点"""
        state = GameState(board_size=9)
        mcts.search(state, num_simulations=50)

        action = mcts.get_best_action()

        # 移动到子节点
        if action is not None:
            success = mcts.advance_to_child(action)
            assert success
            assert mcts.root is not None
            assert mcts.root.is_root

    def test_search_terminal_state(self, mcts):
        """测试终局状态的搜索"""
        state = GameState(board_size=9)
        # 双方连续 PASS
        state.pass_turn()
        state.pass_turn()

        assert state.is_game_over

        # 搜索应该处理终局状态
        root = mcts.search(state, num_simulations=10)
        assert root is not None


class TestMCTSPlayer:
    """测试 MCTS AI 玩家"""

    @pytest.fixture
    def player(self):
        """创建 AI 玩家"""
        evaluator = RandomEvaluator(board_size=9)
        config = MCTSConfig(
            num_simulations=50,
            temperature=1.0,
            add_noise=False
        )
        return MCTSPlayer(evaluator, config)

    def test_select_action(self, player):
        """测试选择动作"""
        state = GameState(board_size=9)
        action = player.select_action(state)

        # 动作应该是合法的
        legal_moves = state.get_legal_moves()
        assert action in legal_moves or action is None

    def test_select_action_with_probs(self, player):
        """测试选择动作并返回概率"""
        state = GameState(board_size=9)
        action, policy = player.select_action(state, return_probs=True)

        assert policy.shape == (82,)
        assert np.isclose(policy.sum(), 1.0)

    def test_get_action_with_info(self, player):
        """测试获取动作和详细信息"""
        state = GameState(board_size=9)
        info = player.get_action_with_info(state)

        assert "action" in info
        assert "policy" in info
        assert "value" in info
        assert "visits" in info
        assert "top_moves" in info


class TestNetworkEvaluator:
    """测试神经网络评估器"""

    @pytest.fixture
    def evaluator(self):
        """创建神经网络评估器"""
        config = ModelConfig.small(board_size=9)
        network = AlphaGoZeroNetwork(config)
        return NetworkEvaluator(network)

    def test_evaluate(self, evaluator):
        """测试评估"""
        state = GameState(board_size=9)
        state.play(Point(4, 4))

        policy, value = evaluator.evaluate(state)

        assert policy.shape == (82,)
        assert np.isclose(policy.sum(), 1.0, atol=1e-5)
        assert -1 <= value <= 1

    def test_evaluate_batch(self, evaluator):
        """测试批量评估"""
        states = []
        for i in range(4):
            state = GameState(board_size=9)
            if i > 0:
                state.play(Point(4, 4))
            states.append(state)

        policies, values = evaluator.evaluate_batch(states)

        assert policies.shape == (4, 82)
        assert values.shape == (4,)


class TestMCTSWithNetwork:
    """测试 MCTS 与神经网络配合"""

    @pytest.fixture
    def mcts_with_network(self):
        """创建使用神经网络的 MCTS"""
        config = ModelConfig.small(board_size=9)
        network = AlphaGoZeroNetwork(config)
        evaluator = NetworkEvaluator(network)

        mcts_config = MCTSConfig(
            num_simulations=20,  # 较少的模拟次数用于测试
            add_noise=True
        )
        return MCTS(evaluator, mcts_config)

    def test_search_with_network(self, mcts_with_network):
        """测试使用神经网络的搜索"""
        state = GameState(board_size=9)
        root = mcts_with_network.search(state)

        assert root is not None
        assert root.visit_count > 0

    def test_full_game(self, mcts_with_network):
        """测试完整对局"""
        state = GameState(board_size=9)
        max_moves = 20  # 限制步数用于测试

        for _ in range(max_moves):
            if state.is_game_over:
                break

            mcts_with_network.search(state, num_simulations=10)
            action = mcts_with_network.get_best_action()

            if action is None:
                state.pass_turn()
            else:
                success, _ = state.play(action)
                if not success:
                    state.pass_turn()

        # 应该能进行一些步数
        assert state.move_count > 0


class TestMCTSPlayerFromNetwork:
    """测试从神经网络创建 AI 玩家"""

    def test_from_network(self):
        """测试从网络创建玩家"""
        config = ModelConfig.small(board_size=9)
        network = AlphaGoZeroNetwork(config)

        mcts_config = MCTSConfig(num_simulations=20)
        player = MCTSPlayer.from_network(network, mcts_config)

        state = GameState(board_size=9)
        action = player.select_action(state)

        legal_moves = state.get_legal_moves()
        assert action in legal_moves or action is None


class TestMCTSConfig:
    """测试 MCTS 配置"""

    def test_default_config(self):
        config = MCTSConfig()
        assert config.num_simulations == 800
        assert config.c_puct == 1.0
        assert config.dirichlet_alpha == 0.03

    def test_custom_config(self):
        config = MCTSConfig(
            num_simulations=100,
            c_puct=2.0,
            temperature=0.5
        )
        assert config.num_simulations == 100
        assert config.c_puct == 2.0
        assert config.temperature == 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
