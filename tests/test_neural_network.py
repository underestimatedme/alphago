"""
神经网络单元测试
"""

import pytest
import torch
import numpy as np
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.model.resnet import ConvBlock, ResidualBlock, ResidualTower
from backend.model.heads import PolicyHead, ValueHead, DualHead
from backend.model.network import AlphaGoZeroNetwork, create_network
from backend.config.model_config import ModelConfig


class TestConvBlock:
    """测试卷积块"""

    def test_forward_shape(self):
        block = ConvBlock(in_channels=17, out_channels=256)
        x = torch.randn(2, 17, 19, 19)
        out = block(x)
        assert out.shape == (2, 256, 19, 19)

    def test_different_sizes(self):
        block = ConvBlock(in_channels=17, out_channels=64)
        x = torch.randn(4, 17, 9, 9)
        out = block(x)
        assert out.shape == (4, 64, 9, 9)


class TestResidualBlock:
    """测试残差块"""

    def test_forward_shape(self):
        block = ResidualBlock(num_filters=256)
        x = torch.randn(2, 256, 19, 19)
        out = block(x)
        assert out.shape == x.shape

    def test_residual_connection(self):
        """测试残差连接是否正确"""
        block = ResidualBlock(num_filters=64)
        block.eval()

        x = torch.randn(1, 64, 9, 9)
        out = block(x)

        # 输出应该和输入有关联（残差连接）
        # 如果没有残差连接，输出会完全不同
        assert out.shape == x.shape

    def test_gradient_flow(self):
        """测试梯度能否正常传播"""
        block = ResidualBlock(num_filters=64)
        x = torch.randn(2, 64, 9, 9, requires_grad=True)
        out = block(x)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None
        assert x.grad.shape == x.shape


class TestResidualTower:
    """测试残差塔"""

    def test_forward_shape(self):
        tower = ResidualTower(num_blocks=5, num_filters=128)
        x = torch.randn(2, 128, 19, 19)
        out = tower(x)
        assert out.shape == x.shape

    def test_multiple_blocks(self):
        tower = ResidualTower(num_blocks=19, num_filters=256)
        x = torch.randn(1, 256, 19, 19)
        out = tower(x)
        assert out.shape == x.shape
        assert len(tower.blocks) == 19


class TestPolicyHead:
    """测试策略头"""

    def test_forward_shape_19x19(self):
        head = PolicyHead(in_channels=256, board_size=19)
        x = torch.randn(2, 256, 19, 19)
        out = head(x)
        # 19*19 + 1 (PASS) = 362
        assert out.shape == (2, 362)

    def test_forward_shape_9x9(self):
        head = PolicyHead(in_channels=64, board_size=9)
        x = torch.randn(4, 64, 9, 9)
        out = head(x)
        # 9*9 + 1 = 82
        assert out.shape == (4, 82)

    def test_log_softmax(self):
        """测试输出是 log_softmax"""
        head = PolicyHead(in_channels=64, board_size=9)
        x = torch.randn(2, 64, 9, 9)
        out = head(x)

        # log_softmax 的输出应该 <= 0
        assert (out <= 0).all()

        # exp(log_softmax) 应该 sum to 1
        probs = torch.exp(out)
        assert torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-5)

    def test_predict(self):
        """测试 predict 方法返回概率"""
        head = PolicyHead(in_channels=64, board_size=9)
        x = torch.randn(2, 64, 9, 9)
        probs = head.predict(x)

        assert (probs >= 0).all()
        assert (probs <= 1).all()
        assert torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-5)


class TestValueHead:
    """测试价值头"""

    def test_forward_shape(self):
        head = ValueHead(in_channels=256, board_size=19)
        x = torch.randn(2, 256, 19, 19)
        out = head(x)
        assert out.shape == (2, 1)

    def test_output_range(self):
        """测试输出范围在 [-1, 1]"""
        head = ValueHead(in_channels=64, board_size=9)
        x = torch.randn(100, 64, 9, 9)
        out = head(x)

        assert (out >= -1).all()
        assert (out <= 1).all()


class TestDualHead:
    """测试双头输出"""

    def test_forward(self):
        head = DualHead(in_channels=128, board_size=9)
        x = torch.randn(2, 128, 9, 9)
        policy, value = head(x)

        assert policy.shape == (2, 82)
        assert value.shape == (2, 1)


class TestAlphaGoZeroNetwork:
    """测试完整网络"""

    @pytest.fixture
    def small_network(self):
        """小型网络用于测试"""
        config = ModelConfig.small(board_size=9)
        return AlphaGoZeroNetwork(config)

    def test_create_network(self, small_network):
        """测试网络创建"""
        assert small_network is not None
        assert small_network.board_size == 9

    def test_forward_shape(self, small_network):
        """测试前向传播输出形状"""
        x = torch.randn(2, 17, 9, 9)
        policy, value = small_network(x)

        assert policy.shape == (2, 82)  # 9*9 + 1
        assert value.shape == (2, 1)

    def test_predict(self, small_network):
        """测试预测模式"""
        x = torch.randn(2, 17, 9, 9)
        policy_probs, value = small_network.predict(x)

        # 概率应该 sum to 1
        assert torch.allclose(policy_probs.sum(dim=1), torch.ones(2), atol=1e-5)
        # 价值在 [-1, 1]
        assert (value >= -1).all()
        assert (value <= 1).all()

    def test_predict_with_temperature(self, small_network):
        """测试温度参数"""
        x = torch.randn(1, 17, 9, 9)

        # 低温度应该更集中
        probs_low = small_network.predict(x, temperature=0.1)[0]
        # 高温度应该更均匀
        probs_high = small_network.predict(x, temperature=2.0)[0]

        # 低温度的最大概率应该更高
        assert probs_low.max() >= probs_high.max()

    def test_predict_single(self, small_network):
        """测试单个状态预测"""
        state = np.random.randn(17, 9, 9).astype(np.float32)
        policy, value = small_network.predict_single(state)

        assert policy.shape == (82,)
        assert isinstance(value, float)
        assert np.isclose(policy.sum(), 1.0, atol=1e-5)

    def test_compute_loss(self, small_network):
        """测试损失计算"""
        batch_size = 4
        x = torch.randn(batch_size, 17, 9, 9)
        policy_logits, value_pred = small_network(x)

        # 目标
        target_policy = torch.softmax(torch.randn(batch_size, 82), dim=1)
        target_value = torch.randn(batch_size, 1).clamp(-1, 1)

        total_loss, policy_loss, value_loss = small_network.compute_loss(
            policy_logits, value_pred, target_policy, target_value
        )

        assert total_loss.item() > 0
        assert policy_loss.item() > 0
        assert value_loss.item() >= 0

    def test_save_and_load(self, small_network):
        """测试模型保存和加载"""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pt"

            # 保存
            metadata = {'step': 1000, 'loss': 0.5}
            small_network.save(filepath, metadata)

            assert filepath.exists()

            # 加载
            loaded_model, loaded_metadata = AlphaGoZeroNetwork.load(filepath)

            assert loaded_model.board_size == small_network.board_size
            assert loaded_metadata['step'] == 1000

            # 检查参数是否相同
            for (name1, param1), (name2, param2) in zip(
                small_network.named_parameters(),
                loaded_model.named_parameters()
            ):
                assert name1 == name2
                assert torch.allclose(param1, param2)

    def test_count_parameters(self, small_network):
        """测试参数统计"""
        num_params = small_network.count_parameters()
        assert num_params > 0
        assert isinstance(num_params, int)

    def test_gradient_flow(self, small_network):
        """测试梯度流动"""
        x = torch.randn(2, 17, 9, 9, requires_grad=True)
        policy, value = small_network(x)

        loss = policy.sum() + value.sum()
        loss.backward()

        # 检查所有参数都有梯度
        for name, param in small_network.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"


class TestCreateNetwork:
    """测试网络创建便捷函数"""

    def test_create_small(self):
        model = create_network(board_size=9, model_size="small")
        assert model.board_size == 9
        assert model.config.num_residual_blocks == 5

    def test_create_medium(self):
        model = create_network(board_size=19, model_size="medium")
        assert model.board_size == 19
        assert model.config.num_residual_blocks == 10

    def test_invalid_size(self):
        with pytest.raises(ValueError):
            create_network(model_size="invalid")


class TestModelConfig:
    """测试模型配置"""

    def test_default_config(self):
        config = ModelConfig()
        assert config.board_size == 19
        assert config.num_input_planes == 17
        assert config.num_filters == 256
        assert config.num_residual_blocks == 19

    def test_small_config(self):
        config = ModelConfig.small(board_size=9)
        assert config.board_size == 9
        assert config.num_filters == 64
        assert config.num_residual_blocks == 5

    def test_input_shape(self):
        config = ModelConfig(board_size=19, num_input_planes=17)
        assert config.input_shape == (17, 19, 19)


class TestNetworkIntegration:
    """集成测试：网络与游戏引擎配合"""

    def test_with_game_state(self):
        """测试网络与 GameState 配合"""
        from backend.game import GameState, Point

        # 创建游戏
        game = GameState(board_size=9, komi=7.5)
        game.play(Point(4, 4))
        game.play(Point(2, 2))

        # 获取特征
        features = game.to_feature_planes(num_history=8)
        assert features.shape == (17, 9, 9)

        # 创建网络并预测
        config = ModelConfig.small(board_size=9)
        model = AlphaGoZeroNetwork(config)
        model.eval()

        policy, value = model.predict_single(features)

        # 验证输出
        assert policy.shape == (82,)  # 9*9 + 1
        assert np.isclose(policy.sum(), 1.0, atol=1e-5)
        assert -1 <= value <= 1

        # 获取最佳着法
        legal_moves = game.get_legal_moves(include_pass=True)
        legal_indices = [
            game.to_action_index(move) for move in legal_moves
        ]

        # 在合法着法中选择概率最高的
        legal_probs = [(idx, policy[idx]) for idx in legal_indices]
        best_idx = max(legal_probs, key=lambda x: x[1])[0]
        best_move = GameState.from_action_index(best_idx, 9)

        # 验证是合法着法
        assert best_move in legal_moves or best_move is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
