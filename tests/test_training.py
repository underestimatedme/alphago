"""
训练系统单元测试
"""

import pytest
import numpy as np
import tempfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.game.state import GameState
from backend.game.board import Point
from backend.model.network import AlphaGoZeroNetwork
from backend.config.model_config import ModelConfig
from backend.training.replay_buffer import (
    ReplayBuffer, TrainingSample, GameRecord, PrioritizedReplayBuffer
)
from backend.training.self_play import SelfPlayWorker, SelfPlayConfig
from backend.training.evaluator import ModelEvaluator, EloRating


class TestTrainingSample:
    """测试训练样本"""

    def test_create_sample(self):
        state = np.random.randn(17, 9, 9).astype(np.float32)
        policy = np.random.dirichlet(np.ones(82))
        value = 1.0

        sample = TrainingSample(state=state, policy=policy, value=value)

        assert sample.state.shape == (17, 9, 9)
        assert sample.policy.shape == (82,)
        assert sample.value == 1.0

    def test_to_tuple(self):
        state = np.random.randn(17, 9, 9).astype(np.float32)
        policy = np.random.dirichlet(np.ones(82))
        value = -1.0

        sample = TrainingSample(state=state, policy=policy, value=value)
        s, p, v = sample.to_tuple()

        assert np.array_equal(s, state)
        assert np.array_equal(p, policy)
        assert v == value


class TestGameRecord:
    """测试对局记录"""

    def test_create_record(self):
        states = [np.random.randn(17, 9, 9).astype(np.float32) for _ in range(10)]
        policies = [np.random.dirichlet(np.ones(82)) for _ in range(10)]
        winner = 1  # 黑赢

        record = GameRecord(
            board_size=9,
            states=states,
            policies=policies,
            winner=winner
        )

        assert len(record) == 10
        assert record.winner == 1

    def test_to_samples_black_wins(self):
        """测试黑棋胜时的样本转换"""
        states = [np.random.randn(17, 9, 9).astype(np.float32) for _ in range(4)]
        policies = [np.random.dirichlet(np.ones(82)) for _ in range(4)]
        winner = 1  # 黑赢

        record = GameRecord(
            board_size=9,
            states=states,
            policies=policies,
            winner=winner
        )

        samples = record.to_samples()

        assert len(samples) == 4
        # 黑棋视角 (步数0, 2): value=1
        assert samples[0].value == 1.0
        assert samples[2].value == 1.0
        # 白棋视角 (步数1, 3): value=-1
        assert samples[1].value == -1.0
        assert samples[3].value == -1.0

    def test_to_samples_white_wins(self):
        """测试白棋胜时的样本转换"""
        states = [np.random.randn(17, 9, 9).astype(np.float32) for _ in range(4)]
        policies = [np.random.dirichlet(np.ones(82)) for _ in range(4)]
        winner = -1  # 白赢

        record = GameRecord(
            board_size=9,
            states=states,
            policies=policies,
            winner=winner
        )

        samples = record.to_samples()

        # 黑棋视角: value=-1
        assert samples[0].value == -1.0
        # 白棋视角: value=1
        assert samples[1].value == 1.0

    def test_to_samples_draw(self):
        """测试和棋时的样本转换"""
        states = [np.random.randn(17, 9, 9).astype(np.float32) for _ in range(4)]
        policies = [np.random.dirichlet(np.ones(82)) for _ in range(4)]
        winner = 0  # 和棋

        record = GameRecord(
            board_size=9,
            states=states,
            policies=policies,
            winner=winner
        )

        samples = record.to_samples()

        for sample in samples:
            assert sample.value == 0.0


class TestReplayBuffer:
    """测试经验回放池"""

    @pytest.fixture
    def buffer(self):
        return ReplayBuffer(capacity=1000)

    def test_add_sample(self, buffer):
        sample = TrainingSample(
            state=np.random.randn(17, 9, 9).astype(np.float32),
            policy=np.random.dirichlet(np.ones(82)),
            value=1.0
        )

        buffer.add_sample(sample)
        assert len(buffer) == 1

    def test_add_game(self, buffer):
        states = [np.random.randn(17, 9, 9).astype(np.float32) for _ in range(10)]
        policies = [np.random.dirichlet(np.ones(82)) for _ in range(10)]

        record = GameRecord(
            board_size=9,
            states=states,
            policies=policies,
            winner=1
        )

        buffer.add_game(record)

        assert len(buffer) == 10
        assert buffer.game_count == 1

    def test_sample(self, buffer):
        # 添加足够的样本
        for _ in range(100):
            sample = TrainingSample(
                state=np.random.randn(17, 9, 9).astype(np.float32),
                policy=np.random.dirichlet(np.ones(82)),
                value=np.random.choice([-1, 0, 1])
            )
            buffer.add_sample(sample)

        # 采样
        states, policies, values = buffer.sample(batch_size=32)

        assert states.shape == (32, 17, 9, 9)
        assert policies.shape == (32, 82)
        assert values.shape == (32, 1)

    def test_sample_insufficient(self, buffer):
        """测试样本不足时的采样"""
        sample = TrainingSample(
            state=np.random.randn(17, 9, 9).astype(np.float32),
            policy=np.random.dirichlet(np.ones(82)),
            value=1.0
        )
        buffer.add_sample(sample)

        with pytest.raises(ValueError):
            buffer.sample(batch_size=10)

    def test_capacity(self):
        """测试容量限制"""
        buffer = ReplayBuffer(capacity=10)

        for i in range(20):
            sample = TrainingSample(
                state=np.ones((17, 9, 9)).astype(np.float32) * i,
                policy=np.random.dirichlet(np.ones(82)),
                value=1.0
            )
            buffer.add_sample(sample)

        assert len(buffer) == 10
        # 应该只保留最新的10个
        assert buffer.buffer[-1].state[0, 0, 0] == 19

    def test_save_and_load(self, buffer):
        # 添加一些数据
        for _ in range(50):
            sample = TrainingSample(
                state=np.random.randn(17, 9, 9).astype(np.float32),
                policy=np.random.dirichlet(np.ones(82)),
                value=np.random.choice([-1, 0, 1])
            )
            buffer.add_sample(sample)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "buffer.pkl.gz"

            # 保存
            buffer.save(filepath)
            assert filepath.exists()

            # 加载
            loaded = ReplayBuffer.load(filepath)

            assert len(loaded) == len(buffer)
            assert loaded.capacity == buffer.capacity

    def test_iterate_batches(self, buffer):
        # 添加数据
        for _ in range(100):
            sample = TrainingSample(
                state=np.random.randn(17, 9, 9).astype(np.float32),
                policy=np.random.dirichlet(np.ones(82)),
                value=1.0
            )
            buffer.add_sample(sample)

        # 迭代批次
        batch_count = 0
        for states, policies, values in buffer.iterate_batches(batch_size=32):
            assert states.shape[0] == 32
            batch_count += 1

        assert batch_count == 3  # 100 // 32 = 3

    def test_statistics(self, buffer):
        # 添加数据
        for v in [1, 1, 1, -1, -1, 0]:
            sample = TrainingSample(
                state=np.random.randn(17, 9, 9).astype(np.float32),
                policy=np.random.dirichlet(np.ones(82)),
                value=v
            )
            buffer.add_sample(sample)

        stats = buffer.get_statistics()

        assert stats['size'] == 6
        assert abs(stats['black_win_rate'] - 0.5) < 0.01
        assert abs(stats['white_win_rate'] - 1/3) < 0.01


class TestPrioritizedReplayBuffer:
    """测试优先经验回放池"""

    def test_add_with_priority(self):
        buffer = PrioritizedReplayBuffer(capacity=100)

        sample = TrainingSample(
            state=np.random.randn(17, 9, 9).astype(np.float32),
            policy=np.random.dirichlet(np.ones(82)),
            value=1.0
        )

        buffer.add_sample(sample, priority=2.0)

        assert len(buffer) == 1
        assert len(buffer.priorities) == 1

    def test_prioritized_sample(self):
        buffer = PrioritizedReplayBuffer(capacity=100)

        for i in range(50):
            sample = TrainingSample(
                state=np.random.randn(17, 9, 9).astype(np.float32),
                policy=np.random.dirichlet(np.ones(82)),
                value=1.0
            )
            buffer.add_sample(sample, priority=float(i + 1))

        states, policies, values, weights, indices = buffer.sample(batch_size=10)

        assert states.shape == (10, 17, 9, 9)
        assert weights.shape == (10,)
        assert len(indices) == 10


class TestSelfPlayConfig:
    """测试自我对弈配置"""

    def test_default_config(self):
        config = SelfPlayConfig()
        assert config.board_size == 19
        assert config.num_simulations == 800

    def test_fast_config(self):
        config = SelfPlayConfig.fast(board_size=9)
        assert config.board_size == 9
        assert config.num_simulations == 100
        assert config.dirichlet_alpha == 0.3


class TestSelfPlayWorker:
    """测试自我对弈工作器"""

    @pytest.fixture
    def worker(self):
        config = ModelConfig.small(board_size=9)
        network = AlphaGoZeroNetwork(config)

        self_play_config = SelfPlayConfig.fast(board_size=9)
        self_play_config.num_simulations = 10  # 很少的模拟次数用于测试
        self_play_config.max_moves = 50

        return SelfPlayWorker(network, self_play_config)

    def test_play_game(self, worker):
        """测试单局对弈"""
        record = worker.play_game(verbose=False)

        assert record.board_size == 9
        assert len(record.states) > 0
        assert len(record.policies) == len(record.states)
        assert record.winner in [-1, 0, 1]

    def test_generate_training_data(self, worker):
        """测试生成训练数据"""
        samples = worker.generate_training_data(
            num_games=2,
            augment=False,
            progress=False
        )

        assert len(samples) > 0
        for sample in samples:
            assert sample.state.shape == (17, 9, 9)
            assert sample.policy.shape == (82,)
            assert sample.value in [-1, 0, 1]

    def test_data_augmentation(self, worker):
        """测试数据增强"""
        # 不增强
        samples_no_aug = worker.generate_training_data(
            num_games=1,
            augment=False,
            progress=False
        )

        # 增强
        worker.config.augment_data = True
        samples_aug = worker.generate_training_data(
            num_games=1,
            augment=True,
            progress=False
        )

        # 增强后样本数应该是 8 倍（4旋转 x 2翻转）
        # 由于两次生成的游戏可能步数不同，只检查增强后更多
        assert len(samples_aug) >= len(samples_no_aug)


class TestModelEvaluator:
    """测试模型评估器"""

    @pytest.fixture
    def evaluator(self):
        config = ModelConfig.small(board_size=9)
        current_model = AlphaGoZeroNetwork(config)
        best_model = AlphaGoZeroNetwork(config)

        return ModelEvaluator(
            current_model=current_model,
            best_model=best_model,
            board_size=9
        )

    def test_evaluate(self, evaluator):
        """测试评估（很少的对局）"""
        win_rate = evaluator.evaluate(
            num_games=4,
            num_simulations=5,  # 非常少的模拟
            progress=False
        )

        assert 0 <= win_rate <= 1


class TestEloRating:
    """测试 Elo 等级分"""

    def test_initial_rating(self):
        elo = EloRating(initial_rating=1500)
        assert elo.get_rating("player1") == 1500

    def test_expected_score(self):
        elo = EloRating()

        # 相同等级分
        expected = elo.expected_score(1500, 1500)
        assert abs(expected - 0.5) < 0.01

        # 高等级分玩家期望更高
        expected = elo.expected_score(1600, 1400)
        assert expected > 0.5

    def test_update_ratings(self):
        elo = EloRating(k_factor=32)

        # A 战胜 B
        new_a, new_b = elo.update_ratings("A", "B", result=1.0)

        assert new_a > 1500  # A 分数上升
        assert new_b < 1500  # B 分数下降
        assert abs((new_a - 1500) + (new_b - 1500)) < 0.01  # 零和

    def test_update_from_match(self):
        elo = EloRating()

        # A 赢 7 局，B 赢 3 局
        new_a, new_b = elo.update_from_match("A", "B", wins_a=7, wins_b=3)

        assert new_a > 1500
        assert new_b < 1500


class TestDataAugmentation:
    """测试数据增强正确性"""

    def test_augment_preserves_structure(self):
        """测试增强后数据结构正确"""
        config = ModelConfig.small(board_size=9)
        network = AlphaGoZeroNetwork(config)
        self_play_config = SelfPlayConfig.fast(board_size=9)

        worker = SelfPlayWorker(network, self_play_config)

        # 创建简单样本
        state = np.zeros((17, 9, 9), dtype=np.float32)
        state[0, 4, 4] = 1  # 中心有一个棋子
        policy = np.zeros(82, dtype=np.float32)
        policy[40] = 1.0  # 中心位置

        sample = TrainingSample(state=state, policy=policy, value=1.0)

        # 增强
        augmented = worker._augment_samples([sample])

        # 应该有 8 个样本
        assert len(augmented) == 8

        # 检查所有样本结构
        for aug in augmented:
            assert aug.state.shape == (17, 9, 9)
            assert aug.policy.shape == (82,)
            assert abs(aug.policy.sum() - 1.0) < 0.01


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
