"""
自我对弈模块

实现 AlphaGo Zero 的自我对弈数据生成
"""

from __future__ import annotations
from typing import Optional, List, Tuple
from dataclasses import dataclass
import numpy as np
from tqdm import tqdm

from ..game.state import GameState, Player
from ..game.board import Point
from ..mcts import MCTS, MCTSConfig, NetworkEvaluator
from ..model.network import AlphaGoZeroNetwork
from .replay_buffer import GameRecord, TrainingSample


@dataclass
class SelfPlayConfig:
    """自我对弈配置"""
    board_size: int = 19
    komi: float = 7.5

    # MCTS 配置
    num_simulations: int = 800
    c_puct: float = 1.0
    dirichlet_alpha: float = 0.03
    dirichlet_epsilon: float = 0.25

    # 温度配置
    temperature: float = 1.0
    temperature_threshold: int = 30  # 前N步用温度1.0
    temperature_final: float = 0.0   # 之后用贪婪

    # 游戏配置
    max_moves: int = 722  # 19*19*2 + 2
    resign_threshold: float = -0.9  # 认输阈值

    # 数据增强
    augment_data: bool = True

    @classmethod
    def fast(cls, board_size: int = 9) -> SelfPlayConfig:
        """快速配置（用于测试）"""
        return cls(
            board_size=board_size,
            num_simulations=100,
            dirichlet_alpha=0.3,  # 9路用更大的值
            temperature_threshold=10,
            max_moves=200
        )


class SelfPlayWorker:
    """
    自我对弈工作器

    使用当前模型进行自我对弈，生成训练数据
    """

    def __init__(
        self,
        network: AlphaGoZeroNetwork,
        config: Optional[SelfPlayConfig] = None,
        device=None
    ):
        """
        初始化自我对弈工作器

        Args:
            network: AlphaGo Zero 神经网络
            config: 自我对弈配置
            device: 计算设备
        """
        self.network = network
        self.config = config or SelfPlayConfig()
        self.device = device

        # 创建评估器
        self.evaluator = NetworkEvaluator(network, device)

        # 创建 MCTS 配置
        self.mcts_config = MCTSConfig(
            num_simulations=self.config.num_simulations,
            c_puct=self.config.c_puct,
            dirichlet_alpha=self.config.dirichlet_alpha,
            dirichlet_epsilon=self.config.dirichlet_epsilon,
            temperature=self.config.temperature,
            add_noise=True
        )

    def play_game(self, verbose: bool = False) -> GameRecord:
        """
        进行一局自我对弈

        Args:
            verbose: 是否打印对局过程

        Returns:
            对局记录
        """
        game = GameState(
            board_size=self.config.board_size,
            komi=self.config.komi
        )

        states: List[np.ndarray] = []
        policies: List[np.ndarray] = []

        mcts = MCTS(self.evaluator, self.mcts_config)
        move_count = 0

        while not game.is_game_over and move_count < self.config.max_moves:
            # 获取当前状态特征
            state_features = game.to_feature_planes()
            states.append(state_features)

            # MCTS 搜索
            mcts.search(game, add_noise=(move_count < 30))

            # 获取策略
            policy = mcts.get_policy_target()
            policies.append(policy)

            # 选择温度
            if move_count < self.config.temperature_threshold:
                temperature = self.config.temperature
            else:
                temperature = self.config.temperature_final

            # 选择动作
            actions, probs = mcts.get_action_probs(temperature)

            if temperature == 0:
                # 贪婪选择
                action = actions[np.argmax(probs)] if actions else None
            else:
                # 按概率采样
                if actions:
                    idx = np.random.choice(len(actions), p=probs)
                    action = actions[idx]
                else:
                    action = None

            # 检查是否认输
            if self.config.resign_threshold > -1:
                root_value = mcts.root.q_value if mcts.root else 0
                if root_value < self.config.resign_threshold:
                    game.resign()
                    break

            # 执行动作
            success, _ = game.play(action)
            if not success:
                # 落子失败，PASS
                game.pass_turn()

            if verbose:
                action_str = action.to_gtp(game.board_size) if action else "PASS"
                print(f"Move {move_count + 1}: {action_str}")

            move_count += 1

            # 尝试复用搜索树
            if action is not None:
                mcts.advance_to_child(action)

        # 确定胜者
        if game.result:
            if game.result.winner == Player.BLACK:
                winner = 1
            elif game.result.winner == Player.WHITE:
                winner = -1
            else:
                winner = 0
        else:
            winner = 0

        if verbose:
            print(f"Game over: {game.result}")

        return GameRecord(
            board_size=self.config.board_size,
            states=states,
            policies=policies,
            winner=winner
        )

    def play_games(
        self,
        num_games: int,
        progress: bool = True
    ) -> List[GameRecord]:
        """
        进行多局自我对弈

        Args:
            num_games: 对局数
            progress: 是否显示进度条

        Returns:
            对局记录列表
        """
        games = []
        iterator = range(num_games)

        if progress:
            iterator = tqdm(iterator, desc="Self-play")

        for _ in iterator:
            game = self.play_game()
            games.append(game)

            if progress:
                iterator.set_postfix({
                    'moves': len(game),
                    'winner': game.winner
                })

        return games

    def generate_training_data(
        self,
        num_games: int,
        augment: bool = True,
        progress: bool = True
    ) -> List[TrainingSample]:
        """
        生成训练数据

        Args:
            num_games: 对局数
            augment: 是否进行数据增强
            progress: 是否显示进度条

        Returns:
            训练样本列表
        """
        games = self.play_games(num_games, progress)

        samples = []
        for game in games:
            game_samples = game.to_samples()

            if augment and self.config.augment_data:
                # 数据增强：旋转和翻转
                game_samples = self._augment_samples(game_samples)

            samples.extend(game_samples)

        return samples

    def _augment_samples(
        self,
        samples: List[TrainingSample]
    ) -> List[TrainingSample]:
        """
        数据增强

        对棋盘进行 8 种变换（4 次旋转 × 2 次翻转）
        """
        augmented = []
        board_size = self.config.board_size

        for sample in samples:
            # 原始样本
            augmented.append(sample)

            state = sample.state
            policy = sample.policy

            # 将 policy 重塑为棋盘形状（不含 PASS）
            policy_board = policy[:-1].reshape(board_size, board_size)
            pass_prob = policy[-1]

            # 7 种额外变换
            for k in range(1, 4):  # 旋转 90, 180, 270 度
                rot_state = np.rot90(state, k, axes=(1, 2))
                rot_policy_board = np.rot90(policy_board, k)
                rot_policy = np.append(rot_policy_board.flatten(), pass_prob)

                augmented.append(TrainingSample(
                    state=rot_state.copy(),
                    policy=rot_policy,
                    value=sample.value
                ))

            # 水平翻转
            flip_state = np.flip(state, axis=2)
            flip_policy_board = np.flip(policy_board, axis=1)
            flip_policy = np.append(flip_policy_board.flatten(), pass_prob)

            augmented.append(TrainingSample(
                state=flip_state.copy(),
                policy=flip_policy,
                value=sample.value
            ))

            # 翻转后旋转
            for k in range(1, 4):
                rot_flip_state = np.rot90(flip_state, k, axes=(1, 2))
                rot_flip_policy_board = np.rot90(flip_policy_board, k)
                rot_flip_policy = np.append(rot_flip_policy_board.flatten(), pass_prob)

                augmented.append(TrainingSample(
                    state=rot_flip_state.copy(),
                    policy=rot_flip_policy,
                    value=sample.value
                ))

        return augmented


def self_play_worker_fn(
    network_path: str,
    config: SelfPlayConfig,
    num_games: int,
    device: str = "cpu"
) -> List[TrainingSample]:
    """
    独立进程的自我对弈工作函数

    用于多进程并行自我对弈

    Args:
        network_path: 模型路径
        config: 配置
        num_games: 对局数
        device: 设备

    Returns:
        训练样本列表
    """
    import torch

    # 加载模型
    network, _ = AlphaGoZeroNetwork.load(network_path, torch.device(device))
    network.eval()

    # 创建工作器
    worker = SelfPlayWorker(network, config, torch.device(device))

    # 生成数据
    samples = worker.generate_training_data(num_games, augment=True, progress=False)

    return samples
