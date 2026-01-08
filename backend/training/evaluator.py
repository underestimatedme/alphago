"""
模型评估器

评估新模型与最佳模型的对战胜率
"""

from __future__ import annotations
from typing import Optional, Tuple
import torch
from tqdm import tqdm

from ..game.state import GameState, Player
from ..model.network import AlphaGoZeroNetwork
from ..mcts import MCTS, MCTSConfig, NetworkEvaluator


class ModelEvaluator:
    """
    模型评估器

    让两个模型对战，评估胜率
    """

    def __init__(
        self,
        current_model: AlphaGoZeroNetwork,
        best_model: AlphaGoZeroNetwork,
        board_size: int = 19,
        komi: float = 7.5,
        device: Optional[torch.device] = None
    ):
        """
        初始化评估器

        Args:
            current_model: 当前模型
            best_model: 最佳模型
            board_size: 棋盘大小
            komi: 贴目
            device: 计算设备
        """
        self.current_model = current_model
        self.best_model = best_model
        self.board_size = board_size
        self.komi = komi
        self.device = device or torch.device('cpu')

        # 创建评估器
        self.current_evaluator = NetworkEvaluator(current_model, device)
        self.best_evaluator = NetworkEvaluator(best_model, device)

    def evaluate(
        self,
        num_games: int = 100,
        num_simulations: int = 200,
        progress: bool = True
    ) -> float:
        """
        评估当前模型的胜率

        每个模型各执黑执白一半对局

        Args:
            num_games: 总对局数
            num_simulations: MCTS 模拟次数
            progress: 是否显示进度

        Returns:
            当前模型的胜率
        """
        self.current_model.eval()
        self.best_model.eval()

        current_wins = 0
        games_per_side = num_games // 2

        iterator = range(num_games)
        if progress:
            iterator = tqdm(iterator, desc="Evaluating")

        for i in iterator:
            # 前半部分当前模型执黑，后半部分执白
            current_is_black = (i < games_per_side)

            winner = self._play_game(
                current_is_black=current_is_black,
                num_simulations=num_simulations
            )

            # 统计当前模型胜场
            if current_is_black:
                if winner == Player.BLACK:
                    current_wins += 1
            else:
                if winner == Player.WHITE:
                    current_wins += 1

            if progress:
                win_rate = current_wins / (i + 1)
                iterator.set_postfix({'win_rate': f'{win_rate:.1%}'})

        return current_wins / num_games

    def _play_game(
        self,
        current_is_black: bool,
        num_simulations: int
    ) -> Optional[Player]:
        """
        进行一局对战

        Args:
            current_is_black: 当前模型是否执黑
            num_simulations: MCTS 模拟次数

        Returns:
            获胜方
        """
        game = GameState(board_size=self.board_size, komi=self.komi)

        # MCTS 配置（评估时不加噪声）
        mcts_config = MCTSConfig(
            num_simulations=num_simulations,
            c_puct=1.0,
            add_noise=False,
            temperature=0  # 贪婪选择
        )

        # 创建两个 MCTS
        if current_is_black:
            black_mcts = MCTS(self.current_evaluator, mcts_config)
            white_mcts = MCTS(self.best_evaluator, mcts_config)
        else:
            black_mcts = MCTS(self.best_evaluator, mcts_config)
            white_mcts = MCTS(self.current_evaluator, mcts_config)

        max_moves = self.board_size * self.board_size * 2

        for _ in range(max_moves):
            if game.is_game_over:
                break

            # 选择当前玩家的 MCTS
            if game.current_player == Player.BLACK:
                mcts = black_mcts
            else:
                mcts = white_mcts

            # 搜索
            mcts.search(game, add_noise=False)
            action = mcts.get_best_action()

            # 执行动作
            success, _ = game.play(action)
            if not success:
                game.pass_turn()

        if game.result:
            return game.result.winner
        return None


class EloRating:
    """
    Elo 等级分系统

    用于追踪模型实力变化
    """

    def __init__(self, initial_rating: float = 1500.0, k_factor: float = 32.0):
        """
        初始化 Elo 系统

        Args:
            initial_rating: 初始等级分
            k_factor: K 因子（调整幅度）
        """
        self.k_factor = k_factor
        self.ratings: dict[str, float] = {}
        self.initial_rating = initial_rating

    def get_rating(self, player_id: str) -> float:
        """获取玩家等级分"""
        return self.ratings.get(player_id, self.initial_rating)

    def expected_score(self, rating_a: float, rating_b: float) -> float:
        """计算预期得分"""
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400))

    def update_ratings(
        self,
        player_a: str,
        player_b: str,
        result: float  # 1=A赢, 0=B赢, 0.5=和棋
    ) -> Tuple[float, float]:
        """
        更新等级分

        Args:
            player_a: 玩家 A ID
            player_b: 玩家 B ID
            result: 比赛结果

        Returns:
            (A 的新等级分, B 的新等级分)
        """
        rating_a = self.get_rating(player_a)
        rating_b = self.get_rating(player_b)

        expected_a = self.expected_score(rating_a, rating_b)
        expected_b = 1 - expected_a

        new_rating_a = rating_a + self.k_factor * (result - expected_a)
        new_rating_b = rating_b + self.k_factor * ((1 - result) - expected_b)

        self.ratings[player_a] = new_rating_a
        self.ratings[player_b] = new_rating_b

        return new_rating_a, new_rating_b

    def update_from_match(
        self,
        player_a: str,
        player_b: str,
        wins_a: int,
        wins_b: int,
        draws: int = 0
    ) -> Tuple[float, float]:
        """
        从多局比赛更新等级分

        Args:
            player_a: 玩家 A ID
            player_b: 玩家 B ID
            wins_a: A 胜场
            wins_b: B 胜场
            draws: 和棋场次

        Returns:
            (A 的新等级分, B 的新等级分)
        """
        rating_a = self.get_rating(player_a)
        rating_b = self.get_rating(player_b)

        total_games = wins_a + wins_b + draws
        score_a = (wins_a + 0.5 * draws) / total_games

        expected_a = self.expected_score(rating_a, rating_b)

        # 使用较小的 K 因子，因为是多局比赛的平均
        effective_k = self.k_factor * total_games / 10

        new_rating_a = rating_a + effective_k * (score_a - expected_a)
        new_rating_b = rating_b + effective_k * ((1 - score_a) - (1 - expected_a))

        self.ratings[player_a] = new_rating_a
        self.ratings[player_b] = new_rating_b

        return new_rating_a, new_rating_b
