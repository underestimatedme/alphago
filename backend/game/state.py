"""
游戏状态管理

管理完整的围棋游戏状态，包括:
- 当前棋盘
- 历史记录
- 玩家轮次
- 劫点
- 提子计数
"""

from __future__ import annotations
from enum import IntEnum
from dataclasses import dataclass, field
from typing import Optional, List, Set, Tuple
import numpy as np
from copy import deepcopy

from .board import Board, Stone, Point
from .rules import GoRules, MoveResult, MoveRecord


class Player(IntEnum):
    """玩家"""
    BLACK = 1
    WHITE = 2

    @property
    def stone(self) -> Stone:
        """对应的棋子颜色"""
        return Stone.BLACK if self == Player.BLACK else Stone.WHITE

    @property
    def opponent(self) -> Player:
        """对手"""
        return Player.WHITE if self == Player.BLACK else Player.BLACK

    def __str__(self) -> str:
        return "Black" if self == Player.BLACK else "White"


@dataclass
class GameResult:
    """游戏结果"""
    winner: Optional[Player]
    black_score: float
    white_score: float
    margin: float  # 胜负差距
    resign: bool = False
    details: dict = field(default_factory=dict)

    @property
    def is_draw(self) -> bool:
        return self.winner is None and not self.resign

    def __str__(self) -> str:
        if self.resign:
            return f"{self.winner} wins by resignation"
        if self.is_draw:
            return "Draw"
        return f"{self.winner} wins by {abs(self.margin):.1f} points"


class GameState:
    """
    围棋游戏状态

    封装完整的游戏状态，提供落子、悔棋、获取合法着法等功能
    """

    def __init__(
        self,
        board_size: int = 19,
        komi: float = 7.5,
        rules: Optional[GoRules] = None
    ):
        """
        初始化游戏状态

        Args:
            board_size: 棋盘大小
            komi: 贴目
            rules: 规则引擎
        """
        self.board = Board(board_size)
        self.rules = rules or GoRules(board_size, komi)
        self.komi = komi

        self.current_player = Player.BLACK
        self.move_history: List[MoveRecord] = []
        self.board_history: List[int] = [self.board.hash]  # 用于超级劫判断
        self.ko_point: Optional[Point] = None
        self.consecutive_passes = 0
        self.captures = {Player.BLACK: 0, Player.WHITE: 0}  # 提子数

        self._game_over = False
        self._result: Optional[GameResult] = None

    @property
    def board_size(self) -> int:
        return self.board.size

    @property
    def move_count(self) -> int:
        return len(self.move_history)

    @property
    def is_game_over(self) -> bool:
        return self._game_over

    @property
    def result(self) -> Optional[GameResult]:
        return self._result

    def copy(self) -> GameState:
        """深拷贝游戏状态"""
        new_state = GameState(
            board_size=self.board_size,
            komi=self.komi,
            rules=self.rules
        )
        new_state.board = self.board.copy()
        new_state.current_player = self.current_player
        new_state.move_history = list(self.move_history)
        new_state.board_history = list(self.board_history)
        new_state.ko_point = self.ko_point
        new_state.consecutive_passes = self.consecutive_passes
        new_state.captures = dict(self.captures)
        new_state._game_over = self._game_over
        new_state._result = self._result
        return new_state

    def is_valid_move(self, point: Optional[Point]) -> Tuple[bool, MoveResult]:
        """
        检查落子是否合法

        Args:
            point: 落子位置，None 表示 PASS

        Returns:
            (是否合法, 结果类型)
        """
        if self._game_over:
            return False, MoveResult.GAME_OVER

        if point is None:
            return True, MoveResult.OK

        history_hashes = set(self.board_history) if self.rules.use_superko else None
        result, _ = self.rules.is_valid_move(
            self.board,
            point,
            self.current_player.stone,
            self.ko_point,
            history_hashes
        )
        return result == MoveResult.OK, result

    def play(self, point: Optional[Point]) -> Tuple[bool, MoveResult]:
        """
        执行落子

        Args:
            point: 落子位置，None 表示 PASS

        Returns:
            (是否成功, 结果类型)
        """
        is_valid, result = self.is_valid_move(point)
        if not is_valid:
            return False, result

        stone = self.current_player.stone

        if point is None:
            # PASS
            self.consecutive_passes += 1
            record = MoveRecord(
                point=None,
                stone=stone,
                captured=set(),
                ko_point=self.ko_point
            )
            self.ko_point = None
        else:
            # 正常落子
            self.consecutive_passes = 0
            captured, new_ko = self.rules.apply_move(self.board, point, stone)

            # 记录提子
            self.captures[self.current_player] += len(captured)

            record = MoveRecord(
                point=point,
                stone=stone,
                captured=captured,
                ko_point=self.ko_point
            )
            self.ko_point = new_ko

        self.move_history.append(record)
        self.board_history.append(self.board.hash)

        # 切换玩家
        self.current_player = self.current_player.opponent

        # 检查游戏是否结束
        if self.rules.is_game_over(self.consecutive_passes, self.move_count):
            self._end_game()

        return True, MoveResult.OK

    def pass_turn(self) -> Tuple[bool, MoveResult]:
        """PASS（虚着）"""
        return self.play(None)

    def resign(self) -> None:
        """认输"""
        winner = self.current_player.opponent
        self._game_over = True
        self._result = GameResult(
            winner=winner,
            black_score=0,
            white_score=0,
            margin=0,
            resign=True
        )

    def undo(self) -> bool:
        """
        悔棋

        Returns:
            是否成功
        """
        if not self.move_history:
            return False

        if self._game_over:
            self._game_over = False
            self._result = None

        record = self.move_history.pop()
        self.board_history.pop()

        # 恢复棋盘
        if record.point is not None:
            # 移除刚下的棋子
            self.board.remove_stone(record.point)
            # 恢复被提的棋子
            opponent_stone = record.stone.opponent
            for p in record.captured:
                self.board.set(p, opponent_stone)
            # 恢复提子计数
            self.captures[Player(record.stone.value)] -= len(record.captured)

        # 恢复劫点
        self.ko_point = record.ko_point

        # 恢复连续 PASS 计数
        if record.point is None:
            self.consecutive_passes = max(0, self.consecutive_passes - 1)
        else:
            # 需要重新计算连续 PASS
            self.consecutive_passes = 0
            for r in reversed(self.move_history):
                if r.point is None:
                    self.consecutive_passes += 1
                else:
                    break

        # 切换玩家
        self.current_player = self.current_player.opponent

        return True

    def get_legal_moves(self, include_pass: bool = True) -> List[Optional[Point]]:
        """
        获取所有合法落子点

        Args:
            include_pass: 是否包含 PASS

        Returns:
            合法落子点列表
        """
        if self._game_over:
            return []

        history_hashes = set(self.board_history) if self.rules.use_superko else None
        return self.rules.get_legal_moves(
            self.board,
            self.current_player.stone,
            self.ko_point,
            history_hashes,
            include_pass
        )

    def _end_game(self) -> None:
        """结束游戏并计算得分"""
        self._game_over = True
        black_score, white_score, details = self.rules.score_position(self.board)

        margin = black_score - white_score
        if margin > 0:
            winner = Player.BLACK
        elif margin < 0:
            winner = Player.WHITE
        else:
            winner = None

        self._result = GameResult(
            winner=winner,
            black_score=black_score,
            white_score=white_score,
            margin=margin,
            details=details
        )

    def score(self, method: str = "chinese") -> Tuple[float, float, dict]:
        """计算当前得分"""
        return self.rules.score_position(self.board, method)

    def to_feature_planes(self, num_history: int = 8) -> np.ndarray:
        """
        转换为神经网络输入特征平面

        AlphaGo Zero 使用 17 个特征平面:
        - 8 个平面: 己方棋子历史 (最近8步)
        - 8 个平面: 对方棋子历史 (最近8步)
        - 1 个平面: 当前玩家颜色

        Args:
            num_history: 历史步数

        Returns:
            形状为 (17, board_size, board_size) 的特征张量
        """
        size = self.board_size
        num_planes = num_history * 2 + 1
        planes = np.zeros((num_planes, size, size), dtype=np.float32)

        current_stone = self.current_player.stone
        opponent_stone = current_stone.opponent

        # 构建历史棋盘状态
        boards = [self.board]

        # 回溯历史
        temp_state = self.copy()
        for _ in range(num_history - 1):
            if not temp_state.undo():
                break
            boards.insert(0, temp_state.board.copy())

        # 填充历史特征
        for i, hist_board in enumerate(boards[-num_history:]):
            idx = num_history - len(boards) + i
            if idx < 0:
                continue

            grid = hist_board.to_numpy()
            planes[idx] = (grid == current_stone.value).astype(np.float32)
            planes[num_history + idx] = (grid == opponent_stone.value).astype(np.float32)

        # 当前玩家平面
        if self.current_player == Player.BLACK:
            planes[-1] = np.ones((size, size), dtype=np.float32)

        return planes

    def to_action_index(self, point: Optional[Point]) -> int:
        """
        将落子位置转换为动作索引

        Args:
            point: 落子位置，None 表示 PASS

        Returns:
            动作索引 (0 ~ board_size^2 表示落子位置，board_size^2 表示 PASS)
        """
        if point is None:
            return self.board_size * self.board_size  # PASS
        return point.to_index(self.board_size)

    @staticmethod
    def from_action_index(index: int, board_size: int) -> Optional[Point]:
        """
        从动作索引转换为落子位置

        Args:
            index: 动作索引
            board_size: 棋盘大小

        Returns:
            落子位置，None 表示 PASS
        """
        if index >= board_size * board_size:
            return None
        return Point.from_index(index, board_size)

    def __str__(self) -> str:
        """棋盘的字符串表示"""
        info = f"Move {self.move_count}, {self.current_player} to play\n"
        info += f"Captures - Black: {self.captures[Player.BLACK]}, White: {self.captures[Player.WHITE]}\n"
        if self.ko_point:
            info += f"Ko at: {self.ko_point.to_gtp(self.board_size)}\n"
        info += str(self.board)
        return info

    def __repr__(self) -> str:
        return f"GameState(size={self.board_size}, moves={self.move_count}, player={self.current_player})"
