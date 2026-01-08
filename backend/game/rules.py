"""
围棋规则引擎

实现围棋的完整规则，包括:
- 落子合法性判断
- 劫的处理
- 自杀规则
- 终局判定
- 数子/数目
"""

from __future__ import annotations
from enum import Enum, auto
from dataclasses import dataclass
from typing import Optional, Set, Tuple
import numpy as np

from .board import Board, Stone, Point, Group


class MoveResult(Enum):
    """落子结果"""
    OK = auto()                    # 合法落子
    INVALID_POINT = auto()         # 无效坐标
    OCCUPIED = auto()              # 位置已有棋子
    SUICIDE = auto()               # 自杀（禁止）
    KO = auto()                    # 劫（禁止）
    SUPERKO = auto()               # 全局同形禁止
    GAME_OVER = auto()             # 游戏已结束


@dataclass
class MoveRecord:
    """落子记录"""
    point: Optional[Point]         # None 表示 PASS
    stone: Stone
    captured: Set[Point]           # 被提的棋子
    ko_point: Optional[Point]      # 产生的劫点


class GoRules:
    """
    围棋规则引擎

    支持中国规则和日本规则
    """

    # 贴目设置
    KOMI_CHINESE = 7.5   # 中国规则贴 7.5 目
    KOMI_JAPANESE = 6.5  # 日本规则贴 6.5 目

    def __init__(
        self,
        board_size: int = 19,
        komi: float = 7.5,
        allow_suicide: bool = False,
        use_superko: bool = True
    ):
        """
        初始化规则引擎

        Args:
            board_size: 棋盘大小
            komi: 贴目
            allow_suicide: 是否允许自杀
            use_superko: 是否使用全局同形禁止
        """
        self.board_size = board_size
        self.komi = komi
        self.allow_suicide = allow_suicide
        self.use_superko = use_superko

    def is_valid_move(
        self,
        board: Board,
        point: Point,
        stone: Stone,
        ko_point: Optional[Point] = None,
        history_hashes: Optional[Set[int]] = None
    ) -> Tuple[MoveResult, Optional[Set[Point]]]:
        """
        检查落子是否合法

        Args:
            board: 当前棋盘
            point: 落子位置
            stone: 棋子颜色
            ko_point: 当前劫点
            history_hashes: 历史局面哈希（用于超级劫判断）

        Returns:
            (结果类型, 会被提掉的棋子)
        """
        # 检查坐标有效性
        if not board.is_on_board(point):
            return MoveResult.INVALID_POINT, None

        # 检查是否已有棋子
        if not board.is_empty(point):
            return MoveResult.OCCUPIED, None

        # 检查劫
        if point == ko_point:
            return MoveResult.KO, None

        # 模拟落子
        test_board = board.copy()
        test_board.set(point, stone)

        # 找出会被提掉的对手棋子
        captured: Set[Point] = set()
        opponent = stone.opponent

        for neighbor in point.neighbors(board.size):
            if test_board.get(neighbor) == opponent:
                group = test_board.get_group(neighbor)
                if group and group.num_liberties == 0:
                    captured.update(group.stones)

        # 移除被提的棋子
        for p in captured:
            test_board.set(p, Stone.EMPTY)

        # 检查自杀
        own_group = test_board.get_group(point)
        if own_group and own_group.num_liberties == 0:
            if not self.allow_suicide:
                return MoveResult.SUICIDE, None
            # 允许自杀时，把自己的棋子也加入 captured
            captured.update(own_group.stones)

        # 检查超级劫
        if self.use_superko and history_hashes:
            if test_board.hash in history_hashes:
                return MoveResult.SUPERKO, None

        return MoveResult.OK, captured

    def apply_move(
        self,
        board: Board,
        point: Point,
        stone: Stone
    ) -> Tuple[Set[Point], Optional[Point]]:
        """
        执行落子

        Args:
            board: 棋盘（会被修改）
            point: 落子位置
            stone: 棋子颜色

        Returns:
            (被提的棋子, 新的劫点)
        """
        board.set(point, stone)
        captured: Set[Point] = set()
        opponent = stone.opponent

        # 提掉没气的对手棋串
        for neighbor in point.neighbors(board.size):
            if board.get(neighbor) == opponent:
                group = board.get_group(neighbor)
                if group and group.num_liberties == 0:
                    captured.update(group.stones)

        for p in captured:
            board.set(p, Stone.EMPTY)

        # 判断是否形成劫
        ko_point = None
        if len(captured) == 1:
            # 提了一个子，检查是否是劫
            captured_point = next(iter(captured))
            own_group = board.get_group(point)
            if own_group and len(own_group.stones) == 1 and own_group.num_liberties == 1:
                # 只有一个子且只有一口气，是劫
                ko_point = captured_point

        return captured, ko_point

    def get_legal_moves(
        self,
        board: Board,
        stone: Stone,
        ko_point: Optional[Point] = None,
        history_hashes: Optional[Set[int]] = None,
        include_pass: bool = True
    ) -> list[Optional[Point]]:
        """
        获取所有合法落子点

        Args:
            board: 当前棋盘
            stone: 要落子的颜色
            ko_point: 当前劫点
            history_hashes: 历史局面哈希
            include_pass: 是否包含 PASS

        Returns:
            合法落子点列表（None 表示 PASS）
        """
        legal_moves: list[Optional[Point]] = []

        for row in range(board.size):
            for col in range(board.size):
                point = Point(row, col)
                result, _ = self.is_valid_move(
                    board, point, stone, ko_point, history_hashes
                )
                if result == MoveResult.OK:
                    legal_moves.append(point)

        if include_pass:
            legal_moves.append(None)  # PASS

        return legal_moves

    def score_position(
        self,
        board: Board,
        method: str = "chinese"
    ) -> Tuple[float, float, dict]:
        """
        计算当前局面得分

        Args:
            board: 棋盘
            method: 计算方法 ("chinese" 中国规则 / "japanese" 日本规则)

        Returns:
            (黑棋得分, 白棋得分, 详细信息)
        """
        if method == "chinese":
            return self._score_chinese(board)
        else:
            return self._score_japanese(board)

    def _score_chinese(self, board: Board) -> Tuple[float, float, dict]:
        """
        中国规则数子

        子空皆地：棋子数 + 围住的空点数
        """
        black_stones = 0
        white_stones = 0
        black_territory = 0
        white_territory = 0
        neutral = 0

        # 计算棋子数
        for row in range(board.size):
            for col in range(board.size):
                stone = board.get(Point(row, col))
                if stone == Stone.BLACK:
                    black_stones += 1
                elif stone == Stone.WHITE:
                    white_stones += 1

        # 计算领地
        territory_map = self._compute_territory(board)

        for row in range(board.size):
            for col in range(board.size):
                owner = territory_map[row, col]
                if owner == Stone.BLACK.value:
                    black_territory += 1
                elif owner == Stone.WHITE.value:
                    white_territory += 1
                elif owner == 0 and board.is_empty(Point(row, col)):
                    neutral += 1

        black_score = black_stones + black_territory
        white_score = white_stones + white_territory + self.komi

        details = {
            "black_stones": black_stones,
            "white_stones": white_stones,
            "black_territory": black_territory,
            "white_territory": white_territory,
            "neutral": neutral,
            "komi": self.komi,
            "method": "chinese"
        }

        return black_score, white_score, details

    def _score_japanese(self, board: Board) -> Tuple[float, float, dict]:
        """
        日本规则数目

        只计算围住的空点数 + 提子
        """
        black_territory = 0
        white_territory = 0

        territory_map = self._compute_territory(board)

        for row in range(board.size):
            for col in range(board.size):
                if board.is_empty(Point(row, col)):
                    owner = territory_map[row, col]
                    if owner == Stone.BLACK.value:
                        black_territory += 1
                    elif owner == Stone.WHITE.value:
                        white_territory += 1

        black_score = float(black_territory)
        white_score = float(white_territory) + self.komi

        details = {
            "black_territory": black_territory,
            "white_territory": white_territory,
            "komi": self.komi,
            "method": "japanese"
        }

        return black_score, white_score, details

    def _compute_territory(self, board: Board) -> np.ndarray:
        """
        计算领地归属

        使用 flood fill 算法确定每个空点的归属

        Returns:
            领地图 (0=中立, 1=黑, 2=白)
        """
        territory = np.zeros((board.size, board.size), dtype=np.int8)
        visited = np.zeros((board.size, board.size), dtype=bool)

        for row in range(board.size):
            for col in range(board.size):
                point = Point(row, col)
                if visited[row, col] or not board.is_empty(point):
                    continue

                # BFS 找连通的空点区域
                region: Set[Point] = set()
                borders: Set[Stone] = set()
                queue = [point]

                while queue:
                    current = queue.pop(0)
                    if visited[current.row, current.col]:
                        continue
                    visited[current.row, current.col] = True

                    stone = board.get(current)
                    if stone != Stone.EMPTY:
                        borders.add(stone)
                        continue

                    region.add(current)

                    for neighbor in current.neighbors(board.size):
                        if not visited[neighbor.row, neighbor.col]:
                            queue.append(neighbor)

                # 确定区域归属
                if len(borders) == 1:
                    owner = next(iter(borders))
                    for p in region:
                        territory[p.row, p.col] = owner.value

        return territory

    def estimate_score(self, board: Board) -> float:
        """
        快速估计当前得分差（用于 MCTS）

        Returns:
            黑棋领先的目数（正数=黑优，负数=白优）
        """
        black_score, white_score, _ = self._score_chinese(board)
        return black_score - white_score

    def is_eye(self, board: Board, point: Point, stone: Stone) -> bool:
        """
        判断是否是真眼

        真眼条件：
        1. 四周都是己方棋子
        2. 对角位置控制足够（角上至少3个，边上至少2个，中腹至少3个）
        """
        if not board.is_empty(point):
            return False

        # 检查四周
        for neighbor in point.neighbors(board.size):
            if board.get(neighbor) != stone:
                return False

        # 检查对角
        opponent = stone.opponent
        diagonals = [
            Point(point.row - 1, point.col - 1),
            Point(point.row - 1, point.col + 1),
            Point(point.row + 1, point.col - 1),
            Point(point.row + 1, point.col + 1),
        ]

        friendly_corners = 0
        off_board_corners = 0

        for diag in diagonals:
            if not board.is_on_board(diag):
                off_board_corners += 1
            elif board.get(diag) == stone:
                friendly_corners += 1
            elif board.get(diag) == opponent:
                pass  # 对手占据

        # 角上/边上的眼需要更少的己方对角棋子
        total_corners = 4 - off_board_corners
        if off_board_corners > 0:
            # 边角位置
            return friendly_corners >= total_corners - 1
        else:
            # 中腹
            return friendly_corners >= 3

    def is_game_over(
        self,
        consecutive_passes: int,
        move_count: int,
        max_moves: int = 722  # 19*19*2 + 2
    ) -> bool:
        """
        判断游戏是否结束

        结束条件：
        1. 双方连续 PASS
        2. 达到最大步数
        """
        return consecutive_passes >= 2 or move_count >= max_moves
