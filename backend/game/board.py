"""
围棋棋盘实现

实现了基础的棋盘数据结构，包括:
- 棋盘状态表示
- 棋子放置
- 气的计算
- 连通块（棋串）识别
"""

from __future__ import annotations
from enum import IntEnum
from dataclasses import dataclass
from typing import Optional, Set, FrozenSet, Iterator
import numpy as np


class Stone(IntEnum):
    """棋子类型"""
    EMPTY = 0
    BLACK = 1
    WHITE = 2

    @property
    def opponent(self) -> Stone:
        """获取对手棋子颜色"""
        if self == Stone.BLACK:
            return Stone.WHITE
        elif self == Stone.WHITE:
            return Stone.BLACK
        return Stone.EMPTY

    def __str__(self) -> str:
        symbols = {Stone.EMPTY: '.', Stone.BLACK: 'X', Stone.WHITE: 'O'}
        return symbols[self]


@dataclass(frozen=True)
class Point:
    """棋盘坐标点 (不可变)"""
    row: int
    col: int

    def neighbors(self, board_size: int) -> Iterator[Point]:
        """获取相邻的四个点（上下左右）"""
        if self.row > 0:
            yield Point(self.row - 1, self.col)
        if self.row < board_size - 1:
            yield Point(self.row + 1, self.col)
        if self.col > 0:
            yield Point(self.row, self.col - 1)
        if self.col < board_size - 1:
            yield Point(self.row, self.col + 1)

    def to_index(self, board_size: int) -> int:
        """转换为一维索引"""
        return self.row * board_size + self.col

    @classmethod
    def from_index(cls, index: int, board_size: int) -> Point:
        """从一维索引创建"""
        return cls(index // board_size, index % board_size)

    @classmethod
    def from_gtp(cls, gtp_str: str, board_size: int = 19) -> Point:
        """从 GTP 格式解析 (如 'D4', 'Q16')"""
        if not gtp_str or len(gtp_str) < 2:
            raise ValueError(f"Invalid GTP coordinate: {gtp_str}")

        col_char = gtp_str[0].upper()
        # GTP 跳过 'I' 字母
        if col_char >= 'J':
            col = ord(col_char) - ord('A') - 1
        else:
            col = ord(col_char) - ord('A')

        row = int(gtp_str[1:]) - 1

        if not (0 <= row < board_size and 0 <= col < board_size):
            raise ValueError(f"Coordinate out of bounds: {gtp_str}")

        return cls(row, col)

    def to_gtp(self, board_size: int = 19) -> str:
        """转换为 GTP 格式"""
        # GTP 跳过 'I' 字母
        if self.col >= 8:
            col_char = chr(ord('A') + self.col + 1)
        else:
            col_char = chr(ord('A') + self.col)
        return f"{col_char}{self.row + 1}"

    @classmethod
    def from_sgf(cls, sgf_str: str, board_size: int = 19) -> Point:
        """从 SGF 格式解析 (如 'dd', 'pq')"""
        if not sgf_str or len(sgf_str) != 2:
            raise ValueError(f"Invalid SGF coordinate: {sgf_str}")

        col = ord(sgf_str[0].lower()) - ord('a')
        row = ord(sgf_str[1].lower()) - ord('a')

        # SGF 坐标系: 左上角为原点, 需要翻转行
        row = board_size - 1 - row

        if not (0 <= row < board_size and 0 <= col < board_size):
            raise ValueError(f"Coordinate out of bounds: {sgf_str}")

        return cls(row, col)

    def to_sgf(self, board_size: int = 19) -> str:
        """转换为 SGF 格式"""
        col_char = chr(ord('a') + self.col)
        row_char = chr(ord('a') + (board_size - 1 - self.row))
        return f"{col_char}{row_char}"

    def __repr__(self) -> str:
        return f"Point({self.row}, {self.col})"


@dataclass
class Group:
    """棋串（连通的同色棋子）"""
    color: Stone
    stones: FrozenSet[Point]
    liberties: FrozenSet[Point]

    @property
    def num_liberties(self) -> int:
        """气的数量"""
        return len(self.liberties)

    def __len__(self) -> int:
        return len(self.stones)


class Board:
    """
    围棋棋盘

    使用 numpy 数组存储棋盘状态，支持:
    - 棋子放置和移除
    - 气的计算
    - 棋串识别
    - Zobrist 哈希（用于劫的判断）
    """

    def __init__(self, size: int = 19):
        """
        初始化棋盘

        Args:
            size: 棋盘大小，默认19路
        """
        if size not in (9, 13, 19):
            raise ValueError(f"Invalid board size: {size}. Must be 9, 13, or 19.")

        self.size = size
        self._grid = np.zeros((size, size), dtype=np.int8)
        self._group_cache: dict[Point, Group] = {}

        # Zobrist 哈希表（用于快速判断重复局面）
        self._zobrist_table = self._init_zobrist_table()
        self._hash = 0

    def _init_zobrist_table(self) -> np.ndarray:
        """初始化 Zobrist 哈希表"""
        np.random.seed(42)  # 固定种子保证一致性
        # 为每个位置的每种状态生成随机数
        return np.random.randint(
            0, 2**63,
            size=(self.size, self.size, 3),
            dtype=np.uint64
        )

    @property
    def hash(self) -> int:
        """获取当前棋盘的 Zobrist 哈希值"""
        return int(self._hash)

    def copy(self) -> Board:
        """深拷贝棋盘"""
        new_board = Board(self.size)
        new_board._grid = self._grid.copy()
        new_board._hash = self._hash
        new_board._zobrist_table = self._zobrist_table  # 共享哈希表
        return new_board

    def get(self, point: Point) -> Stone:
        """获取指定位置的棋子"""
        return Stone(self._grid[point.row, point.col])

    def set(self, point: Point, stone: Stone) -> None:
        """设置指定位置的棋子（内部使用）"""
        old_stone = self._grid[point.row, point.col]
        self._grid[point.row, point.col] = stone.value

        # 更新 Zobrist 哈希
        self._hash ^= int(self._zobrist_table[point.row, point.col, old_stone])
        self._hash ^= int(self._zobrist_table[point.row, point.col, stone.value])

        # 清除缓存
        self._group_cache.clear()

    def is_empty(self, point: Point) -> bool:
        """检查位置是否为空"""
        return self._grid[point.row, point.col] == Stone.EMPTY

    def is_on_board(self, point: Point) -> bool:
        """检查坐标是否在棋盘内"""
        return 0 <= point.row < self.size and 0 <= point.col < self.size

    def get_group(self, point: Point) -> Optional[Group]:
        """
        获取包含指定位置棋子的棋串

        使用 BFS 找到所有连通的同色棋子及其气
        """
        if point in self._group_cache:
            return self._group_cache[point]

        stone = self.get(point)
        if stone == Stone.EMPTY:
            return None

        # BFS 找连通块
        stones: Set[Point] = set()
        liberties: Set[Point] = set()
        queue = [point]
        visited = {point}

        while queue:
            current = queue.pop(0)
            stones.add(current)

            for neighbor in current.neighbors(self.size):
                if neighbor in visited:
                    continue
                visited.add(neighbor)

                neighbor_stone = self.get(neighbor)
                if neighbor_stone == Stone.EMPTY:
                    liberties.add(neighbor)
                elif neighbor_stone == stone:
                    queue.append(neighbor)

        group = Group(
            color=stone,
            stones=frozenset(stones),
            liberties=frozenset(liberties)
        )

        # 缓存结果
        for s in stones:
            self._group_cache[s] = group

        return group

    def count_liberties(self, point: Point) -> int:
        """计算指定位置棋串的气数"""
        group = self.get_group(point)
        return group.num_liberties if group else 0

    def get_all_groups(self, color: Optional[Stone] = None) -> list[Group]:
        """获取所有棋串"""
        groups = []
        visited: Set[Point] = set()

        for row in range(self.size):
            for col in range(self.size):
                point = Point(row, col)
                if point in visited:
                    continue

                stone = self.get(point)
                if stone == Stone.EMPTY:
                    continue

                if color is not None and stone != color:
                    continue

                group = self.get_group(point)
                if group:
                    groups.append(group)
                    visited.update(group.stones)

        return groups

    def place_stone(self, point: Point, stone: Stone) -> Set[Point]:
        """
        放置棋子并处理提子

        Args:
            point: 落子位置
            stone: 棋子颜色

        Returns:
            被提掉的棋子位置集合
        """
        if not self.is_empty(point):
            raise ValueError(f"Position {point} is not empty")

        self.set(point, stone)
        captured: Set[Point] = set()

        # 检查相邻的对手棋串是否被吃
        opponent = stone.opponent
        for neighbor in point.neighbors(self.size):
            if self.get(neighbor) == opponent:
                group = self.get_group(neighbor)
                if group and group.num_liberties == 0:
                    captured.update(group.stones)

        # 移除被提的棋子
        for p in captured:
            self.set(p, Stone.EMPTY)

        return captured

    def remove_stone(self, point: Point) -> None:
        """移除棋子"""
        self.set(point, Stone.EMPTY)

    def get_legal_points(self, stone: Stone, ko_point: Optional[Point] = None) -> list[Point]:
        """
        获取所有合法落子点

        Args:
            stone: 要落子的颜色
            ko_point: 劫禁点

        Returns:
            合法落子点列表
        """
        legal = []
        for row in range(self.size):
            for col in range(self.size):
                point = Point(row, col)
                if point == ko_point:
                    continue
                if self.is_empty(point) and self._is_legal_move(point, stone):
                    legal.append(point)
        return legal

    def _is_legal_move(self, point: Point, stone: Stone) -> bool:
        """检查落子是否合法（不考虑劫）"""
        if not self.is_empty(point):
            return False

        # 模拟落子
        test_board = self.copy()
        test_board.set(point, stone)

        # 检查是否能吃掉对手
        opponent = stone.opponent
        for neighbor in point.neighbors(self.size):
            if test_board.get(neighbor) == opponent:
                group = test_board.get_group(neighbor)
                if group and group.num_liberties == 0:
                    return True  # 可以提子

        # 检查自己是否有气
        group = test_board.get_group(point)
        return group is not None and group.num_liberties > 0

    def to_numpy(self) -> np.ndarray:
        """转换为 numpy 数组"""
        return self._grid.copy()

    def to_feature_planes(self, current_player: Stone) -> np.ndarray:
        """
        转换为神经网络输入特征平面

        返回 3 个平面:
        - 当前玩家的棋子
        - 对手的棋子
        - 当前玩家颜色 (全1=黑, 全0=白)
        """
        planes = np.zeros((3, self.size, self.size), dtype=np.float32)

        opponent = current_player.opponent

        planes[0] = (self._grid == current_player.value).astype(np.float32)
        planes[1] = (self._grid == opponent.value).astype(np.float32)
        planes[2] = np.ones((self.size, self.size), dtype=np.float32) if current_player == Stone.BLACK else 0

        return planes

    def __str__(self) -> str:
        """棋盘的字符串表示"""
        lines = []

        # 列标签
        col_labels = "   "
        for col in range(self.size):
            if col >= 8:
                col_labels += chr(ord('A') + col + 1) + " "
            else:
                col_labels += chr(ord('A') + col) + " "
        lines.append(col_labels)

        # 棋盘内容
        for row in range(self.size - 1, -1, -1):
            row_str = f"{row + 1:2d} "
            for col in range(self.size):
                stone = Stone(self._grid[row, col])
                row_str += str(stone) + " "
            row_str += f"{row + 1:2d}"
            lines.append(row_str)

        lines.append(col_labels)
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"Board(size={self.size}, hash={self._hash})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Board):
            return False
        return self.size == other.size and np.array_equal(self._grid, other._grid)

    def __hash__(self) -> int:
        return self.hash
