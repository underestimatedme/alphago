"""
SGF (Smart Game Format) 棋谱解析器

支持读取和写入 SGF 格式的围棋棋谱
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path

from .board import Point, Stone
from .state import GameState, Player


@dataclass
class SGFNode:
    """SGF 节点"""
    properties: Dict[str, List[str]] = field(default_factory=dict)
    children: List[SGFNode] = field(default_factory=list)
    parent: Optional[SGFNode] = None

    def get(self, key: str, default: Any = None) -> Any:
        """获取属性值"""
        values = self.properties.get(key)
        if values is None:
            return default
        return values[0] if len(values) == 1 else values

    def set(self, key: str, value: str) -> None:
        """设置属性值"""
        self.properties[key] = [value]

    def add(self, key: str, value: str) -> None:
        """添加属性值"""
        if key not in self.properties:
            self.properties[key] = []
        self.properties[key].append(value)


@dataclass
class SGFGameInfo:
    """棋谱信息"""
    player_black: str = ""
    player_white: str = ""
    black_rank: str = ""
    white_rank: str = ""
    result: str = ""
    komi: float = 7.5
    board_size: int = 19
    handicap: int = 0
    date: str = ""
    event: str = ""
    rules: str = ""
    time_limit: str = ""
    overtime: str = ""
    comment: str = ""


class SGFParser:
    """
    SGF 棋谱解析器

    支持解析标准 SGF 格式的围棋棋谱
    """

    # SGF 属性正则
    PROPERTY_PATTERN = re.compile(r'([A-Z]+)((?:\[[^\]]*\])+)')
    VALUE_PATTERN = re.compile(r'\[([^\]]*)\]')

    def __init__(self):
        self.root: Optional[SGFNode] = None
        self.game_info = SGFGameInfo()

    def parse(self, sgf_content: str) -> SGFNode:
        """
        解析 SGF 字符串

        Args:
            sgf_content: SGF 格式字符串

        Returns:
            解析后的根节点
        """
        sgf_content = sgf_content.strip()
        if not sgf_content.startswith('('):
            raise ValueError("Invalid SGF: must start with '('")

        self.root, _ = self._parse_tree(sgf_content, 0)
        self._extract_game_info()
        return self.root

    def parse_file(self, filepath: str | Path) -> SGFNode:
        """从文件解析 SGF"""
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        return self.parse(content)

    def _parse_tree(self, content: str, pos: int) -> Tuple[SGFNode, int]:
        """递归解析 SGF 树"""
        if content[pos] != '(':
            raise ValueError(f"Expected '(' at position {pos}")

        pos += 1  # skip '('
        root_node = None
        current_node = None

        while pos < len(content):
            char = content[pos]

            if char == ')':
                # 结束当前分支
                return root_node or SGFNode(), pos + 1

            elif char == '(':
                # 分支
                if current_node is None:
                    raise ValueError(f"Unexpected '(' at position {pos}")
                child, pos = self._parse_tree(content, pos)
                child.parent = current_node
                current_node.children.append(child)

            elif char == ';':
                # 新节点
                new_node = SGFNode()
                if root_node is None:
                    root_node = new_node
                else:
                    new_node.parent = current_node
                    if current_node:
                        current_node.children.append(new_node)
                current_node = new_node
                pos += 1

            elif char.isalpha():
                # 属性
                match = self.PROPERTY_PATTERN.match(content, pos)
                if match and current_node:
                    prop_name = match.group(1)
                    prop_values = self.VALUE_PATTERN.findall(match.group(2))
                    current_node.properties[prop_name] = prop_values
                    pos = match.end()
                else:
                    pos += 1

            elif char in ' \t\n\r':
                # 空白字符
                pos += 1

            else:
                pos += 1

        return root_node or SGFNode(), pos

    def _extract_game_info(self) -> None:
        """从根节点提取游戏信息"""
        if not self.root:
            return

        info = self.game_info
        info.player_black = self.root.get('PB', '')
        info.player_white = self.root.get('PW', '')
        info.black_rank = self.root.get('BR', '')
        info.white_rank = self.root.get('WR', '')
        info.result = self.root.get('RE', '')
        info.date = self.root.get('DT', '')
        info.event = self.root.get('EV', '')
        info.rules = self.root.get('RU', '')
        info.time_limit = self.root.get('TM', '')
        info.overtime = self.root.get('OT', '')
        info.comment = self.root.get('C', '')

        # 棋盘大小
        size_str = self.root.get('SZ', '19')
        try:
            info.board_size = int(size_str)
        except ValueError:
            info.board_size = 19

        # 贴目
        komi_str = self.root.get('KM', '7.5')
        try:
            info.komi = float(komi_str)
        except ValueError:
            info.komi = 7.5

        # 让子
        handicap_str = self.root.get('HA', '0')
        try:
            info.handicap = int(handicap_str)
        except ValueError:
            info.handicap = 0

    def get_moves(self) -> List[Tuple[Stone, Optional[Point]]]:
        """
        获取棋谱中的所有着法

        Returns:
            (棋子颜色, 落子位置) 列表，位置为 None 表示 PASS
        """
        if not self.root:
            return []

        moves = []
        self._collect_moves(self.root, moves)
        return moves

    def _collect_moves(
        self,
        node: SGFNode,
        moves: List[Tuple[Stone, Optional[Point]]]
    ) -> None:
        """递归收集着法"""
        # 黑棋着法
        if 'B' in node.properties:
            coord = node.properties['B'][0]
            point = self._parse_coord(coord) if coord else None
            moves.append((Stone.BLACK, point))

        # 白棋着法
        if 'W' in node.properties:
            coord = node.properties['W'][0]
            point = self._parse_coord(coord) if coord else None
            moves.append((Stone.WHITE, point))

        # 让子设置 (AB/AW)
        if 'AB' in node.properties:
            for coord in node.properties['AB']:
                point = self._parse_coord(coord)
                if point:
                    moves.append((Stone.BLACK, point))

        if 'AW' in node.properties:
            for coord in node.properties['AW']:
                point = self._parse_coord(coord)
                if point:
                    moves.append((Stone.WHITE, point))

        # 递归处理子节点（只取主分支）
        if node.children:
            self._collect_moves(node.children[0], moves)

    def _parse_coord(self, coord: str) -> Optional[Point]:
        """解析 SGF 坐标"""
        if not coord or len(coord) != 2:
            return None

        try:
            return Point.from_sgf(coord, self.game_info.board_size)
        except ValueError:
            return None

    def to_game_state(self) -> GameState:
        """
        将 SGF 转换为 GameState

        Returns:
            游戏状态
        """
        state = GameState(
            board_size=self.game_info.board_size,
            komi=self.game_info.komi
        )

        moves = self.get_moves()
        for stone, point in moves:
            # 确保轮次正确
            expected_stone = state.current_player.stone
            if stone != expected_stone:
                # 可能是让子棋，需要特殊处理
                if point:
                    state.board.set(point, stone)
                continue

            success, _ = state.play(point)
            if not success:
                # 如果落子失败，尝试直接放置（可能是让子）
                if point:
                    state.board.set(point, stone)

        return state

    @staticmethod
    def from_game_state(
        state: GameState,
        player_black: str = "",
        player_white: str = "",
        result: str = ""
    ) -> str:
        """
        将 GameState 转换为 SGF 字符串

        Args:
            state: 游戏状态
            player_black: 黑方名称
            player_white: 白方名称
            result: 对局结果

        Returns:
            SGF 格式字符串
        """
        lines = ['(;']

        # 文件格式
        lines.append('FF[4]')
        lines.append('GM[1]')  # 围棋
        lines.append(f'SZ[{state.board_size}]')
        lines.append(f'KM[{state.komi}]')

        if player_black:
            lines.append(f'PB[{player_black}]')
        if player_white:
            lines.append(f'PW[{player_white}]')
        if result:
            lines.append(f'RE[{result}]')

        # 着法
        for record in state.move_history:
            if record.point is None:
                coord = ''
            else:
                coord = record.point.to_sgf(state.board_size)

            color = 'B' if record.stone == Stone.BLACK else 'W'
            lines.append(f';{color}[{coord}]')

        lines.append(')')
        return ''.join(lines)

    @staticmethod
    def save_game(
        state: GameState,
        filepath: str | Path,
        player_black: str = "",
        player_white: str = "",
        result: str = ""
    ) -> None:
        """保存游戏到 SGF 文件"""
        sgf_content = SGFParser.from_game_state(
            state, player_black, player_white, result
        )
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(sgf_content)


def parse_result(result_str: str) -> Tuple[Optional[Player], float]:
    """
    解析 SGF 结果字符串

    Args:
        result_str: 如 "B+2.5", "W+R", "0" (和棋)

    Returns:
        (获胜方, 领先目数)
    """
    if not result_str:
        return None, 0

    result_str = result_str.strip().upper()

    if result_str in ('0', 'DRAW', 'VOID', '?'):
        return None, 0

    match = re.match(r'([BW])\+(.+)', result_str)
    if not match:
        return None, 0

    winner = Player.BLACK if match.group(1) == 'B' else Player.WHITE
    margin_str = match.group(2)

    # 认输
    if margin_str in ('R', 'RESIGN', 'RESIGNATION'):
        return winner, float('inf')

    # 超时
    if margin_str in ('T', 'TIME'):
        return winner, float('inf')

    # 具体目数
    try:
        margin = float(margin_str)
        return winner, margin
    except ValueError:
        return winner, 0
