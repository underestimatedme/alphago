/**
 * 游戏相关类型定义
 */

// 棋子类型
export type Stone = 'empty' | 'black' | 'white';

// 坐标点
export interface Point {
  row: number;
  col: number;
}

// 棋盘状态
export interface BoardState {
  size: number;
  grid: Stone[][];
  lastMove: Point | null;
  koPoint: Point | null;
}

// 玩家
export type Player = 'black' | 'white';

// 游戏模式
export type GameMode = 'pvp' | 'pve' | 'eve';

// AI 难度
export type AIDifficulty = 'easy' | 'medium' | 'hard';

// 游戏状态
export interface GameState {
  board: BoardState;
  currentPlayer: Player;
  moveCount: number;
  captures: {
    black: number;
    white: number;
  };
  isGameOver: boolean;
  winner: Player | null;
  moveHistory: Move[];
}

// 落子记录
export interface Move {
  player: Player;
  point: Point | null; // null 表示 PASS
  captures: Point[];
  moveNumber: number;
}

// AI 落子信息
export interface AIMoveInfo {
  action: Point | null;
  policy: number[];
  value: number;
  visits: number;
  topMoves: {
    action: string;
    visits: number;
    qValue: number;
    prior: number;
  }[];
}

// API 响应类型
export interface GameResponse {
  success: boolean;
  state: GameState;
  message?: string;
}

export interface AIMoveResponse {
  success: boolean;
  move: Point | null;
  info: AIMoveInfo;
}

// 游戏配置
export interface GameConfig {
  boardSize: 9 | 13 | 19;
  komi: number;
  mode: GameMode;
  aiDifficulty: AIDifficulty;
  playerColor: Player;
}

// WebSocket 消息类型
export type WSMessageType =
  | 'game_state'
  | 'move'
  | 'ai_thinking'
  | 'ai_move'
  | 'game_over'
  | 'error';

export interface WSMessage {
  type: WSMessageType;
  data: unknown;
}
