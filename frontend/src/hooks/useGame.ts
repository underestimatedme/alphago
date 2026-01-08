/**
 * 游戏状态 Hook
 */

import { useState, useCallback, useEffect, useRef } from 'react';
import type {
  GameState,
  GameConfig,
  Point,
  Player,
  Stone,
  Move,
  AIMoveInfo,
  BoardState,
} from '../types/game';
import { gameApi } from '../services/api';

// 初始棋盘状态
const createInitialBoard = (size: number): BoardState => ({
  size,
  grid: Array(size).fill(null).map(() => Array(size).fill('empty' as Stone)),
  lastMove: null,
  koPoint: null,
});

// 初始游戏状态
const createInitialGameState = (size: number): GameState => ({
  board: createInitialBoard(size),
  currentPlayer: 'black',
  moveCount: 0,
  captures: { black: 0, white: 0 },
  isGameOver: false,
  winner: null,
  moveHistory: [],
});

// 默认配置
const defaultConfig: GameConfig = {
  boardSize: 9,
  komi: 7.5,
  mode: 'pve',
  aiDifficulty: 'medium',
  playerColor: 'black',
};

export interface UseGameReturn {
  // 状态
  gameState: GameState;
  config: GameConfig;
  isThinking: boolean;
  aiInfo: AIMoveInfo | null;
  error: string | null;
  gameStarted: boolean;

  // 配置操作
  setConfig: (config: Partial<GameConfig>) => void;

  // 游戏操作
  startGame: () => Promise<void>;
  makeMove: (point: Point) => Promise<void>;
  pass: () => Promise<void>;
  resign: () => void;
  undo: () => Promise<void>;
  resetGame: () => void;
}

export function useGame(): UseGameReturn {
  const [gameState, setGameState] = useState<GameState>(() =>
    createInitialGameState(defaultConfig.boardSize)
  );
  const [config, setConfigState] = useState<GameConfig>(defaultConfig);
  const [isThinking, setIsThinking] = useState(false);
  const [aiInfo, setAiInfo] = useState<AIMoveInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [gameStarted, setGameStarted] = useState(false);

  // 用于取消 AI 请求
  const abortControllerRef = useRef<AbortController | null>(null);

  // 更新配置
  const setConfig = useCallback((newConfig: Partial<GameConfig>) => {
    setConfigState(prev => {
      const updated = { ...prev, ...newConfig };
      // 如果棋盘大小改变，重置游戏状态
      if (newConfig.boardSize && newConfig.boardSize !== prev.boardSize) {
        setGameState(createInitialGameState(newConfig.boardSize));
        setGameStarted(false);
      }
      return updated;
    });
  }, []);

  // 开始游戏
  const startGame = useCallback(async () => {
    try {
      setError(null);
      const response = await gameApi.newGame(config);
      if (response.success) {
        setGameState(response.state);
        setGameStarted(true);
        setAiInfo(null);

        // 如果 AI 先手
        if (config.mode === 'pve' && config.playerColor === 'white') {
          // AI 执黑先手
          requestAIMove(response.state);
        } else if (config.mode === 'eve') {
          // AI vs AI
          requestAIMove(response.state);
        }
      } else {
        setError(response.message || '创建游戏失败');
      }
    } catch (err) {
      setError('连接服务器失败');
      // 离线模式：直接创建本地游戏
      setGameState(createInitialGameState(config.boardSize));
      setGameStarted(true);
    }
  }, [config]);

  // 请求 AI 落子
  const requestAIMove = useCallback(async (state: GameState) => {
    if (state.isGameOver) return;

    setIsThinking(true);
    abortControllerRef.current = new AbortController();

    try {
      const response = await gameApi.getAIMove(
        config.aiDifficulty,
        abortControllerRef.current.signal
      );

      if (response.success) {
        setAiInfo(response.info);
        // 更新游戏状态
        const newState = await gameApi.makeMove(response.move);
        if (newState.success) {
          setGameState(newState.state);

          // AI vs AI 模式继续
          if (config.mode === 'eve' && !newState.state.isGameOver) {
            setTimeout(() => requestAIMove(newState.state), 500);
          }
        }
      }
    } catch (err: unknown) {
      if (err instanceof Error && err.name !== 'AbortError') {
        console.error('AI move error:', err);
      }
    } finally {
      setIsThinking(false);
    }
  }, [config]);

  // 玩家落子
  const makeMove = useCallback(async (point: Point) => {
    if (gameState.isGameOver || isThinking) return;

    // 检查是否轮到玩家
    if (config.mode === 'pve') {
      const isPlayerTurn = gameState.currentPlayer === config.playerColor;
      if (!isPlayerTurn) return;
    }

    try {
      setError(null);
      const response = await gameApi.makeMove(point);

      if (response.success) {
        setGameState(response.state);

        // 人机模式下，轮到 AI
        if (config.mode === 'pve' && !response.state.isGameOver) {
          requestAIMove(response.state);
        }
      } else {
        setError(response.message || '无效落子');
      }
    } catch (err) {
      // 离线模式：本地处理
      handleLocalMove(point);
    }
  }, [gameState, isThinking, config, requestAIMove]);

  // 本地落子处理（离线模式）
  const handleLocalMove = useCallback((point: Point) => {
    const { board, currentPlayer, moveCount, captures, moveHistory } = gameState;
    const { row, col } = point;

    // 基本检查
    if (board.grid[row][col] !== 'empty') {
      setError('此位置已有棋子');
      return;
    }

    // 更新棋盘
    const newGrid = board.grid.map(r => [...r]);
    newGrid[row][col] = currentPlayer;

    // 简单的提子逻辑（简化版）
    const opponent: Stone = currentPlayer === 'black' ? 'white' : 'black';
    let capturedCount = 0;

    // 检查四个方向的对手棋子
    const directions = [[-1, 0], [1, 0], [0, -1], [0, 1]];
    for (const [dr, dc] of directions) {
      const nr = row + dr;
      const nc = col + dc;
      if (nr >= 0 && nr < board.size && nc >= 0 && nc < board.size) {
        if (newGrid[nr][nc] === opponent) {
          // 简化：不检查气，实际需要完整的气计算
        }
      }
    }

    const newMove: Move = {
      player: currentPlayer,
      point,
      captures: [],
      moveNumber: moveCount + 1,
    };

    setGameState({
      ...gameState,
      board: {
        ...board,
        grid: newGrid,
        lastMove: point,
      },
      currentPlayer: currentPlayer === 'black' ? 'white' : 'black',
      moveCount: moveCount + 1,
      captures: {
        ...captures,
        [currentPlayer]: captures[currentPlayer as keyof typeof captures] + capturedCount,
      },
      moveHistory: [...moveHistory, newMove],
    });
  }, [gameState]);

  // Pass
  const pass = useCallback(async () => {
    if (gameState.isGameOver || isThinking) return;

    try {
      const response = await gameApi.pass();
      if (response.success) {
        setGameState(response.state);

        if (config.mode === 'pve' && !response.state.isGameOver) {
          requestAIMove(response.state);
        }
      }
    } catch (err) {
      // 离线模式
      const newMove: Move = {
        player: gameState.currentPlayer,
        point: null,
        captures: [],
        moveNumber: gameState.moveCount + 1,
      };

      // 检查双方连续 Pass
      const lastMove = gameState.moveHistory[gameState.moveHistory.length - 1];
      const isDoublePass = lastMove?.point === null;

      setGameState({
        ...gameState,
        currentPlayer: gameState.currentPlayer === 'black' ? 'white' : 'black',
        moveCount: gameState.moveCount + 1,
        moveHistory: [...gameState.moveHistory, newMove],
        isGameOver: isDoublePass,
        winner: isDoublePass ? null : gameState.winner, // 简化：和棋
      });
    }
  }, [gameState, isThinking, config, requestAIMove]);

  // 认输
  const resign = useCallback(() => {
    if (gameState.isGameOver) return;

    const winner: Player = gameState.currentPlayer === 'black' ? 'white' : 'black';
    setGameState({
      ...gameState,
      isGameOver: true,
      winner,
    });
  }, [gameState]);

  // 悔棋
  const undo = useCallback(async () => {
    if (gameState.moveCount === 0 || isThinking) return;

    try {
      const response = await gameApi.undo();
      if (response.success) {
        setGameState(response.state);
      }
    } catch (err) {
      // 离线模式：简单悔棋
      if (gameState.moveHistory.length > 0) {
        // 这里需要完整实现，暂时简化
        setError('离线模式暂不支持悔棋');
      }
    }
  }, [gameState, isThinking]);

  // 重置游戏
  const resetGame = useCallback(() => {
    abortControllerRef.current?.abort();
    setGameState(createInitialGameState(config.boardSize));
    setGameStarted(false);
    setIsThinking(false);
    setAiInfo(null);
    setError(null);
  }, [config.boardSize]);

  // 清理
  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  return {
    gameState,
    config,
    isThinking,
    aiInfo,
    error,
    gameStarted,
    setConfig,
    startGame,
    makeMove,
    pass,
    resign,
    undo,
    resetGame,
  };
}

export default useGame;
