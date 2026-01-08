/**
 * 游戏控制组件
 */

import React from 'react';
import type { Player, GameMode, AIDifficulty } from '../types/game';
import './GameControls.css';

interface GameControlsProps {
  currentPlayer: Player;
  moveCount: number;
  captures: { black: number; white: number };
  isGameOver: boolean;
  winner: Player | null;
  isThinking: boolean;
  gameMode: GameMode;
  onPass: () => void;
  onResign: () => void;
  onUndo: () => void;
  onNewGame: () => void;
}

export const GameControls: React.FC<GameControlsProps> = ({
  currentPlayer,
  moveCount,
  captures,
  isGameOver,
  winner,
  isThinking,
  onPass,
  onResign,
  onUndo,
  onNewGame,
}) => {
  return (
    <div className="game-controls">
      {/* 游戏状态 */}
      <div className="status-panel">
        {isGameOver ? (
          <div className="game-over">
            <h3>游戏结束</h3>
            <p className={`winner ${winner}`}>
              {winner === 'black' ? '黑方胜' : winner === 'white' ? '白方胜' : '和棋'}
            </p>
          </div>
        ) : (
          <div className="current-turn">
            <span className={`turn-indicator ${currentPlayer}`}>
              {currentPlayer === 'black' ? '●' : '○'}
            </span>
            <span className="turn-text">
              {currentPlayer === 'black' ? '黑方' : '白方'}行棋
            </span>
            {isThinking && <span className="thinking">AI 思考中...</span>}
          </div>
        )}
      </div>

      {/* 统计信息 */}
      <div className="stats-panel">
        <div className="stat-item">
          <span className="stat-label">步数</span>
          <span className="stat-value">{moveCount}</span>
        </div>
        <div className="stat-item">
          <span className="stat-label">黑方提子</span>
          <span className="stat-value">{captures.black}</span>
        </div>
        <div className="stat-item">
          <span className="stat-label">白方提子</span>
          <span className="stat-value">{captures.white}</span>
        </div>
      </div>

      {/* 控制按钮 */}
      <div className="button-panel">
        <button
          className="control-btn pass-btn"
          onClick={onPass}
          disabled={isGameOver || isThinking}
        >
          虚着 (Pass)
        </button>
        <button
          className="control-btn undo-btn"
          onClick={onUndo}
          disabled={moveCount === 0 || isThinking}
        >
          悔棋
        </button>
        <button
          className="control-btn resign-btn"
          onClick={onResign}
          disabled={isGameOver || isThinking}
        >
          认输
        </button>
        <button
          className="control-btn new-game-btn"
          onClick={onNewGame}
        >
          新游戏
        </button>
      </div>
    </div>
  );
};

// 游戏设置面板
interface GameSettingsProps {
  boardSize: 9 | 13 | 19;
  gameMode: GameMode;
  aiDifficulty: AIDifficulty;
  playerColor: Player;
  onBoardSizeChange: (size: 9 | 13 | 19) => void;
  onGameModeChange: (mode: GameMode) => void;
  onAIDifficultyChange: (difficulty: AIDifficulty) => void;
  onPlayerColorChange: (color: Player) => void;
  onStartGame: () => void;
}

export const GameSettings: React.FC<GameSettingsProps> = ({
  boardSize,
  gameMode,
  aiDifficulty,
  playerColor,
  onBoardSizeChange,
  onGameModeChange,
  onAIDifficultyChange,
  onPlayerColorChange,
  onStartGame,
}) => {
  return (
    <div className="game-settings">
      <h2>游戏设置</h2>

      {/* 棋盘大小 */}
      <div className="setting-group">
        <label>棋盘大小</label>
        <div className="button-group">
          {([9, 13, 19] as const).map((size) => (
            <button
              key={size}
              className={`option-btn ${boardSize === size ? 'active' : ''}`}
              onClick={() => onBoardSizeChange(size)}
            >
              {size}×{size}
            </button>
          ))}
        </div>
      </div>

      {/* 游戏模式 */}
      <div className="setting-group">
        <label>游戏模式</label>
        <div className="button-group">
          <button
            className={`option-btn ${gameMode === 'pvp' ? 'active' : ''}`}
            onClick={() => onGameModeChange('pvp')}
          >
            双人对战
          </button>
          <button
            className={`option-btn ${gameMode === 'pve' ? 'active' : ''}`}
            onClick={() => onGameModeChange('pve')}
          >
            人机对战
          </button>
          <button
            className={`option-btn ${gameMode === 'eve' ? 'active' : ''}`}
            onClick={() => onGameModeChange('eve')}
          >
            AI 对战
          </button>
        </div>
      </div>

      {/* AI 难度 (仅人机模式显示) */}
      {(gameMode === 'pve' || gameMode === 'eve') && (
        <div className="setting-group">
          <label>AI 难度</label>
          <div className="button-group">
            <button
              className={`option-btn ${aiDifficulty === 'easy' ? 'active' : ''}`}
              onClick={() => onAIDifficultyChange('easy')}
            >
              简单
            </button>
            <button
              className={`option-btn ${aiDifficulty === 'medium' ? 'active' : ''}`}
              onClick={() => onAIDifficultyChange('medium')}
            >
              中等
            </button>
            <button
              className={`option-btn ${aiDifficulty === 'hard' ? 'active' : ''}`}
              onClick={() => onAIDifficultyChange('hard')}
            >
              困难
            </button>
          </div>
        </div>
      )}

      {/* 玩家颜色 (仅人机模式显示) */}
      {gameMode === 'pve' && (
        <div className="setting-group">
          <label>执子颜色</label>
          <div className="button-group">
            <button
              className={`option-btn ${playerColor === 'black' ? 'active' : ''}`}
              onClick={() => onPlayerColorChange('black')}
            >
              ● 黑棋
            </button>
            <button
              className={`option-btn ${playerColor === 'white' ? 'active' : ''}`}
              onClick={() => onPlayerColorChange('white')}
            >
              ○ 白棋
            </button>
          </div>
        </div>
      )}

      {/* 开始按钮 */}
      <button className="start-btn" onClick={onStartGame}>
        开始游戏
      </button>
    </div>
  );
};

// AI 分析面板
interface AIAnalysisProps {
  thinking: boolean;
  value: number | null;
  visits: number | null;
  topMoves: {
    action: string;
    visits: number;
    qValue: number;
    prior: number;
  }[];
}

export const AIAnalysis: React.FC<AIAnalysisProps> = ({
  thinking,
  value,
  visits,
  topMoves,
}) => {
  if (!thinking && topMoves.length === 0) {
    return null;
  }

  return (
    <div className="ai-analysis">
      <h3>AI 分析</h3>

      {thinking ? (
        <div className="thinking-indicator">
          <div className="spinner"></div>
          <span>分析中...</span>
        </div>
      ) : (
        <>
          {value !== null && (
            <div className="analysis-stat">
              <span className="label">胜率评估:</span>
              <span className={`value ${value > 0 ? 'positive' : value < 0 ? 'negative' : ''}`}>
                {((value + 1) / 2 * 100).toFixed(1)}%
              </span>
            </div>
          )}

          {visits !== null && (
            <div className="analysis-stat">
              <span className="label">搜索次数:</span>
              <span className="value">{visits}</span>
            </div>
          )}

          {topMoves.length > 0 && (
            <div className="top-moves">
              <h4>候选着法</h4>
              <table>
                <thead>
                  <tr>
                    <th>位置</th>
                    <th>访问</th>
                    <th>Q值</th>
                    <th>先验</th>
                  </tr>
                </thead>
                <tbody>
                  {topMoves.slice(0, 5).map((move, idx) => (
                    <tr key={idx}>
                      <td>{move.action}</td>
                      <td>{move.visits}</td>
                      <td>{move.qValue.toFixed(3)}</td>
                      <td>{(move.prior * 100).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </div>
  );
};

export default GameControls;
