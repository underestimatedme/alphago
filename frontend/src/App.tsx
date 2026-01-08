/**
 * AlphaGo Zero 主应用
 */

import { useState, useMemo } from 'react';
import { Board, GameControls, GameSettings, AIAnalysis } from './components';
import { useGame } from './hooks/useGame';
import './App.css';

function App() {
  const {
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
  } = useGame();

  const [showSettings, setShowSettings] = useState(true);

  // 开始游戏
  const handleStartGame = async () => {
    await startGame();
    setShowSettings(false);
  };

  // 新游戏
  const handleNewGame = () => {
    resetGame();
    setShowSettings(true);
  };

  // 转换 AI 候选着法格式
  const topMoves = useMemo(() => {
    if (!aiInfo?.topMoves) return [];
    return aiInfo.topMoves.map((m) => ({
      action: typeof m.action === 'string' ? m.action : `${m.action}`,
      visits: m.visits,
      qValue: m.qValue,
      prior: m.prior,
    }));
  }, [aiInfo]);

  // 设置界面
  if (showSettings && !gameStarted) {
    return (
      <div className="app">
        <header className="app-header">
          <h1>AlphaGo Zero</h1>
          <p className="subtitle">围棋 AI 对战平台</p>
        </header>
        <main className="settings-container">
          <GameSettings
            boardSize={config.boardSize}
            gameMode={config.mode}
            aiDifficulty={config.aiDifficulty}
            playerColor={config.playerColor}
            onBoardSizeChange={(size) => setConfig({ boardSize: size })}
            onGameModeChange={(mode) => setConfig({ mode })}
            onAIDifficultyChange={(difficulty) => setConfig({ aiDifficulty: difficulty })}
            onPlayerColorChange={(color) => setConfig({ playerColor: color })}
            onStartGame={handleStartGame}
          />
        </main>
      </div>
    );
  }

  // 游戏界面
  return (
    <div className="app">
      <header className="app-header">
        <h1>AlphaGo Zero</h1>
      </header>

      <main className="game-container">
        <div className="board-section">
          <Board
            state={gameState.board}
            onCellClick={makeMove}
            disabled={isThinking || gameState.isGameOver}
          />
        </div>

        <aside className="controls-section">
          <GameControls
            currentPlayer={gameState.currentPlayer}
            moveCount={gameState.moveCount}
            captures={gameState.captures}
            isGameOver={gameState.isGameOver}
            winner={gameState.winner}
            isThinking={isThinking}
            gameMode={config.mode}
            onPass={pass}
            onResign={resign}
            onUndo={undo}
            onNewGame={handleNewGame}
          />

          {config.mode !== 'pvp' && (
            <AIAnalysis
              thinking={isThinking}
              value={aiInfo?.value ?? null}
              visits={aiInfo?.visits ?? null}
              topMoves={topMoves}
            />
          )}

          {error && <div className="error-message">{error}</div>}
        </aside>
      </main>
    </div>
  );
}

export default App;
