/**
 * API 服务
 */

import type {
  GameConfig,
  GameResponse,
  AIMoveResponse,
  Point,
  AIDifficulty,
} from '../types/game';

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000';

class GameApi {
  private baseUrl: string;

  constructor(baseUrl: string = API_BASE) {
    this.baseUrl = baseUrl;
  }

  private async request<T>(
    endpoint: string,
    options: RequestInit = {}
  ): Promise<T> {
    const url = `${this.baseUrl}${endpoint}`;

    const response = await fetch(url, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...options.headers,
      },
    });

    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`);
    }

    return response.json();
  }

  /**
   * 创建新游戏
   */
  async newGame(config: GameConfig): Promise<GameResponse> {
    return this.request<GameResponse>('/api/game/new', {
      method: 'POST',
      body: JSON.stringify({
        board_size: config.boardSize,
        komi: config.komi,
        mode: config.mode,
        ai_difficulty: config.aiDifficulty,
        player_color: config.playerColor,
      }),
    });
  }

  /**
   * 落子
   */
  async makeMove(point: Point | null): Promise<GameResponse> {
    return this.request<GameResponse>('/api/game/move', {
      method: 'POST',
      body: JSON.stringify({
        row: point?.row ?? null,
        col: point?.col ?? null,
      }),
    });
  }

  /**
   * Pass
   */
  async pass(): Promise<GameResponse> {
    return this.request<GameResponse>('/api/game/pass', {
      method: 'POST',
    });
  }

  /**
   * 悔棋
   */
  async undo(): Promise<GameResponse> {
    return this.request<GameResponse>('/api/game/undo', {
      method: 'POST',
    });
  }

  /**
   * 获取 AI 落子
   */
  async getAIMove(
    difficulty: AIDifficulty = 'medium',
    signal?: AbortSignal
  ): Promise<AIMoveResponse> {
    return this.request<AIMoveResponse>('/api/game/ai-move', {
      method: 'POST',
      body: JSON.stringify({ difficulty }),
      signal,
    });
  }

  /**
   * 获取当前游戏状态
   */
  async getGameState(): Promise<GameResponse> {
    return this.request<GameResponse>('/api/game/state');
  }

  /**
   * 健康检查
   */
  async healthCheck(): Promise<{ status: string }> {
    return this.request<{ status: string }>('/health');
  }
}

// 导出单例
export const gameApi = new GameApi();

export default gameApi;
