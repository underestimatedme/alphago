"""
FastAPI 主应用

提供围棋游戏 REST API
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Literal
import uvicorn

from ..game.state import GameState, Player
from ..game.board import Point, Stone
from ..model.network import AlphaGoZeroNetwork, create_network
from ..mcts import MCTSPlayer, MCTSConfig, NetworkEvaluator
from ..config.model_config import ModelConfig

app = FastAPI(
    title="AlphaGo Zero API",
    description="围棋 AI 游戏服务",
    version="0.1.0"
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局游戏状态
game_state: Optional[GameState] = None
ai_player: Optional[MCTSPlayer] = None
network: Optional[AlphaGoZeroNetwork] = None


# ============ 数据模型 ============

class PointModel(BaseModel):
    row: Optional[int] = None
    col: Optional[int] = None


class NewGameRequest(BaseModel):
    board_size: Literal[9, 13, 19] = 9
    komi: float = 7.5
    mode: Literal["pvp", "pve", "eve"] = "pve"
    ai_difficulty: Literal["easy", "medium", "hard"] = "medium"
    player_color: Literal["black", "white"] = "black"


class MoveRequest(BaseModel):
    row: Optional[int] = None
    col: Optional[int] = None


class AIMoveRequest(BaseModel):
    difficulty: Literal["easy", "medium", "hard"] = "medium"


class BoardStateResponse(BaseModel):
    size: int
    grid: List[List[str]]
    lastMove: Optional[PointModel]
    koPoint: Optional[PointModel]


class GameStateResponse(BaseModel):
    board: BoardStateResponse
    currentPlayer: str
    moveCount: int
    captures: dict
    isGameOver: bool
    winner: Optional[str]


class GameResponse(BaseModel):
    success: bool
    state: GameStateResponse
    message: Optional[str] = None


class AIMoveInfo(BaseModel):
    action: Optional[PointModel]
    policy: List[float]
    value: float
    visits: int
    topMoves: List[dict]


class AIMoveResponse(BaseModel):
    success: bool
    move: Optional[PointModel]
    info: AIMoveInfo


# ============ 辅助函数 ============

def get_difficulty_simulations(difficulty: str) -> int:
    """根据难度返回 MCTS 模拟次数"""
    # 优化：大幅减少模拟次数以提升响应速度
    # CPU 上每次神经网络推理约 50ms
    # easy: 10次 ≈ 0.5s, medium: 25次 ≈ 1.3s, hard: 50次 ≈ 2.5s
    return {
        "easy": 10,
        "medium": 25,
        "hard": 50
    }.get(difficulty, 25)


def stone_to_str(stone: Stone) -> str:
    """棋子转字符串"""
    if stone == Stone.BLACK:
        return "black"
    elif stone == Stone.WHITE:
        return "white"
    return "empty"


def player_to_str(player: Optional[Player]) -> Optional[str]:
    """玩家转字符串"""
    if player == Player.BLACK:
        return "black"
    elif player == Player.WHITE:
        return "white"
    return None


def game_state_to_response(state: GameState) -> GameStateResponse:
    """转换游戏状态为响应"""
    board = state.board

    # 转换棋盘
    grid = []
    for row in range(board.size):
        row_data = []
        for col in range(board.size):
            stone = board.get(Point(row, col))
            row_data.append(stone_to_str(stone))
        grid.append(row_data)

    # 最后落子
    last_move = None
    if state.move_history:
        last = state.move_history[-1]
        if last.point:
            last_move = PointModel(row=last.point.row, col=last.point.col)

    # 劫点
    ko_point = None
    if state.ko_point:
        ko_point = PointModel(row=state.ko_point.row, col=state.ko_point.col)

    return GameStateResponse(
        board=BoardStateResponse(
            size=board.size,
            grid=grid,
            lastMove=last_move,
            koPoint=ko_point
        ),
        currentPlayer=player_to_str(state.current_player) or "black",
        moveCount=state.move_count,
        captures={
            "black": state.captures[Player.BLACK],
            "white": state.captures[Player.WHITE]
        },
        isGameOver=state.is_game_over,
        winner=player_to_str(state.result.winner) if state.result else None
    )


def init_ai(board_size: int, difficulty: str):
    """初始化 AI"""
    global network, ai_player

    # 创建或复用网络
    if network is None or network.board_size != board_size:
        network = create_network(board_size=board_size, model_size="small")
        network.eval()

    # 创建 MCTS 配置
    num_sims = get_difficulty_simulations(difficulty)
    config = MCTSConfig(
        num_simulations=num_sims,
        c_puct=1.0,
        temperature=0.5 if difficulty == "easy" else 0.1,
        add_noise=difficulty == "easy"
    )

    ai_player = MCTSPlayer.from_network(network, config)


# ============ API 路由 ============

@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "ok"}


@app.post("/api/game/new", response_model=GameResponse)
async def new_game(request: NewGameRequest):
    """创建新游戏"""
    global game_state

    game_state = GameState(
        board_size=request.board_size,
        komi=request.komi
    )

    # 初始化 AI
    if request.mode in ("pve", "eve"):
        init_ai(request.board_size, request.ai_difficulty)

    return GameResponse(
        success=True,
        state=game_state_to_response(game_state)
    )


@app.get("/api/game/state", response_model=GameResponse)
async def get_game_state():
    """获取当前游戏状态"""
    if game_state is None:
        raise HTTPException(status_code=400, detail="游戏未开始")

    return GameResponse(
        success=True,
        state=game_state_to_response(game_state)
    )


@app.post("/api/game/move", response_model=GameResponse)
async def make_move(request: MoveRequest):
    """落子"""
    global game_state

    if game_state is None:
        raise HTTPException(status_code=400, detail="游戏未开始")

    if game_state.is_game_over:
        return GameResponse(
            success=False,
            state=game_state_to_response(game_state),
            message="游戏已结束"
        )

    # 解析落子位置
    point = None
    if request.row is not None and request.col is not None:
        point = Point(request.row, request.col)

    # 执行落子
    success, result = game_state.play(point)

    if not success:
        return GameResponse(
            success=False,
            state=game_state_to_response(game_state),
            message=f"无效落子: {result.name}"
        )

    return GameResponse(
        success=True,
        state=game_state_to_response(game_state)
    )


@app.post("/api/game/pass", response_model=GameResponse)
async def pass_turn():
    """Pass"""
    global game_state

    if game_state is None:
        raise HTTPException(status_code=400, detail="游戏未开始")

    success, _ = game_state.pass_turn()

    return GameResponse(
        success=success,
        state=game_state_to_response(game_state)
    )


@app.post("/api/game/undo", response_model=GameResponse)
async def undo_move():
    """悔棋"""
    global game_state

    if game_state is None:
        raise HTTPException(status_code=400, detail="游戏未开始")

    success = game_state.undo()

    return GameResponse(
        success=success,
        state=game_state_to_response(game_state),
        message=None if success else "无法悔棋"
    )


@app.post("/api/game/ai-move", response_model=AIMoveResponse)
async def get_ai_move(request: AIMoveRequest):
    """获取 AI 落子"""
    global game_state, ai_player

    if game_state is None:
        raise HTTPException(status_code=400, detail="游戏未开始")

    if ai_player is None:
        init_ai(game_state.board_size, request.difficulty)

    # AI 计算
    info = ai_player.get_action_with_info(game_state)
    action = info["action"]

    # 构建响应
    move = None
    if action is not None:
        move = PointModel(row=action.row, col=action.col)

    top_moves = []
    for m in info.get("top_moves", [])[:5]:
        top_moves.append({
            "action": m["action"],
            "visits": m["visits"],
            "qValue": m["q_value"],
            "prior": m["prior"]
        })

    return AIMoveResponse(
        success=True,
        move=move,
        info=AIMoveInfo(
            action=move,
            policy=info["policy"].tolist(),
            value=float(info["value"]),
            visits=info["visits"],
            topMoves=top_moves
        )
    )


@app.post("/api/game/resign", response_model=GameResponse)
async def resign():
    """认输"""
    global game_state

    if game_state is None:
        raise HTTPException(status_code=400, detail="游戏未开始")

    game_state.resign()

    return GameResponse(
        success=True,
        state=game_state_to_response(game_state)
    )


def main():
    """启动服务器"""
    uvicorn.run(
        "backend.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )


if __name__ == "__main__":
    main()
