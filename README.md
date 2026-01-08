# AlphaGo Zero

基于深度学习的围棋 AI 实现，参考 DeepMind AlphaGo Zero 论文。

## 项目结构

```
alphago/
├── backend/                      # Python 后端
│   ├── game/                     # 围棋引擎 ✅
│   │   ├── board.py             # 棋盘类
│   │   ├── rules.py             # 围棋规则
│   │   ├── state.py             # 游戏状态
│   │   └── sgf.py               # SGF 棋谱解析
│   │
│   ├── model/                    # 神经网络 ✅
│   │   ├── network.py           # AlphaGo Zero 网络
│   │   ├── resnet.py            # 残差网络
│   │   └── heads.py             # Policy/Value 头
│   │
│   ├── mcts/                     # MCTS 搜索 ✅
│   │   ├── node.py              # 搜索树节点
│   │   ├── search.py            # MCTS 算法
│   │   └── evaluator.py         # 状态评估
│   │
│   ├── training/                 # 训练系统 ✅
│   │   ├── self_play.py         # 自我对弈
│   │   ├── replay_buffer.py     # 经验回放
│   │   ├── trainer.py           # 训练循环
│   │   └── evaluator.py         # 模型评估
│   │
│   ├── api/                      # FastAPI 接口 (待实现)
│   └── config/                   # 配置文件 ✅
│
├── frontend/                     # React 前端 (待实现)
├── models/                       # 模型权重
├── data/                         # 训练数据
├── tests/                        # 单元测试 ✅
└── logs/                         # 日志
```

## 技术栈

- **后端**: Python 3.10+, PyTorch 2.x, FastAPI
- **前端**: React 18, TypeScript
- **算法**: AlphaGo Zero (MCTS + 残差神经网络)

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行测试

```bash
pytest tests/ -v
```

### 使用围棋引擎

```python
from backend.game import GameState, Point

# 创建 9 路棋盘游戏
game = GameState(board_size=9, komi=7.5)

# 落子
game.play(Point(4, 4))  # 黑棋天元
game.play(Point(2, 2))  # 白棋

# 查看棋盘
print(game)

# 获取合法着法
legal_moves = game.get_legal_moves()

# PASS
game.pass_turn()

# 悔棋
game.undo()

# 认输
game.resign()
```

### SGF 棋谱

```python
from backend.game import SGFParser

# 解析 SGF
parser = SGFParser()
parser.parse_file("game.sgf")

# 转换为游戏状态
state = parser.to_game_state()

# 保存棋谱
SGFParser.save_game(state, "output.sgf", player_black="AI", player_white="Human")
```

### 神经网络

```python
from backend.model import create_network, AlphaGoZeroNetwork
from backend.game import GameState, Point

# 创建网络 (small/medium/large/full)
model = create_network(board_size=9, model_size="small")
print(model.summary())

# 从游戏状态获取特征
game = GameState(board_size=9)
game.play(Point(4, 4))
features = game.to_feature_planes()

# 预测
policy, value = model.predict_single(features)
print(f"最佳着法概率: {policy.max():.3f}")
print(f"胜率评估: {value:.3f}")

# 保存/加载模型
model.save("models/checkpoint.pt", metadata={"step": 1000})
loaded_model, metadata = AlphaGoZeroNetwork.load("models/checkpoint.pt")
```

### MCTS AI 对弈

```python
from backend.model import create_network
from backend.mcts import MCTSPlayer, MCTSConfig
from backend.game import GameState, Point

# 创建网络和 AI 玩家
network = create_network(board_size=9, model_size="small")
config = MCTSConfig(num_simulations=100, temperature=1.0)
ai = MCTSPlayer.from_network(network, config)

# 创建游戏
game = GameState(board_size=9)

# AI 选择动作
action = ai.select_action(game)
print(f"AI 选择: {action}")

# 获取详细信息
info = ai.get_action_with_info(game)
print(f"评估值: {info['value']:.3f}")
print(f"搜索次数: {info['visits']}")
for move in info['top_moves'][:3]:
    print(f"  {move['action']}: N={move['visits']}, Q={move['q_value']:.3f}")
```

### 训练模型

```python
from backend.training import Trainer
from backend.config import ModelConfig, TrainingConfig

# 创建配置
model_config = ModelConfig.small(board_size=9)
training_config = TrainingConfig.fast(board_size=9)

# 创建训练器
trainer = Trainer(model_config, training_config)

# 开始训练
trainer.train(
    num_iterations=100,
    games_per_iteration=10,
    training_steps_per_iteration=100
)
```

命令行训练:
```bash
python -m backend.training.trainer --board-size 9 --iterations 100 --games 10
```

## 已完成功能

### 围棋引擎 ✅
- [x] 棋盘类 (`Board`)
  - 棋盘状态管理
  - 棋子放置/移除
  - 棋串（连通块）识别
  - 气的计算
  - Zobrist 哈希

- [x] 规则引擎 (`GoRules`)
  - 落子合法性验证
  - 提子处理
  - 劫的判断
  - 超级劫（全局同形禁止）
  - 自杀规则
  - 中国/日本规则数子
  - 眼位判断

- [x] 游戏状态 (`GameState`)
  - 完整游戏流程管理
  - 落子/PASS/认输
  - 悔棋功能
  - 历史记录
  - 神经网络特征提取

- [x] SGF 解析器 (`SGFParser`)
  - SGF 格式解析
  - 棋谱读取/保存
  - 游戏状态转换

### 神经网络 ✅
- [x] 残差网络架构 (`ResidualBlock`, `ResidualTower`)
  - 标准残差块结构
  - 可配置层数 (5/10/19/39 块)
  - 可配置卷积核数量 (64/128/256)

- [x] Policy Head
  - 输出落子概率分布
  - 支持 PASS 动作
  - Log-softmax 输出 (数值稳定)

- [x] Value Head
  - 输出胜率评估 [-1, +1]
  - Tanh 激活函数

- [x] 完整网络 (`AlphaGoZeroNetwork`)
  - 模型保存/加载
  - 温度参数控制
  - 损失函数计算
  - 多种预设配置 (small/medium/large/full)

| 配置 | 棋盘 | 残差块 | 卷积核 | 参数量 |
|------|-----|-------|-------|--------|
| Small | 9x9 | 5 | 64 | 398K |
| Medium | 19x19 | 10 | 128 | 3.3M |
| Large | 19x19 | 19 | 256 | 22.8M |
| Full | 19x19 | 39 | 256 | 46.4M |

### MCTS 搜索 ✅
- [x] 搜索树节点 (`MCTSNode`)
  - UCB 分数计算 (PUCT 公式)
  - 节点扩展和回传
  - Dirichlet 噪声增加探索
  - 动作概率提取

- [x] MCTS 搜索 (`MCTS`)
  - Selection → Expansion → Evaluation → Backpropagation
  - 可配置模拟次数和探索常数
  - 支持复用搜索树

- [x] 评估器 (`Evaluator`)
  - `NetworkEvaluator`: 神经网络评估
  - `RandomEvaluator`: 随机评估（测试用）
  - `RolloutEvaluator`: 随机走子评估

- [x] AI 玩家 (`MCTSPlayer`)
  - 封装 MCTS 搜索
  - 温度参数控制探索
  - 返回动作和详细信息

### 训练系统 ✅
- [x] 经验回放池 (`ReplayBuffer`)
  - 固定容量环形缓冲区
  - 随机采样和批次迭代
  - 保存/加载功能
  - 优先经验回放 (`PrioritizedReplayBuffer`)

- [x] 自我对弈 (`SelfPlayWorker`)
  - MCTS 搜索生成训练数据
  - 温度参数控制探索
  - 8 倍数据增强（旋转+翻转）
  - 认输机制

- [x] 训练器 (`Trainer`)
  - 完整训练循环
  - 学习率调度
  - TensorBoard 日志
  - 检查点保存/恢复

- [x] 模型评估 (`ModelEvaluator`)
  - 新模型 vs 最佳模型对战
  - Elo 等级分追踪

## 待实现功能

### 前端界面
- [ ] 棋盘渲染
- [ ] 游戏控制
- [ ] 人机对弈
- [ ] 训练监控

## 参考文献

- [Mastering the game of Go with deep neural networks and tree search](https://www.nature.com/articles/nature16961) (AlphaGo)
- [Mastering the game of Go without human knowledge](https://www.nature.com/articles/nature24270) (AlphaGo Zero)
- [Mastering Chess and Shogi by Self-Play](https://arxiv.org/abs/1712.01815) (AlphaZero)

## License

MIT
