"""
训练器

实现 AlphaGo Zero 的训练循环
"""

from __future__ import annotations
from typing import Optional, Dict, Callable
from dataclasses import dataclass, field
from pathlib import Path
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm

from ..model.network import AlphaGoZeroNetwork
from ..config.model_config import ModelConfig
from ..config.training_config import TrainingConfig
from .replay_buffer import ReplayBuffer
from .self_play import SelfPlayWorker, SelfPlayConfig


@dataclass
class TrainingStats:
    """训练统计"""
    step: int = 0
    total_loss: float = 0.0
    policy_loss: float = 0.0
    value_loss: float = 0.0
    games_played: int = 0
    samples_generated: int = 0


class Trainer:
    """
    AlphaGo Zero 训练器

    训练循环:
    1. 自我对弈生成数据
    2. 训练神经网络
    3. 评估新模型
    4. 更新最佳模型
    """

    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        training_config: Optional[TrainingConfig] = None,
        device: Optional[torch.device] = None,
        log_dir: Optional[str] = None
    ):
        """
        初始化训练器

        Args:
            model_config: 模型配置
            training_config: 训练配置
            device: 计算设备
            log_dir: 日志目录
        """
        self.model_config = model_config or ModelConfig.small(9)
        self.training_config = training_config or TrainingConfig.fast(9)

        # 设置设备 (支持 CUDA, MPS, CPU)
        if device is None:
            if torch.cuda.is_available():
                device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                device = torch.device('mps')  # Apple Silicon GPU
            else:
                device = torch.device('cpu')
        self.device = device

        # 创建模型
        self.network = AlphaGoZeroNetwork(self.model_config).to(device)
        self.best_network = AlphaGoZeroNetwork(self.model_config).to(device)
        self.best_network.load_state_dict(self.network.state_dict())

        # 创建优化器
        self.optimizer = optim.SGD(
            self.network.parameters(),
            lr=self.training_config.learning_rate,
            momentum=self.training_config.momentum,
            weight_decay=self.training_config.weight_decay
        )

        # 学习率调度器
        self.lr_scheduler = self._create_lr_scheduler()

        # 经验回放池
        self.replay_buffer = ReplayBuffer(self.training_config.replay_buffer_size)

        # 自我对弈配置
        self.self_play_config = SelfPlayConfig(
            board_size=self.model_config.board_size,
            komi=self.training_config.komi,
            num_simulations=self.training_config.num_simulations,
            c_puct=self.training_config.c_puct,
            dirichlet_alpha=self.training_config.dirichlet_alpha,
            dirichlet_epsilon=self.training_config.dirichlet_epsilon,
            temperature=self.training_config.temperature,
            temperature_threshold=self.training_config.temperature_threshold,
            resign_threshold=self.training_config.resign_threshold
        )

        # 统计
        self.stats = TrainingStats()

        # 日志
        self.log_dir = Path(log_dir or self.training_config.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer: Optional[SummaryWriter] = None

        # 检查点目录
        self.checkpoint_dir = Path(self.training_config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _create_lr_scheduler(self) -> optim.lr_scheduler.LambdaLR:
        """创建学习率调度器"""
        schedule = self.training_config.lr_schedule

        def lr_lambda(step: int) -> float:
            # 找到当前步数对应的学习率
            lr = self.training_config.learning_rate
            for threshold, new_lr in sorted(schedule.items()):
                if step >= threshold:
                    lr = new_lr
            return lr / self.training_config.learning_rate

        return optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def train(
        self,
        num_iterations: int = 100,
        games_per_iteration: int = 10,
        training_steps_per_iteration: int = 100,
        eval_interval: int = 10,
        checkpoint_interval: int = 10,
        progress: bool = True
    ):
        """
        主训练循环

        Args:
            num_iterations: 迭代次数
            games_per_iteration: 每次迭代的自我对弈局数
            training_steps_per_iteration: 每次迭代的训练步数
            eval_interval: 评估间隔
            checkpoint_interval: 检查点间隔
            progress: 是否显示进度
        """
        # 初始化 TensorBoard
        self.writer = SummaryWriter(self.log_dir)

        print(f"Training on {self.device}")
        print(f"Model parameters: {self.network.count_parameters():,}")
        print(f"Board size: {self.model_config.board_size}")
        print()

        for iteration in range(num_iterations):
            print(f"\n{'='*50}")
            print(f"Iteration {iteration + 1}/{num_iterations}")
            print(f"{'='*50}")

            # 1. 自我对弈
            print("\n[1] Self-play...")
            self._self_play(games_per_iteration, progress)

            # 2. 训练
            if len(self.replay_buffer) >= self.training_config.min_replay_size:
                print("\n[2] Training...")
                self._train_epoch(training_steps_per_iteration, progress)
            else:
                print(f"\n[2] Skipping training (buffer size: {len(self.replay_buffer)} < {self.training_config.min_replay_size})")

            # 3. 评估
            if (iteration + 1) % eval_interval == 0:
                print("\n[3] Evaluating...")
                self._evaluate()

            # 4. 保存检查点
            if (iteration + 1) % checkpoint_interval == 0:
                print("\n[4] Saving checkpoint...")
                self._save_checkpoint(iteration + 1)

            # 打印统计
            self._print_stats()

        # 保存最终模型
        self._save_checkpoint(num_iterations, final=True)
        self.writer.close()

    def _self_play(self, num_games: int, progress: bool = True):
        """执行自我对弈"""
        self.network.eval()

        worker = SelfPlayWorker(
            self.network,
            self.self_play_config,
            self.device
        )

        samples = worker.generate_training_data(
            num_games,
            augment=self.self_play_config.augment_data,
            progress=progress
        )

        # 添加到回放池
        self.replay_buffer.add_samples(samples)
        self.stats.games_played += num_games
        self.stats.samples_generated += len(samples)

        # 日志
        if self.writer:
            self.writer.add_scalar('self_play/games', self.stats.games_played, self.stats.step)
            self.writer.add_scalar('self_play/buffer_size', len(self.replay_buffer), self.stats.step)

    def _train_epoch(self, num_steps: int, progress: bool = True):
        """训练一个 epoch"""
        self.network.train()

        batch_size = self.training_config.batch_size
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0

        iterator = range(num_steps)
        if progress:
            iterator = tqdm(iterator, desc="Training")

        for _ in iterator:
            # 采样批次
            states, policies, values = self.replay_buffer.sample(batch_size)

            # 转换为 tensor
            states = torch.from_numpy(states).float().to(self.device)
            target_policies = torch.from_numpy(policies).float().to(self.device)
            target_values = torch.from_numpy(values).float().to(self.device)

            # 前向传播
            policy_logits, value_pred = self.network(states)

            # 计算损失
            loss, policy_loss, value_loss = self.network.compute_loss(
                policy_logits, value_pred, target_policies, target_values
            )

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)

            self.optimizer.step()
            self.lr_scheduler.step()

            # 统计
            total_loss += loss.item()
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            self.stats.step += 1

            if progress:
                iterator.set_postfix({
                    'loss': loss.item(),
                    'p_loss': policy_loss.item(),
                    'v_loss': value_loss.item()
                })

        # 更新统计
        self.stats.total_loss = total_loss / num_steps
        self.stats.policy_loss = total_policy_loss / num_steps
        self.stats.value_loss = total_value_loss / num_steps

        # 日志
        if self.writer:
            self.writer.add_scalar('train/total_loss', self.stats.total_loss, self.stats.step)
            self.writer.add_scalar('train/policy_loss', self.stats.policy_loss, self.stats.step)
            self.writer.add_scalar('train/value_loss', self.stats.value_loss, self.stats.step)
            self.writer.add_scalar('train/learning_rate', self.optimizer.param_groups[0]['lr'], self.stats.step)

    def _evaluate(self):
        """评估当前模型 vs 最佳模型"""
        from .evaluator import ModelEvaluator

        evaluator = ModelEvaluator(
            current_model=self.network,
            best_model=self.best_network,
            board_size=self.model_config.board_size,
            device=self.device
        )

        win_rate = evaluator.evaluate(
            num_games=self.training_config.eval_games,
            num_simulations=self.training_config.num_simulations // 4  # 评估时用更少模拟
        )

        print(f"Win rate vs best model: {win_rate:.1%}")

        # 如果新模型更好，更新最佳模型
        if win_rate > self.training_config.eval_threshold:
            print("New best model!")
            self.best_network.load_state_dict(self.network.state_dict())

        # 日志
        if self.writer:
            self.writer.add_scalar('eval/win_rate', win_rate, self.stats.step)

    def _save_checkpoint(self, iteration: int, final: bool = False):
        """保存检查点"""
        suffix = "final" if final else f"iter_{iteration}"

        # 保存当前模型
        model_path = self.checkpoint_dir / f"model_{suffix}.pt"
        self.network.save(model_path, metadata={
            'iteration': iteration,
            'step': self.stats.step,
            'games_played': self.stats.games_played,
            'total_loss': self.stats.total_loss
        })

        # 保存最佳模型
        best_path = self.checkpoint_dir / "model_best.pt"
        self.best_network.save(best_path)

        # 保存回放池
        buffer_path = self.checkpoint_dir / f"buffer_{suffix}.pkl.gz"
        self.replay_buffer.save(buffer_path)

        # 保存统计
        stats_path = self.checkpoint_dir / "training_stats.json"
        with open(stats_path, 'w') as f:
            json.dump({
                'iteration': iteration,
                'step': self.stats.step,
                'games_played': self.stats.games_played,
                'samples_generated': self.stats.samples_generated,
                'total_loss': self.stats.total_loss,
                'policy_loss': self.stats.policy_loss,
                'value_loss': self.stats.value_loss
            }, f, indent=2)

        print(f"Saved checkpoint to {self.checkpoint_dir}")

    def _print_stats(self):
        """打印训练统计"""
        stats = self.replay_buffer.get_statistics()
        print(f"\nStatistics:")
        print(f"  Training step: {self.stats.step}")
        print(f"  Games played: {self.stats.games_played}")
        print(f"  Buffer size: {stats['size']}")
        print(f"  Total loss: {self.stats.total_loss:.4f}")
        print(f"  Policy loss: {self.stats.policy_loss:.4f}")
        print(f"  Value loss: {self.stats.value_loss:.4f}")

    def load_checkpoint(self, checkpoint_dir: str | Path):
        """加载检查点"""
        checkpoint_dir = Path(checkpoint_dir)

        # 加载模型
        model_path = checkpoint_dir / "model_best.pt"
        if model_path.exists():
            self.network, metadata = AlphaGoZeroNetwork.load(model_path, self.device)
            self.best_network.load_state_dict(self.network.state_dict())
            print(f"Loaded model from {model_path}")

        # 加载回放池
        buffer_files = list(checkpoint_dir.glob("buffer_*.pkl.gz"))
        if buffer_files:
            latest_buffer = max(buffer_files, key=lambda p: p.stat().st_mtime)
            self.replay_buffer = ReplayBuffer.load(latest_buffer)
            print(f"Loaded buffer from {latest_buffer}")

        # 加载统计
        stats_path = checkpoint_dir / "training_stats.json"
        if stats_path.exists():
            with open(stats_path) as f:
                data = json.load(f)
            self.stats.step = data.get('step', 0)
            self.stats.games_played = data.get('games_played', 0)
            self.stats.samples_generated = data.get('samples_generated', 0)
            print(f"Loaded stats: step={self.stats.step}, games={self.stats.games_played}")


def main():
    """训练入口点"""
    import argparse

    parser = argparse.ArgumentParser(description="Train AlphaGo Zero")
    parser.add_argument('--board-size', type=int, default=9, help='Board size')
    parser.add_argument('--iterations', type=int, default=100, help='Training iterations')
    parser.add_argument('--games', type=int, default=10, help='Games per iteration')
    parser.add_argument('--steps', type=int, default=100, help='Training steps per iteration')
    parser.add_argument('--checkpoint-dir', type=str, default='models', help='Checkpoint directory')
    parser.add_argument('--log-dir', type=str, default='logs', help='Log directory')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    args = parser.parse_args()

    # 配置
    model_config = ModelConfig.small(args.board_size)
    training_config = TrainingConfig.fast(args.board_size)
    training_config.checkpoint_dir = args.checkpoint_dir
    training_config.log_dir = args.log_dir

    # 创建训练器
    trainer = Trainer(
        model_config=model_config,
        training_config=training_config,
        log_dir=args.log_dir
    )

    # 恢复检查点
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # 开始训练
    trainer.train(
        num_iterations=args.iterations,
        games_per_iteration=args.games,
        training_steps_per_iteration=args.steps
    )


if __name__ == "__main__":
    main()
