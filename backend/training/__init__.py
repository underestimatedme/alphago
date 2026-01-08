"""
训练模块

实现 AlphaGo Zero 的自我对弈训练流程
"""

from .self_play import SelfPlayWorker, SelfPlayConfig
from .replay_buffer import ReplayBuffer, GameRecord, TrainingSample
from .trainer import Trainer, TrainingStats
from .evaluator import ModelEvaluator, EloRating

__all__ = [
    'SelfPlayWorker',
    'SelfPlayConfig',
    'ReplayBuffer',
    'GameRecord',
    'TrainingSample',
    'Trainer',
    'TrainingStats',
    'ModelEvaluator',
    'EloRating',
]
