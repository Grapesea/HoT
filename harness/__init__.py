"""Harness：把三个算法模块编排成一条会做决策的流水线。

对外只有一个入口：``python -m harness``。详见 harness/README.md。
"""
from .contracts import HarnessResult, Path, Question, StageOutcome, vote

__all__ = ["HarnessResult", "Path", "Question", "StageOutcome", "vote"]
__version__ = "0.1.0"
