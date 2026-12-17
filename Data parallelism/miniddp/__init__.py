"""MiniDDP: a from-scratch re-implementation of PyTorch DistributedDataParallel.

Follows "PyTorch Distributed: Experiences on Accelerating Data Parallel Training"
(Li et al., VLDB 2020, arXiv:2006.15704).
"""
from .baselines import ParameterAveraging
from .ddp import MiniDDP
from .launch import DistributedRunError, MemoryPressureError, RankError, find_free_port, run_distributed
from .process_group import ProcessGroupAdapter, RoundRobinProcessGroup
from .reducer import Reducer, compute_bucket_assignment

__all__ = [
    "MiniDDP",
    "Reducer",
    "compute_bucket_assignment",
    "ParameterAveraging",
    "ProcessGroupAdapter",
    "RoundRobinProcessGroup",
    "run_distributed",
    "find_free_port",
    "RankError",
    "DistributedRunError",
    "MemoryPressureError",
]
