"""The benchmark helper: several configurations run one after another in the same processes."""
import gc

from miniddp import run_distributed
from miniddp.bench import BenchConfig, run_config
from miniddp.reducer import Reducer


def two_configs_worker(rank, world_size):
    for _ in range(2):
        run_config(rank, world_size, BenchConfig(model="mnist_resnet", warmup=0, iters=1))
    gc.collect()
    return sum(type(obj) is Reducer for obj in gc.get_objects())


def test_run_config_does_not_keep_finished_models_alive():
    # A reducer that stays alive keeps its model and its bucket buffers in memory.
    assert run_distributed(two_configs_worker, 1) == [0]
