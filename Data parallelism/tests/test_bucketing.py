"""Parameter-to-bucket mapping (§4.2, Alg. 1 line 4).  Pure unit tests, no processes."""
import torch
import torch.nn as nn

from miniddp.models import BertLike, resnet50
from miniddp.reducer import compute_bucket_assignment

F32 = 4  # bytes per float32 element


def _params(*numels, dtype=torch.float32):
    return [nn.Parameter(torch.zeros(n, dtype=dtype)) for n in numels]


def test_reverse_order_single_bucket():
    ps = _params(10, 20, 30)
    assert compute_bucket_assignment(ps, 10**9) == [[2, 1, 0]]


def test_zero_cap_gives_one_parameter_per_bucket():
    ps = _params(10, 20, 30)
    assert compute_bucket_assignment(ps, 0) == [[2], [1], [0]]


def test_cap_is_respected_and_oversized_param_gets_own_bucket():
    ps = _params(100, 100, 100, 1000, 100)        # 400 B, 400 B, 400 B, 4000 B, 400 B
    buckets = compute_bucket_assignment(ps, 800)
    assert buckets == [[4], [3], [2, 1], [0]]
    for b in buckets:
        size = sum(ps[i].numel() * F32 for i in b)
        assert size <= 800 or len(b) == 1


def test_mixed_dtypes_never_share_a_bucket():
    ps = [
        nn.Parameter(torch.zeros(10)),
        nn.Parameter(torch.zeros(10, dtype=torch.float64)),
        nn.Parameter(torch.zeros(10)),
        nn.Parameter(torch.zeros(10, dtype=torch.float64)),
    ]
    buckets = compute_bucket_assignment(ps, 10**9)
    assert buckets == [[3, 1], [2, 0]]
    for b in buckets:
        assert len({ps[i].dtype for i in b}) == 1


def test_resnet50_every_parameter_exactly_once_in_reverse_order():
    ps = list(resnet50().parameters())
    assert len(ps) == 161
    buckets = compute_bucket_assignment(ps, 25 * 1024 * 1024)
    flat = [i for b in buckets for i in b]
    assert flat == list(reversed(range(len(ps))))
    # 25.56M float32 parameters = ~97.5 MiB -> at least 4 buckets of <= 25 MiB
    assert len(buckets) >= 4


def test_bert_embedding_lands_in_last_bucket():
    """The word embedding is registered first, so it is reduced last (cannot overlap)."""
    model = BertLike(layers=2)
    ps = list(model.parameters())
    buckets = compute_bucket_assignment(ps, 25 * 1024 * 1024)
    assert 0 in buckets[-1]
