"""Benchmark harness shared by the latency experiments (paper §5.1-§5.4).

Methodology (mirrors §5 of the paper, scaled to one CPU machine):

* synthetic random inputs and labels, ``CrossEntropyLoss`` and SGD, as in §5;
* every process runs ``warmup`` untimed iterations, then ``iters`` timed ones, and
  :func:`measure` does that twice for every configuration (order A B C ... C B A);
* a barrier aligns the ranks before the timed window;
* per-iteration latency is measured on every rank.  The figures use rank 0, which is
  representative: AllReduce synchronizes the ranks every iteration;
* inputs are generated before the timed loop, so data creation is never measured;
* several configurations share one process group, saving the ~3 s process-spawn cost
  per run.

Phase timings per iteration (seconds):

``fwd``           forward pass + loss (includes the buffer broadcast, §4.1)
``bwd``           ``loss.backward()`` including DDP's end-of-backward finalize
``comm_exposed``  time spent in finalize: waiting for AllReduce plus writing averaged
                  gradients back.  This is the communication *not* hidden behind backward.
                  With ``overlap=False`` it is the whole communication time (Fig. 6 "COMM").
``bwd_compute``   ``bwd - comm_exposed``
``opt``           ``optimizer.step()`` + ``zero_grad()``
``iter``          the whole iteration
"""
from __future__ import annotations

import json
import statistics
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .ddp import MiniDDP
from .launch import run_distributed
from .models import build_benchmark_model, count_parameters
from .process_group import RoundRobinProcessGroup


@dataclass
class BenchConfig:
    model: str = "resnet50"          # resnet18 | resnet50 | resnet152 | bert | mnist_resnet
    impl: str = "mini"               # mini (MiniDDP) | official (torch DDP) | local (no DDP)
    batch_size: int = 8              # per process
    image_size: int = 64
    seq_len: int = 32
    bert_layers: int = 6
    bert_hidden: int = 768
    bert_vocab: int = 30522
    bucket_cap_mb: float = 25.0
    overlap: bool = True
    round_robin: int = 0             # 0: default group; k >= 1: RoundRobinProcessGroup(k)
    sync_every: int = 1              # gradient sync every n iterations (no_sync otherwise, Fig. 10)
    warmup: int = 3
    iters: int = 15
    lr: float = 0.01
    seed: int = 0
    trace_iteration: bool = False    # record one per-bucket overlap timeline (miniddp only)
    tag: str = ""                    # free-form label carried into the results


def _phase_summary(values: List[float]) -> Dict[str, float]:
    if not values:
        return {}
    vs = sorted(values)
    q = statistics.quantiles(vs, n=4) if len(vs) >= 2 else [vs[0]] * 3
    return {"median": statistics.median(vs), "mean": statistics.fmean(vs), "p25": q[0], "p75": q[2],
            "min": vs[0], "max": vs[-1]}


def run_config(rank: int, world_size: int, cfg: BenchConfig) -> Dict[str, Any]:
    torch.manual_seed(cfg.seed)
    model, make_batch = build_benchmark_model(cfg.model, image_size=cfg.image_size, seq_len=cfg.seq_len,
                                              bert_layers=cfg.bert_layers, bert_hidden=cfg.bert_hidden,
                                              bert_vocab=cfg.bert_vocab)
    n_params = count_parameters(model)
    if cfg.impl == "mini":
        pg = RoundRobinProcessGroup(cfg.round_robin) if cfg.round_robin else None
        ddp = MiniDDP(model, process_group=pg, bucket_cap_mb=cfg.bucket_cap_mb, overlap=cfg.overlap)
        num_buckets = len(ddp.reducer.buckets)
    elif cfg.impl == "official":
        if cfg.round_robin:
            raise ValueError("round_robin is only implemented for impl='mini'")
        ddp = nn.parallel.DistributedDataParallel(model, bucket_cap_mb=cfg.bucket_cap_mb)
        num_buckets = None
    elif cfg.impl == "local":
        ddp = model
        num_buckets = 0
    else:
        raise ValueError(f"unknown impl {cfg.impl!r}")
    opt = torch.optim.SGD(ddp.parameters(), lr=cfg.lr)
    g = torch.Generator().manual_seed(cfg.seed * 1000 + rank)
    batches = [make_batch(cfg.batch_size, g) for _ in range(4)]

    phases = {k: [] for k in ("iter", "fwd", "bwd", "comm_exposed", "bwd_compute", "opt")}
    sync_flags: List[bool] = []
    trace = None
    total = cfg.warmup + cfg.iters
    if dist.is_initialized():
        dist.barrier()
    for it in range(total):
        if it == cfg.warmup and dist.is_initialized():
            dist.barrier()                    # align ranks at the start of the timed window
        sync = (it + 1) % cfg.sync_every == 0
        tracing = cfg.trace_iteration and cfg.impl == "mini" and it == total - 1 and sync
        if tracing:
            ddp.reducer.trace = True
        x, y = batches[it % len(batches)]
        use_no_sync = (not sync) and cfg.impl in ("mini", "official")
        ctx = ddp.no_sync() if use_no_sync else nullcontext()
        t0 = time.perf_counter()
        with ctx:
            loss = F.cross_entropy(ddp(x), y)
            t1 = time.perf_counter()
            loss.backward()
            t2 = time.perf_counter()
        if sync:                              # accumulate gradients until the next sync (§3.2.4)
            opt.step()
            opt.zero_grad(set_to_none=True)
        t3 = time.perf_counter()
        if it < cfg.warmup:
            continue
        comm = 0.0
        if cfg.impl == "mini" and sync:
            st = ddp.reducer.last_stats
            comm = st.get("t_finalize_end", t2) - st.get("t_finalize_start", t2)
        phases["iter"].append(t3 - t0)
        phases["fwd"].append(t1 - t0)
        phases["bwd"].append(t2 - t1)
        phases["comm_exposed"].append(comm)
        phases["bwd_compute"].append((t2 - t1) - comm)
        phases["opt"].append(t3 - t2)
        sync_flags.append(sync)
        if tracing:
            time.sleep(0.05)                  # let completion callbacks of the last bucket land
            st = ddp.reducer.last_stats
            trace = {
                "buckets": [dict(e) for e in ddp.reducer.bucket_trace],
                "t_backward_start": t1 - st["t_prepare"],
                "t_backward_end": t2 - st["t_prepare"],
                "t_all_ready": st.get("t_all_ready", float("nan")) - st["t_prepare"],
                "t_finalize_start": st.get("t_finalize_start", float("nan")) - st["t_prepare"],
            }
            ddp.reducer.trace = False

    result = {
        "config": asdict(cfg),
        "world_size": world_size,
        "rank": rank,
        "num_params": n_params,
        "grad_megabytes": n_params * 4 / (1024 * 1024),
        "num_buckets": num_buckets,
        "phases": phases,
        "summary": {k: _phase_summary(v) for k, v in phases.items()},
        "sync_flags": sync_flags,
        "trace": trace,
    }
    if cfg.impl == "mini":
        # The hooks keep the reducer, and with it the model and the buckets, alive: without this,
        # every config run in the same process would leave its memory behind.
        ddp.reducer.remove_hooks()
    del ddp, model, opt
    return result


def bench_worker(rank: int, world_size: int, configs: List[dict]) -> List[Dict[str, Any]]:
    """Entry point for :func:`miniddp.run_distributed`: run several configs in one group.

    Returns full results from rank 0 and only the summaries from the other ranks, to
    keep the transfer small.
    """
    out = []
    for c in configs:
        res = run_config(rank, world_size, BenchConfig(**c))
        if rank != 0:
            res = {"rank": rank, "summary": res["summary"], "config": res["config"]}
        out.append(res)
        if dist.is_initialized():
            dist.barrier()
    return out


def measure(world_size: int, configs: List[dict], threads: int) -> List[Dict[str, Any]]:
    """Time ``configs`` on ``world_size`` processes and return rank 0's result for each of them.

    The configs run in the order A B C ... C B A, and the steps of the two runs of each config
    are pooled.  A laptop slows down as it warms up; this way no config is measured only early
    or only late.  ``result["passes"]`` keeps the median step time of each of the two runs, to
    show how well a measurement repeats.  On the laptop this was written on, the two differed by
    up to 20% with nothing else running (the time of a large AllReduce varies a lot there).
    Above 25% a warning asks for the experiment to be run again.
    """
    results = run_distributed(bench_worker, world_size, configs + configs[::-1], threads=threads, timeout_s=300)[0]
    pooled = results[:len(configs)]
    for first, second in zip(pooled, reversed(results[len(configs):])):
        first["passes"] = [first["summary"]["iter"]["median"], second["summary"]["iter"]["median"]]
        low, high = sorted(first["passes"])
        if high > 1.25 * low:
            print(f"[warn] the two runs of one setting took {low:.3f} s and {high:.3f} s per step: the computer was "
                  "probably busy with something else.  Run this experiment again.", flush=True)
        for phase, values in first["phases"].items():
            values += second["phases"][phase]
        first["summary"] = {phase: _phase_summary(values) for phase, values in first["phases"].items()}
        first["sync_flags"] += second["sync_flags"]
    return pooled


# ------------------------------------------------------------------------- results --
def save_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
