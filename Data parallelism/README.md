# Data parallelism: PyTorch's DistributedDataParallel, rebuilt small

A small, tested re-implementation of **"PyTorch Distributed: Experiences on Accelerating Data Parallel Training"** (Li et al., VLDB 2020, [arXiv:2006.15704](https://arxiv.org/abs/2006.15704)). The paper explains how PyTorch trains one model on many GPUs at once, with a module called `DistributedDataParallel` (DDP for short). Here the same algorithm is written again in plain Python, as **MiniDDP**, so that it can be read next to the paper and run on a laptop.

**The result here.** MiniDDP trains exactly like one process, and like PyTorch's own DDP. On a laptop with 2 processes, the paper's tricks work in the direction the paper reports: sending during the backward pass made a training step take 25% (ResNet-18) and 19% (BERT-like) less time, a bucket size in the middle (10 MB) beat both ends, and synchronizing only every 8th step took 43% less time per step. The times are this laptop's, and they are noisy: read "How well the numbers repeat" before trusting a small difference.

| File | What it is |
|---|---|
| [miniddp/reducer.py](miniddp/reducer.py) | The heart of the paper: the buckets, the hook on every gradient, sending while the backward pass still runs, and the layers that got no gradient. |
| [miniddp/ddp.py](miniddp/ddp.py) | `MiniDDP`: the one-line wrapper around a model, and `no_sync`. |
| [miniddp/process_group.py](miniddp/process_group.py) | How the processes talk: AllReduce, broadcast, and several process groups used in turn. |
| [miniddp/baselines.py](miniddp/baselines.py) | Parameter averaging, the other way to do it, which the paper argues against. |
| [miniddp/launch.py](miniddp/launch.py) | Starts N processes on this machine and connects them. |
| [miniddp/models.py](miniddp/models.py), [miniddp/data.py](miniddp/data.py), [miniddp/bench.py](miniddp/bench.py) | The models, MNIST, and the stopwatch used by the experiments. |
| [examples/](examples/) | Five short scripts, one idea each. Start here. |
| [experiments/](experiments/) | One script per figure of the paper (Figs. 2 and 6 to 12), and `run_all.py` to run them all. |
| [tests/](tests/) | 42 tests that check the code against the paper. |
| [results/](results/) | The figures and numbers from the run described below. |

## How to run

You need [uv](https://docs.astral.sh/uv/). It sets up Python and the packages (CPU-only PyTorch, torchvision, matplotlib, SciPy, pytest) in a local `.venv` folder. No GPU is needed. The processes talk to each other through Gloo, a communication library that comes with PyTorch and works without a GPU.

```
cd "Data parallelism"
uv sync                                       # one time: install everything
uv run pytest -q                              # the 42 tests, 1.5 to 3 minutes
uv run python examples/01_quickstart.py       # the examples: 01 to 05, under a minute each
uv run python experiments/run_all.py          # every experiment on this page, about 10 minutes
```

The last command writes its figures and numbers to `results/`. It measures time, so run it while the computer is doing nothing else. To run only some experiments, add for example `--only fig6,fig7_8`. To draw the figures again from the saved numbers, add `--plot-only`. Example 5 and the experiment for Fig. 11 download MNIST once (about 11 MB).

**A bigger run.** The numbers on this page come from small models and 2 processes, because that is what the laptop could hold. This command uses the paper's models (ResNet-50, and a BERT-like model as wide as BERT-base) and up to 4 processes:

```
uv run python experiments/run_all.py --preset standard --out results/standard
```

It was **not run for this page**. Two processes with these models already used about 2 GB here, which was all the free memory, so plan for several GB of free memory and a longer wait.

## The paper in simple words

**The problem.** Training a large model on one GPU is slow. The obvious fix is to use many GPUs: give each one a copy of the model and a part of the data, and let the copies learn together. This is called **data-parallel training**. Getting it *right* is easy. Getting it *fast* is the hard part: the copies must talk to each other at every training step, and talking takes time.

**The idea.** Every process computes gradients on its own part of the data. Then the processes **average their gradients**, so every copy of the model makes the same update and all copies stay equal. The paper describes how PyTorch's DDP does this with one new line in the training script, and three tricks that keep the talking cheap:

1. **Buckets.** Do not send every small gradient on its own. Pack gradients into larger "buckets" and send each bucket in one go.
2. **Overlap.** Do not wait for the backward pass to end. Send a bucket as soon as it is full, while the rest of the backward pass is still computing.
3. **Skip.** Do not synchronize at every step when you do not have to (`no_sync`).

**The result.** On 32 GPUs, sending during the backward pass makes a training step take 38.0% (ResNet-50) and 35.2% (BERT) less time with NCCL, the communication library for NVIDIA GPUs, and 26.8% and 21.5% less with Gloo. A well-chosen bucket size "could lead to more than 2X speedup". With up to 256 GPUs, skipping synchronization lowers the average time per step further "without noticeably degrading convergence speed", if it is done with care. These techniques were first released in PyTorch 1.1. In a study at Facebook in 2020, more than 60% of the production GPU hours went to this package.

## How it works, piece by piece

### 1. Many copies of the model, one shared gradient (§2.2, §3)

Every process holds a full copy of the model. At every training step:

1. each process takes its own part of the batch and computes its own gradient;
2. the processes **average their gradients**;
3. the optimizer in each process applies that average.

All copies start equal and apply the same update, so they stay equal. And the average is not an approximation. If the loss is a mean over the samples and every process has the same number of samples, then

```
gradient of the whole batch  =  (gradient of process 1 + ... + gradient of process N) / N
```

So N processes with B samples each train exactly like one process with N·B samples. The paper calls this **mathematical equivalence** and makes it the first requirement: moving from one GPU to many must not change what the model learns.

Checked in [examples/02_equivalence.py](examples/02_equivalence.py) and [tests/test_equivalence.py](tests/test_equivalence.py).

### 2. Why average gradients and not parameters? (§2.2)

There is a simpler-looking way, called *parameter averaging*: every process takes its own optimizer step, and afterwards the processes average their parameters. The paper decides against it for two reasons.

**It is not the same as training in one process.** Each process steps along its own gradient, so the result depends on the optimizer. The paper names optimizers that remember past gradients, such as momentum. The tests in [tests/test_param_averaging.py](tests/test_param_averaging.py) pin down where the line is:

| Optimizer, and how often the parameters are averaged | Same as one process? | Why |
|---|---|---|
| Plain SGD, every step | yes | The update is a straight-line function of the gradient, so averaging before or after the step gives the same result. |
| SGD with momentum, every step | yes | The memory of each process is different, but the average of the memories follows the same rule as the memory of one process. |
| Adam, every step | **no** | Adam divides by a running size of the gradient. That is not a straight-line function, so the two orders differ. |
| SGD, with or without momentum, every 2nd step | **no** | Between two averagings each process moves on its own, to a different place. |

**It cannot be hidden behind the backward pass.** Parameters can only be averaged after `optimizer.step()`, when all the computing is over. So computing and talking always take turns.

Averaging **gradients** is exact for every optimizer, and it can start while the backward pass is still running. That is why DDP is built on it. The code for parameter averaging is in [miniddp/baselines.py](miniddp/baselines.py).

### 3. AllReduce: how the processes add up their gradients (§2.3)

The processes use one operation, **AllReduce**. Every process hands in a tensor of the same size, and every process gets back the sum of all of them. Divide by N and you have the average.

```
process 0 hands in [1, 2]                      process 0 gets [4, 6]
process 1 hands in [3, 4]    -- AllReduce -->  process 1 gets [4, 6]
```

AllReduce comes from a communication library: NCCL (for NVIDIA GPUs only), Gloo (works without a GPU) or MPI. This project uses Gloo.

Two things about AllReduce shape the whole design:

- **A call cannot start until every process has joined it.** The processes have to line up.
- **Every call has a fixed cost**, however small the tensor is. So many small calls cost far more than one large call that carries the same numbers. The first experiment below measures this.

### 4. One new line (§3.1)

```python
net = nn.Linear(10, 10)
net = MiniDDP(net)                           # the only new line
opt = optim.SGD(net.parameters(), lr=0.01)

out = net(inp)                               # forward pass
loss = nn.MSELoss()(out, exp)
loss.backward()                              # backward pass: the gradients are averaged in here
opt.step()                                   # update the parameters
```

This is the paper's own example with one name changed. The paper sets two goals for this interface:

- **Non-intrusive.** You keep your training script. One line changes.
- **Interceptive.** DDP must still get to see everything it needs. It does: the constructor sees the model, the forward pass goes through `MiniDDP.forward`, and small functions called hooks run inside `loss.backward()`.

Code: [miniddp/ddp.py](miniddp/ddp.py). Run it: [examples/01_quickstart.py](examples/01_quickstart.py).

### 5. Start equal, then the simple way (§3.2.1)

**Start equal.** The constructor copies the parameters of process 0 to every other process. From then on all copies get the same gradients, so they never drift apart.

**The simple way.** After `loss.backward()`, run one AllReduce for every gradient tensor and divide by N. This is already correct. It is slow for two reasons:

- one AllReduce per tensor pays the fixed cost of a call again and again. ResNet-50 has 161 parameter tensors;
- nothing is sent before the backward pass has finished, so computing and talking take turns.

`MiniDDP(model, bucket_cap_mb=0, overlap=False)` is exactly this simple way. The next two pieces remove the two problems.

### 6. Buckets (§3.2.2)

Instead of one AllReduce per tensor, DDP copies the gradients into a few flat blocks of memory, the **buckets**, and sends each bucket with one AllReduce. `bucket_cap_mb` sets how large a bucket may get. PyTorch's default is 25 MB.

Why not put everything into one giant bucket? Because then nothing could be sent before the backward pass ends. The best size is somewhere in between, and the paper says to find it by measuring.

[`compute_bucket_assignment`](miniddp/reducer.py) builds the buckets once, in the constructor:

- it walks through the parameters in the **reverse** order of `model.parameters()`. Layers are usually listed in the order the forward pass uses them, and the backward pass goes through them backwards. So the first bucket is the first to be full;
- it closes a bucket before it would grow past the cap. With a cap of 0, every parameter gets its own bucket;
- it keeps tensors of different number types apart, so each bucket is one plain block of memory.

### 7. Send while the backward pass is still running (§3.2.3)

The constructor puts one **hook** on every parameter: a small function that autograd calls at the moment the gradient of that parameter is ready. The hook

1. copies the gradient into its place in its bucket;
2. counts down how many gradients that bucket is still waiting for;
3. when the count reaches 0, starts an AllReduce on the bucket **without waiting for it to finish**. Autograd goes on computing the gradients of earlier layers in the meantime.

```
backward:   [gradients of the last layers][ ...middle layers... ][gradients of the first layers]
bucket 0:                      |== AllReduce ==|
bucket 1:                                    |== AllReduce ==|
bucket 2:                                                   |== AllReduce ==|
                                                                      only this tail costs extra time
```

When the backward pass ends, DDP waits for the AllReduce calls that are still running and writes the averaged gradients back into `param.grad`. Then `optimizer.step()` runs as if DDP did not exist. The user never calls this last part: the first hook of every backward pass asks autograd to call it at the end ([`_finalize_backward`](miniddp/reducer.py)).

### 8. Two traps (§3.2.3, Fig. 3)

**Trap 1: every process must send its buckets in the same order.** AllReduce pairs calls by position: the first call of process 0 is added to the first call of process 1. If each process sent a bucket the moment it was full, and the buckets filled up in a different order on two processes, the gradient of one layer would be added to the gradient of another layer. The numbers would be wrong, and nothing would report an error. So every process sends bucket 0 first, then bucket 1, and so on. A full bucket waits until the ones before it have been sent ([`_launch_ready_buckets_in_order`](miniddp/reducer.py)).

**Trap 2: a layer that gets no gradient.** If the forward pass skips a layer, that layer's hook never runs. Its bucket never fills up, and DDP would wait for it forever. With `find_unused_parameters=True`, MiniDDP looks at the graph that the forward pass built and finds the parameters that will get a gradient. All others are marked ready at once. Without that setting, MiniDDP stops with a clear error that names the skipped parameters. (The paper says that the backward pass "could hang" here. Today's PyTorch reports an error at the next step.)

There is one more detail. "Skipped in this process" does not mean "skipped in every process". An optimizer such as Adam should leave a parameter alone only if no process used it. So each process keeps a list of the parameters it used, and one extra AllReduce adds these lists up. A parameter that nobody used keeps `.grad = None`. A parameter that some processes used gets the correct average everywhere.

Run both traps: [examples/03_pitfalls.py](examples/03_pitfalls.py).

### 9. Skipping synchronization: `no_sync` (§3.2.4)

Sometimes you do not want to synchronize after every backward pass. One reason is a batch that is too large for memory: you cut it into smaller batches and take one optimizer step for all of them. Another is to save communication.

```python
with ddp.no_sync():
    for inp, exp in zip(inputs, expected_outputs):
        loss_fn(ddp(inp), exp).backward()            # no talking: the gradients add up in .grad
loss_fn(ddp(another_inp), another_exp).backward()    # everything that has added up is sent now
opt.step()
```

Inside the block the hooks send nothing, and the gradients simply add up in `param.grad`. The first backward pass after the block sends everything at once.

One thing to keep in mind: the gradients of n batches are **added**, not averaged. One optimizer step with that sum is n times as long as a normal step. The convergence experiment below shows when that hurts.

Run it: [examples/04_no_sync.py](examples/04_no_sync.py).

### 10. Buffers, and several process groups (§4.1, §3.3)

**Buffers.** Some layers keep numbers that are not trained by gradients, such as the running mean in BatchNorm. They cannot be averaged like gradients. DDP lets process 0 decide: before a forward pass, the buffers of process 0 are copied to all other processes. Note what this does not do. Each process still normalizes its batch with the statistics of its own part of the data, so a model with BatchNorm is not exactly the same as in one process. PyTorch has `SyncBatchNorm` for that. It is not part of this project.

**Process groups.** DDP does not call the communication library directly. It talks to a *process group*, an object that offers AllReduce whichever library is underneath. One group runs its calls one after another. If one group cannot use the whole connection, DDP can hand the buckets to several groups in turn ("round robin"), so several buckets travel at the same time. PyTorch has since removed its helper for this, so [`RoundRobinProcessGroup`](miniddp/process_group.py) builds it again in a few lines.

### The paper's Algorithm 1, and where it is in the code

| Algorithm 1 in the paper | MiniDDP |
|---|---|
| Constructor: copy the model of process 0 to everyone (lines 2-3) | `MiniDDP.__init__` → `broadcast_coalesced` |
| Constructor: build the buckets in reverse order (line 4) | `compute_bucket_assignment`, `Reducer.__init__` |
| Constructor: one hook per parameter (lines 5-7) | `register_post_accumulate_grad_hook` in `Reducer.__init__` |
| Forward: run the model, find the parameters that were not used (lines 8-10) | `MiniDDP.forward` → `Reducer.prepare_for_backward` |
| Hook: copy the gradient into its bucket, send the full buckets in order (lines 12-19) | `_autograd_hook` → `_mark_variable_ready` → `_launch_ready_buckets_in_order` |
| Wait for every AllReduce and write the averages back (lines 20-21) | `_finalize_backward` |
| The list of parameters that no process used (§4.2) | `_local_used`, `_launch_bitmap` |

## The examples

Five short scripts. Each one starts 2 processes on your machine, prints a few lines and ends. The output below is what they printed here.

| Example | What it shows |
|---|---|
| [01_quickstart.py](examples/01_quickstart.py) | The paper's code example. One new line, and two processes stay equal. |
| [02_equivalence.py](examples/02_equivalence.py) | Two processes train exactly like one. Parameter averaging does not, with Adam. |
| [03_pitfalls.py](examples/03_pitfalls.py) | The two traps of Fig. 3: a different order, and a skipped layer. |
| [04_no_sync.py](examples/04_no_sync.py) | `no_sync`: nothing is sent inside the block, everything after it. |
| [05_train_mnist.py](examples/05_train_mnist.py) | Real training: a small ResNet on MNIST with 2 processes. |

**Example 1.** The two processes start with different weights and see different data. After `MiniDDP(net)` they are equal, and they stay equal:

```
Largest difference between the parameters of process 0 and process 1
  before MiniDDP(net): 0.542
  after  MiniDDP(net): 0

step   loss on process 0   loss on process 1   largest parameter difference
   1              1.5484              1.3219                              0
   2              1.5464              1.3193                              0
   3              1.5444              1.3167                              0
   4              1.5423              1.3141                              0
   5              1.5403              1.3116                              0

net.parameters() order: weight, bias
bucket 0 (one AllReduce call per step): bias, weight
```

The losses differ because the data differs. The parameters do not, because both processes apply the same averaged gradient. The last line shows the reverse order of piece 6.

**Example 2.** The largest difference to a model trained in one process on all 16 samples, after 5 steps:

```
2 processes with 8 samples each, against 1 process with all 16 samples

method               optimizer  largest parameter difference
MiniDDP              SGD        2.8e-17
PyTorch DDP          SGD        2.8e-17
parameter averaging  SGD        1.1e-16
MiniDDP              Adam       8.3e-17
PyTorch DDP          Adam       8.3e-17
parameter averaging  Adam       3.8e-02
```

Numbers like 2.8e-17 are rounding in the last digit of a 64-bit number: these models are the same. MiniDDP and PyTorch's own DDP give the same difference. Only parameter averaging with Adam ends somewhere else (piece 2).

**Example 3.**

```
(a) Process 0 runs b(a(x)), process 1 runs a(b(x)).
    send each gradient as soon as it is ready
        process 0 sends b.weight, a.weight;  process 1 sends a.weight, b.weight
        error in the gradient of a.weight: 3.5e-02
    send in the same fixed order everywhere (DDP)
        process 0 sends b.weight, a.weight;  process 1 sends b.weight, a.weight
        error in the gradient of a.weight: 0.0e+00

(b) Both processes skip the layer 'branch'.
    find_unused_parameters=False
        error: MiniDDP: 1 gradient bucket(s) never became ready during this backward pass, so their AllReduce was never launched.  These parameters did not receive gradients: ['branch.weight', 'branch.bias'].
    find_unused_parameters=True
        works: branch.weight no gradient, head.weight has a gradient
```

In (a), the first run added the gradient of `b` in one process to the gradient of `a` in the other. No error was raised: the result was simply wrong.

**Example 4.**

```
AllReduce calls after each of the 3 backward passes: [0, 0, 1]
Largest difference between the gradient after the last backward pass and
the average of what the 2 processes added up on their own: 0.0e+00
Largest difference between the gradients of the 2 processes: 0.0e+00
```

**Example 5.** Each process trains on its own half of MNIST, with 32 images per step:

```
2 processes, 32 images each per step
steps   1- 50: mean training loss 1.258
steps  51-100: mean training loss 0.338
steps 101-150: mean training loss 0.213
steps 151-200: mean training loss 0.157
steps 201-250: mean training loss 0.150
steps 251-300: mean training loss 0.100
test accuracy after 300 steps: 96.7%
largest difference between the parameters of the 2 processes: 0
```

## What we ran

The paper measures on 4 servers with 32 GPUs, and on up to 256 GPUs of a shared cluster. This project has one laptop without a GPU. So every experiment of the paper is run again in a much smaller form: 2 processes on one CPU, with small models. The questions are the paper's. The numbers are this laptop's, and they cannot be compared one to one with the paper's GPU numbers. What can be compared is the direction of each effect.

| | Paper | Here |
|---|---|---|
| Machine | 4 servers, each with 8 NVIDIA Tesla V100 GPUs, on a fast network; up to 256 GPUs in a shared cluster | one laptop: Ryzen 7 5800HS (8 cores), no GPU, 15 GB of memory |
| Processes | one per GPU, up to 256 | 2, with 1 thread each (1 and 2 processes in the scaling experiment) |
| Communication | NCCL and Gloo, between machines | Gloo, between processes on the same machine |
| Models | ResNet-50 and BERT | ResNet-18 (11.7 million parameters, 45 MB of gradients) and a BERT-like model with 4 layers and hidden size 512 (17.2 million parameters, 66 MB) |
| Inputs | random inputs and labels; MNIST for the convergence experiment | the same. Per process: 8 images of 64×64 for ResNet-18, 4 sequences of 32 tokens for the BERT-like model |
| Loss and optimizer | cross-entropy and SGD | the same |
| The code that averages the gradients | C++ | Python (MiniDDP) |
| Bucket size, where it is not the thing being varied | 25 MB | 5 MB |

**Why smaller models?** Two processes with ResNet-50, or with a BERT-like model as wide as BERT-base, used about 2 GB of memory, which was all the laptop had free. With the two models here, a process needs about 0.5 GB.

**What "BERT-like" means.** The same kind of network as BERT (word embeddings, then Transformer layers), with BERT's proportions between the layer sizes, but only 4 layers and a vocabulary of 8,000 tokens instead of 30,522. The smaller vocabulary matters. The word-embedding table is the first layer, so its gradient is ready last and cannot be sent during the backward pass. With BERT's full vocabulary, the table would be most of such a small model, and the experiments would mostly measure that one table. With 8,000 tokens the embeddings are 25% of the parameters. In BERT-base they are 22%.

**Why 5 MB buckets?** PyTorch's default of 25 MB would cut these small models into only 2 or 3 buckets, too few to send much during the backward pass. 5 MB is the size the paper found best with Gloo. It gives 10 buckets for ResNet-18 and 15 for the BERT-like model.

**How the time is measured.** The inputs are made before the clock starts, and every process uses 1 thread. Every setting gets 3 warm-up steps and then 10 timed steps, and it gets them twice: the settings of one experiment run in the order A B C and then C B A. A laptop slows down as it warms up, and this way no setting is measured only early or only late. The 20 timed steps are pooled, and the numbers below are medians. The scaling experiment uses 8 warm-up steps and 16 timed steps instead, so that "synchronize every 8th step" is timed over whole rounds of 8.

**How well the numbers repeat.** Not very well, and this limits what can be said. The time of a step with 2 processes jumps up and down from one step to the next: in the bucket experiment the middle half of the 20 steps of a setting is spread over 10% to 27% of the median. Because every setting is timed in two runs, the two can be compared. Over the 41 timed settings their medians differed by 4% in the middle case and by 20% in the worst, and for 6 settings by more than 10%. The pooled medians are steadier. One setting (MiniDDP, 5 MB buckets, 2 processes) is part of five experiments, and its median step took between 0.303 and 0.318 s for ResNet-18 and between 0.410 and 0.432 s for the BERT-like model. So a difference of 5% between two settings means nothing here, and one of 10% is doubtful. The script prints a warning when the two runs of a setting differ by more than 25%. (The run on this page was made while that limit was still 10%, so its log holds 6 warnings.)

## The results

All numbers come from one run of `experiments/run_all.py`. It took 573 seconds. The numbers are saved in `results/` as JSON files, next to the figures.

| Question | The paper, on GPUs | Here, 2 processes on a laptop | Same direction? |
|---|---|---|---|
| Fig. 2(a,b): many small AllReduce calls, or a few large ones? | The total time falls as the calls get larger. With Gloo it stops falling at about 500K values per call. | 1K values per call: 2.12 s. 100K per call: 0.040 s. Larger calls are slower again: 0.13 to 0.22 s. | yes up to 100K values per call, no above |
| Fig. 2(c,d): when are the gradients ready? | One after another, all through the backward pass | The same: half of the values are ready after half of the backward pass | yes |
| Fig. 6: send during the backward pass | 26.8% and 21.5% less time per step with Gloo | 25% and 19% less | yes |
| Figs. 7 and 8: bucket size | The best size is in the middle: 5 MB with Gloo | The best size is in the middle: 10 MB. One bucket for the whole model: 44% and 54% more time. | yes |
| Fig. 9: more processes | A step takes longer with more GPUs | With 2 processes a step takes 2.0 and 2.3 times as long as without synchronization | yes |
| Fig. 10: synchronize every n-th step | The average step gets shorter | Every 8th step: 43% less time per step | yes |
| Fig. 11: does skipping hurt learning? | Hardly with batch size 8, clearly with batch size 256 | A little for every 2nd or 4th step, clearly for every 8th, with both batch sizes | partly |
| Fig. 12: several process groups in turn | 3 groups are faster than 1 with Gloo (ResNet-50) | 3 groups: 18% and 22% less time. 5 groups: no better than 3. | yes |

### Many small AllReduce calls, or a few large ones? (Fig. 2a,b)

![Time to AllReduce 10M values, by the size of one call](results/fig2ab_allreduce_size.png)

10 million float32 values are added up across 2 processes, cut into calls of 1K to 10M values. All calls are started at once and then waited for, the way DDP sends its buckets. The paper does this with 60 million values.

- **Small calls are expensive, as in the paper.** With 1K values per call there are 10,000 calls and they take 2.12 s. With 100K values per call there are 100 calls and they take 0.040 s: 53 times less. Up to 30K values a call costs about 0.2 ms whatever its size. That is the fixed cost of a call, and it is the reason for buckets.
- **Large calls are slow here, unlike in the paper.** In the paper the curve goes flat. Here it turns up again: one call of 100K values (0.4 MB) takes 0.4 ms, and one call of 300K values (1.2 MB) takes 6.4 ms. Above that size, 10 million values take 0.13 to 0.22 s. The cause was not found. It belongs to Gloo between two processes on this Windows laptop, not to the paper's method. It matters for everything below: the buckets of a real model are larger than 1 MB, so sending gradients is slow on this machine, and its time varies a lot.

### When are the gradients ready? (Fig. 2c,d)

![When the gradients become ready during the backward pass](results/fig2cd_backward_timeline.png)

One backward pass of ResNet-152 (60.2 million values in 467 tensors) on the CPU with 8 threads. It takes 0.21 s. The first gradient is ready after 0.002 s, and half of all values after 0.10 s. So the gradients do not all arrive at the end, and there is time to send the first buckets while the rest is computed. This is what the paper's figure shows.

The gradients also become ready in almost exactly the reverse order of `model.parameters()`, the order in which DDP fills its buckets (piece 6). Kendall's tau between the two orders is 0.997, where 1 would be exactly the same order.

### Send during the backward pass (Fig. 6)

![Where the time of one training step goes](results/fig6_latency_breakdown.png)

Each bar is one training step, split into the forward pass (FWD), computing the gradients (BWD), the sending that is still going on after the backward computation has ended (COMM) and the optimizer (OPT).

| | No overlap | Overlap | Time saved |
|---|---|---|---|
| ResNet-18 | 0.411 s | 0.306 s | 25% |
| BERT-like | 0.527 s | 0.428 s | 19% |

Without overlap, sending is more than half of the step: 53% for ResNet-18 and 62% for the BERT-like model. With overlap, a part of the sending hides behind the computing: the sending that is left after the backward computation falls from 0.218 s to 0.095 s for ResNet-18 and from 0.336 s to 0.225 s for the BERT-like model. The computing itself gets a little slower (0.123 s to 0.142 s for ResNet-18), because it now shares the processor with the sending.

The paper reports 26.8% (ResNet-50) and 21.5% (BERT) less time with Gloo on 32 GPUs. The numbers here are close to these, but that is partly luck: the machines and models are different. What agrees is the direction.

### Bucket size (Figs. 7 and 8)

![Time per step for different bucket sizes](results/fig7_8_bucket_size_2procs.png)

Median time per step in seconds. The second line of each row is the number of buckets.

| Bucket size (MB) | 0 | 1 | 5 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| ResNet-18 | 0.361 | 0.353 | 0.318 | **0.310** | 0.367 | 0.447 | |
| buckets | 62 | 22 | 10 | 6 | 2 | 1 | |
| BERT-like | 0.437 | 0.455 | 0.426 | **0.392** | 0.438 | 0.552 | 0.605 |
| buckets | 57 | 37 | 15 | 7 | 3 | 2 | 1 |

- **One bucket for the whole model is the worst**: 44% (ResNet-18) and 54% (BERT-like) more time than the best size. Nothing can be sent before the backward pass has ended.
- **One bucket per tensor (0 MB) is also worse than the best size**: 16% and 11% more time.
- **The best size is in the middle**, at 10 MB for both models. The difference between 5 and 10 MB is too small to trust (see "How well the numbers repeat").

The paper finds the same shape, with the best size at 5 MB for Gloo. It skips the "one bucket" end, because the trend was already clear.

### More processes (Fig. 9)

![Time per step for 1 and 2 processes](results/fig9_scalability.png)

The blue line is MiniDDP. The grey line is the same processes training side by side without talking to each other. The gap between the lines is what synchronizing costs.

| Median time per step | ResNet-18 | BERT-like |
|---|---|---|
| 1 process, MiniDDP | 0.152 s | 0.176 s |
| 1 process, no synchronization | 0.128 s | 0.150 s |
| 2 processes, MiniDDP | 0.313 s | 0.414 s |
| 2 processes, no synchronization | 0.156 s | 0.178 s |

With 2 processes, a step with MiniDDP takes 2.0 times (ResNet-18) and 2.3 times (BERT-like) as long as a step without synchronization. The model with more to send pays more, as in the paper, where a step on 256 GPUs with Gloo takes about 3 times as long for ResNet-50 and about 6 times as long for BERT. Two things to note:

- Even with 1 process MiniDDP costs about 0.025 s per step. Nothing is sent to anyone then. This is the cost of the Python code that copies the gradients into buckets and back.
- Two processes that do not talk are also a little slower than one (0.156 s against 0.128 s for ResNet-18). They share one processor.

Two processes handle twice as many samples per step. With MiniDDP the step takes about twice as long, so on this laptop 2 processes are no faster than 1. The paper's GPUs are in a different position: computing is the large part there, and on this laptop sending is.

### Synchronize only every n-th step (Fig. 10)

![Average time per step with no_sync](results/fig10_no_sync.png)

ResNet-18 with `no_sync`. The figure shows the average over all steps, because most steps are now cheap and every n-th one is expensive.

| 2 processes, synchronize | every step | every 2nd | every 4th | every 8th | never |
|---|---|---|---|---|---|
| Average time per step | 0.315 s | 0.235 s | 0.194 s | 0.179 s | 0.159 s |
| Time saved | | 25% | 39% | 43% | |

Each halving of the number of synchronizations removes about half of what is left above "never". The paper reports "38% and 57% speed up" for ResNet-50 with NCCL and Gloo on 256 GPUs when synchronizing every 8th step.

### Does skipping synchronization hurt learning? (Fig. 11)

![Training loss with no_sync](results/fig11_convergence.png)

A small ResNet on MNIST, 2 processes, 350 iterations, one run with one seed. The dots are the measured losses and the lines are the smoothed losses, as in the paper. "Final loss" is the mean over the last 70 iterations.

| Final loss, synchronize | every iteration | every 2nd | every 4th | every 8th |
|---|---|---|---|---|
| Batch size 8, learning rate 0.02 | 0.509 | 0.555 | 0.582 | 0.793 |
| Batch size 64, learning rate 0.06 | 0.108 | 0.116 | 0.146 | 0.344 |

Skipping costs little for every 2nd or 4th iteration and clearly more for every 8th, in both settings. The optimizer steps only once per synchronization, with the sum of the gradients (piece 9), so in 350 iterations "every 8th" takes only 43 steps, each 8 times as long.

The paper sees almost no effect with batch size 8, and a worse final loss with batch size 256 and learning rate 0.06. Here the effect is visible in both settings, so this agrees only in part. Two differences may play a role: this run is short, and the second setting uses batch size 64, not 256, to fit the laptop. The paper does not say which ResNet it trained or on how many GPUs.

### Several process groups in turn (Fig. 12)

![Time per step with 1, 3 and 5 process groups](results/fig12_round_robin.png)

| Median time per step | 1 group | 3 groups | 5 groups |
|---|---|---|---|
| ResNet-18 | 0.309 s | 0.252 s | 0.251 s |
| BERT-like | 0.410 s | 0.320 s | 0.346 s |

With 3 groups a step takes 18% (ResNet-18) and 22% (BERT-like) less time than with 1, because several buckets can now travel at the same time. 5 groups are no better than 3. The paper finds the same for ResNet-50 with Gloo: 3 groups are faster than 1.

### Extra: MiniDDP against PyTorch's own DDP

![MiniDDP against PyTorch DDP](results/official_vs_mini.png)

Both run the same algorithm, PyTorch in C++ and MiniDDP in Python.

| Median time per step | PyTorch DDP | MiniDDP | Extra time |
|---|---|---|---|
| ResNet-18 | 0.276 s | 0.303 s | 9% |
| BERT-like | 0.380 s | 0.432 s | 14% |

MiniDDP was slower in both cases, by an amount that is at the edge of what this laptop can measure. So the Python code is not what makes the steps above slow: sending is. One difference between the two: PyTorch's DDP builds its buckets again after the first step, in the order in which the gradients really arrived. MiniDDP keeps the paper's fixed order.

## Checks against the paper

`uv run pytest -q` runs 42 tests. Most of them start 2 to 4 processes and compare the result with something independent: a model trained in one process, PyTorch's own DDP, or a gradient worked out without any communication.

| What is checked | How it is checked |
|---|---|
| §3: training on N processes is the same as training on one | 1, 2 and 4 processes are compared with one process that sees the whole batch. The first gradients agree to 12 decimal places and the parameters after 4 steps of SGD with momentum to 10. This is done for 8 settings: four bucket sizes, with and without overlap, 3 process groups in turn, and PyTorch's own DDP. |
| §3: all copies of the model stay equal | After training, the parameters of every process are exactly equal to those of process 0, bit for bit. |
| Algorithm 1, lines 2-3: start equal | Every process changes its weights on purpose before `MiniDDP(model)` is called. The run above still matches. |
| §2.2: averaging gradients is exact for every optimizer | MiniDDP matches one process with SGD, SGD with momentum and Adam. |
| §2.2: averaging parameters is not | Parameter averaging matches one process for SGD and SGD with momentum when averaged every step, and does not match for Adam or when averaged every 2nd step (the table in piece 2). |
| §4.2: the buckets | Reverse order of `model.parameters()`. A cap of 0 gives one parameter per bucket. The cap is kept. A tensor larger than the cap gets a bucket of its own. Different number types never share a bucket. For ResNet-50, each of the 161 tensors is in exactly one bucket. |
| §3.2.3, Fig. 3(a): the same order everywhere | Two processes get their gradients ready in opposite orders. With the rule, both send in the same order and the gradients are right. With the rule switched off, the gradient of one layer ends up in the other, with no error. |
| §3.2.3, Fig. 3(b): a skipped layer | Without `find_unused_parameters`, MiniDDP raises an error that names the skipped parameters. When only one process skips the layer, no process finishes as if all were well. |
| §3.2.3: parameters that no process used | Skipped by every process: `.grad` stays `None`, and there is exactly one extra AllReduce. Skipped by some: every process gets the right average. Checked with 2 and 3 processes. |
| §3.2.4: `no_sync` | No AllReduce inside the block, then one per bucket. The gradients and the parameters after the step match one process that adds up the same batches. A gradient that added up inside the block survives a synchronized step that skips its layer. |
| §4.1: buffers | After a training step the BatchNorm statistics of the two processes differ. On the next forward pass every process has those of process 0. With `broadcast_buffers=False` they stay different. |
| The launcher (not in the paper) | Results come back in the order of the processes. An error in one process is reported with its traceback. A time limit and a memory guard stop the processes, and none is left running. |
| The stopwatch (not in the paper) | Timing several settings in the same processes does not keep finished models in memory. |

## What is left out (on purpose)

| Left out | Why |
|---|---|
| GPUs, NCCL, several machines, up to 256 GPUs (§5) | Needs hardware a laptop does not have. Everything here is 1 to 2 processes on one CPU, with Gloo. |
| The reducer in C++ (§4.2) | The point here is to read the algorithm. MiniDDP is Python, and the experiment "MiniDDP against PyTorch's own DDP" measures what that costs. |
| Models spread over several devices (§4.1) | One device per process is enough to show the algorithm. |
| A copy of the list of used parameters on the GPU (§4.2) | Only needed for NCCL, which works on GPU tensors only. |
| `SyncBatchNorm` | Not part of the paper. Piece 10 says what the buffer broadcast does and does not do. |
| The paper's ideas for later (§6.2): learning the gradient order from the first steps, dropping layers, compressing gradients | The paper only proposes them. Newer PyTorch versions do sort the buckets again after the first step. MiniDDP keeps the paper's fixed reverse order. |

## Conclusion

**What this project shows**

- The paper's algorithm fits in about 600 lines of Python ([reducer.py](miniddp/reducer.py) and [ddp.py](miniddp/ddp.py)), and it is exact: 1, 2 and 4 processes train like one process, and like PyTorch's own DDP.
- The two traps are real. With a different sending order in two processes the gradients are silently wrong, and a layer without a gradient stops the backward pass unless DDP looks for it first.
- Each of the paper's three tricks helped on a laptop with 2 processes. Buckets: the best size was in the middle, and one bucket for the whole model cost 44% to 54% more time. Overlap: 25% and 19% less time per step. Skipping: 43% less time per step when synchronizing every 8th step.
- Skipping is not free. With every 8th step the training loss after 350 iterations was clearly worse, at both batch sizes.

**What it does not show**

- The paper's numbers. Those need GPUs, NCCL, a real network and up to 256 processes. Here everything is 1 or 2 processes on one CPU.
- That 2 processes are faster than 1. On this laptop they were not: sending the gradients took as long as computing them.
- Why sending is slow here. One AllReduce call above about 1 MB is slow on this machine, and the cause was not found.
- Small differences. Times repeat to about 5% at best, so nothing on this page rests on a smaller difference.
- Convergence in general. Fig. 11 is one short run with one seed and a very small model.
- The bigger presets (`standard`, `full`). They were not run.

**The idea to take away**

Training on many devices is easy to get right: every process computes a gradient, and all of them apply the average. The work is in making the talking cheap. Pack small gradients together, start sending while you are still computing, and skip a round when the model can take it. How much each of these brings depends on the model and the machine, so the paper's advice is to measure. This project is a small place to do that.
