"""Train the Transformer on a toy sequence-to-sequence task.  Runs on a laptop CPU in a few minutes.

    uv run python train.py                 # reverse a sequence of digits (default)
    uv run python train.py --task sort     # or: --task copy

The model is the paper's architecture (transformer.py), only much smaller: 2 layers,
d_model = 64 and 4 heads, instead of 6 layers, d_model = 512 and 8 heads.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from transformer import Transformer, count_parameters, label_smoothed_loss, noam_lr

PAD, BOS, EOS = 0, 1, 2          # padding, begin-of-sequence, end-of-sequence
FIRST_DIGIT = 3                  # token ids 3..12 stand for the digits 0..9
VOCAB = FIRST_DIGIT + 10

TASKS = {
    "copy": lambda x: x,                       # 3 1 4  ->  3 1 4
    "reverse": lambda x: x.flip(0),            # 3 1 4  ->  4 1 3
    "sort": lambda x: x.sort().values,         # 3 1 4  ->  1 3 4
}


def make_batch(task: str, batch_size: int, min_len: int, max_len: int, gen: torch.Generator):
    """Random digit sequences and the answers the model should produce.

    src [B, max_len + 1]:  d1 ... dn EOS PAD ...
    tgt [B, max_len + 2]:  BOS f(d1 ... dn) EOS PAD ...     (f = the task)
    """
    src = torch.full((batch_size, max_len + 1), PAD)
    tgt = torch.full((batch_size, max_len + 2), PAD)
    for b in range(batch_size):
        n = int(torch.randint(min_len, max_len + 1, (1,), generator=gen))
        digits = torch.randint(FIRST_DIGIT, VOCAB, (n,), generator=gen)
        src[b, :n], src[b, n] = digits, EOS
        tgt[b, 0], tgt[b, 1:n + 1], tgt[b, n + 1] = BOS, TASKS[task](digits), EOS
    return src, tgt


def tokens(ids) -> list:
    """Token ids -> readable symbols, stopping after EOS: [5, 4, 2, 0] -> ['2', '1', '<eos>']."""
    names = {PAD: "<pad>", BOS: "<bos>", EOS: "<eos>"}
    out = []
    for i in ids.tolist():
        out.append(names.get(i, str(i - FIRST_DIGIT)))
        if i == EOS:
            break
    return out


def evaluate(model: Transformer, task: str, n: int, min_len: int, max_len: int, gen: torch.Generator) -> float:
    """Share of n new sequences that the model gets completely right (greedy decoding)."""
    src, tgt = make_batch(task, n, min_len, max_len, gen)
    out = model.greedy_decode(src, BOS, EOS, max_len=tgt.size(1) - 1)
    return sum(tokens(o) == tokens(t) for o, t in zip(out, tgt[:, 1:])) / n


def train(task: str = "reverse", steps: int = 3000, batch_size: int = 32, min_len: int = 4, max_len: int = 10,
          d_model: int = 64, num_heads: int = 4, num_layers: int = 2, d_ff: int = 256, dropout: float = 0.1,
          warmup: int = 400, smoothing: float = 0.1, seed: int = 0, log_every: int = 200, log=print):
    """Train a small Transformer on ``task``.  Returns (model, history)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Transformer(VOCAB, VOCAB, d_model, num_heads, num_layers, d_ff, dropout, pad_id=PAD)
    # Section 5.3: Adam with beta1 = 0.9, beta2 = 0.98, eps = 1e-9 and the schedule of Eq. (3).
    # The paper warms up for 4000 of its 100,000 steps; this short run uses fewer.
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: noam_lr(s + 1, d_model, warmup))
    history = {"step": [], "loss": [], "lr": []}
    model.train()
    for step in range(1, steps + 1):
        src, tgt = make_batch(task, batch_size, min_len, max_len, gen)
        # Teacher forcing: the decoder is given the right answer shifted one place to the
        # right (starting with BOS) and has to predict the next token at every position.
        logits = model(src, tgt[:, :-1])
        loss = label_smoothed_loss(logits, tgt[:, 1:], PAD, smoothing)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history["step"].append(step)
        history["loss"].append(loss.item())
        history["lr"].append(optimizer.param_groups[0]["lr"])
        schedule.step()
        if step == 1 or step % log_every == 0:
            log(f"step {step:5d}   loss {loss.item():.3f}   lr {history['lr'][-1]:.5f}")
    return model, history


def smoothed_loss_floor(smoothing: float, vocab: int) -> float:
    """The lowest loss label smoothing allows: the entropy of the smoothed target."""
    other = smoothing / vocab
    right = 1 - smoothing + other
    return -(right * math.log(right) + (vocab - 1) * other * math.log(other))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="reverse", choices=sorted(TASKS))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)          # the matrices here are tiny: more threads only add overhead
    min_len, max_len, smoothing = 4, 10, 0.1

    t0 = time.perf_counter()
    model, history = train(args.task, steps=args.steps, min_len=min_len, max_len=max_len, smoothing=smoothing,
                           seed=args.seed)
    train_seconds = time.perf_counter() - t0

    # Test on freshly generated sequences (another seed than training).  Short sequences can
    # repeat by chance; the long ones are new to the model.
    gen = torch.Generator().manual_seed(args.seed + 1)
    accuracy = evaluate(model, args.task, 1000, min_len, max_len, gen)
    print(f"\ntrained {count_parameters(model):,} parameters for {args.steps} steps in {train_seconds:.0f} s")
    print(f"sequences completely right on 1000 freshly generated examples: {accuracy:.1%}\n")

    src, tgt = make_batch(args.task, 5, min_len, max_len, gen)
    out = model.greedy_decode(src, BOS, EOS, max_len=tgt.size(1) - 1)
    examples = []
    for s, t, o in zip(src, tgt[:, 1:], out):
        given, want, got = (" ".join(x for x in tokens(ids) if x != "<eos>") for ids in (s, t, o))
        right = tokens(o) == tokens(t)                               # the same rule as evaluate()
        print(f"  input {given:<20}  output {got:<20}  {'ok' if right else 'WRONG, expected ' + want}")
        examples.append({"input": given, "output": got, "expected": want})

    # One example without padding, for the attention picture.
    src, tgt = make_batch(args.task, 1, 8, 8, gen)
    model.eval()
    with torch.no_grad():
        model(src, tgt[:, :-1])
    # [layers, heads, T, S]: where each decoder position looks in the source.
    attention = torch.stack([layer.cross_attn.last_weights[0] for layer in model.decoder])

    import plots                                                  # imported late: training needs no matplotlib
    floor = smoothed_loss_floor(smoothing, VOCAB)
    figures = [
        plots.plot_training(history, floor, out_dir / f"{args.task}_training.png", args.task),
        plots.plot_attention(attention, tokens(src[0]), tokens(tgt[0, 1:]), out_dir / f"{args.task}_attention.png",
                             args.task),
    ]
    last_losses = history["loss"][-50:]
    metrics = {
        "task": args.task, "steps": args.steps, "seed": args.seed, "parameters": count_parameters(model),
        "train_seconds": round(train_seconds, 1), "final_loss": round(sum(last_losses) / len(last_losses), 4),
        "loss_floor_with_label_smoothing": round(floor, 4), "exact_match_accuracy": accuracy,
        "sequence_lengths": [min_len, max_len], "examples": examples, "torch": torch.__version__,
    }
    (out_dir / f"{args.task}_metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print(f"\nsaved {', '.join(Path(f).name for f in figures)} and {args.task}_metrics.json in {out_dir}")


if __name__ == "__main__":
    main()
