# Attention Is All You Need: a simple implementation

A small, tested implementation of the Transformer from **"Attention Is All You Need"** (Vaswani et al., 2017, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)). The whole model is one file, [transformer.py](transformer.py), written to be read next to the paper.

Trained on a toy task (reverse a list of digits), a tiny version of the model gets **99.3% of 1,000 test lists completely right** after about 5 minutes on a laptop CPU. The same code also learns to copy lists (100.0%) and to sort them (96.0%). The attention maps further down show how it does it.

| File | What it is |
|---|---|
| [transformer.py](transformer.py) | The model. Each part names the section of the paper it implements. |
| [train.py](train.py) | Trains a tiny Transformer on a toy task: reverse, sort or copy a list of digits. Runs on a laptop CPU. |
| [plots.py](plots.py) | Draws the training curve and the attention maps. |
| [test_transformer.py](test_transformer.py) | 20 tests that check the code against the paper. |
| [results/](results/) | The figures and numbers from the runs described below. |

## How to run

You need [uv](https://docs.astral.sh/uv/). It sets up Python and the packages (CPU-only PyTorch, matplotlib, pytest) in a local `.venv` folder.

```
cd attention
uv sync                                # one time: install everything
uv run pytest                          # the 20 tests, about a minute
uv run python train.py                 # train on "reverse", about 5 minutes
uv run python train.py --task sort     # or: --task copy
```

Training prints the loss as it goes. At the end it writes two figures and a file with the numbers to `results/`. `uv run python train.py --help` lists the other options (`--steps`, `--seed`, `--out`).

## The paper in simple words

**The problem.** In 2017 the best translation models read a sentence one word at a time (recurrent networks, RNNs). That has two costs:

- **It is slow.** Word 10 can only be processed after word 9, so the work cannot be done in parallel.
- **Far-apart words are hard to connect.** Information from word 1 has to survive many steps to reach word 30.

**The idea.** Let every word look directly at every other word, all at once. This "looking" is called **attention**. The paper shows that a model built only from attention, with no recurrence at all, works better. Hence the title.

**The result.** Better translations than the best earlier models: 28.4 BLEU for English to German and 41.8 for English to French. (BLEU is the usual score for translation quality. Higher is better.) And at a fraction of the training cost: 12 hours on 8 GPUs for the base model, 3.5 days for the big one. Today's large language models are built on this architecture.

## How it works, piece by piece

### 1. Attention: look things up by meaning (§3.2.1)

Think of a library. You arrive with a question (the **query**). Every book has a label (its **key**) and a content (its **value**). You compare your question with every label, then read mostly from the books whose labels match best.

```
Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V          (Equation 1)
```

| Part | What it does |
|---|---|
| `Q·Kᵀ` | One score for every (query, key) pair: how well they match. |
| `/ √d_k` | Keeps the scores small. Large scores push softmax to an extreme, where learning stalls. |
| `softmax` | Turns the scores of one query into weights that add up to 1. |
| `· V` | The output is the weighted average of the values. |

Code: [`scaled_dot_product_attention`](transformer.py), 5 lines.

### 2. Multi-head attention: several lookups at once (§3.2.2)

One attention gives one weighted average, so it can focus on one kind of thing. The Transformer runs several attentions in parallel (**heads**: 8 in the paper). Each head works on its own smaller projection of the vectors (64 of the 512 numbers), and the results are joined. Different heads can then look for different things. Because each head is smaller, the total cost is about the same as one full-size attention.

Code: [`MultiHeadAttention`](transformer.py).

### 3. Positional encoding: telling the model the word order (§3.5)

Attention has no sense of order: "dog bites man" and "man bites dog" would look the same to it. So each word's position is added to its vector, as a pattern of sine and cosine waves with different wavelengths:

```
PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
```

Nothing here is learned. A useful property: moving k positions ahead is always the same linear map of the encoding, which makes it easy to attend by relative position ("the word two places back"). A test checks this.

Code: [`PositionalEncoding`](transformer.py).

### 4. The encoder: understand the input (§3.1)

A stack of 6 identical layers. Each layer has two parts:

1. **Self-attention.** Every input word looks at every input word.
2. **A small feed-forward network**, applied to each word separately (Equation 2).

Each part is wrapped the same way: add the part's input back to its output (a residual connection), then normalize: `LayerNorm(x + Sublayer(x))`.

Code: [`EncoderLayer`](transformer.py).

### 5. The decoder: write the output one word at a time (§3.1, §3.2.3)

Also 6 layers, each with three parts:

1. **Masked self-attention** over the words written so far. The mask hides the future: when predicting word 5, the model may only see words 1 to 4. During training the whole correct answer is fed in at once, so without the mask the model could cheat by looking ahead.
2. **Encoder-decoder attention.** Each output position looks at the whole input. This is where "which input word am I translating now?" is decided.
3. **The feed-forward network.**

Code: [`DecoderLayer`](transformer.py) and [`Transformer.make_masks`](transformer.py).

### 6. Embeddings and the output layer (§3.4)

Each word id is turned into a vector (an embedding, multiplied by √d_model). At the end, a linear layer and a softmax turn the decoder's vectors into a probability for every word in the vocabulary. The paper uses **one shared weight matrix** for the input embedding, the output embedding and that last linear layer, and so does this code.

Code: [`Transformer`](transformer.py).

### 7. The training recipe (§5)

- **Optimizer.** Adam with β1 = 0.9, β2 = 0.98, ε = 10⁻⁹. The learning rate rises linearly for the first `warmup` steps, then falls like 1/√step (Equation 3). Code: [`noam_lr`](transformer.py).
- **Dropout** of 0.1 on the output of every sub-layer and on the sum of embedding and position.
- **Label smoothing** of 0.1. The target is not "100% this word" but "90% this word, 10% spread over all words". The model stays a little unsure. The paper notes that this makes one measure worse (perplexity: how surprised the model is by the right word) but makes the translations better. Code: [`label_smoothed_loss`](transformer.py).

### Why attention instead of recurrence? (§4, Table 1)

| For a sentence of n words with vectors of size d | Self-attention | Recurrent layer |
|---|---|---|
| Steps that must run one after another | 1 | n |
| Longest path between two words | 1 | n |
| Work per layer | n² · d | n · d² |

Every word reaches every other word in one step, and all positions are computed at the same time. The price is the n² term. It is the cheaper of the two as long as sentences are shorter than the vector size d, which is the usual case in translation.

## What we ran

The paper trains on 4.5 million sentence pairs, for 12 hours on 8 GPUs. A laptop cannot do that. So this project trains **the same architecture, made much smaller, on a toy task** that it can learn in minutes.

**The task: reverse a list of digits.**

```
input    2 4 7 8 9 2 9
output   9 2 9 8 7 4 2
```

Each list has 4 to 10 random digits. Nobody tells the model the rule. It only sees examples, the way a translation model only sees pairs of sentences. To write each output digit, the decoder has to find the right place in the input. That is exactly the job of encoder-decoder attention.

| | Paper (base model) | Here |
|---|---|---|
| Layers | 6 encoder + 6 decoder | 2 + 2 |
| Vector size (d_model) | 512 | 64 |
| Heads | 8 | 4 |
| Feed-forward size (d_ff) | 2048 | 256 |
| Parameters | 65 million | 232,768 |
| Vocabulary | about 37,000 tokens (pieces of words) | 13 symbols: the 10 digits, start, end, padding |
| Training data | 4.5 million sentence pairs | random lists, made on the fly |
| One batch | about 25,000 input and 25,000 output tokens | 32 lists |
| Training steps | 100,000 | 3,000 |
| Warm-up steps | 4,000 | 400 |
| Training time | 12 hours on 8 GPUs | about 5 minutes on a laptop CPU |
| Writing the output | beam search with 4 beams | greedy: always take the most likely next token |

Everything else follows the paper: the architecture, the Adam settings, the learning-rate formula, dropout 0.1, label smoothing 0.1 and the shared weight matrix.

### The result

The run is `uv run python train.py` with the default seed 0. Its numbers are saved in [results/reverse_metrics.json](results/reverse_metrics.json).

```
step     1   loss 3.009   lr 0.00002
step   400   loss 0.867   lr 0.00625
step  1000   loss 0.593   lr 0.00395
step  3000   loss 0.562   lr 0.00228

trained 232,768 parameters for 3000 steps in 309 s
sequences completely right on 1000 freshly generated examples: 99.3%

  input 3 5 9 4 9 3           output 3 9 4 9 5 3           ok
  input 2 4 7 8 9 2 9         output 9 2 9 8 7 4 2         ok
  input 5 8 7 9 6 8 7 9 3 5   output 5 3 9 7 8 6 9 7 8 5   ok
```

(Shortened: the run prints the loss every 200 steps and 5 examples.)

- **99.3% of 1,000 test lists are reversed completely right**: every digit and the end marker. 7 lists have a mistake somewhere.
- **The loss falls from 3.0 to 0.558** (the average of the last 50 steps). The lowest value it can reach is 0.537. The next part explains why that is not 0.
- **Training took 309 seconds** on a laptop CPU that was busy with other work.

**Did the model only memorize lists it had seen?** No. The test lists are freshly generated. About 1 test list in 8 had also come up during training, because short lists repeat by chance (122 of the 1,000, counted once with a separate script). The rest were new to the model, and it still got almost all of them right. There are 11 billion possible lists and training used 96,000 of them, so the model must have learned the rule.

**Does the run repeat?** Yes, on the same machine. Run twice, it gave the same loss at every printed step and the same 99.3%. On another machine or PyTorch version the numbers can differ a little.

### The training curve

![Training loss and learning rate on the reverse task](results/reverse_training.png)

- **Top: the loss.** The faint line is every step. The strong line is the average of the last 25 steps. The loss drops fast while the learning rate warms up, then flattens out just above the dashed line.
- **The dashed line (0.54) is the lowest loss that label smoothing allows.** The target is never "100% this token". It is "90% this token, 10% spread over all 13 symbols". Even a perfect model cannot score below that line. So a loss of 0.56 here means "almost perfect", not "half wrong".
- **Bottom: the learning rate** of Equation 3. It rises in a straight line for 400 steps, up to 0.00625, then falls like 1/√step.

### What the attention looks at

![Encoder-decoder attention for one example, one panel per layer and head](results/reverse_attention.png)

This is one example: the input `4 1 4 8 3 3 3 8` and its output `8 3 3 3 8 4 1 4`. Each small square is one head of the encoder-decoder attention. A row is one output token being written, the first one at the top. A column is one input token. A dark cell means: while writing this output token, this head looks at that input token.

- **Layer 2 (bottom row): all four heads show a dark line from the top right to the bottom left.** To write the first output digit, the decoder looks at the last input digit. For the second, it looks at the one before. And so on. That line is the "reverse" rule. Nobody programmed it: the model found it from examples.
- **Layer 1 (top row) is less tidy.** Heads 2 and 4 follow the same line, less sharply. Head 1 follows a line that is one step off: it looks at the input digit that was written one step earlier. Head 3 spreads its attention over almost the whole input.
- **For the end marker**, three of the four heads in layer 2 look at the input's end marker.

Different heads look at different places. That is what several heads are for (part 2 above).

### The other two tasks

The same command with `--task copy` or `--task sort`. Same model size, same settings, 3,000 steps, seed 0. The numbers are in [results/copy_metrics.json](results/copy_metrics.json) and [results/sort_metrics.json](results/sort_metrics.json).

| Task | Example | Test lists completely right | Final loss |
|---|---|---|---|
| copy | `3 1 4` → `3 1 4` | 100.0% | 0.573 |
| reverse | `3 1 4` → `4 1 3` | 99.3% | 0.558 |
| sort | `3 1 4` → `1 3 4` | 96.0% | 0.569 |

(The loss measures how sure the model is, not only whether it is right. So the task with the lowest loss need not be the one with the most lists right.)

The attention maps of the three tasks use the same input, `4 1 4 8 3 3 3 8`, and look very different:

| Task | What the encoder-decoder attention shows |
|---|---|
| copy | A line from the top left to the bottom right, in all eight heads: the first output digit looks at the first input digit, and so on. See [results/copy_attention.png](results/copy_attention.png). |
| reverse | The mirrored line, from the top right to the bottom left (the picture above). |
| sort | No line, but blocks (the picture below). |

![Encoder-decoder attention on the sort task, one panel per layer and head](results/sort_attention.png)

**Sorting needs a different kind of looking.** The output here is `1 3 3 3 4 4 8 8`. In layer 2, while the model writes a `3`, the heads look mostly at the three `3`s in the input. While it writes a `4`, they look mostly at the two `4`s, and for an `8` at the two `8`s. Layer 1 spreads its attention over almost the whole input.

So for copying and reversing the model attends by **position** ("the next one along"). For sorting it attends by **content** ("where are the 3s?"). The code is the same in all three runs. Only the examples differ.

## Checks against the paper

`uv run pytest` runs 20 tests. Where possible a test compares the code with something independent: the formula written out by hand, PyTorch's own attention, or a number printed in the paper.

| What the paper says | How it is checked |
|---|---|
| Equation 1: attention | Same output as PyTorch's own `scaled_dot_product_attention`. The weights of each query add up to 1, and hidden positions get weight 0. A second test works one small example by hand, where leaving out the division by √d_k would change the answer. |
| §3.2.2: multi-head attention | Given the same weights, the output and the attention weights equal those of PyTorch's `nn.MultiheadAttention`. |
| §3.1: the encoder layer and the decoder layer | Given the same weights, each layer gives the same output as PyTorch's own `nn.TransformerEncoderLayer` and `nn.TransformerDecoderLayer`. Those follow the paper's layout: add the input back, then normalize. |
| §3.5: positional encoding | The values equal the sine and cosine formula. Moving k positions ahead is one fixed rotation, the same for every position. |
| §3.4, §3.5: what enters the first layer | It equals embedding × √d_model + positional encoding. |
| §3.2.3: the decoder must not look ahead | Changing later target tokens leaves all earlier predictions unchanged. |
| Padding | Adding padding to the input changes nothing in the output. Padding in the target does not count in the loss. |
| §3.4: weight sharing | The two embeddings and the output layer are one and the same matrix. |
| Table 3: model size | With the paper's settings and a vocabulary of 37,000 tokens, the code has 63.0 million parameters for the base model (paper: 65) and 214.2 million for the big one (paper: 213). The paper gives its vocabulary only as "about 37000 tokens". |
| Equation 3: learning rate | Highest at the last warm-up step. Half as high half-way through the warm-up, and half as high again at 4 times the warm-up. |
| §5.4: label smoothing | The loss is lowest when the model predicts exactly the smoothed target, and higher when it is 100% sure. |
| The accuracy measure | A list counts as right only if every digit and the end marker are right. Checked with made-up answers: one wrong digit, or a missing end marker, makes the list count as wrong. |
| The whole model | A tiny model learns to copy short lists in 400 steps. The test asks for more than 80% of 200 test lists completely right; it reached 99% when measured. |

## What is left out (on purpose)

| Left out | Why |
|---|---|
| Real translation: the WMT 2014 data, the sub-word vocabulary, BLEU scores (§5.1, §6.1) | Needs GPUs and hours to days. The toy tasks use the same model code. |
| Beam search with a length penalty (§6.1) | Greedy decoding is the simplest form of it: a beam of 1. |
| Averaging the last checkpoints (§6.1) | A finishing touch for the last BLEU points. |
| Batching sentences of similar length (§5.1) | The toy lists are short, so plain padding is enough. |
| Training the big model, the variations of Table 3, the parsing experiment (§6.2, §6.3) | Out of reach on a laptop. The big model's size is checked, but it is not trained. |
| Speed tricks | The decoder re-reads everything it has written at every step. That is slower, but the code is shorter. |

## Conclusion

**What this project shows**

1. **The paper's description is enough to rebuild the model.** The whole Transformer fits in one file of under 300 lines. Built with the paper's settings it has 63.0 million (base) and 214.2 million (big) parameters; the paper reports 65 and 213 million. The attention, the multi-head attention, the encoder and decoder layers, the positional encoding, the learning-rate formula and the label smoothing are each checked against the paper's formula or against PyTorch's own implementation.
2. **Attention alone is enough to learn a sequence task.** There is no recurrence and no convolution anywhere in the code. A model with 233 thousand parameters learned to reverse lists of digits from examples only: 99.3% of 1,000 test lists completely right, after about 5 minutes on a laptop CPU. It also learned to copy them (100.0%) and to sort them (96.0%).
3. **You can see what it learned.** In the attention maps for reversing, the heads of the last decoder layer point at exactly the input digit that has to be written next. For copying the line runs the other way. For sorting the heads look at all the input digits with the value being written. Same code, three different ways of looking, each learned from examples.
4. **The training recipe behaves as the paper describes.** The learning rate warms up and then decays (Equation 3). Label smoothing keeps the model from becoming 100% sure, which shows up as a loss that levels off just above 0.54 instead of going to 0.

**What it does not show**

Translation quality, the comparison with recurrent and convolutional models, and the gain from the big model. Those need the real data and GPUs. For them the paper's own numbers are the source: 28.4 BLEU on English to German and 41.8 on English to French.

**The idea to take away**

Let every position look directly at every other position, and let the model learn where to look. That one operation, stacked a few times with a small network in between, is the whole model. It is also what makes it fast to train: all positions are computed at the same time, and nothing has to wait for the previous word.
