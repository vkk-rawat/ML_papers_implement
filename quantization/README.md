# Quantization: a simple INT8 quantizer

A small, tested INT8 quantizer in PyTorch, following **"Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference"** (Jacob et al., CVPR 2018, [arXiv:1712.05877](https://arxiv.org/abs/1712.05877)). The quantizer is one short file, [quantizer.py](quantizer.py), written to be read next to the paper.

Quantizing means storing real numbers (32-bit floats) as small whole numbers (int8: -128 to 127). Here the quantizer is applied to the weights of one trained linear layer, in two ways: with **one scale for the whole weight matrix**, which is what the paper does, and with **one scale per output channel**, which for a linear layer means one scale per row.

What came out:

- **INT8 makes the layer 4 times smaller and costs no accuracy here.** Before INT8 the network gets 97.12% of the test images right. After, it gets 97.12% (one scale) and 97.13% (one scale per row).
- **One scale per row halves the rounding error of the weights**: 1.57% becomes 0.76%, for 635 extra bytes.
- **When the rows differ a lot in size, one scale breaks and one scale per row does not.** On networks that compute exactly the same as the trained one, but whose rows are up to 6,000 times apart in size, one scale falls to 88.13%. One scale per row stays at 97.13%.

| File | What it is |
|---|---|
| [quantizer.py](quantizer.py) | The quantizer: four small functions. Each names the part of the paper it follows. |
| [compare.py](compare.py) | Trains a small network, quantizes its first layer in the two ways and measures the difference. |
| [plots.py](plots.py) | Draws the two figures. |
| [test_quantizer.py](test_quantizer.py) | 20 tests that check the code against the paper, against numbers worked out by hand and against PyTorch's own quantizer. |
| [results/](results/) | The numbers and figures of the run described below. |

## How to run

You need [uv](https://docs.astral.sh/uv/). It sets up Python and the packages (CPU-only PyTorch, torchvision, matplotlib, pytest) in a local `.venv` folder.

```
cd quantization
uv sync                       # one time: install everything
uv run pytest                 # the 20 tests, a few seconds
uv run python compare.py      # train, quantize, compare: under a minute
```

The first run of `compare.py` downloads the MNIST digits (about 12 MB) into `data/`. It prints two tables and writes `metrics.json` and two figures to `results/`. There are no options. The few settings are constants in the file.

## The paper in simple words

**The problem.** A trained network keeps its weights as 32-bit floating-point numbers and computes with them. For a phone that is heavy. The model takes up memory. And on the processors that phones have, arithmetic on 8-bit whole numbers can be made faster than floating-point arithmetic. Some chips can only do whole-number (integer) arithmetic.

**The idea.** Store the weights, and the numbers that flow through the network, as 8-bit integers `q`. (Only the biases get more: 32 bits.) Keep two constants per array that say what the integers mean:

```
r = S * (q - Z)          (Equation 1)
```

`r` is the real value. `S`, the scale, is what one integer step is worth. `Z`, the zero-point, is the integer that stands for the real value 0.

The paper then shows that a whole layer can be computed with integers only. The big sum of a matrix product becomes a sum of products of integers. One number per layer is left that is not an integer, the multiplier `M = S1 * S2 / S3`. `S1` is the scale of the weights, `S2` the scale of the layer's input and `S3` the scale of its output. `M` is applied as an integer multiplication followed by a bit shift (Section 2.2).

**Keeping the accuracy.** Rounding the weights of a finished network works well for large networks but hurts small ones. So the paper trains with the rounding already switched on in the forward pass ("simulated quantization"). The network then learns weights that still work after rounding (Section 3).

**The result.** With that training, networks of 8-bit integers stay close to the floating-point ones:

- On ImageNet, ResNet-50 goes from 76.4% to 74.9%, ResNet-100 from 78.0% to 76.6% and ResNet-150 from 78.8% to 76.7%.
- The models are 4 times smaller.
- On a phone processor (a Snapdragon 835 LITTLE core), integer MobileNets are about 10 percentage points more accurate than floating-point MobileNets that take the same time. That is measured at 33 ms per picture, the time allowed when 30 pictures a second have to be handled.
- For object detection on COCO, the running time falls by up to 50% and the accuracy by at most 1.8% (relative).

**What this project covers.** The first step only: the quantization scheme itself (Sections 2.1 and 3.1), applied to the weights of one layer after training. The integer-only engine and the special training are left out. The end of this page lists what is missing and why.

## The quantizer, piece by piece

### 1. Real numbers and integers (§2.1, Equation 1)

```
r = S * (q - Z)
```

| Symbol | What it is |
|---|---|
| `r` | The real value, for example a weight of 0.137. |
| `q` | The integer that is stored. For INT8 it is a whole number from -128 to 127, so there are 256 possible values. |
| `S` | The **scale**: how much one integer step is worth. A positive real number. |
| `Z` | The **zero-point**: the integer that stands for the real value 0. |

Think of a ruler with 256 marks. `S` is the distance between two marks. `Z` says which mark sits at 0. Quantizing moves every real number to the nearest mark.

Why a zero-point? It lets the 256 marks cover a range that is not centred on 0, like the -1 to 2 of the worked example below. And because `Z` is a whole number, the real value 0 has a mark of its own and is stored without any error. The paper asks for this because networks often pad their arrays with zeros.

### 2. Choosing S and Z (§3.1)

For weights, the paper takes the range from the smallest weight to the largest: `r_min` to `r_max`. Then:

```
S = (r_max - r_min) / 255          255 steps lie between 256 marks      (Equation 12)
Z = -128 - round(r_min / S)        so that r_min lands on -128
```

Two details:

- **The range must contain 0.** If all weights are positive, `r_min` is set to 0. If all are negative, `r_max` is set to 0. Otherwise 0 would have no mark.
- **`Z` must be a whole number, so it is rounded.** That shifts the range by at most half a step. The paper calls this nudging the range.

The paper does not print a formula for either detail. The code uses the usual ones. PyTorch's own tools for this (its min/max observers, set to int8 with a free zero-point) pick the same `S` and `Z`: a test checks that on a matrix whose rows hold positive and negative weights. (They differ only for ranges narrower than about 0.00003: there PyTorch does not let the scale get any smaller.)

Code: [`choose_qparams`](quantizer.py).

### 3. Quantize: scale, round, shift, clip

```
q = clip( round(r / S) + Z,  -128, 127 )
```

| Step | What it does |
|---|---|
| `r / S` | **Scale.** How many steps fit into `r`. |
| `round` | **Round** to a whole number of steps. This is where information is lost: up to half a step. |
| `+ Z` | **Shift by the zero-point**, so that the real value 0 becomes the integer `Z`. |
| `clip` | **Clip.** Anything below -128 becomes -128, and anything above 127 becomes 127. A value outside the range lands on the end of the range. |

Code: [`quantize`](quantizer.py), three lines.

One detail the paper leaves open: what happens to a value exactly half-way between two marks. The paper only says "rounding to the nearest integer". `torch.round` sends such a value to the even neighbour (2.5 becomes 2, and 3.5 becomes 4).

### 4. Dequantize: back to real numbers

This is Equation 1 itself: `r = S * (q - Z)`. Code: [`dequantize`](quantizer.py).

Going to int8 and back does not return the number you started with. It returns the nearest mark on the ruler. The difference is the **quantization error**.

### A worked example

Take the range from -1 to 2. Then `S = 3 / 255 = 1/85`, about 0.0118. The value -1 is 85 steps below 0 and has to land on -128, so `Z = -128 + 85 = -43`.

| `r` | `r / S` | rounded | `+ Z` | clipped: `q` | back: `S * (q - Z)` |
|---|---|---|---|---|---|
| -1 | -85 | -85 | -128 | -128 | -1 |
| 0 | 0 | 0 | -43 | -43 | 0 |
| 0.25 | 21.25 | 21 | -22 | -22 | 0.2471 |
| 1 | 85 | 85 | 42 | 42 | 1 |
| 2 | 170 | 170 | 127 | 127 | 2 |
| 5 | 425 | 425 | 382 | 127 | 2 |

- 0.25 comes back as 0.2471. Rounding moved it by a quarter of a step.
- 5 lies outside the range and comes back as 2. That is clipping.
- 0 is stored exactly.

This table is the first test in [test_quantizer.py](test_quantizer.py).

### 5. One scale, or one scale per row

A linear layer computes `output = W * input + bias`. Row `i` of the weight matrix `W` holds the weights that produce output number `i`. So a row is an **output channel**.

- **One scale** (also called per-tensor or per-layer): one `S` and one `Z` for the whole matrix, from its smallest and its largest weight. This is the paper's scheme. Section 2.1 says it uses "a single set of quantization parameters" for all values within each weights array.
- **One scale per row** (also called per-channel): every row gets its own `S` and `Z`, from its own smallest and largest weight.

Why would that matter? Take two rows, where the first is the second divided by 100:

| Row | Weights | One scale: stored | One scale: stands for | Per row: stored | Per row: stands for |
|---|---|---|---|---|---|
| small | 0.012, -0.018, 0.0045 | 26, 23, 25 | 0.0118, -0.0235, 0 | 127, -128, 63 | 0.012, -0.018, 0.00447 |
| large | 1.2, -1.8, 0.45 | 127, -128, 63 | 1.2, -1.8, 0.447 | 127, -128, 63 | 1.2, -1.8, 0.447 |

With one scale, the ruler is made for the large row: one step is 1/85 and `Z` is 25. Measured with that ruler, the small row is only about 2.5 steps wide. Its weights are 1.02, -1.53 and 0.38 steps, which round to 1, -2 and 0. So -0.018 becomes -2/85 = -0.0235, which is 31% off, and 0.0045 becomes 0. With its own scale (one step is 1/8500), the small row uses all 256 marks and gets the very same integers as the large row. This example is a test too.

The paper names this as the first way in which quantizing after training goes wrong (Section 3): "large differences (more than 100×) in ranges of weights for different output channels". All channels of a layer get the same resolution, "which causes weights in channels with smaller ranges to have much higher relative error". The paper's cure is the special training. One scale per channel is another cure. A later whitepaper ([Krishnamoorthi, 2018](https://arxiv.org/abs/1806.08342)) builds on the paper's scheme and recommends it for weights.

**Why per row, and not per column?** Because of the integer arithmetic. In the paper's engine the input is stored as integers too: `x_j = S_x * (qx_j - Z_x)`, with one scale `S_x` and one zero-point `Z_x` for the whole input. For every weight take the real value that its integer stands for, `S_i * (q_ij - Z_i)`, and leave the bias aside. Then output `i` is a sum over the inputs `j`:

```
output_i = sum over j of  W_ij * x_j
         = sum over j of  S_i (q_ij - Z_i) * S_x (qx_j - Z_x)
         = S_i * S_x * ( sum over j of  (q_ij - Z_i) * (qx_j - Z_x) )
```

The scale of row `i` is the same in every term of that sum, so it can be taken out in front. What is left inside is a sum of products of integers, as in the paper's Equation 4. A scale per column `j` would differ from term to term and stay stuck inside the sum. A test checks that the sum needs only integers, for one scale and for one scale per row.

Code: [`weight_qparams`](quantizer.py).

## What we ran

The paper's experiments need ImageNet and phones. This project does its comparison on something a laptop finishes in seconds.

| | |
|---|---|
| Data | MNIST: pictures of handwritten digits, 28 x 28 = 784 pixels each. 60,000 for training and 10,000 for testing. |
| Network | 784 pixels → 128 hidden units with ReLU → 10 digits. |
| Training | 5 passes over the training pictures with Adam (learning rate 0.001, 128 pictures per step), seed 0. A few seconds. |
| The layer that is quantized | The first one. Its weight matrix has 128 rows (one per hidden unit) and 784 columns (one per pixel): 100,352 weights. |
| What is quantized | Only that weight matrix. Its bias, the second layer and all the numbers that flow through the network stay floating point. So every change in the network's answers comes from these weights alone. |

To measure the effect, the layer is run with the real values that the stored integers stand for.

| Measure | What it means |
|---|---|
| Weight error | How far the weights moved: the length of the change divided by the length of the weights. Length is the square root of the sum of the squares. |
| Size of a row | Its largest weight minus its smallest. |
| Row in use | A row whose hidden unit switches on for at least one of the 70,000 pictures (training and test). 123 of the 128 rows are in use. |
| Error of the layer's output | The same kind of error, for what the layer computes on the 10,000 test pictures. |
| Test accuracy | The share of the 10,000 test pictures that the network gets right. |
| Predictions changed | For how many test pictures the network's answer changes. |
| Bytes | 1 per weight, and 5 for every scale with its zero-point (a float32 and an int8). |

### Result 1: the trained layer

The run is `uv run python compare.py`. Its numbers are saved in [results/metrics.json](results/metrics.json).

Before quantization the network gets 97.12% of the test pictures right. The weights of the layer lie between -0.690 and +0.416.

| | float32 | INT8, one scale | INT8, one scale per row |
|---|---|---|---|
| Scale (the size of one step) | | 0.00434 | 0.00031 to 0.00378 |
| Weight error | 0 | 1.57% | 0.76% |
| Weight error of the worst row | | 5.90% | 0.99% |
| Weight error of the worst row in use | | 2.07% | 0.99% |
| Error of the layer's output | 0 | 0.53% | 0.27% |
| Test accuracy | 97.12% | 97.12% | 97.13% |
| Predictions changed (of 10,000) | | 2 | 1 |
| Bytes | 401,408 | 100,357 | 100,992 |

- **4 times smaller, same accuracy.** 401,408 bytes become 100,357 or 100,992. Only 2 and 1 of the 10,000 answers change. The extra 0.01% of one scale per row is a single picture. That is chance, not a gain.
- **One scale per row halves the error.** The weights are off by 1.57% with one scale and by 0.76% with one scale per row. The layer's output is off by 0.53% and by 0.27%.
- **Why half?** The whole matrix spans 1.107 (from -0.690 to +0.416). A typical row spans only 0.505, less than half of that. With one scale, such a row reaches less than half of the 256 integers. With its own scale it reaches all of them, so its steps are more than twice as fine.
- **The price** is 127 more scales and zero-points: 635 bytes, or 0.6% of the layer.

![The weight error of every row, against the size of the row](results/rows.png)

Each dot is one row. With one scale (blue), the smaller a row is, the larger its error: the dots rise towards the left. With one scale per row (orange), every row is off by 1% or less, whatever its size.

**The five dots at the far left.** Five rows are much smaller than all the others: their sizes are 0.08 to 0.10, and the next one is 0.39. With one scale they are almost 6% off. But they matter little. They belong to hidden units that never switch on: for every one of the 70,000 pictures (training and test) their output is 0. A unit that is off adds nothing to the answer, and an error in its weights changes that only if it is large enough to switch the unit on. Among the rows in use, the worst is 2.07% off with one scale.

**Does the run repeat?** Yes, on the same machine. Run several times, it gave the same numbers every time. Only the training time changed. On another machine or PyTorch version the numbers can differ a little.

**Other seeds.** In a side check with seeds 1, 2 and 3 (not part of the saved results) the picture was the same, with one difference. The weight error was 1.36% to 1.53% with one scale and 0.76% with one scale per row. With both, the accuracy stayed within 0.03 percentage points of the floating-point network. The difference: with seeds 2 and 3, one of the small rows counts as in use, because its unit switches on for a single test picture. There the worst row in use is 5.6% and 5.0% off with one scale, and the rows in use differ in size by a factor of 12 and 10 instead of 2.5.

### Result 2: rows made unequal on purpose

In this layer the rows in use differ in size by a factor of 2.5 at most. The paper speaks of more than 100. To see what happens then, the script builds networks that compute exactly the same as the trained one, but whose rows are unequal.

**How.** A hidden unit with ReLU has a handy property. Multiply everything that goes into it (its row of weights and its bias) by a positive number `c`, and divide everything that comes out of it (its column in the next layer) by `c`. The unit's output becomes `c` times larger, and the next layer undoes that. The network computes the same as before, because `max(0, c * z) = c * max(0, z)`.

Every row gets its own `c`: a random power of two between 1/N and N. Powers of two are used because multiplying a float by a power of two is exact. The script checks this: before quantization, each of these networks gives the trained network's outputs bit for bit.

The same property is known from [Nagel et al. (ICCV 2019)](https://arxiv.org/abs/1906.04721). They use it the other way round: to make the rows more equal before quantizing.

| N | Largest row ÷ smallest row | One scale: accuracy | One scale: rows rounded to 0 | One scale per row: accuracy |
|---|---|---|---|---|
| 1 (the trained network) | 2.5 | 97.12% | 0 | 97.13% |
| 2 | 9.9 | 97.11% | 0 | 97.13% |
| 4 | 38.8 | 97.11% | 0 | 97.13% |
| 8 | 155 | 97.00% | 0 | 97.13% |
| 16 | 621 | 91.84% | 15 | 97.13% |
| 32 | 2,482 | 89.84% | 38 | 97.13% |
| 64 | 6,036 | 88.13% | 47 | 97.13% |

The row sizes and the rows rounded to 0 are counted over the 123 rows in use.

![Test accuracy after INT8, against how unequal the rows are](results/unequal_rows.png)

Up to a factor of 155 the blue dots lie hidden under the orange ones, because the two accuracies are almost equal there.

- **One scale per row does not notice.** It gives 97.13% every time, with the same single changed answer. Multiplying a row by `c` multiplies its own scale by `c`, and the stored integers stay the same. A test checks this.
- **One scale still holds at a factor of 155 and is broken at 621.** At 155 the accuracy is 97.00%. At 621 it is 91.84%. Nothing in between was measured. At 6,036 it is 88.13%, and 1,094 of the 10,000 answers have changed.
- **Why it breaks.** With one scale, the ruler is made for the largest row. A row that is 10 times smaller gets about 25 of the 256 marks. A row that is more than about 255 times smaller is narrower than a single step. Then all its weights can round to 0, and its hidden unit no longer sees the picture. The fourth column counts the rows where that happened. There are none up to a factor of 155, then 15, 38 and 47.

In the side check with seeds 1, 2 and 3, one scale also began to fall at N = 16 and ended between 81% and 91% at N = 64. One scale per row did not move.

**How real is this?** The unequal rows here were made by hand, to show the effect cleanly. The trained layer does not have them, and one scale works fine there. But real networks can have them. The later whitepaper ([Krishnamoorthi, 2018](https://arxiv.org/abs/1806.08342), Table 2) quantized only the weights of trained ImageNet networks to 8 bits. For MobileNet v1 it reports an accuracy of 0.1% with one scale and zero-point per layer, 70.4% with one per channel, and 70.9% in floating point. As the main cause it names batch normalization: once folded into the weights, it multiplies every output channel by a factor of its own, much like the `c` above.

## Checks against the paper

`uv run pytest` runs 20 tests. Where possible a test compares the code with something independent: numbers worked out by hand, the paper's formula written out, or PyTorch's own quantization functions.

| What is checked | How it is checked |
|---|---|
| Equation 1 and §3.1: `r = S (q - Z)`, with `S` and `Z` from the smallest and the largest value | Five ranges worked out by hand: the example above, and four more with exact fractions (one where the zero-point has to be rounded, one with only positive values, one with only negative values, one lopsided). The code gives the same `S`, the same `Z` and the same integers. |
| §2.1: the real value 0 is stored exactly | For 300 random ranges, also ranges that do not contain 0: 0 becomes `Z` and comes back as exactly 0. |
| The quantizer undoes Equation 1 | All 256 integers are turned into real numbers and quantized again. They come back unchanged. |
| Rounding to the nearest integer | Inside the range, a value moves by at most half a step. |
| Clipping | Values outside the range, even huge ones, land on -128 or 127. They do not wrap around. |
| Equation 12 | The formula is written out as the paper prints it: clamp, count the steps from the lower end, round, go back. It gives the same result as quantize followed by dequantize (for values that are not exactly half-way between two marks). |
| Another quantizer agrees | With the same `S` and `Z`, the result equals that of PyTorch's `fake_quantize_per_tensor_affine` and `fake_quantize_per_channel_affine`. The test values keep clear of exact half-way points: there the last bit of a float decides, and PyTorch can round the other way. PyTorch's min/max observers, set to int8 with a free zero-point, pick the same `S` and `Z` from a weight matrix. |
| §3: one scale hurts rows with a small range | The two-row example above, by hand. And on a matrix whose rows differ about 100 times in size: the smallest row is more than 30% off with one scale, and every row is under 1% off with one scale per row. |
| One scale per row | It equals the quantizer applied to each row on its own. A row's own scale is never coarser than the shared one. A row of only zeros gives zeros. |
| Equations 3 and 4: the sum needs only integers | The product of the real values equals the scale of the weights times the scale of the input, times a sum of products of integers. Checked for one scale and for one scale per row. |
| compare.py: the quantized layer | Only the weights change. The bias and the original layer stay as they were. The new weights are exactly the values of the stored integers. |
| compare.py: the measurements | On a small made-up network, the numbers that `measure()` returns are computed a second time in the test, with PyTorch's own quantizer for the weights. The row sizes, the list of rows in use and the accuracy before INT8 are worked out in `main()` and have no test. |
| compare.py: the networks with unequal rows | Their outputs equal the original's bit for bit. Every row is multiplied by one power of two between 1/64 and 64. With one scale per row the stored integers do not change. |

## What is left out (on purpose)

| Left out | Why |
|---|---|
| Integer-only inference: the fixed-point multiplier (§2.2), the fast handling of zero-points (§2.3), whole layers in one operation (§2.4), the ARM NEON code (Appendix B) | That is the engine that runs a quantized network. The task here is the quantizer. A test checks the one fact the engine rests on: the big sum needs only integers. |
| Quantizing the layer's input, its output and its bias (§2.4) | Only the weights are compared. Everything else stays floating point, so no other rounding mixes into the numbers. |
| Training with simulated quantization (§3) and learning the ranges of the activations (§3.1) | The paper's cure for accuracy that is lost by quantizing after training. Here almost nothing is lost. |
| Batch-norm folding (§3.2) | The network has no batch normalization. |
| Weights from -127 to 127 only (§3.1, Appendix B) | The paper's own weights never take the value -128. That makes a speed trick possible on ARM processors. This code uses all 256 integers, which is simpler. |
| uint8 | The paper writes its layers with uint8 (0 to 255) and notes that int8 is the same with shifted zero-points (§2.4). |
| A zero-point fixed at 0 | Today's [TensorFlow Lite 8-bit format](https://www.tensorflow.org/lite/performance/quantization_spec) stores weights that way, from -127 to 127, with one scale per output channel for convolutions. Here the paper's general scheme with a free zero-point is implemented. |
| Fewer than 8 bits | INT8 only. |
| Real networks and data: convolutions, MobileNets, ImageNet, COCO | Out of reach on a laptop. For those, the numbers of the paper and of the whitepaper are quoted above. |

## Conclusion

**What this project shows**

1. **The quantizer is small.** Scale, round, shift, clip: three lines. Choosing `S` and `Z` takes a few more. It gives the same integers as PyTorch's own quantizer and as numbers worked out by hand.
2. **INT8 costs this layer almost nothing.** It gets 4 times smaller, its weights are off by 0.8% to 1.6%, and the network's accuracy stays at 97.1%: 2 answers of 10,000 change with one scale, and 1 with one scale per row.
3. **One scale per row is the more precise one.** A row's own scale is never coarser than the shared one. Here it halves the weight error (1.57% to 0.76%) and the error of the layer's output (0.53% to 0.27%), for 0.6% more bytes. On this layer that does not show in the accuracy, because one scale is already good enough.
4. **One scale depends on the rows being of similar size. One scale per row does not.** When the rows in use are more than a few hundred times apart, one scale rounds the small rows to 0 and the accuracy falls from 97.1% to as low as 88.1%. One scale per row stores the very same integers as before and keeps 97.13%.

**What it does not show**

Speed, because nothing here runs on integers alone. Real networks, where unequal rows come from training and from batch normalization and not from a script. And the paper's own cure, training with simulated quantization. The unequal rows of Result 2 were made by hand: they show what can happen, not how often it happens.

**The idea to take away**

A scale is a ruler. One ruler for the whole matrix has to be long enough for the largest weight, and then it is too coarse for the small rows. Giving every row its own ruler costs two small numbers per row: a scale and a zero-point, 5 bytes.
