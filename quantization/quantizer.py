"""An INT8 quantizer, following "Quantization and Training of Neural Networks for Efficient
Integer-Arithmetic-Only Inference" (Jacob et al., 2017).

Quantizing means storing real numbers (float32) as small whole numbers (int8: -128 .. 127).
The paper links the two with Equation (1):

    r = S * (q - Z)

    r   the real value, for example a weight of 0.137
    q   the integer that is stored
    S   the scale: how much one integer step is worth (a positive real number)
    Z   the zero-point: the integer that stands for the real value 0

Read it from top to bottom:

    choose_qparams    pick S and Z for a range of real values            Sections 2.1 and 3.1
    quantize          real -> int8: scale, round, shift, clip            Equation (12): quantize, then dequantize
    dequantize        int8 -> real                                       Equation (1)
    weight_qparams    one S and Z for a whole weight matrix, or one per output channel
"""
from __future__ import annotations

import torch

Q_MIN, Q_MAX = -128, 127          # the integers an int8 can hold


def choose_qparams(r_min: torch.Tensor, r_max: torch.Tensor):
    """Pick the scale S and the zero-point Z that spread the real range [r_min, r_max] over all 256 integers.

    r_min and r_max are tensors: one number each for a single scale, or one number per channel.
    Returns (scale, zero_point) with the shape of r_min: the scale as float32, the zero-point as int8.
    """
    # The real value 0 must get an integer of its own (Section 2.1), so the range has to contain 0.
    r_min = r_min.clamp(max=0.0)
    r_max = r_max.clamp(min=0.0)
    scale = ((r_max - r_min) / (Q_MAX - Q_MIN)).float()              # Equation (12): s = (b - a) / (n - 1), n = 256
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)   # S must be positive; only zeros to store: S = 1
    # r_min should land on Q_MIN:  r_min = S (Q_MIN - Z)  gives  Z = Q_MIN - r_min / S.  Z must be a whole
    # number, so it is rounded.  That moves the range by at most half a step (the "nudge" of Section 3.1).
    zero_point = Q_MIN - torch.round(r_min / scale)
    return scale, zero_point.to(torch.int8)


def quantize(r: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor) -> torch.Tensor:
    """Real numbers -> int8.  The four steps: scale, round, shift by the zero-point, clip."""
    q = torch.round(r / scale) + zero_point       # count the steps in r, round to a whole number, shift so 0.0 -> Z
    q = q.clamp(Q_MIN, Q_MAX)                     # clip: what lies outside the range lands on its end
    return q.to(torch.int8)


def dequantize(q: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor) -> torch.Tensor:
    """int8 -> real numbers.  Equation (1): r = S (q - Z)."""
    # Go to float before subtracting: q - Z can be as large as 127 - (-128) = 255, which does not fit in int8.
    return scale * (q.float() - zero_point)


def weight_qparams(weight: torch.Tensor, per_channel: bool):
    """S and Z for the weight matrix of a linear layer, from its smallest and its largest weight (Section 3.1).

    weight is [out_features, in_features]: row i holds the weights of output channel i.

    per_channel=False   one S and Z for the whole matrix.  This is the paper's scheme.
    per_channel=True    one S and Z for each row, shaped [out_features, 1] so that they line up with the rows.
    """
    if per_channel:
        return choose_qparams(weight.amin(dim=1, keepdim=True), weight.amax(dim=1, keepdim=True))
    return choose_qparams(weight.min(), weight.max())
