"""Checks that quantizer.py does what the paper says, and that compare.py measures what it claims.

    uv run pytest

Where possible a test compares against something independent: numbers worked out by hand,
the paper's formula written out, or PyTorch's own quantization functions.
"""
import torch
from torch.ao.quantization.observer import MinMaxObserver, PerChannelMinMaxObserver

from compare import Net, measure, quantized_layer, with_unequal_rows
from quantizer import Q_MAX, Q_MIN, choose_qparams, dequantize, quantize, weight_qparams


def unequal_matrix(rows: int = 8, columns: int = 30) -> torch.Tensor:
    """A weight matrix whose rows differ in size by a factor of 100, and are not centred on 0."""
    torch.manual_seed(0)
    return (torch.randn(rows, columns) + 0.3) * torch.logspace(-2, 0, rows)[:, None]


def away_from_ties(scale: torch.Tensor, columns: int = 400) -> torch.Tensor:
    """Real values that are a whole number of steps plus at most 0.4 of a step.

    Exactly half-way between two integers, the last bit of a float decides the rounding, and PyTorch's
    own functions (which multiply by 1 / scale) may then round the other way.  These values stay clear
    of that.  Some of them lie outside the int8 range, so clipping is exercised too.
    """
    steps = torch.randint(-300, 301, (scale.numel(), columns)) + (torch.rand(scale.numel(), columns) * 0.8 - 0.4)
    return scale.reshape(-1, 1) * steps


# ---------------------------------------------------------------- the quantizer (Sections 2.1 and 3)
def test_example_worked_out_by_hand():
    """The range -1 .. 2:  S = 3 / 255 = 1 / 85, and -1 must land on -128, so Z = -128 + 85 = -43."""
    scale, zero_point = choose_qparams(torch.tensor(-1.0), torch.tensor(2.0))
    assert torch.isclose(scale, torch.tensor(1 / 85)) and scale.dtype == torch.float32
    assert zero_point == -43 and zero_point.dtype == torch.int8

    r = torch.tensor([-1.0, 0.0, 0.25, 1.0, 2.0, 5.0])
    q = quantize(r, scale, zero_point)
    # r / S = -85, 0, 21.25, 85, 170, 425.  Round: 21.25 -> 21.  Add Z = -43.  Clip: 382 -> 127.
    assert q.tolist() == [-128, -43, -22, 42, 127, 127] and q.dtype == torch.int8
    # back: S (q - Z) = (q + 43) / 85
    assert torch.allclose(dequantize(q, scale, zero_point), torch.tensor([-1.0, 0.0, 21 / 85, 1.0, 2.0, 2.0]))


def test_four_more_ranges_worked_out_with_exact_fractions():
    """S, Z and q for four other ranges, worked out from the paper's rule with exact fractions.

    Each case: the range, its S, its Z, and some values r with the integer they must become.
    """
    cases = [
        # -0.6 is 95.625 steps below 0: not a whole number, so the zero-point is rounded (-128 + 96 = -32)
        ((-0.6, 1.0), 8 / 1275, -32, {-0.6: -128, -0.3: -80, -0.005: -33, 0.0: -32, 0.25: 8, 0.71: 81, 1.0: 127, 42.0: 127}),
        # all positive: the range is stretched down to 0, and 0 sits at -128
        ((0.2, 1.5), 1 / 170, -128, {0.0: -128, 0.2: -94, 0.7: -9, 1.234: 82, 1.5: 127, -2.0: -128}),
        # all negative: the range is stretched up to 0, and 0 sits at 127
        ((-2.7, -0.4), 9 / 850, 127, {0.0: 127, -2.7: -128, -1.25: 9, -0.4: 89, -0.15: 113, 4.0: 127}),
        # lopsided: almost the whole range is positive
        ((-0.01, 4.0), 401 / 25500, -127, {-0.01: -128, 0.0: -127, 0.02: -126, 1.0: -63, 2.5: 32, 4.0: 127}),
    ]
    for (r_min, r_max), want_scale, want_zero_point, points in cases:
        scale, zero_point = choose_qparams(torch.tensor(r_min), torch.tensor(r_max))
        assert torch.isclose(scale, torch.tensor(want_scale), rtol=1e-6) and zero_point == want_zero_point
        assert quantize(torch.tensor(list(points)), scale, zero_point).tolist() == list(points.values())


def test_zero_gets_an_integer_of_its_own():
    """Section 2.1: the real value 0 must be exactly representable.  Also for ranges that do not contain 0."""
    torch.manual_seed(0)
    low, width = torch.randn(300) * 3, torch.rand(300) * 5 + 1e-3     # 300 ranges: mixed, all positive, all negative
    scale, zero_point = choose_qparams(low, low + width)
    assert (scale > 0).all()
    zero = quantize(torch.zeros(300), scale, zero_point)
    assert torch.equal(zero, zero_point)
    assert torch.equal(dequantize(zero, scale, zero_point), torch.zeros(300))


def test_integers_survive_a_round_trip():
    """Equation (1) and the quantizer are each other's inverse on the integers."""
    q = torch.arange(Q_MIN, Q_MAX + 1, dtype=torch.int8)
    for scale, zero_point in [(0.02, 0), (1 / 85, -43), (3.7, 127), (1e-4, -128)]:
        scale, zero_point = torch.tensor(scale), torch.tensor(zero_point, dtype=torch.int8)
        assert torch.equal(quantize(dequantize(q, scale, zero_point), scale, zero_point), q)


def test_rounding_error_is_at_most_half_a_step():
    """Inside the range, rounding moves a value by at most S / 2."""
    torch.manual_seed(0)
    low, width = torch.randn(200, 1) * 3, torch.rand(200, 1) * 5 + 1e-3
    r = low + width * torch.rand(200, 50)                             # 50 values inside each of 200 ranges
    scale, zero_point = choose_qparams(low, low + width)
    error = (dequantize(quantize(r, scale, zero_point), scale, zero_point) - r).abs()
    assert (error <= 0.5001 * scale).all()
    assert (error > 0.4 * scale).any()                                # and the bound is nearly reached


def test_clipping_lands_on_the_ends_of_the_range():
    """Values outside the range become -128 or 127.  They must not wrap around, as a careless cast would."""
    scale, zero_point = choose_qparams(torch.tensor(-1.0), torch.tensor(2.0))
    q = quantize(torch.tensor([-1e30, -50.0, -1.01, 2.01, 50.0, 1e30]), scale, zero_point)
    assert q.tolist() == [-128, -128, -128, 127, 127, 127]
    assert torch.allclose(dequantize(q, scale, zero_point), torch.tensor([-1.0, -1.0, -1.0, 2.0, 2.0, 2.0]))


def test_equation_12_written_out():
    """Equation (12): clamp to [a, b], count the steps from a, round, and go back.

    [a, b] is the range after the nudge of Section 3.1, i.e. the real values of -128 and 127.
    """
    torch.manual_seed(0)
    scale, zero_point = choose_qparams(torch.tensor(-0.731), torch.tensor(0.412))
    r = away_from_ties(scale).flatten()
    a, b, n = scale * (Q_MIN - zero_point.float()), scale * (Q_MAX - zero_point.float()), 256
    s = (b - a) / (n - 1)
    equation_12 = torch.round((r.clamp(a, b) - a) / s) * s + a
    ours = dequantize(quantize(r, scale, zero_point), scale, zero_point)
    assert torch.allclose(ours, equation_12, rtol=0, atol=1e-6)
    assert (r < a).any() and (r > b).any()                            # the clamp was exercised


def test_same_as_pytorch_with_one_scale():
    """PyTorch has its own quantizer: fake_quantize does quantize + dequantize in one go.

    Given the same S and Z, both must land on the same step.  A result that is one integer off would
    differ by a whole step S, far more than the tolerance.
    """
    torch.manual_seed(0)
    scale, zero_point = torch.tensor(0.0123), torch.tensor(-17, dtype=torch.int8)
    r = away_from_ties(scale).flatten()
    ours = dequantize(quantize(r, scale, zero_point), scale, zero_point)
    theirs = torch.fake_quantize_per_tensor_affine(r, scale.item(), zero_point.item(), Q_MIN, Q_MAX)
    assert torch.allclose(ours, theirs, rtol=1e-6, atol=0)
    assert (r < ours.min()).any() and (r > ours.max()).any()          # some values were clipped


def test_same_as_pytorch_with_one_scale_per_row():
    torch.manual_seed(0)
    scale, zero_point = weight_qparams(unequal_matrix(), per_channel=True)
    r = away_from_ties(scale)
    ours = dequantize(quantize(r, scale, zero_point), scale, zero_point)
    theirs = torch.fake_quantize_per_channel_affine(r, scale.flatten(), zero_point.flatten().int(), 0, Q_MIN, Q_MAX)
    assert torch.allclose(ours, theirs, rtol=1e-6, atol=0)


def test_same_scale_and_zero_point_as_pytorch_observers():
    """PyTorch's observers pick S and Z from the smallest and largest value too."""
    weight = unequal_matrix()
    for per_channel, observer in [
        (False, MinMaxObserver(dtype=torch.qint8, qscheme=torch.per_tensor_affine)),
        (True, PerChannelMinMaxObserver(ch_axis=0, dtype=torch.qint8, qscheme=torch.per_channel_affine)),
    ]:
        observer(weight)
        their_scale, their_zero_point = observer.calculate_qparams()
        scale, zero_point = weight_qparams(weight, per_channel)
        assert torch.allclose(scale.flatten(), their_scale.flatten(), rtol=1e-6, atol=0)
        assert torch.equal(zero_point.flatten().long(), their_zero_point.flatten().long())


# ---------------------------------------------------------------- one scale, or one scale per row
def test_small_row_next_to_a_large_row():
    """The example of the README: the small row is the large row divided by 100."""
    weight = torch.tensor([[0.012, -0.018, 0.0045],
                           [1.200, -1.800, 0.4500]])
    # One scale: the range -1.8 .. 1.2 gives S = 3 / 255 = 1 / 85 and Z = -128 + 153 = 25.
    scale, zero_point = weight_qparams(weight, per_channel=False)
    q = quantize(weight, scale, zero_point)
    assert q.tolist() == [[26, 23, 25], [127, -128, 63]]              # the small row: 1.02, -1.53, 0.38 steps
    assert torch.allclose(dequantize(q, scale, zero_point),
                          torch.tensor([[1 / 85, -2 / 85, 0.0], [1.2, -1.8, 38 / 85]]), atol=1e-6)
    # One scale per row: the small row gets a step 100 times finer, and then the very same integers.
    scale, zero_point = weight_qparams(weight, per_channel=True)
    q = quantize(weight, scale, zero_point)
    assert q.tolist() == [[127, -128, 63], [127, -128, 63]]
    assert torch.allclose(dequantize(q, scale, zero_point),
                          torch.tensor([[0.012, -0.018, 0.38 / 85], [1.2, -1.8, 38 / 85]]), atol=1e-6)


def test_one_scale_per_row_is_the_quantizer_applied_to_each_row():
    weight = unequal_matrix()
    scale, zero_point = weight_qparams(weight, per_channel=True)
    assert scale.shape == zero_point.shape == (8, 1)
    q = quantize(weight, scale, zero_point)
    for i, row in enumerate(weight):
        row_scale, row_zero_point = weight_qparams(row[None], per_channel=False)      # the row as its own matrix
        assert scale[i, 0] == row_scale and zero_point[i, 0] == row_zero_point
        assert torch.equal(q[i], quantize(row, row_scale, row_zero_point))


def test_a_row_never_gets_a_coarser_scale_of_its_own():
    """A row's range lies inside the matrix's range, so its own step is at most the shared step."""
    weight = unequal_matrix()
    shared, _ = weight_qparams(weight, per_channel=False)
    own, _ = weight_qparams(weight, per_channel=True)
    assert shared.shape == () and (own <= shared).all()
    assert own.min() < shared / 50                                    # the small rows get a much finer step


def test_one_scale_hurts_the_small_rows():
    """The paper's failure mode (Section 3): with one scale, rows with a small range get a large relative error."""
    weight = unequal_matrix()
    error = {}
    for per_channel in (False, True):
        scale, zero_point = weight_qparams(weight, per_channel)
        back = dequantize(quantize(weight, scale, zero_point), scale, zero_point)
        error[per_channel] = (back - weight).norm(dim=1) / weight.norm(dim=1)
    assert error[False][0] > 0.3                # the smallest row (100 times smaller than the largest) is ruined
    assert error[True].max() < 0.01             # with its own scale every row is within 1%
    assert torch.isclose(error[False][-1], error[True][-1], rtol=0.5)     # the largest row hardly cares


def test_a_row_of_zeros():
    weight = unequal_matrix()
    weight[3] = 0.0
    scale, zero_point = weight_qparams(weight, per_channel=True)
    assert (scale > 0).all()                                          # S stays positive, also for the row of zeros
    back = dequantize(quantize(weight, scale, zero_point), scale, zero_point)
    assert torch.isfinite(back).all() and torch.equal(back[3], torch.zeros(30))
    assert (back[4] != 0).any()                                       # its neighbours are quantized as usual


def test_the_big_sum_needs_only_integers():
    """Equations (3) and (4): the matrix product of the real values is S_w S_x times a sum of
    products of integers.  A scale per ROW can be taken out of that sum too, because row i of the
    result only uses row i of the weights.  (A scale per column could not.)
    """
    weight = unequal_matrix()
    torch.manual_seed(1)
    x = torch.rand(30, 5)                                             # five inputs, like pixels between 0 and 1
    x_scale, x_zero_point = choose_qparams(x.min(), x.max())
    q_x = quantize(x, x_scale, x_zero_point)
    for per_channel in (False, True):
        scale, zero_point = weight_qparams(weight, per_channel)
        q_w = quantize(weight, scale, zero_point)
        integer_sum = (q_w.int() - zero_point.int()) @ (q_x.int() - x_zero_point.int())      # int32 only
        assert integer_sum.dtype == torch.int32
        real = scale.double() * x_scale.double() * integer_sum                # one multiplication per output
        expected = dequantize(q_w, scale, zero_point).double() @ dequantize(q_x, x_scale, x_zero_point).double()
        assert torch.allclose(real, expected, rtol=1e-5, atol=1e-7)


# ---------------------------------------------------------------- applying it to a layer (compare.py)
def untrained_model() -> Net:
    """The network of compare.py with random weights (no training is needed to check the arithmetic).

    Three rows are special: rows 0 and 1 are 1000 times smaller than the rest, and row 2 has one huge weight.
    """
    torch.manual_seed(0)
    model = Net()
    with torch.no_grad():
        model.hidden.weight[:2] *= 0.001
        model.hidden.weight[2, 0] = 1.0
    return model


def test_quantized_layer_changes_only_the_weights():
    layer = untrained_model().hidden
    before = layer.weight.detach().clone()
    for per_channel in (False, True):
        new_layer, q, scale = quantized_layer(layer, per_channel)
        assert q.dtype == torch.int8 and q.shape == layer.weight.shape
        assert torch.equal(layer.weight, before)                      # the original layer is untouched
        assert torch.equal(new_layer.bias, layer.bias)
        assert not torch.equal(new_layer.weight, layer.weight)
        _, zero_point = weight_qparams(before, per_channel)
        assert torch.equal(new_layer.weight, dequantize(q, scale, zero_point))
        # at most 256 different values in the matrix (one scale), or in every row (one scale per row)
        groups = new_layer.weight if per_channel else new_layer.weight.reshape(1, -1)
        assert all(len(group.unique()) <= 256 for group in groups)


def test_measure_agrees_with_pytorch_fake_quantization():
    """Recompute every number that measure() reports, with PyTorch's own quantizer for the weights."""
    model = untrained_model()
    with torch.no_grad():
        model.hidden.weight[3] *= 0.001                               # a third small row, and this one is in use
    torch.manual_seed(1)
    x, y = torch.rand(300, 784), torch.randint(0, 10, (300,))
    in_use = torch.ones(128, dtype=torch.bool)
    in_use[0] = in_use[2] = False                                     # pretend that units 0 and 2 never switch on
    weight, bias = model.hidden.weight.detach(), model.hidden.bias.detach()
    got = {}
    for per_channel in (False, True):
        got[per_channel], row_error = measure(model, per_channel, x, y, in_use)

        scale, zero_point = weight_qparams(weight, per_channel)
        if per_channel:
            theirs = torch.fake_quantize_per_channel_affine(weight, scale.flatten(), zero_point.flatten().int(),
                                                            0, Q_MIN, Q_MAX)
        else:
            theirs = torch.fake_quantize_per_tensor_affine(weight, scale.item(), zero_point.item(), Q_MIN, Q_MAX)
        their_row_error = (theirs - weight).norm(dim=1) / weight.norm(dim=1)
        with torch.no_grad():
            out, q_out = x @ weight.T + bias, x @ theirs.T + bias
            pred, q_pred = model(x).argmax(dim=1), model.out(q_out.relu()).argmax(dim=1)
        want = {
            "smallest_scale": scale.min(),
            "largest_scale": scale.max(),
            "weight_error": (theirs - weight).norm() / weight.norm(),
            "worst_row_error": their_row_error.max(),
            "worst_row_error_in_use": their_row_error[in_use].max(),
            "rows_in_use_rounded_to_zero": (theirs == 0).all(dim=1)[in_use].sum(),
            "output_error": (q_out - out).norm() / out.norm(),
            "accuracy": (q_pred == y).float().mean(),
            "predictions_changed": (q_pred != pred).sum(),
            "bytes": 128 * 784 + (5 * 128 if per_channel else 5),
        }
        assert set(got[per_channel]) == set(want)
        for name, value in want.items():
            assert abs(got[per_channel][name] - float(value)) <= 1e-4 * abs(float(value)), name
        assert torch.allclose(torch.tensor(row_error), their_row_error, rtol=1e-4)

    # The example is built so that each of these numbers can only be right if the code is:
    one, per_row = got[False], got[True]
    assert one["rows_in_use_rounded_to_zero"] == 2          # rows 0, 1 and 3 are lost, but row 0 is not in use
    assert per_row["rows_in_use_rounded_to_zero"] == 0
    assert per_row["worst_row_error"] > 3 * per_row["worst_row_error_in_use"]     # the worst row (2) is not in use
    assert one["predictions_changed"] > 0 and per_row["weight_error"] < one["weight_error"]


def test_unequal_rows_network_computes_exactly_the_same():
    model = untrained_model()
    torch.manual_seed(1)
    x = torch.rand(200, 784)
    other = with_unequal_rows(model, k_max=6)
    with torch.no_grad():
        assert torch.equal(other(x), model(x))                        # not just close: the same bits

    ratio = (other.hidden.weight / model.hidden.weight).detach()      # every row was multiplied by one power of two
    assert all(len(row.unique()) == 1 for row in ratio)
    assert ratio.min() == 1 / 64 and ratio.max() == 64 and torch.equal(torch.log2(ratio).round(), torch.log2(ratio))
    assert torch.equal(with_unequal_rows(model, k_max=0).hidden.weight, model.hidden.weight)


def test_one_scale_per_row_does_not_notice_unequal_rows():
    """Multiplying a row by a power of two multiplies its scale by the same number: the integers stay the same."""
    model = untrained_model()
    other = with_unequal_rows(model, k_max=6)
    integers = {}
    for per_channel in (False, True):
        integers[per_channel] = [quantized_layer(m.hidden, per_channel)[1] for m in (model, other)]
    assert torch.equal(*integers[True])
    assert not torch.equal(*integers[False])
