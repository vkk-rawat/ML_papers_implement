"""Checks that transformer.py does what the paper says.

    uv run pytest

Where possible a test compares against something independent: the formula written out
by hand, PyTorch's own attention modules, or a number printed in the paper.
"""
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer import (BASE, BIG, DecoderLayer, EncoderLayer, MultiHeadAttention, PositionalEncoding, Transformer,
                         count_parameters, label_smoothed_loss, noam_lr, scaled_dot_product_attention)


def tiny_model(**kwargs) -> Transformer:
    torch.manual_seed(0)
    return Transformer(20, 20, d_model=32, num_heads=4, num_layers=2, d_ff=64, dropout=0.0, **kwargs).eval()


def copy_attention(ours: MultiHeadAttention, reference: nn.MultiheadAttention) -> None:
    """Give PyTorch's attention module our weights (and no biases: the paper's formula has none)."""
    with torch.no_grad():
        reference.in_proj_weight.copy_(torch.cat([ours.w_q.weight, ours.w_k.weight, ours.w_v.weight]))
        reference.out_proj.weight.copy_(ours.w_o.weight)
        if reference.in_proj_bias is not None:
            reference.in_proj_bias.zero_()
            reference.out_proj.bias.zero_()


def give_same_weights(ours, reference) -> None:
    """Copy the weights of our encoder or decoder layer into PyTorch's layer.

    Every LayerNorm first gets its own random weights.  Fresh LayerNorms are all alike, so
    without this a layer that used the wrong one would go unnoticed.
    """
    copy_attention(ours.self_attn, reference.self_attn)
    if hasattr(ours, "cross_attn"):
        copy_attention(ours.cross_attn, reference.multihead_attn)
    reference.linear1.load_state_dict(ours.ff[0].state_dict())
    reference.linear2.load_state_dict(ours.ff[2].state_dict())
    for name in ("norm1", "norm2", "norm3"):
        if hasattr(ours, name):
            norm = getattr(ours, name)
            nn.init.normal_(norm.weight, 1.0, 0.3)
            nn.init.normal_(norm.bias, 0.0, 0.3)
            getattr(reference, name).load_state_dict(norm.state_dict())


def padding(batch: int, length: int) -> torch.Tensor:
    """A [batch, length] mask, True = real token.  The ends of sequences 0 and 2 are padding."""
    keep = torch.ones(batch, length, dtype=torch.bool)
    keep[0, 5:] = keep[2, 3:] = False
    return keep


# ---------------------------------------------------------------- attention (Section 3.2)
def test_attention_is_equation_1():
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 5, 8), torch.randn(2, 7, 8), torch.randn(2, 7, 6)
    mask = torch.rand(2, 5, 7) > 0.3
    mask[..., 0] = True                                    # every query may look at something
    out, weights = scaled_dot_product_attention(q, k, v, mask)

    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, attn_mask=mask), atol=1e-6)
    assert torch.allclose(weights.sum(-1), torch.ones(2, 5), atol=1e-6)   # the weights of a query sum to 1
    assert (weights[~mask] == 0).all()                                    # masked positions get nothing


def test_attention_scales_by_sqrt_dk():
    """Without a mask and with one key the output is the value; with two keys the scaling matters."""
    q = torch.tensor([[[2.0, 0.0, 0.0, 0.0]]])                 # d_k = 4, so scores are divided by 2
    k = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]])
    v = torch.tensor([[[1.0], [0.0]]])
    out, weights = scaled_dot_product_attention(q, k, v)
    expected = math.exp(1.0) / (math.exp(1.0) + 1.0)           # softmax([2 / sqrt(4), 0]) = softmax([1, 0])
    assert weights[0, 0, 0].item() == pytest.approx(expected, abs=1e-6)
    assert out.item() == pytest.approx(expected, abs=1e-6)


def test_multi_head_attention_matches_pytorch():
    torch.manual_seed(0)
    d, h = 16, 4
    ours = MultiHeadAttention(d, h)
    reference = nn.MultiheadAttention(d, h, bias=False, batch_first=True)
    copy_attention(ours, reference)
    x, memory = torch.randn(3, 5, d), torch.randn(3, 7, d)
    keep = padding(3, 7)                                       # some keys are padding

    out = ours(x, memory, memory, keep[:, None, None, :])
    ref_out, ref_weights = reference(x, memory, memory, key_padding_mask=~keep, average_attn_weights=False)
    assert torch.allclose(out, ref_out, atol=1e-5)
    assert torch.allclose(ours.last_weights, ref_weights, atol=1e-6)
    assert ours.last_weights.shape == (3, h, 5, 7)


# ------------------------------------------------------------------ layers (Section 3.1)
def test_encoder_layer_matches_pytorch():
    """PyTorch's own encoder layer follows the paper (norm after the residual), so the two must agree."""
    torch.manual_seed(0)
    d, h, d_ff = 16, 4, 32
    ours = EncoderLayer(d, h, d_ff, dropout=0.0)
    reference = nn.TransformerEncoderLayer(d, h, d_ff, dropout=0.0, batch_first=True)
    give_same_weights(ours, reference)
    x, keep = torch.randn(3, 7, d), padding(3, 7)

    out = ours(x, keep[:, None, None, :])
    assert torch.allclose(out, reference(x, src_key_padding_mask=~keep), atol=1e-5)


def test_decoder_layer_matches_pytorch():
    """Masked self-attention, then attention over the encoder output, then the feed-forward network."""
    torch.manual_seed(0)
    d, h, d_ff = 16, 4, 32
    ours = DecoderLayer(d, h, d_ff, dropout=0.0)
    reference = nn.TransformerDecoderLayer(d, h, d_ff, dropout=0.0, batch_first=True)
    give_same_weights(ours, reference)
    x, memory, keep = torch.randn(3, 5, d), torch.randn(3, 7, d), padding(3, 7)
    no_peek = torch.tril(torch.ones(5, 5, dtype=torch.bool))   # position i sees positions <= i

    out = ours(x, memory, keep[:, None, None, :], no_peek)
    # PyTorch's masks say the opposite of ours: True = may NOT look.
    ref_out = reference(x, memory, tgt_mask=~no_peek, memory_key_padding_mask=~keep)
    assert torch.allclose(out, ref_out, atol=1e-5)


# ------------------------------------------------------- positional encoding (Section 3.5)
def test_positional_encoding_follows_the_formula():
    d = 16
    pe = PositionalEncoding(d, max_len=50).pe
    for pos in (0, 1, 7, 49):
        for i in (0, 3, 7):
            angle = pos / 10000 ** (2 * i / d)
            assert pe[pos, 2 * i].item() == pytest.approx(math.sin(angle), abs=1e-5)
            assert pe[pos, 2 * i + 1].item() == pytest.approx(math.cos(angle), abs=1e-5)


def test_shifting_a_position_is_a_linear_map():
    """Section 3.5: for a fixed offset k, PE(pos + k) is a linear function of PE(pos)."""
    d, k = 16, 5
    pe = PositionalEncoding(d, max_len=100).pe
    rotation = torch.zeros(d, d)
    for j in range(d // 2):                                    # one 2x2 rotation per frequency
        angle = k / 10000 ** (2 * j / d)
        c, s = math.cos(angle), math.sin(angle)
        rotation[2 * j, 2 * j], rotation[2 * j, 2 * j + 1] = c, s
        rotation[2 * j + 1, 2 * j], rotation[2 * j + 1, 2 * j + 1] = -s, c
    assert torch.allclose(pe[:-k] @ rotation.T, pe[k:], atol=1e-4)    # the same matrix for every pos


def test_both_stacks_get_scaled_embedding_plus_position():
    """Sections 3.4 and 3.5: what enters the first layer of each stack is  embedding * sqrt(d_model) + PE."""
    model = tiny_model()                                       # d_model = 32, no dropout
    seen = {}
    model.encoder[0].register_forward_pre_hook(lambda module, args: seen.update(encoder=args[0]))
    model.decoder[0].register_forward_pre_hook(lambda module, args: seen.update(decoder=args[0]))
    src, tgt = torch.randint(3, 20, (2, 6)), torch.randint(3, 20, (2, 8))
    model(src, tgt)
    assert torch.allclose(seen["encoder"], model.src_embed(src) * math.sqrt(32) + model.pos.pe[:6], atol=1e-6)
    assert torch.allclose(seen["decoder"], model.tgt_embed(tgt) * math.sqrt(32) + model.pos.pe[:8], atol=1e-6)


def test_every_layer_of_both_stacks_is_used():
    """Section 3.1: each stack runs all of its N layers, in order."""
    model = tiny_model()                                       # 2 encoder layers and 2 decoder layers
    layers = [*model.encoder, *model.decoder]
    used = []
    for layer in layers:
        layer.register_forward_hook(lambda module, args, output: used.append(module))
    model(torch.randint(3, 20, (2, 6)), torch.randint(3, 20, (2, 8)))
    assert len(used) == 4 and all(a is b for a, b in zip(used, layers))


# ------------------------------------------------------------------- the model (Figure 1)
def test_output_shape():
    model = tiny_model()
    logits = model(torch.randint(3, 20, (2, 6)), torch.randint(3, 20, (2, 8)))
    assert logits.shape == (2, 8, 20)


def test_decoder_cannot_see_the_future():
    """Section 3.2.3: the prediction at position i depends only on positions <= i."""
    model = tiny_model()
    src, tgt = torch.randint(3, 20, (2, 6)), torch.randint(3, 20, (2, 8))
    changed = tgt.clone()
    changed[:, 5:] = (tgt[:, 5:] - 3 + 1) % 17 + 3             # different tokens at positions 5, 6, 7
    before, after = model(src, tgt), model(src, changed)
    assert torch.allclose(before[:, :5], after[:, :5], atol=1e-6)
    assert not torch.allclose(before[:, 5:], after[:, 5:], atol=1e-3)


@pytest.mark.parametrize("pad_id", [0, 5])
def test_source_padding_changes_nothing(pad_id):
    model = tiny_model(pad_id=pad_id)
    src, tgt = torch.randint(6, 20, (2, 6)), torch.randint(6, 20, (2, 5))
    padded = torch.cat([src, torch.full((2, 4), pad_id)], dim=1)             # 4 PAD tokens at the end
    assert torch.allclose(model(src, tgt), model(padded, tgt), atol=1e-5)


def test_weights_are_shared():
    """Section 3.4: one matrix for both embeddings and the pre-softmax linear layer."""
    model = tiny_model()
    assert model.src_embed.weight is model.tgt_embed.weight is model.generator.weight
    separate = Transformer(20, 30, d_model=32, num_heads=4, num_layers=1, d_ff=64, share_embeddings=False)
    assert separate.src_embed.weight is not separate.tgt_embed.weight
    assert separate.tgt_embed.weight is separate.generator.weight
    with pytest.raises(ValueError):
        Transformer(20, 30, d_model=32, num_heads=4, num_layers=1, d_ff=64)


@pytest.mark.parametrize("config, paper_millions, our_millions", [(BASE, 65, 63.0), (BIG, 213, 214.2)])
def test_parameter_count_matches_table_3(config, paper_millions, our_millions):
    """The paper's English-German models use a shared vocabulary of about 37,000 tokens (Section 5.1)."""
    # The "meta" device gives tensors a shape but no memory, so even the 213M model costs nothing here.
    with torch.device("meta"):
        model = Transformer(37000, 37000, **config)
    millions = count_parameters(model) / 1e6
    assert millions == pytest.approx(our_millions, abs=0.05)             # what this code has
    assert abs(millions - paper_millions) / paper_millions < 0.05        # within 5% of the paper's number


def test_greedy_decode_turns_dropout_off_and_restores_the_mode():
    torch.manual_seed(0)
    model = Transformer(20, 20, d_model=32, num_heads=4, num_layers=2, d_ff=64, dropout=0.5)   # in training mode
    src = torch.randint(3, 20, (16, 6))
    out = model.greedy_decode(src, bos_id=1, eos_id=2, max_len=9)
    assert out.shape[0] == 16 and 1 <= out.shape[1] <= 9
    assert model.training                                      # the mode is restored afterwards
    model.eval()
    assert torch.equal(out, model.greedy_decode(src, bos_id=1, eos_id=2, max_len=9))   # so dropout was off


def test_greedy_decode_agrees_with_the_forward_pass():
    """Writing token by token picks what the forward pass (tested above) rates highest, also with padding."""
    model = tiny_model()
    src = torch.randint(3, 20, (32, 6))
    src[:16, 4:] = 0                                           # half of the batch ends in padding
    out = model.greedy_decode(src, bos_id=1, eos_id=2, max_len=9)
    shifted = torch.cat([torch.full((32, 1), 1), out[:, :-1]], dim=1)     # BOS, then the output moved one place right
    logits = model(src, shifted)
    chosen = logits.gather(-1, out.unsqueeze(-1)).squeeze(-1)             # the score of each token that was written
    assert torch.allclose(chosen, logits.max(dim=-1).values, atol=1e-4)


# ------------------------------------------------------------------- training (Section 5)
def test_learning_rate_schedule():
    """Equation (3): linear warm-up to step 4000, then proportional to 1 / sqrt(step)."""
    d, warmup = 512, 4000
    lr = {s: noam_lr(s, d, warmup) for s in range(1, 20001)}
    assert max(lr, key=lr.get) == warmup
    assert lr[2000] == pytest.approx(lr[4000] / 2)             # half-way through the warm-up: half the rate
    assert lr[16000] == pytest.approx(lr[4000] / 2)            # 4x the steps: half the rate
    assert lr[4000] == pytest.approx(d ** -0.5 * warmup ** -0.5)


def test_label_smoothing_rewards_being_a_little_unsure():
    """Section 5.4: with smoothing, the best prediction is not 100% confident."""
    from train import smoothed_loss_floor

    vocab, right, eps = 10, 3, 0.2
    target = torch.tensor([[right]])
    smoothed = torch.full((vocab,), eps / vocab)
    smoothed[right] += 1 - eps
    best = label_smoothed_loss(smoothed.log().view(1, 1, vocab), target, pad_id=0, smoothing=eps)
    confident = torch.full((1, 1, vocab), -20.0)
    confident[0, 0, right] = 20.0
    too_sure = label_smoothed_loss(confident, target, pad_id=0, smoothing=eps)
    entropy = -(smoothed * smoothed.log()).sum()
    assert best.item() == pytest.approx(entropy.item(), abs=1e-5)       # predicting the smoothed target is optimal
    assert too_sure.item() > best.item()
    assert smoothed_loss_floor(eps, vocab) == pytest.approx(entropy.item(), abs=1e-5)   # the dashed line in the figure


def test_loss_ignores_padding():
    torch.manual_seed(0)
    logits = torch.randn(1, 4, 10)
    target = torch.tensor([[3, 5, 0, 0]])                      # two real tokens, two PAD
    full = label_smoothed_loss(logits, target, pad_id=0)
    real_only = label_smoothed_loss(logits[:, :2], target[:, :2], pad_id=0)
    assert full.item() == pytest.approx(real_only.item(), abs=1e-6)


def test_batches_hold_the_right_answers():
    """The toy data: digits, end marker, padding; and the target is the copied, reversed or sorted list."""
    from train import BOS, EOS, PAD, make_batch

    answers = {"copy": list, "reverse": lambda digits: digits[::-1], "sort": sorted}
    for task, answer in answers.items():
        src, tgt = make_batch(task, 8, 3, 6, torch.Generator().manual_seed(0))
        assert src.shape == (8, 7) and tgt.shape == (8, 8)
        for s, t in zip(src.tolist(), tgt.tolist()):
            digits = s[:s.index(EOS)]
            assert 3 <= len(digits) <= 6 and all(3 <= d <= 12 for d in digits)
            assert s[len(digits) + 1:] == [PAD] * (6 - len(digits))
            assert t == [BOS] + answer(digits) + [EOS] + [PAD] * (6 - len(digits))


class Cheat:
    """Stands in for a model in the two accuracy tests: its "decoding" returns what it was handed."""

    def __init__(self, outputs):
        self.outputs = outputs

    def greedy_decode(self, src, bos_id, eos_id, max_len):
        assert self.outputs.size(1) <= max_len                 # no longer than a real model may answer
        return self.outputs


def test_accuracy_counts_only_completely_right_sequences():
    """The accuracy reported in the README: every token and the end marker must be right."""
    from train import EOS, PAD, evaluate, make_batch

    _, tgt = make_batch("reverse", 4, 3, 6, torch.Generator().manual_seed(0))
    outputs = tgt[:, 1:].clone()                                        # the right answers: digits, end marker, padding
    assert (outputs == PAD).any()
    outputs[outputs == PAD] = 7                                         # junk after the end marker is ignored
    outputs[0, 0] = (outputs[0, 0] - 3 + 1) % 10 + 3                    # sequence 0: one wrong digit
    outputs[1][outputs[1] == EOS] = 7                                   # sequence 1: never ends
    # evaluate() draws the same 4 sequences again from the same seed; 2 of the 4 answers are right.
    assert evaluate(Cheat(outputs), "reverse", 4, 3, 6, torch.Generator().manual_seed(0)) == 0.5


def test_accuracy_needs_the_end_marker_on_the_longest_lists():
    """All digits right is not enough: a list of the longest length must still end with the end marker."""
    from train import evaluate, make_batch

    _, tgt = make_batch("copy", 2, 6, 6, torch.Generator().manual_seed(0))     # two lists of the longest length
    outputs = tgt[:, 1:].clone()                                               # 6 digits and the end marker
    outputs[0, -1] = 7                                                         # list 0: a digit where the end marker belongs
    assert evaluate(Cheat(outputs), "copy", 2, 6, 6, torch.Generator().manual_seed(0)) == 0.5


def test_learns_to_copy():
    """End to end: a tiny Transformer learns to copy short digit sequences in a few hundred steps."""
    from train import evaluate, train

    model, history = train("copy", steps=400, batch_size=64, min_len=3, max_len=6, warmup=100, log=lambda _: None)
    accuracy = evaluate(model, "copy", 200, 3, 6, torch.Generator().manual_seed(123))
    assert history["loss"][-1] < history["loss"][0] / 2
    # 0.99 when this was written.  The bar is lower because short runs vary from machine to machine.
    assert accuracy > 0.8, accuracy
