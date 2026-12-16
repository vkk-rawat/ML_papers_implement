"""The Transformer from "Attention Is All You Need" (Vaswani et al., 2017), in one small file.

Read it from top to bottom.  Every piece names the part of the paper it implements:

    scaled_dot_product_attention    Section 3.2.1, Equation (1)
    MultiHeadAttention              Section 3.2.2
    PositionalEncoding              Section 3.5
    EncoderLayer, DecoderLayer      Sections 3.1 and 3.3
    Transformer                     Figure 1, Sections 3.1 and 3.4
    noam_lr                         Section 5.3, Equation (3)
    label_smoothed_loss             Section 5.4

Shapes used in the comments: B = batch size, S = source length, T = target length,
d = d_model, h = number of heads.  Masks are boolean: True means "may look here".
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Table 3 of the paper: the two model sizes it trains.
BASE = dict(d_model=512, num_heads=8, num_layers=6, d_ff=2048, dropout=0.1)
BIG = dict(d_model=1024, num_heads=16, num_layers=6, d_ff=4096, dropout=0.3)


# --------------------------------------------------------------------------- attention
def scaled_dot_product_attention(q, k, v, mask=None):
    """Equation (1):  Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

    Every query is compared with every key (a dot product).  The scores are turned into
    weights that sum to 1 (softmax), and the output is the weighted average of the values.
    Dividing by sqrt(d_k) keeps the scores small, so that the softmax does not saturate
    and its gradients do not vanish (Section 3.2.1).

    q: [..., n_q, d_k]    k: [..., n_k, d_k]    v: [..., n_k, d_v]
    mask: broadcastable to [..., n_q, n_k]; positions that are False get weight 0.
    Returns (output [..., n_q, d_v], weights [..., n_q, n_k]).
    """
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))      # softmax turns -inf into 0
    weights = scores.softmax(dim=-1)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    """Section 3.2.2: h attentions in parallel, each looking at its own small projection.

        MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
        head_i             = Attention(Q W_i^Q, K W_i^K, V W_i^V)

    The h projection matrices W_i^Q (each d_model x d_k, with d_k = d_model / h) are
    stored side by side in one d_model x d_model matrix, and likewise for K and V.
    Because every head is h times smaller, the total cost is about the same as one
    full-size attention, as the paper points out.
    """

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.d_head = d_model // num_heads                      # d_k = d_v = d_model / h
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.last_weights = None        # [B, h, n_q, n_k] from the latest call, kept for plots

    def forward(self, query, key, value, mask=None):
        batch = query.size(0)

        def split_heads(x):                                     # [B, n, d] -> [B, h, n, d/h]
            return x.view(batch, -1, self.num_heads, self.d_head).transpose(1, 2)

        q, k, v = split_heads(self.w_q(query)), split_heads(self.w_k(key)), split_heads(self.w_v(value))
        out, weights = scaled_dot_product_attention(q, k, v, mask)          # all heads at once
        self.last_weights = weights.detach()
        out = out.transpose(1, 2).reshape(batch, -1, self.num_heads * self.d_head)   # concatenate heads
        return self.w_o(out)


# ------------------------------------------------------------------ positional encoding
class PositionalEncoding(nn.Module):
    """Section 3.5: attention itself ignores word order, so the position is added to the input.

        PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    Nothing here is learned.  Each pair of dimensions is a sine and a cosine wave; the
    wavelengths grow from 2*pi to 10000 * 2*pi.
    """

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        if d_model % 2:
            raise ValueError("d_model must be even")
        pos = torch.arange(max_len).unsqueeze(1)                # [max_len, 1]
        two_i = torch.arange(0, d_model, 2)                     # the even dimensions 2i
        angle = pos / 10000 ** (two_i / d_model)                # [max_len, d/2]
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(angle)
        pe[:, 1::2] = torch.cos(angle)
        self.register_buffer("pe", pe)

    def forward(self, x):                                       # x: [B, n, d]
        return x + self.pe[: x.size(1)]


# ---------------------------------------------------------------------------- layers
def feed_forward(d_model: int, d_ff: int) -> nn.Module:
    """Equation (2):  FFN(x) = max(0, x W1 + b1) W2 + b2, applied to each position separately."""
    return nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))


class EncoderLayer(nn.Module):
    """Section 3.1: self-attention, then a feed-forward network.

    Each of the two sub-layers is wrapped as  LayerNorm(x + Dropout(Sublayer(x))):
    a residual connection followed by layer normalization (dropout: Section 5.4).
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.ff = feed_forward(d_model, d_ff)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, src_mask)))
        x = self.norm2(x + self.dropout(self.ff(x)))
        return x


class DecoderLayer(nn.Module):
    """Section 3.1: like an encoder layer, with a third sub-layer in the middle.

    1. masked self-attention over the words written so far (it cannot look ahead);
    2. encoder-decoder attention: queries from the decoder, keys and values from the
       encoder output ("memory"), so every output position can look at the whole input;
    3. the feed-forward network.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.ff = feed_forward(d_model, d_ff)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, tgt_mask)))
        x = self.norm2(x + self.dropout(self.cross_attn(x, memory, memory, src_mask)))
        x = self.norm3(x + self.dropout(self.ff(x)))
        return x


# ------------------------------------------------------------------------- the model
class Transformer(nn.Module):
    """Figure 1: an encoder stack and a decoder stack built only from attention.

    The encoder reads the whole source sentence.  The decoder writes the target one token
    at a time, looking at what it has written so far and at the encoder's output.

    Defaults are the paper's base model (Table 3).  ``share_embeddings=True`` uses one
    weight matrix for the source embedding, the target embedding and the output layer,
    as the paper does with its shared vocabulary (Section 3.4).  It needs
    ``src_vocab == tgt_vocab``.  With ``False`` only the target embedding and the output
    layer are shared.
    """

    def __init__(self, src_vocab: int, tgt_vocab: int, d_model: int = 512, num_heads: int = 8,
                 num_layers: int = 6, d_ff: int = 2048, dropout: float = 0.1, max_len: int = 5000,
                 pad_id: int = 0, share_embeddings: bool = True):
        super().__init__()
        if share_embeddings and src_vocab != tgt_vocab:
            raise ValueError("share_embeddings=True needs src_vocab == tgt_vocab")
        self.d_model, self.pad_id = d_model, pad_id
        self.src_embed = nn.Embedding(src_vocab, d_model)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model)
        self.pos = PositionalEncoding(d_model, max_len)
        self.encoder = nn.ModuleList(EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers))
        self.decoder = nn.ModuleList(DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers))
        self.generator = nn.Linear(d_model, tgt_vocab, bias=False)   # the "pre-softmax linear transformation"
        self.dropout = nn.Dropout(dropout)

        # The paper does not say how weights are initialized.  Xavier-uniform is a common choice.
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # Embeddings get variance 1/d_model: after the multiplication by sqrt(d_model) below
        # they have about the same size as the positional encodings (which lie in [-1, 1]).
        nn.init.normal_(self.src_embed.weight, std=d_model ** -0.5)
        nn.init.normal_(self.tgt_embed.weight, std=d_model ** -0.5)
        # Section 3.4: weight sharing.
        self.generator.weight = self.tgt_embed.weight
        if share_embeddings:
            self.src_embed.weight = self.tgt_embed.weight

    def make_masks(self, src, tgt):
        """Who may look where.

        src_mask [B, 1, 1, S]: nobody looks at padding in the source.
        tgt_mask [B, 1, T, T]: target position i sees only positions <= i (and no padding).
        This is the mask that keeps the decoder auto-regressive (Section 3.2.3).
        """
        src_mask = (src != self.pad_id)[:, None, None, :]
        t = tgt.size(1)
        no_peek = torch.tril(torch.ones(t, t, dtype=torch.bool, device=tgt.device))
        tgt_mask = (tgt != self.pad_id)[:, None, None, :] & no_peek
        return src_mask, tgt_mask

    def embed(self, table, ids):
        """Token ids [B, n] -> vectors [B, n, d]:  embedding * sqrt(d_model) + positional encoding.

        Section 3.4 gives the sqrt(d_model) factor, Section 3.5 the positions, and
        Section 5.4 the dropout on their sum.
        """
        return self.dropout(self.pos(table(ids) * math.sqrt(self.d_model)))

    def encode(self, src, src_mask):
        x = self.embed(self.src_embed, src)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return x                                                 # the "memory", [B, S, d]

    def decode(self, tgt, memory, src_mask, tgt_mask):
        x = self.embed(self.tgt_embed, tgt)
        for layer in self.decoder:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.generator(x)                                 # logits [B, T, vocab]; the loss applies softmax

    def forward(self, src, tgt_in):
        """src: [B, S] token ids.  tgt_in: [B, T] target ids *shifted right* (starting with BOS).

        Returns logits [B, T, vocab]: position t predicts target token t + 1.
        """
        src_mask, tgt_mask = self.make_masks(src, tgt_in)
        return self.decode(tgt_in, self.encode(src, src_mask), src_mask, tgt_mask)

    @torch.no_grad()
    def greedy_decode(self, src, bos_id: int, eos_id: int, max_len: int):
        """Write the output one token at a time, always taking the most likely next token.

        (The paper uses beam search with 4 beams.  Greedy search is beam search with 1.)
        Returns [B, <= max_len] token ids without the leading BOS.
        """
        was_training = self.training
        self.eval()
        src_mask = (src != self.pad_id)[:, None, None, :]
        memory = self.encode(src, src_mask)                      # the source is read only once
        out = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
        for _ in range(max_len):
            _, tgt_mask = self.make_masks(src, out)
            next_token = self.decode(out, memory, src_mask, tgt_mask)[:, -1].argmax(dim=-1, keepdim=True)
            out = torch.cat([out, next_token], dim=1)
            if (out == eos_id).any(dim=1).all():                 # every sequence has finished
                break
        self.train(was_training)
        return out[:, 1:]


# -------------------------------------------------------------------------- training
def noam_lr(step: int, d_model: int, warmup: int = 4000) -> float:
    """Equation (3):  lrate = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)

    The rate rises linearly for ``warmup`` steps, then falls like 1 / sqrt(step).
    """
    step = max(step, 1)
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


def label_smoothed_loss(logits, target, pad_id: int, smoothing: float = 0.1):
    """Section 5.4: cross-entropy against a "softened" target.

    A fraction ``smoothing`` of the probability is spread evenly over the whole vocabulary
    and the right token keeps the rest, so the model is never pushed to be 100% sure.
    Padding positions are ignored.
    """
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1),
                           ignore_index=pad_id, label_smoothing=smoothing)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())           # shared weights are counted once
