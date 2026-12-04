import torch
import torch.nn as nn
import math


# ---------------------------------------------------------------------------
# ConvTransformerModel  (Task 4)
#
# Goal: make the attention mechanism behave EXACTLY like a 1-D convolution
#       with d channels and kernel size k.
#
# Key insight (Cordonnier et al. 2020):
#   A convolution with kernel size k computes output at position i as a
#   weighted sum of positions {i-k+1, ..., i} — i.e., the k positions
#   immediately to the left (including the current one in a causal setting).
#
#   We can replicate this with attention by:
#     1. Constraining Q and K so that Q_i · K_j is large only when j ∈ [i-k+1, i]
#        and decays steeply outside that window.
#     2. Initialising V as the identity so each "channel" starts as a copy of
#        the input, just like the d input/output channels of a conv layer.
#     3. Applying relative-position biases instead of (or on top of) the
#        standard absolute sinusoidal PE so that the attention only depends on
#        the offset (i - j) — exactly what a conv kernel does.
#
# Concretely we implement this via a **relative-position bias** A:
#   A[i, j] = learnable_bias[i - j]   if 0 ≤ (i-j) < k
#            = -inf                    otherwise
#
# This additive bias is injected into the attention logits before softmax,
# giving the model a strong inductive bias towards local, causal, kernel-like
# receptive fields.  The rest of the architecture (MHA + FFN + residuals)
# remains identical to the standard Transformer.
# ---------------------------------------------------------------------------


def scaled_dot_product_attention(Q, K, V, mask=None):
    """Standard SDPA used by ConvTransformerModel."""
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores + mask
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, V)
    return out, attn


class SinusoidalPE(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class LearnedPE(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.embedding = nn.Embedding(max_len, d_model)

    def forward(self, x):
        T = x.size(1)
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        return x + self.embedding(pos)


# ---------------------------------------------------------------------------
# Convolutional multi-head attention block
# ---------------------------------------------------------------------------

class ConvAttentionBlock(nn.Module):
    """
    A single Transformer encoder block whose attention is biased to behave
    like a causal 1-D convolution with kernel size `kernel_size`.

    The relative-position bias table has shape (num_heads, kernel_size):
      - offset 0  → current position (like the centre tap of a causal kernel)
      - offset k-1 → k steps in the past
    Offsets ≥ kernel_size receive -inf so they are never attended to.
    """

    def __init__(self, d_model, num_heads, kernel_size, d_ff=None):
        super().__init__()
        assert d_model % num_heads == 0
        if d_ff is None:
            d_ff = 4 * d_model

        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.kernel_size = kernel_size

        # Standard QKV + output projections
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        # Relative-position bias: (num_heads, kernel_size)
        # bias[h, offset] is added to the attention logit when j = i - offset
        self.rel_bias = nn.Parameter(torch.zeros(num_heads, kernel_size))

        # Layer norms + FFN
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )

    def _conv_mask(self, T, device):
        """
        Build an additive (T, T) mask that:
          - assigns learnable bias[offset] for valid causal offsets [0, k)
          - assigns -inf for j > i (future) and j < i - k + 1 (too far past)

        Returns shape (num_heads, T, T).
        """
        # Offset matrix: offset[i, j] = i - j
        i_idx = torch.arange(T, device=device).unsqueeze(1)   # (T, 1)
        j_idx = torch.arange(T, device=device).unsqueeze(0)   # (1, T)
        offset = i_idx - j_idx                                 # (T, T)

        # Valid positions: 0 ≤ offset < kernel_size
        valid = (offset >= 0) & (offset < self.kernel_size)   # (T, T) bool

        # Initialise with -inf
        mask = torch.full((self.num_heads, T, T), float('-inf'), device=device)

        # For each head and each valid (i,j), fill in the learned bias
        for h in range(self.num_heads):
            # rel_bias[h]: shape (k,)  — index by offset value
            bias_vals = torch.full((T, T), float('-inf'), device=device)
            bias_vals[valid] = self.rel_bias[h][offset[valid]]
            mask[h] = bias_vals

        return mask.unsqueeze(0)   # (1, num_heads, T, T)

    def forward(self, x, return_attn=False):
        """
        x: (B, T, d_model)
        """
        B, T, _ = x.shape

        # Project Q, K, V
        Q = self.W_q(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        # Q, K, V: (B, num_heads, T, d_k)

        # Build conv-style mask (replaces standard causal mask)
        mask = self._conv_mask(T, x.device)   # (1, num_heads, T, T)

        # Scaled dot-product attention with the conv mask
        attn_out, attn_weights = scaled_dot_product_attention(Q, K, V, mask=mask)

        # Merge heads
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, -1)
        attn_out = self.W_o(attn_out)

        # Residual + norm
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))

        if return_attn:
            return x, attn_weights
        return x, None


# ---------------------------------------------------------------------------
# Full ConvTransformer model
# ---------------------------------------------------------------------------

class ConvTransformerModel(nn.Module):
    """
    A Transformer whose self-attention is biased to behave like a 1-D causal
    convolution with `kernel_size` taps and `d_model` channels.

    Architecture:
        embedding → positional encoding → N × ConvAttentionBlock → linear head
    """

    def __init__(
        self,
        d_model=64,
        num_heads=2,
        num_layers=3,
        max_len=256,
        pe_type='sin',
        kernel_size=3,
    ):
        super().__init__()

        self.d_model = d_model
        self.kernel_size = kernel_size

        # Token embedding: vocab = 10 digits
        self.embed = nn.Embedding(10, d_model)

        # Positional encoding
        if pe_type == 'sin':
            self.pos_enc = SinusoidalPE(d_model, max_len=max_len)
        elif pe_type == 'learned':
            self.pos_enc = LearnedPE(d_model, max_len=max_len)
        else:
            raise ValueError(f"Unknown pe_type '{pe_type}'. Use 'sin' or 'learned'.")

        # Stack of convolutional attention blocks
        self.layers = nn.ModuleList([
            ConvAttentionBlock(d_model, num_heads, kernel_size)
            for _ in range(num_layers)
        ])

        # Output projection → prefix-sum vocab (0..450)
        self.out_proj = nn.Linear(d_model, 451)

    def forward(self, x, return_attn=False):
        """
        x: (B, T)  — integer token ids
        returns:
          logits:    (B, T, 451)
          attn_list: list of (B, num_heads, T, T) [only if return_attn=True]
        """
        B, T = x.shape

        # Embed + positional encoding
        x = self.embed(x)
        x = self.pos_enc(x)

        attn_list = []
        for layer in self.layers:
            x, attn_weights = layer(x, return_attn=return_attn)
            if return_attn:
                attn_list.append(attn_weights)

        logits = self.out_proj(x)   # (B, T, 451)

        if return_attn:
            return logits, attn_list
        return logits
