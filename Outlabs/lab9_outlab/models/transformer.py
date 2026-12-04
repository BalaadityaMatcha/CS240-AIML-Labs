import torch
import torch.nn as nn
import math


# ---------------------------------------------------------------------------
# Scaled dot-product attention
# ---------------------------------------------------------------------------

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Args:
            Q: (..., seq_len, d_k)
            K: (..., seq_len, d_k)
            V: (..., seq_len, d_k)
        mask: optional (..., seq_len, seq_len) additive mask
              (use -inf for positions to ignore)
    Returns:
        out:    (..., seq_len, d_k)
        scores: (..., seq_len, seq_len)  — attention weights (after softmax)
    """
    d_k = Q.size(-1)

    # 1. Raw attention scores
    scores = torch.matmul(Q, K.transpose(-2, -1))   # (..., L, L)

    # 2. Scale
    scores = scores / math.sqrt(d_k)

    # 3. Optional mask (causal or padding)
    if mask is not None:
        scores = scores + mask

    # 4. Softmax over key dimension
    attn_weights = torch.softmax(scores, dim=-1)    # (..., L, L)

    # 5. Weighted sum of values
    out = torch.matmul(attn_weights, V)             # (..., L, d_k)

    return out, attn_weights


# ---------------------------------------------------------------------------
# Positional encoding
# ---------------------------------------------------------------------------

class SinusoidalPE(nn.Module):
    """
    Fixed sinusoidal positional encoding (Vaswani et al. 2017).
        PE(pos, 2j)   = sin(pos / 10000^(2j/d))
        PE(pos, 2j+1) = cos(pos / 10000^(2j/d))
    """
    def __init__(self, d_model, max_len=5000):
        super().__init__()

        # Build (max_len, d_model) table once and register as buffer
        pe = torch.zeros(max_len, d_model)                      # (L, d)
        position = torch.arange(0, max_len).unsqueeze(1).float()  # (L, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )                                                         # (d/2,)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)   # (1, L, d)  — batch broadcast
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        x: (B, T, d_model)
        returns x + positional encoding of the same shape
        """
        return x + self.pe[:, :x.size(1), :]


# ---------------------------------------------------------------------------
# Learned positional embedding (alternative to sinusoidal)
# ---------------------------------------------------------------------------

class LearnedPE(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.embedding = nn.Embedding(max_len, d_model)

    def forward(self, x):
        B, T, _ = x.shape
        positions = torch.arange(T, device=x.device).unsqueeze(0)  # (1, T)
        return x + self.embedding(positions)


# ---------------------------------------------------------------------------
# Multi-head attention
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_model = d_model

        # Single linear layers that project for ALL heads at once
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)

        # Output projection
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None):
        """
        x:    (B, T, d_model)
        mask: (1, 1, T, T) or None
        returns:
          out:        (B, T, d_model)
          attn_weights: (B, num_heads, T, T)
        """
        B, T, _ = x.shape

        # 1. Project x → Q, K, V  (B, T, d_model)
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # 2. Split into heads: (B, num_heads, T, d_k)
        def split_heads(t):
            return t.view(B, T, self.num_heads, self.d_k).transpose(1, 2)

        Q, K, V = split_heads(Q), split_heads(K), split_heads(V)

        # 3. Scaled dot-product attention (broadcasts over heads)
        out, attn_weights = scaled_dot_product_attention(Q, K, V, mask=mask)
        # out: (B, num_heads, T, d_k)

        # 4. Concatenate heads: (B, T, d_model)
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)

        # 5. Final linear projection
        out = self.W_o(out)

        return out, attn_weights


# ---------------------------------------------------------------------------
# Transformer encoder block
# ---------------------------------------------------------------------------

class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff=None):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model

        # Multi-head attention
        self.attn = MultiHeadAttention(d_model, num_heads)

        # Layer norms
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Position-wise feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x, mask=None):
        """
        x: (B, T, d_model)
        returns:
          x:           (B, T, d_model)
          attn_weights: (B, num_heads, T, T)
        """
        # 1. Self-attention + residual + norm
        attn_out, attn_weights = self.attn(x, mask=mask)
        x = self.norm1(x + attn_out)

        # 2. FFN + residual + norm
        x = self.norm2(x + self.ffn(x))

        return x, attn_weights


# ---------------------------------------------------------------------------
# Full Transformer model
# ---------------------------------------------------------------------------

class TransformerModel(nn.Module):
    def __init__(self, d_model=64, num_heads=2, num_layers=3, max_len=256, pe_type='sin'):
        super().__init__()

        # Token embedding: vocab size = 10 (digits 0–9)
        self.embed = nn.Embedding(10, d_model)

        # Positional encoding
        if pe_type == 'sin':
            self.pos_enc = SinusoidalPE(d_model, max_len=max_len)
        elif pe_type == 'learned':
            self.pos_enc = LearnedPE(d_model, max_len=max_len)
        else:
            raise ValueError(f"Unknown pe_type: {pe_type}. Choose 'sin' or 'learned'.")

        # Stack of encoder blocks
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, num_heads)
            for _ in range(num_layers)
        ])

        # Output projection → prefix-sum vocab (0..450)
        self.out_proj = nn.Linear(d_model, 451)

        self.d_model = d_model
        self.max_len = max_len

    def _causal_mask(self, T, device):
        """
        Returns an additive causal mask of shape (1, 1, T, T).
        Positions (i, j) where j > i get -inf so they are masked out.
        """
        mask = torch.zeros(T, T, device=device)
        mask = mask.masked_fill(
            torch.triu(torch.ones(T, T, device=device), diagonal=1).bool(),
            float('-inf')
        )
        return mask.unsqueeze(0).unsqueeze(0)   # (1, 1, T, T)

    def forward(self, x, return_attn=False):
        """
        x: (B, T)  — integer token ids
        returns:
          logits:        (B, T, 451)
          attn_list:     list of (B, num_heads, T, T) tensors  [only if return_attn=True]
        """
        B, T = x.shape

        # 1. Embed tokens → (B, T, d_model)
        x = self.embed(x)

        # 2. Add positional encoding
        x = self.pos_enc(x)

        # Build causal mask once
        mask = self._causal_mask(T, device=x.device)

        # 3. Pass through encoder layers
        attn_list = []
        for layer in self.layers:
            x, attn_weights = layer(x, mask=mask)
            if return_attn:
                attn_list.append(attn_weights)

        # 4. Project to vocabulary
        logits = self.out_proj(x)   # (B, T, 451)

        if return_attn:
            return logits, attn_list
        return logits
