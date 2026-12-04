import torch
import torch.nn as nn
import math


class RNNCell(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # Learnable weights W, U, V, b, c
        self.W = nn.Linear(dim, dim, bias=False)
        self.U = nn.Linear(dim, dim, bias=False)
        self.V = nn.Linear(dim, dim, bias=False)

        self.b = nn.Parameter(torch.zeros(dim))
        self.c = nn.Parameter(torch.zeros(dim))

    def forward(self, x, hidden_prev):
        """
        Processes a single time step.
        x:           (B, d_model)
        hidden_prev: (B, d_model)
        returns:
          o: (B, d_model)  — output at this step
          h: (B, d_model)  — new hidden state
        """
        # ht = tanh(W * h_{t-1} + U * x_t + b)
        h = torch.tanh(self.W(hidden_prev) + self.U(x) + self.b)
        # ot = V * ht + c
        o = self.V(h) + self.c
        return o, h


class RNNModel(nn.Module):
    def __init__(self, d_model=128, num_layers=1):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers

        # Token embedding: vocab size = 10 (digits 0–9)
        self.embed = nn.Embedding(10, d_model)

        # Stack of manual RNN cells
        self.rnn_cells = nn.ModuleList([
            RNNCell(d_model) for _ in range(num_layers)
        ])

        # Output projection → prefix-sum vocab (0..450)
        self.out_proj = nn.Linear(d_model, 451)

    def forward(self, x):
        """
        x: (B, T)  — integer token ids
        returns logits: (B, T, 451)
        """
        B, T = x.shape

        # Embed tokens → (B, T, d_model)
        x = self.embed(x)

        # Initialise hidden states for each layer
        hidden = [
            torch.zeros(B, self.d_model, device=x.device)
            for _ in range(self.num_layers)
        ]

        outputs = []

        for t in range(T):
            inp = x[:, t, :]  # (B, d_model)

            for l in range(self.num_layers):
                out, hidden[l] = self.rnn_cells[l](inp, hidden[l])
                inp = out

            outputs.append(out)

        # (B, T, d_model)
        outputs = torch.stack(outputs, dim=1)

        # (B, T, 451)
        logits = self.out_proj(outputs)

        return logits
