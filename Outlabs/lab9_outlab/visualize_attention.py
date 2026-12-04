import matplotlib.pyplot as plt
import torch


def visualize_attention_grid(model, sample, device, save_path="attention_grid.png"):
    """
    Plots a grid of attention heatmaps for a single sample.

    Grid layout:
        Rows    → Transformer layers  (num_layers)
        Columns → Attention heads     (num_heads)

    Each cell shows the (T x T) attention weight matrix for that
    (layer, head) pair, with position j on the x-axis (key / source)
    and position i on the y-axis (query / target).

    Args:
        model     : ConvTransformerModel instance (already trained / on `device`)
        sample    : 1-D integer tensor of shape (T,) — a single input sequence
        device    : torch.device
        save_path : file path for the saved PNG
    """
    model.eval()

    # sample may be a (inputs, targets) tuple from a DataLoader batch
    if isinstance(sample, (tuple, list)):
        sample = sample[0]

    # If already batched (B, T), take the first item; else add batch dim
    if sample.dim() == 2:
        sample = sample[0]

    # Add batch dimension → (1, T)
    x = sample.unsqueeze(0).to(device)

    with torch.no_grad():
        _, attn_list = model(x, return_attn=True)
    # attn_list: list of length num_layers
    # each element has shape (1, num_heads, T, T)

    num_layers = len(attn_list)
    num_heads  = attn_list[0].shape[1]
    T          = attn_list[0].shape[-1]

    fig, axes = plt.subplots(
        num_layers, num_heads,
        figsize=(3 * num_heads, 3 * num_layers),
        squeeze=False,           # always return 2-D array of axes
    )

    for layer_idx in range(num_layers):
        # attn shape: (1, num_heads, T, T)  →  (num_heads, T, T)
        attn = attn_list[layer_idx].squeeze(0).cpu().numpy()

        for head_idx in range(num_heads):
            ax = axes[layer_idx][head_idx]
            im = ax.imshow(
                attn[head_idx],          # (T, T)
                aspect="auto",
                cmap="viridis",
                vmin=0.0, vmax=1.0,
            )

            # Labels only on the outer edges to avoid clutter
            if layer_idx == num_layers - 1:
                ax.set_xlabel("Key position (j)", fontsize=8)
            else:
                ax.set_xticklabels([])

            if head_idx == 0:
                ax.set_ylabel(f"Layer {layer_idx}\nQuery pos (i)", fontsize=8)
            else:
                ax.set_yticklabels([])

            ax.set_title(f"Head {head_idx}", fontsize=9)

            # Colorbar on the rightmost column only
            if head_idx == num_heads - 1:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Attention heatmaps  |  {num_layers} layers × {num_heads} heads  |  seq_len={T}",
        fontsize=12,
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved attention grid to '{save_path}'")
