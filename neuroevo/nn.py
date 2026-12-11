"""Feed-forward MLP helpers (no training code here: weights are evolved, never back-propagated).

Genome layout (MUST match makePolicy() in web/app.js and any Rust/C++ port):
  for each layer (in -> out):  W[in*out] row-major (index i*out + j), then b[out]
  hidden layers use tanh, output layer is linear.
"""
import numpy as np


def layer_sizes(obs, hidden, out):
    return [int(obs), *[int(h) for h in hidden], int(out)]


def n_params(sizes):
    return int(sum((a + 1) * b for a, b in zip(sizes[:-1], sizes[1:])))


def init_genome(sizes, rng):
    parts = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        parts.append(rng.normal(0.0, 1.0 / np.sqrt(a), a * b))
        parts.append(np.zeros(b))
    return np.concatenate(parts)


def forward(sizes, genome, x):
    """Reference forward pass (same math as the JS runner)."""
    o, x = 0, np.asarray(x, dtype=np.float64)
    for li, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        W = genome[o:o + a * b].reshape(a, b); o += a * b
        B = genome[o:o + b]; o += b
        x = x @ W + B
        if li < len(sizes) - 2:
            x = np.tanh(x)
    return x
