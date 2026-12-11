"""Minimal feed-forward neural net for neuroevolution.\nGenome is a flat float array: for each layer W (row-major) then b.\n"""
import numpy as np


def sizes_from_obs_action(obs_size, action, hidden):
    """Return list of layer sizes including input and output."""
    if isinstance(action, dict):
        if action.get("type") == "discrete":
            out = int(action["n"])
        else:
            out = int(np.prod(action.get("shape", [1])))
    else:
        out = int(action)
    return [obs_size] + list(hidden) + [out]


def genome_size(sizes):
    n = 0
    for i in range(len(sizes) - 1):
        n += sizes[i] * sizes[i + 1] + sizes[i + 1]  # W + b
    return n


def forward(genome, sizes, x, continuous=False):
    """Evaluate network. x is 1d array. Returns output vector."""
    x = np.asarray(x, dtype=np.float64)
    idx = 0
    for i in range(len(sizes) - 1):
        nin, nout = sizes[i], sizes[i + 1]
        W = genome[idx:idx + nin * nout].reshape(nin, nout)
        idx += nin * nout
        b = genome[idx:idx + nout]
        idx += nout
        x = x @ W + b
        if i < len(sizes) - 2:
            x = np.tanh(x)
    if continuous:
        return np.tanh(x)
    return x


def action_from_output(out, action_space):
    if action_space.get("type") == "discrete":
        return int(np.argmax(out))
    return out.tolist()
