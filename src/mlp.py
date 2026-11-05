"""
MLP baseline.

depth = number of linear (weight) layers, as in the paper's tables: "MLP D=2, W=10" is
d -> 10 -> 1, i.e. one hidden layer. All hidden layers have the same width.
Activation: tanh by default (Appendix N does not say which; see NOTES.md), SiLU optional.
"gauss" = exp(-z^2), a LOCAL activation (a Gaussian bump, ~0 away from z = 0). Used only in
Phase 4 to test the paper's own caveat that avoiding forgetting comes from local activations,
not from the KAN architecture.
Initialisation: PyTorch's default for nn.Linear.

Parameter count = sum over layers of (fan_in * fan_out + fan_out)   (weights + biases).
"""

import torch


class MLP(torch.nn.Module):
    def __init__(self, d_in, width, depth, d_out=1, activation="tanh", dtype=torch.float64):
        super().__init__()
        assert depth >= 1
        dims = [d_in] + [width] * (depth - 1) + [d_out]
        self.linears = torch.nn.ModuleList(
            torch.nn.Linear(a, b, dtype=dtype) for a, b in zip(dims[:-1], dims[1:])
        )
        self.act = {"tanh": torch.tanh, "silu": torch.nn.functional.silu,
                    "gauss": lambda z: torch.exp(-z * z)}[activation]
        self.width, self.depth, self.activation = width, depth, activation

    def forward(self, x):
        for i, lin in enumerate(self.linears):
            x = lin(x)
            if i < len(self.linears) - 1:   # no activation on the output layer
                x = self.act(x)
        return x

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def mlp_width_for_params(d_in, depth, target, d_out=1):
    """Smallest hidden width whose parameter count is >= target (for matched comparisons)."""
    w = 1
    while MLP(d_in, w, depth, d_out).n_params() < target:
        w += 1
    return w
