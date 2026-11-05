"""
Phase 1 - checks on the KAN layer built on top of the (already tested) splines.

  - the fast local spline evaluation equals the dense reference, values AND gradients,
    including points outside the grid and exactly on knots
  - parameter count matches the formula E * (G + k + 2)
  - grid extension on a nested grid leaves the network's output unchanged
  - grid update moves the grid to the data range and keeps it uniform

Run:  python -m pytest tests/
"""

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from kan_scratch import KAN, make_grid, spline_eval, spline_eval_dense  # noqa: E402

DT = torch.float64


def _points(n, d, lo, hi, seed=0):
    g = torch.Generator().manual_seed(seed)
    return lo + (hi - lo) * torch.rand(n, d, generator=g, dtype=DT)


def test_local_equals_dense():
    k, G, d, m = 3, 17, 3, 4
    knots = make_grid(G, k, torch.tensor([-1.0, -3.0, 0.2]), torch.tensor([1.0, 2.5, 0.9]), n_dims=d)
    g = torch.Generator().manual_seed(1)
    c = torch.randn(d, m, G + k, generator=g, dtype=DT)
    # Points well inside, near the edges, beyond the extended knots, and exactly on knots.
    x = torch.cat([_points(2000, d, -4.0, 4.0), knots[:, ::3].T.contiguous()], dim=0)
    a, b = spline_eval(x, knots, c, k), spline_eval_dense(x, knots, c, k)
    assert (a - b).abs().max() < 1e-12


def test_local_gradients_equal_dense():
    k, G, d, m = 3, 9, 2, 3
    knots = make_grid(G, k, -1.0, 1.0, n_dims=d)
    x = _points(500, d, -1.2, 1.2)
    w = torch.randn(500, d, m, dtype=DT, generator=torch.Generator().manual_seed(2))
    grads = []
    for f in (spline_eval, spline_eval_dense):
        c = torch.randn(d, m, G + k, dtype=DT, generator=torch.Generator().manual_seed(3)).requires_grad_()
        (f(x, knots, c, k) * w).sum().backward()
        grads.append(c.grad)
    assert (grads[0] - grads[1]).abs().max() < 1e-12


def test_param_count():
    for widths, G in (([2, 5, 1], 5), ([2, 5, 1], 50), ([4, 2, 1, 1], 10)):
        m = KAN(widths, G=G, k=3)
        E = sum(a * b for a, b in zip(widths[:-1], widths[1:]))
        assert m.n_params() == E * (G + 3 + 2)


def test_nested_extension_keeps_output():
    torch.manual_seed(0)
    m = KAN([2, 5, 1], G=5, k=3)
    x = _points(1000, 2, -1.0, 1.0)
    m.update_grid(x)                      # grids now cover exactly what each layer sees
    xt = _points(500, 2, -0.95, 0.95, seed=5)
    with torch.no_grad():
        before = m(xt)
        m.extend_grid(10, x)              # 5 -> 10 is nested in every layer
        after = m(xt)
    assert (after - before).abs().max() < 1e-10


def test_grid_update_covers_data_and_stays_uniform():
    torch.manual_seed(0)
    m = KAN([2, 3, 1], G=7, k=3)
    x = _points(300, 2, -2.0, 3.0)
    m.update_grid(x)
    kn = m.layers[0].knots
    assert torch.allclose(kn[:, 3], x.min(0).values) and torch.allclose(kn[:, -4], x.max(0).values)
    h = kn.diff(dim=1)
    assert (h - h[:, :1]).abs().max() < 1e-12
