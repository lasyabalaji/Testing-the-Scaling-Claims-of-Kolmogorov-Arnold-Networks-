"""
My from-scratch KAN, written from the paper (Liu et al., ICLR 2025) and standard B-spline math.
No code from pykan is used or imported here (see the project plan, "Rules for using pykan's code").

This file is built bottom-up:
  1. B-spline basis functions on a uniform, extended grid      (this part: Phase 1, Step 1)
  2. Least-squares fitting of spline coefficients               (used by grid update/extension)
  3. KAN layer and model                                        (added after the spline tests pass)

Notation used throughout:
  G  = number of grid intervals on the domain [lo, hi]
  k  = spline degree (k = 3 means cubic, the paper's default)
  h  = (hi - lo) / G, the width of one grid interval
  A degree-k spline on G intervals needs G + k basis functions B_0 ... B_{G+k-1}.
"""

import torch


# ---------------------------------------------------------------------------
# 1. The grid
# ---------------------------------------------------------------------------

def make_grid(G, k, lo=-1.0, hi=1.0, n_dims=1, dtype=torch.float64):
    """
    Uniform knot vector for degree-k B-splines on G intervals of [lo, hi].

    A B-spline of degree k is built from k+1 consecutive intervals. So near the edge of the
    domain, the basis functions that should still be "on" need knots outside [lo, hi].
    We therefore add k extra knots on each side, spaced h apart:

        lo - k*h, ..., lo - h, lo, lo + h, ..., hi, hi + h, ..., hi + k*h

    That is G + 1 + 2k knots in total, which gives exactly G + k basis functions.
    Example (G=5, k=3, [-1,1]): the 6 points inside are -1, -0.6, -0.2, 0.2, 0.6, 1.0,
    matching the grid the paper describes; 3 more are added on each side.

    Returns a tensor of shape (n_dims, G + 1 + 2k): one grid per input dimension, because
    in a KAN every input dimension gets its own grid once grid update moves it.
    lo and hi may be plain numbers (same range for every dimension) or tensors of shape
    (n_dims,) (one range per dimension, which is what grid update produces).
    """
    lo = torch.as_tensor(lo, dtype=dtype).reshape(-1, 1)   # (n_dims, 1) or (1, 1)
    hi = torch.as_tensor(hi, dtype=dtype).reshape(-1, 1)
    h = (hi - lo) / G
    idx = torch.arange(-k, G + k + 1, dtype=dtype)          # -k, ..., 0, ..., G, ..., G+k
    knots = lo + idx.unsqueeze(0) * h                        # (n_dims or 1, G+1+2k)
    return knots.expand(max(n_dims, knots.shape[0]), -1).clone()


# ---------------------------------------------------------------------------
# 2. Evaluating the basis: Cox-de Boor recursion
# ---------------------------------------------------------------------------

def bspline_basis(x, knots, k):
    """
    Evaluate all B-spline basis functions of degree k at the points x.

    x     : (n, d)       n sample points, d input dimensions
    knots : (d, K)       one knot vector per dimension (K = G + 1 + 2k)
    returns (n, d, K - 1 - k) = (n, d, G + k)

    How it works (Cox-de Boor):
      Degree 0: B_{i,0}(x) = 1 if t_i <= x < t_{i+1}, else 0.
                (a "box" over one interval; there are K-1 of them)
      Degree p: B_{i,p}(x) = (x - t_i) / (t_{i+p} - t_i)           * B_{i,p-1}(x)
                           + (t_{i+p+1} - x) / (t_{i+p+1} - t_{i+1}) * B_{i+1,p-1}(x)
                Each step blends two neighbouring degree-(p-1) functions with linear
                ramps, so the result is one degree higher, one interval wider, and smoother.
                Each step leaves one fewer function, so after k steps we have K-1-k.
    On a uniform grid every denominator is p*h > 0, so there is no 0/0 case to guard.
    """
    x = x.unsqueeze(-1)             # (n, d, 1) so it broadcasts against the knots
    t = knots.unsqueeze(0)          # (1, d, K)

    # Degree 0: indicator of the interval [t_i, t_{i+1}) that x falls in.
    B = ((x >= t[..., :-1]) & (x < t[..., 1:])).to(knots.dtype)   # (n, d, K-1)

    for p in range(1, k + 1):
        # Left ramp: rises from 0 at t_i to 1 at t_{i+p}.
        left = (x - t[..., : -(p + 1)]) / (t[..., p:-1] - t[..., : -(p + 1)])
        # Right ramp: falls from 1 at t_{i+1} to 0 at t_{i+p+1}.
        right = (t[..., p + 1:] - x) / (t[..., p + 1:] - t[..., 1:-p])
        B = left * B[..., :-1] + right * B[..., 1:]
    return B


def spline_eval_dense(x, knots, coeffs, k):
    """
    Evaluate splines s(x) = sum_i c_i B_i(x) by computing ALL G+k basis functions.
    Simple, works for any knot vector, but costs O(G) per point. Used as the reference
    that spline_eval is tested against.

    x      : (n, d)
    knots  : (d, K)
    coeffs : (d, m, G + k)   m separate splines per input dimension
                             (in a KAN layer, m = number of outputs)
    returns (n, d, m)
    """
    B = bspline_basis(x, knots, k)                  # (n, d, G+k)
    return torch.einsum("ndb,dmb->ndm", B, coeffs)


def local_basis(x, knots, k):
    """
    The k+1 basis functions that are non-zero at each x, for a UNIFORM knot vector.

    A degree-k B-spline B_i is non-zero only on [t_i, t_{i+k+1}). So if x lies in interval
    m (t_m <= x < t_{m+1}), only B_{m-k}, ..., B_m can be non-zero - k+1 of them, however
    large G is. We find m directly (uniform grid: m = floor((x - t_0) / h)), then run the
    same Cox-de Boor recursion as bspline_basis, but only on the 2k+2 knots
    t_{m-k}, ..., t_{m+k+1} around x. Cost per point: O(k^2) instead of O(G).

    Returns
      first : (n, d) long   index m - k of the first of the k+1 basis functions
      vals  : (n, d, k+1)   their values; all zero if x is outside [t_0, t_{K-1})
    """
    t0 = knots[:, 0]                                 # (d,)
    h = knots[:, 1] - knots[:, 0]                    # (d,)  uniform spacing per dimension
    K = knots.shape[1]
    m = torch.floor((x - t0) / h).long()             # (n, d) interval index
    inside = (m >= 0) & (m <= K - 2)
    m = m.clamp(0, K - 2)

    # Local knots t_{m-k}, ..., t_{m+k+1}. On a uniform grid t_j = t_0 + j*h, so we can
    # compute them even when m-k < 0 (those "virtual" knots only feed basis functions that
    # don't exist, and their coefficients are zero-padded in spline_eval).
    offs = torch.arange(-k, k + 2, dtype=x.dtype)                     # (2k+2,)
    t = t0[:, None] + (m.unsqueeze(-1).to(x.dtype) + offs) * h[:, None]   # (n, d, 2k+2)
    xx = x.unsqueeze(-1)

    # Degree 0: of the 2k+1 local intervals, x lies in the middle one (position k).
    B = torch.zeros(*x.shape, 2 * k + 1, dtype=x.dtype)
    B[..., k] = 1.0
    for p in range(1, k + 1):                        # identical formula to bspline_basis
        left = (xx - t[..., : -(p + 1)]) / (t[..., p:-1] - t[..., : -(p + 1)])
        right = (t[..., p + 1:] - xx) / (t[..., p + 1:] - t[..., 1:-p])
        B = left * B[..., :-1] + right * B[..., 1:]
    return m - k, B * inside.unsqueeze(-1)


def spline_eval(x, knots, coeffs, k):
    """
    Same result as spline_eval_dense, but only touches the k+1 non-zero basis functions per
    point, so the cost does not grow with G. Requires a uniform grid (make_grid always
    produces one; grid update and extension keep it uniform).

    x : (n, d),  knots : (d, K),  coeffs : (d, m, G + k)   ->   (n, d, m)
    """
    first, vals = local_basis(x, knots, k)                        # (n, d), (n, d, k+1)
    # Pad k zero coefficients on each side so indices m-k .. m are always valid; the padded
    # entries stand for basis functions that do not exist, so they must contribute 0.
    c = torch.nn.functional.pad(coeffs, (k, k)).permute(0, 2, 1)  # (d, G+3k, m)
    idx = first.unsqueeze(-1) + k + torch.arange(k + 1)           # (n, d, k+1)
    dim = torch.arange(x.shape[1]).view(1, -1, 1)                  # (1, d, 1)
    c_local = c[dim, idx]                                          # (n, d, k+1, m)
    return torch.einsum("ndr,ndrm->ndm", vals, c_local)


# ---------------------------------------------------------------------------
# 3. Least-squares fitting of coefficients
# ---------------------------------------------------------------------------

def fit_spline_coeffs(x, y, knots, k):
    """
    Find coefficients c that make sum_i c_i B_i(x) match y as closely as possible
    in the least-squares sense: minimise || B c - y ||^2.

    This one routine is used for three things:
      - the 1D convergence test (fit a known function like sin(pi x)),
      - grid extension (fit a fine-grid spline to a coarse-grid spline, Eq. 18),
      - grid update (refit after the grid is moved to the data range).

    x : (n, d),  y : (n, d, m),  knots : (d, K)
    returns coeffs of shape (d, m, G + k)
    """
    B = bspline_basis(x, knots, k).permute(1, 0, 2)  # (d, n, G+k): one design matrix per dim
    Y = y.permute(1, 0, 2)                           # (d, n, m)
    # Batched least squares over the d dimensions. "gelsd" uses an SVD, which is robust
    # even if some basis function has few samples under it.
    sol = torch.linalg.lstsq(B, Y, driver="gelsd").solution   # (d, G+k, m)
    return sol.permute(0, 2, 1)                                # (d, m, G+k)


# ---------------------------------------------------------------------------
# 4. One KAN layer  (paper Eq. 5 and Appendix I, Eq. 15-17)
# ---------------------------------------------------------------------------

class KANLayer(torch.nn.Module):
    """
    A KAN layer maps in_dim inputs to out_dim outputs. Every (input i, output j) pair is an
    "edge" with its own learnable 1D function phi_ij, and each output node just adds up its
    incoming edges (no extra nonlinearity on nodes):

        out_j = sum_i phi_ij(x_i)                                        (Eq. 5)
        phi_ij(x) = w_b[i,j] * silu(x) + w_s[i,j] * spline_ij(x)          (Eq. 15, 16)
        spline_ij(x) = sum_b c[i,j,b] * B_b(x)                            (Eq. 17)

    All edges leaving the same input i share one grid (the B_b depend only on i); they
    differ in their coefficients c[i,j,:] and their two scales w_b[i,j], w_s[i,j].

    Initialisation, as Appendix I prescribes:
      w_s = 1, c ~ N(0, 0.1^2) so the spline starts close to 0, w_b ~ Xavier.
    So at the start every edge is roughly w_b * silu(x): a small, plain MLP-like layer.
    """

    def __init__(self, in_dim, out_dim, G=5, k=3, grid_range=(-1.0, 1.0), coef_std=0.1,
                 use_base=True, dtype=torch.float64):
        super().__init__()
        self.in_dim, self.out_dim, self.G, self.k = in_dim, out_dim, G, k
        self.use_base = use_base   # False = drop b(x) entirely (the Appendix G ablation)
        # Knots are not trained by gradient descent; they only change via update/extension.
        self.register_buffer("knots", make_grid(G, k, *grid_range, n_dims=in_dim, dtype=dtype))
        self.coeffs = torch.nn.Parameter(coef_std * torch.randn(in_dim, out_dim, G + k, dtype=dtype))
        self.w_s = torch.nn.Parameter(torch.ones(in_dim, out_dim, dtype=dtype))
        w_b = torch.empty(in_dim, out_dim, dtype=dtype)
        torch.nn.init.xavier_uniform_(w_b)   # U(-a, a), a = sqrt(6 / (in_dim + out_dim))
        self.w_b = torch.nn.Parameter(w_b, requires_grad=use_base)
        if not use_base:
            self.w_b.data.zero_()

    def edge_outputs(self, x):
        """phi_ij(x_i) for every edge. x: (n, in_dim) -> (n, in_dim, out_dim)."""
        spline = spline_eval(x, self.knots, self.coeffs, self.k)          # (n, in, out)
        phi = self.w_s * spline
        if self.use_base:
            phi = phi + self.w_b * torch.nn.functional.silu(x).unsqueeze(-1)
        return phi

    def forward(self, x):
        return self.edge_outputs(x).sum(dim=1)                            # (n, out_dim)

    # -- changing the grid -------------------------------------------------------------

    @torch.no_grad()
    def _refit(self, new_knots, x):
        """
        Move every spline onto new_knots while keeping its shape (Appendix L, Eq. 18):
        evaluate the current splines at sample points, then least-squares fit coefficients
        on the new grid to those values. The base part w_b*silu(x) does not depend on the
        grid, so it is left alone.

        Sample points = the layer's actual inputs x  PLUS  a uniform sweep of each new grid
        range. The paper's Eq. 18 only says "x ~ p(x)"; using data alone leaves basis functions
        with no samples under them once G is large (e.g. G=200 with 1000 points), and then
        the least-squares problem does not pin them down. The sweep makes every basis
        function constrained, so the refit preserves the curve everywhere on the grid.
        """
        G_new = new_knots.shape[1] - 1 - 2 * self.k
        n_sweep = 4 * (G_new + self.k)
        lo, hi = new_knots[:, self.k], new_knots[:, -self.k - 1]                  # (in_dim,)
        u = torch.linspace(0, 1, n_sweep, dtype=x.dtype).unsqueeze(1)             # (n_sweep, 1)
        sweep = lo + u * (hi - lo)                                                # (n_sweep, in_dim)
        xs = torch.cat([x, sweep], dim=0)
        y_old = spline_eval(xs, self.knots, self.coeffs, self.k)                  # (n', in, out)
        new_coeffs = fit_spline_coeffs(xs, y_old, new_knots, self.k)
        self.knots = new_knots
        self.G = G_new
        self.coeffs = torch.nn.Parameter(new_coeffs)

    @torch.no_grad()
    def update_grid(self, x, keep_range=None):
        """Grid update (Sec 2.5): same G, grid moved to cover [min x_i, max x_i] for each input i.
        keep_range=(a, b): the grid always covers at least [a, b] as well. Used for the FIRST
        layer with the known input domain [-1, 1]: otherwise the grid shrinks to the range of
        the 1000 random training points, and test points just outside it are extrapolated
        (the boundary effect found at the checkpoint)."""
        lo, hi = x.min(dim=0).values, x.max(dim=0).values
        if keep_range is not None:
            lo, hi = torch.clamp(lo, max=keep_range[0]), torch.clamp(hi, min=keep_range[1])
        tiny = (hi - lo) < 1e-8          # an input that never varies: keep a non-empty grid
        lo, hi = torch.where(tiny, lo - 0.5, lo), torch.where(tiny, hi + 0.5, hi)
        self._refit(make_grid(self.G, self.k, lo, hi, n_dims=self.in_dim, dtype=x.dtype), x)

    @torch.no_grad()
    def extend_grid(self, G_new, x):
        """Grid extension (Sec 2.5, Appendix L): same range, G -> G_new intervals."""
        lo, hi = self.knots[:, self.k], self.knots[:, -self.k - 1]
        self._refit(make_grid(G_new, self.k, lo, hi, n_dims=self.in_dim, dtype=x.dtype), x)

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# 5. A KAN = KAN layers stacked
# ---------------------------------------------------------------------------

class KAN(torch.nn.Module):
    """
    widths = [n_0, n_1, ..., n_L], e.g. [2, 5, 1]: 2 inputs, 5 hidden nodes, 1 output.
    Layer l maps n_l -> n_{l+1}. Same G and k for every layer.

    Trainable parameters, per edge: (G + k) spline coefficients + w_b + w_s.
    Total = E * (G + k + 2) with E = sum_l n_l * n_{l+1} edges (E * (G + k + 1) without the
    base). The paper's "15G" for [2,5,1] (E = 15) is the leading term of this.
    """

    def __init__(self, widths, G=5, k=3, grid_range=(-1.0, 1.0), coef_std=0.1, use_base=True,
                 dtype=torch.float64):
        super().__init__()
        self.widths = list(widths)
        self.layers = torch.nn.ModuleList(
            KANLayer(a, b, G, k, grid_range, coef_std, use_base, dtype)
            for a, b in zip(self.widths[:-1], self.widths[1:])
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    @property
    def G(self):
        return self.layers[0].G

    def n_edges(self):
        return sum(a * b for a, b in zip(self.widths[:-1], self.widths[1:]))

    def n_params(self):
        return sum(layer.n_params() for layer in self.layers)

    @torch.no_grad()
    def update_grid(self, x, input_domain=None):
        """Update layer by layer: each layer's grid follows the inputs it actually receives,
        computed AFTER the previous layer has been updated. input_domain=(a, b) keeps the
        first layer's grid covering the whole known input domain (hidden layers have no
        known domain, so they always follow their activations)."""
        for i, layer in enumerate(self.layers):
            layer.update_grid(x, keep_range=input_domain if i == 0 else None)
            x = layer(x)

    @torch.no_grad()
    def extend_grid(self, G_new, x):
        for layer in self.layers:
            layer.extend_grid(G_new, x)
            x = layer(x)

    @torch.no_grad()
    def layer_inputs(self, x):
        """Inputs seen by every layer, for plotting edge functions: list of (n, n_l)."""
        out = []
        for layer in self.layers:
            out.append(x)
            x = layer(x)
        return out
