"""
The synthetic test functions from the paper (Sec 4 "Toy datasets", Figure 5, Appendix N)
and one dataset builder shared by every experiment.

Fixed setup (instructor feedback item 4, the project plan): inputs ~ U[-1,1]^d, 1000 train / 1000 test.
The data seeds are separate from the model seed, so changing the model seed never changes
the data, and the test points are identical across every run that is compared.
"""

import math

import torch
from scipy.special import j0

TRAIN_SEED = 0      # training inputs
TEST_SEED = 1       # test inputs: never changes, so all runs share one test set


def f_bessel(x):            # 1. J0(20x), d = 1
    return torch.from_numpy(j0(20 * x[:, :1].numpy()))


def f_exp_sin(x):           # 2. exp(sin(pi x) + y^2), d = 2
    return torch.exp(torch.sin(math.pi * x[:, :1]) + x[:, 1:2] ** 2)


def f_product(x):           # 3. x y, d = 2
    return x[:, :1] * x[:, 1:2]


def f_exp_sin100(x):        # 4. exp((1/100) sum_i sin^2(pi x_i / 2)), d = 100
    return torch.exp(torch.sin(math.pi * x / 2).pow(2).mean(dim=1, keepdim=True))


def f_four_var(x):          # 5. exp(0.5 (sin(pi(x1^2 + x2^2)) + sin(pi(x3^2 + x4^2)))), d = 4
    # The text's formula (with pi and 1/2); Figure 5's label drops both. See NOTES.md.
    a = torch.sin(math.pi * (x[:, :1] ** 2 + x[:, 1:2] ** 2))
    b = torch.sin(math.pi * (x[:, 2:3] ** 2 + x[:, 3:4] ** 2))
    return torch.exp(0.5 * (a + b))


# name -> (function, input dimension d)
FUNCTIONS = {
    "bessel": (f_bessel, 1),
    "exp_sin": (f_exp_sin, 2),
    "product": (f_product, 2),
    "exp_sin100": (f_exp_sin100, 100),
    "four_var": (f_four_var, 4),
}


def make_dataset(name, n_train=1000, n_test=1000, dtype=torch.float64):
    """Returns dict with train_x (n_train, d), train_y (n_train, 1), test_x, test_y, plus settings."""
    f, d = FUNCTIONS[name]
    out = {"name": name, "d": d, "domain": [-1.0, 1.0], "n_train": n_train, "n_test": n_test,
           "train_seed": TRAIN_SEED, "test_seed": TEST_SEED}
    for split, n, seed in (("train", n_train, TRAIN_SEED), ("test", n_test, TEST_SEED)):
        g = torch.Generator().manual_seed(seed)
        x = 2 * torch.rand(n, d, generator=g, dtype=dtype) - 1          # U[-1,1]^d, random
        out[f"{split}_x"], out[f"{split}_y"] = x, f(x).to(dtype)
    return out
