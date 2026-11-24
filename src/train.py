"""
Shared training loop for my KAN and the MLP baseline.

One "step" means one optimizer.step() call. For LBFGS that is up to 20 inner iterations
(torch's default max_iter), the same convention pykan's model.fit() uses, so "200 steps"
means the same amount of work in both.

Metrics recorded at every logged step (instructor feedback item 6: always say which):
  train_rmse / test_rmse          = sqrt(mean of squared errors)    <- "mean-based RMSE"
  test_rmse_median                = sqrt(median of squared errors)  <- the paper's Fig. 19 variant
"""

import random
import time

import numpy as np
import torch


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rmse(pred, y):
    return float(((pred - y) ** 2).mean().sqrt())


def rmse_median(pred, y):
    return float(((pred - y) ** 2).median().sqrt())


def make_optimizer(model, name, lr):
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "lbfgs":
        # Settings matched to pykan's fit() so the hand-check compares like with like
        # (consulted, see NOTES.md): lr=1, history 10, strong-Wolfe line search, and
        # tolerances set so tiny that LBFGS never stops early on its own.
        return torch.optim.LBFGS(params, lr=lr, history_size=10, line_search_fn="strong_wolfe",
                                 tolerance_grad=1e-32, tolerance_change=1e-32)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    raise ValueError(name)


@torch.no_grad()
def evaluate(model, data):
    p_tr, p_te = model(data["train_x"]), model(data["test_x"])
    return {"train_rmse": rmse(p_tr, data["train_y"]),
            "test_rmse": rmse(p_te, data["test_y"]),
            "test_rmse_median": rmse_median(p_te, data["test_y"])}


def fit(model, data, steps, opt="lbfgs", lr=1.0, grid_update_every=5, grid_update_until=50,
        log_every=1, history=None, step_offset=0, t_offset=0.0, plateau_patience=None,
        time_budget=None, input_domain=None):
    """
    Train for `steps` full-batch steps. If the model has a grid (a KAN), update the grid from
    the training inputs every `grid_update_every` steps during the first `grid_update_until`
    steps (pykan's fit() default schedule; the paper gives no frequency). Set
    grid_update_every=0 to keep the grid fixed.

    A grid update replaces the spline coefficients, so the optimizer is rebuilt after each
    one: LBFGS's stored curvature history refers to the old coefficients.

    Two optional early stops (both recorded in the history as "stopped"):
      plateau_patience = P : stop once the training loss has changed by less than 1e-12
                             (relative) for P consecutive steps - LBFGS has converged, and
                             further steps would only repeat the same value.
      time_budget = T      : stop once training time (excluding evaluation) reaches T seconds
                             - used for the matched wall-clock comparison in Phase 3.
    input_domain = (a, b): passed to the KAN's grid update so the first layer's grid never
                           shrinks inside the known input domain (post-checkpoint boundary fix).

    Returns the history list: one dict per logged step.
    """
    history = [] if history is None else history
    x, y = data["train_x"], data["train_y"]
    has_grid = hasattr(model, "update_grid")
    optimizer = make_optimizer(model, opt, lr)
    train_time = t_offset   # wall-clock of training only; evaluation time is excluded

    def closure():
        optimizer.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        return loss

    prev_loss, flat_steps, stop_reason = None, 0, None
    for s in range(steps):
        t0 = time.perf_counter()
        if has_grid and grid_update_every and s % grid_update_every == 0 and s < grid_update_until:
            if input_domain is None:
                model.update_grid(x)
            else:   # keep the first layer's grid on the full input domain (boundary fix)
                model.update_grid(x, input_domain=input_domain)
            optimizer = make_optimizer(model, opt, lr)
        if opt == "lbfgs":
            loss = float(optimizer.step(closure))   # loss at the start of this step
        else:
            loss = float(closure())
            optimizer.step()
        train_time += time.perf_counter() - t0

        if plateau_patience:
            same = prev_loss is not None and abs(loss - prev_loss) <= 1e-12 * max(abs(prev_loss), 1e-300)
            flat_steps = flat_steps + 1 if same else 0
            prev_loss = loss
            if flat_steps >= plateau_patience:
                stop_reason = "plateau"
        if time_budget is not None and train_time >= time_budget:
            stop_reason = "time_budget"

        if (s + 1) % log_every == 0 or s == steps - 1 or stop_reason:
            row = {"step": step_offset + s + 1, "seconds": train_time}
            if has_grid:
                row["G"] = model.G
            row.update(evaluate(model, data))
            history.append(row)
            if not np.isfinite(row["train_rmse"]):
                row["diverged"] = True
                break
        if stop_reason:
            history[-1]["stopped"] = stop_reason
            break
    return history


def fit_with_grid_extension(model, data, G_schedule, steps_per_grid, on_stage_end=None, **kw):
    """
    The paper's recipe (Sec 4, Appendix L): train at G_schedule[0], then extend the grid to the
    next G every `steps_per_grid` steps. Each stage is a fresh fit() call, so grid updates run
    again at the start of each stage (as with pykan's refine() followed by fit()).
    on_stage_end(model, last_history_row), if given, is called after every stage.
    """
    history, t = [], 0.0
    for i, G in enumerate(G_schedule):
        if G != model.G:
            model.extend_grid(G, data["train_x"])
        fit(model, data, steps_per_grid, history=history, step_offset=i * steps_per_grid,
            t_offset=t, **kw)
        t = history[-1]["seconds"]
        if on_stage_end is not None:
            on_stage_end(model, history[-1])
        if history[-1].get("diverged"):
            break
    return history
