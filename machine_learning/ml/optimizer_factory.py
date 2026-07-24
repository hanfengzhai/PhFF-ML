"""Build PyTorch optimizers for phase-field surrogate training."""

from __future__ import annotations

import torch


class Lion(torch.optim.Optimizer):
    """Lion (EvoLved Sign Momentum) optimizer — sign-based alternative to Adam."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)
                exp_avg = state["exp_avg"]
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                update = exp_avg * beta1 + grad * (1.0 - beta1)
                p.add_(torch.sign(update), alpha=-lr)
                exp_avg.mul_(beta2).add_(grad, alpha=1.0 - beta2)
        return loss


def _build_muon(params, lr, weight_decay):
    try:
        from muon import MuonWithAuxAdam, SingleDeviceMuonWithAuxAdam
        import torch.distributed as dist
    except ImportError as exc:
        raise ImportError(
            "Muon optimizer requires the optional 'muon' package "
            "(pip install git+https://github.com/KellerJordan/Muon.git)."
        ) from exc
    matrix_params = [p for p in params if p.ndim >= 2]
    other_params = [p for p in params if p.ndim < 2]
    if not matrix_params:
        raise ValueError("Muon requires at least one 2D parameter tensor.")
    groups = [
        dict(params=matrix_params, use_muon=True, lr=lr, weight_decay=weight_decay),
        dict(
            params=other_params,
            use_muon=False,
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=weight_decay,
        ),
    ]
    # KellerJordan MuonWithAuxAdam requires an initialized process group.
    # Use the single-device variant for local / single-GPU training jobs.
    if dist.is_available() and dist.is_initialized():
        return MuonWithAuxAdam(groups)
    return SingleDeviceMuonWithAuxAdam(groups)


def build_optimizer(name, params, lr, weight_decay=0.0, sgd_momentum=0.9):
    """Return an optimizer for ``params`` with benchmark-friendly defaults."""
    key = str(name).lower()
    if key == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if key == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if key == "sgd":
        return torch.optim.SGD(
            params,
            lr=lr,
            momentum=sgd_momentum,
            nesterov=True,
            weight_decay=weight_decay,
        )
    if key == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=weight_decay, momentum=0.9)
    if key == "adagrad":
        return torch.optim.Adagrad(params, lr=lr, weight_decay=weight_decay)
    if key == "lion":
        return Lion(params, lr=lr, weight_decay=weight_decay)
    if key in ("muon", "nuon"):
        return _build_muon(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(
        f"Unknown optimizer '{name}'. "
        "Choose from: adam, adamw, sgd, rmsprop, adagrad, lion, muon."
    )


OPTIMIZER_CHOICES = ("adam", "adamw", "sgd", "rmsprop", "adagrad", "lion", "muon")
