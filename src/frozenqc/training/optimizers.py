"""Optimizer factory.

Purpose:
    Construct the configured optimizer (AdamW, SGD, Lion or LAMB) from
    configuration (TRAINING_ENGINE.md -> Optimizers). AdamW and SGD come from
    torch; Lion (Chen et al., 2023) and LAMB (You et al., 2020) are small, correct
    implementations added here because torch does not ship them.

Responsibilities:
    Object construction and two optimizer implementations. No training loop.

Dependencies:
    Standard library, torch, and the config layer.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch

from frozenqc.config.models import OptimizerConfig

_ADAMW = "adamw"
_SGD = "sgd"
_LION = "lion"
_LAMB = "lamb"


def buildOptimizer(
    config: OptimizerConfig, parameters: Iterable[torch.nn.Parameter]
) -> torch.optim.Optimizer:
    """Construct the configured optimizer over ``parameters``.

    Args:
        config: The optimizer configuration.
        parameters: The model parameters to optimise.

    Returns:
        A ready :class:`torch.optim.Optimizer`.
    """
    betas = (config.beta1, config.beta2)
    if config.name == _ADAMW:
        return torch.optim.AdamW(
            parameters, lr=config.learningRate, betas=betas, weight_decay=config.weightDecay
        )
    if config.name == _SGD:
        return torch.optim.SGD(
            parameters,
            lr=config.learningRate,
            momentum=config.momentum,
            weight_decay=config.weightDecay,
            nesterov=config.momentum > 0.0,
        )
    if config.name == _LION:
        return Lion(parameters, lr=config.learningRate, betas=betas, weightDecay=config.weightDecay)
    return Lamb(parameters, lr=config.learningRate, betas=betas, weightDecay=config.weightDecay)


class Lion(torch.optim.Optimizer):
    """Lion optimizer: sign-of-momentum updates with decoupled weight decay."""

    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        lr: float,
        betas: tuple[float, float],
        weightDecay: float,
    ) -> None:
        """Initialise Lion with learning rate, betas and decoupled weight decay."""
        defaults: dict[str, Any] = {"lr": lr, "betas": betas, "weightDecay": weightDecay}
        super().__init__(parameters, defaults)

    @torch.no_grad()
    def step(  # type: ignore[override]
        self, closure: Callable[[], float] | None = None
    ) -> float | None:
        """Perform one Lion optimisation step."""
        loss = _evaluateClosure(closure)
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                state = self.state[parameter]
                if not state:
                    state["momentum"] = torch.zeros_like(parameter)
                momentum = state["momentum"]
                parameter.mul_(1.0 - group["lr"] * group["weightDecay"])
                update = momentum.mul(beta1).add_(gradient, alpha=1.0 - beta1).sign_()
                parameter.add_(update, alpha=-group["lr"])
                momentum.mul_(beta2).add_(gradient, alpha=1.0 - beta2)
        return loss


class Lamb(torch.optim.Optimizer):
    """LAMB optimizer: layer-wise adaptive trust-ratio scaling on Adam updates."""

    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        lr: float,
        betas: tuple[float, float],
        weightDecay: float,
        eps: float = 1e-6,
    ) -> None:
        """Initialise LAMB with learning rate, betas, weight decay and epsilon."""
        defaults: dict[str, Any] = {
            "lr": lr,
            "betas": betas,
            "weightDecay": weightDecay,
            "eps": eps,
        }
        super().__init__(parameters, defaults)

    @torch.no_grad()
    def step(  # type: ignore[override]
        self, closure: Callable[[], float] | None = None
    ) -> float | None:
        """Perform one LAMB optimisation step."""
        loss = _evaluateClosure(closure)
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None:
                    self._stepParameter(group, parameter)
        return loss

    def _stepParameter(self, group: dict[str, Any], parameter: torch.nn.Parameter) -> None:
        """Apply the LAMB update to a single parameter."""
        gradient = parameter.grad
        beta1, beta2 = group["betas"]
        state = self.state[parameter]
        if not state:
            state["step"] = 0
            state["mean"] = torch.zeros_like(parameter)
            state["variance"] = torch.zeros_like(parameter)
        state["step"] += 1
        mean, variance = state["mean"], state["variance"]
        mean.mul_(beta1).add_(gradient, alpha=1.0 - beta1)
        variance.mul_(beta2).addcmul_(gradient, gradient, value=1.0 - beta2)
        meanHat = mean / (1.0 - beta1 ** state["step"])
        varianceHat = variance / (1.0 - beta2 ** state["step"])
        update = meanHat / (varianceHat.sqrt() + group["eps"])
        if group["weightDecay"] != 0.0:
            update = update.add(parameter, alpha=group["weightDecay"])
        parameter.add_(update, alpha=-group["lr"] * _trustRatio(parameter, update))


def _trustRatio(parameter: torch.Tensor, update: torch.Tensor) -> float:
    """Return the LAMB trust ratio ``|w| / |update|`` (1.0 when either norm is 0)."""
    weightNorm = float(parameter.norm())
    updateNorm = float(update.norm())
    if weightNorm > 0.0 and updateNorm > 0.0:
        return weightNorm / updateNorm
    return 1.0


def _evaluateClosure(closure: Callable[[], float] | None) -> float | None:
    """Re-evaluate the model through ``closure`` under grad, if one was provided."""
    if closure is None:
        return None
    with torch.enable_grad():
        return closure()
