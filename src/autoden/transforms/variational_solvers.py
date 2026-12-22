"""
Variational algorithms for solving denoising problems.
"""

from abc import ABC, abstractmethod
from copy import deepcopy

import torch as pt

from autoden.transforms.custom_filters import ConvolutionalDecompositionBase

State = dict[str, pt.Tensor]


class LearnableRegularizer(pt.nn.Module, ABC):
    """Base regularizer class."""

    fb: ConvolutionalDecompositionBase

    def set_parameters(self, new_params: list[pt.nn.Parameter]) -> None:
        for (name, _), param in zip(self.named_parameters(), new_params):
            # Split the name into parts (e.g., "0.weight" -> ["0", "weight"])
            parts = name.split('.')
            module = self
            # Traverse the module hierarchy
            for part in parts[:-1]:
                module = getattr(module, part)
            # Set the final attribute (e.g., "weight")
            setattr(module, parts[-1], param if isinstance(param, pt.nn.Parameter) else pt.nn.Parameter(param))

    @abstractmethod
    def primal_prox(self, y: pt.Tensor, scale: float = 1.0) -> pt.Tensor:
        """Compute the primal proximal of the regularizer.

        Parameters
        ----------
        y : pt.Tensor
            The input vector
        scale : float, optional
            The step length, by default 1.0

        Returns
        -------
        pt.Tensor
            The result of the proximal
        """

    @abstractmethod
    def prox(self, x: pt.Tensor, scale: float = 1.0) -> pt.Tensor:
        """Compute the proximal gradient step of the regularizer.

        Parameters
        ----------
        x : pt.Tensor
            The input vector
        scale : float, optional
            The step length, by default 1.0

        Returns
        -------
        pt.Tensor
            The result of the proximal
        """


class Solver(ABC):
    """
    Abstract interface for iterative reconstruction solvers.

    Every solver must implement:
        step(state, y, reg, params)    -> State   [one iteration, differentiable]
        init_state(y, reg, params)     -> State   [initialise state]
        state_to_image(state)          -> Tensor  [extract primal image]

    The `params` dict is produced by reg.build_params() and contains the
    currently active tensors (with or without grad depending on training phase).
    """

    iterations: int

    def __init__(self) -> None:
        self.iterations = 1

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def info(self) -> str: ...

    @abstractmethod
    def step(self, state: State, y: pt.Tensor, reg: LearnableRegularizer) -> State: ...

    @abstractmethod
    def init_state(self, y: pt.Tensor, reg: LearnableRegularizer) -> State: ...

    @abstractmethod
    def state_to_image(self, state: State) -> pt.Tensor: ...

    @abstractmethod
    def process(self, y: pt.Tensor, reg: LearnableRegularizer) -> pt.Tensor: ...

    def to_fixed_point(self, y: pt.Tensor, reg: LearnableRegularizer, max_iterations: int = 100, tol: float = 1e-6) -> State:
        """Run to approximate fixed point (no gradient tracking)."""
        # Detach all params for the forward pass
        reg_detached = deepcopy(reg)
        for p in reg_detached.parameters():
            p.detach_()
        state = self.init_state(y.detach(), reg_detached)
        with pt.no_grad():
            for ii in range(max_iterations):
                state_new = self.step(state, y.detach(), reg_detached)
                x_new = self.state_to_image(state_new)
                x_old = self.state_to_image(state)
                if (x_new - x_old).norm() < tol * (1.0 + x_old.norm()):
                    # print(f"found state at {ii = }, {(x_new - x_old).norm() = }, {x_new.norm() = }, {x_old.norm() = }")
                    return state_new
                state = state_new
            # print(f"found state at {ii = }, {(x_new - x_old).norm() = }")
        return state

    def flatten_state(self, state: State) -> pt.Tensor:
        """Flatten all state tensors into a single 1D vector."""
        return pt.cat([v.flatten() for v in state.values()])

    def unflatten_state(self, flat: pt.Tensor, template: State) -> State:
        """Reconstruct state dict from flat vector using template for shapes."""
        out = {}
        offset = 0
        for k, v in template.items():
            n = v.numel()
            out[k] = flat[offset : offset + n].view_as(v)
            offset += n
        return out


class ProxSolver(Solver):
    """
    Proximal Gradient Solver for optimization problems.

    This solver implements the proximal gradient method for solving optimization
    problems of the form: min_x 1/2||x - y||^2 + R(x), where R(x) is a regularizer
    defined by the Regularizer class.

    The solver performs a single proximal gradient step to update the solution.
    """

    @property
    def name(self) -> str:
        return "Prox"

    @property
    def info(self) -> str:
        return self.name

    def init_state(self, y: pt.Tensor, reg: LearnableRegularizer) -> dict[str, pt.Tensor]:
        return {'x': y.clone()}

    def state_to_image(self, state: State) -> pt.Tensor:
        return state['x']

    def process(self, y: pt.Tensor, reg: LearnableRegularizer) -> pt.Tensor:
        state = self.init_state(y, reg)
        return self.step(state, y, reg)["x"]

    def step(self, state: State, y: pt.Tensor, reg: LearnableRegularizer) -> dict[str, pt.Tensor]:
        x = state['x']

        x_new = reg.prox(x, 1.0)

        return {'x': x_new}


class PDHGSolver(Solver):
    """
    PDHG (Chambolle-Pock) for denoising:  min_x  1/2||x - y||^2 + R(Wx)

    Primal:  x^{k+1} = (x^k - tau*W^T p^{k+1} + tau*y) / (1 + tau)
    Dual:    p^{k+1} = p^k + sigma*W*xbar^k  - sigma*prox_{(1/sigma)*R^*}(...)
                     = dual_shrink(p^k + sigma*W*xbar^k, sigma, lam, delta)
             via Moreau: p_new = u - sigma*prox_{(lam/sigma)*phi}(u/sigma)
                 where u = p + sigma*W*xbar and prox can be HuberProx or SoftThresh
    Extrapolation:  xbar = 2*x_new - x

    State: {'x': ..., 'p': ..., 'xbar': ...}
           p is in coefficient domain.

    Step size condition: tau * sigma * ||W||_op^2 <= 1
    Safe default: tau = sigma = 0.95
    """

    iterations: int

    def __init__(self, iterations: int = 100) -> None:
        super().__init__()
        self.iterations = iterations

    @property
    def name(self) -> str:
        return "PDHG"

    @property
    def info(self) -> str:
        return self.name + f"(it={self.iterations})"

    def init_state(self, y: pt.Tensor, reg: LearnableRegularizer) -> dict[str, pt.Tensor]:
        with pt.no_grad():
            p = pt.zeros_like(reg.fb.analyze(y), device=y.device)
        return {'x': y.clone(), 'p': p, 'xbar': y.clone()}

    def state_to_image(self, state: State) -> pt.Tensor:
        return state['x']

    def process(self, y: pt.Tensor, reg: LearnableRegularizer) -> pt.Tensor:
        state = self.init_state(y, reg)
        for ii in range(self.iterations):
            state = self.step(state, y, reg)
        return state["x"]

    def step(self, state: State, y: pt.Tensor, reg: LearnableRegularizer) -> dict[str, pt.Tensor]:
        x, p, xbar = state['x'], state['p'], state['xbar']

        # We're using normalized operators, so m_ = 1.0
        tau = sigma = m_ = 0.95

        # Dual update, through Moreau decomposition
        # - prox_{sigma*(scale*R)^*}(u) = u - sigma*prox_{(lam/sigma)*phi}(u/sigma)
        u = p + sigma * reg.fb.analyze(xbar)  # u in coeff domain
        # - prox_{(lam/sigma)*phi}(u/sigma): use prox on u/sigma with lam=m*lam/sigma
        p_new = u - sigma * reg.primal_prox(u / sigma, m_ / sigma)

        # Primal update
        WTp = reg.fb.synthesize(p_new)
        x_new = (x - tau * WTp + tau * y) / (1.0 + tau)

        # Extrapolation
        xbar_new = 2.0 * x_new - x

        return {'x': x_new, 'p': p_new, 'xbar': xbar_new}


class FISTASolver(Solver):
    """
    FISTA (accelerated proximal gradient) for denoising: min_x  1/2||x - y||^2 + R(x)

    Gradient step:  grad_f(z) = z - y           (f smooth, L = 1)
    Primal update:  x^{k+1} = prox_{(1/L)*R}(z^k - (1/L)*grad_f(z^k))
                            = reg.prox(z^k - (1/L)*(z^k - y), 1/L)

    Momentum:       t^{k+1} = (1 + sqrt(1 + 4*(t^k)^2)) / 2
                    z^{k+1} = x^{k+1} + ((t^k - 1) / t^{k+1}) * (x^{k+1} - x^k)

    State: {'x': ..., 'z': ..., 't': ...}
           't' is kept as a 0-d tensor so it fits the State = dict[str, pt.Tensor] contract.

    Parameters
    ----------
    iterations : number of FISTA iterations to run in `process`
    lip_const  : Lipschitz constant L of grad f; defaults to 1.0 to match
                 the normalized data term used elsewhere in this module.
    """

    iterations: int

    def __init__(self, iterations: int = 100, lip_const: float = 1.0) -> None:
        super().__init__()
        self.iterations = iterations
        self.lip_const = lip_const

    @property
    def name(self) -> str:
        return "FISTA"

    @property
    def info(self) -> str:
        return self.name + f"(it={self.iterations})"

    def init_state(self, y: pt.Tensor, reg: LearnableRegularizer) -> dict[str, pt.Tensor]:
        t0 = pt.ones((), device=y.device, dtype=y.dtype)
        return {'x': y.clone(), 'z': y.clone(), 't': t0}

    def state_to_image(self, state: State) -> pt.Tensor:
        return state['x']

    def process(self, y: pt.Tensor, reg: LearnableRegularizer) -> pt.Tensor:
        state = self.init_state(y, reg)
        for ii in range(self.iterations):
            state = self.step(state, y, reg)
        return state["x"]

    def step(self, state: State, y: pt.Tensor, reg: LearnableRegularizer) -> dict[str, pt.Tensor]:
        x, z, t = state['x'], state['z'], state['t']

        step_size = 1.0 / self.lip_const

        # Gradient step on the smooth data term, evaluated at the extrapolated point
        grad = z - y
        x_new = reg.prox(z - step_size * grad, step_size)

        # Nesterov momentum update
        t_new = (1.0 + pt.sqrt(1.0 + 4.0 * t**2)) / 2.0
        z_new = x_new + ((t - 1.0) / t_new) * (x_new - x)

        return {'x': x_new, 'z': z_new, 't': t_new}
