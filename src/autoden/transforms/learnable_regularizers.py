"""
Learnable filters for custom decompositions.
"""

import math
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch as pt
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from torch.utils.data import DataLoader
from tqdm.auto import tqdm, trange

from autoden.algorithms.datasets import AugmentationGaussianNoise, DatasetNumpy, DatasetsList, get_flip_axes, get_flip_dims
from autoden.transforms.custom_filters import ConvolutionalDecompositionBase
from autoden.transforms.learnable_filters import LearnableParsevalFilterBank
from autoden.transforms.variational_solvers import ProxSolver, Regularizer, Solver

eps = float(np.finfo(np.float32).eps)


class LearnableRegularizerL1(nn.Module, Regularizer):
    """
    R(x) = sum_i{ lambda_i ||q_i * x||_1 }

    Proximal operator (ADMM / proximal-gradient style):
        prox_{scale * R}(v) = v - (1/m) * W^T * SoftThresh_{m * scale * lambda}(Wv)

    Dual proximal operator (PDHG style, on the dual variable u):
        prox_{sigma * (scale * R)^T}(u) = clamp(u, -scale * lambda, scale * lambda)
    """

    fb: ConvolutionalDecompositionBase
    fix_dc: bool
    isotropic: bool

    log_lambda: pt.Tensor

    def __init__(
        self,
        filterbank: ConvolutionalDecompositionBase,
        lambda_init: float | NDArray | pt.Tensor = 0.05,
        fix_dc: bool = True,
        isotropic: bool = False,
    ):
        super().__init__()
        self.fb = filterbank
        self.fix_dc = fix_dc
        self.isotropic = isotropic

        m = filterbank.m
        n_dims = filterbank.n_dims
        ones_k = (1,) * n_dims

        if isinstance(lambda_init, float):
            lambda_init = pt.full((1, m, *ones_k), lambda_init)
            if not fix_dc:
                lambda_init[0, 0] *= 0.01
        elif isinstance(lambda_init, (np.ndarray, pt.Tensor)):
            if isinstance(lambda_init, np.ndarray):
                lambda_init = pt.tensor(lambda_init)
            if lambda_init.numel() != m:
                raise ValueError(f"The number of `lambda_init` should be: {m}, but {lambda_init.numel()} found instead.")
            kernels = filterbank.get_kernels()
            lambda_init = lambda_init.to(kernels.device, dtype=kernels.dtype).view((1, m, *ones_k))
        else:
            raise ValueError("Parameter `init_lambda` should be one of: float | NDArray | pt.Tensor")
        self.log_lambda = nn.Parameter(lambda_init.log())

    @property
    def lambdas(self) -> pt.Tensor:
        """lambda_i > 0, shape (1, m, 1, 1). DC channel forced to 0 if fix_dc."""
        lam = self.log_lambda.exp()
        if self.fix_dc:
            mask = pt.ones_like(lam)
            mask[0, 0] = 0.0
            lam = lam * mask
        return lam

    def get_params_vectors(self) -> dict[str, NDArray]:
        """Return the current parameters as NumPy NDArray."""
        return {"lambdas": self.lambdas.detach().squeeze().cpu().numpy().copy()}

    def trainable_params(self) -> list:
        """Return only the genuinely trained parameters. This includes the fb.A matrix, if fb is a learnable filterbank."""
        params = [self.log_lambda]
        if isinstance(self.fb, LearnableParsevalFilterBank):
            params += self.fb.trainable_params()
        return params

    # Primal prox
    def primal_prox(self, y: pt.Tensor, scale: float = 1.0) -> pt.Tensor:
        lam = self.lambdas * scale
        if self.isotropic:
            sqrt_lams_1 = pt.sqrt(self.lambdas.detach())
            y_w2n = pt.linalg.vector_norm(sqrt_lams_1 * y, dim=1, keepdims=True)
            y_st = y * F.relu(1 - lam / pt.maximum(y_w2n, pt.tensor(1e-6)))
        else:
            y_st = pt.sign(y) * F.relu(y.abs() - lam)
        return y_st

    # ADMM / proximal-gradient prox
    def prox(self, x: pt.Tensor, scale: float = 1.0) -> pt.Tensor:
        """
        prox_{scale * R}(v) = v - (1/m) * W^T * SoftThresh_{m * scale * lambda}(Wv)

        Exact when FF^T = I_m AND spectral flatness holds (cond. A + B).
        Approximate (boundary only) when only cond. A holds.
        """
        Wv = self.fb.analyze(x)
        Wv_st = self.primal_prox(Wv, scale)
        shrinkage = Wv - Wv_st
        return x - self.fb.synthesize(shrinkage)

    # PDHG's style dual prox
    def dual_prox(self, u: pt.Tensor, scale: float = 1.0) -> pt.Tensor:
        """
        prox_{sigma * (scale * R)^T}(u) = clamp(u, -scale * lambda, scale * lambda)

        This is the Moreau-dual proximal, used in the PDHG dual update:
            u <- dual_prox(u + sigma * Wx,  scale=1)    with lambda already encoded
        or equivalently clamp(u + sigma * Wx, -lambda, lambda) for the problem: lambda * ||Wx||_1.

        The clamp bound passed here is scale * lambda_i per channel i.
        """
        lam = self.lambdas * scale
        if self.isotropic:
            sqrt_lams_1 = pt.sqrt(self.lambdas.detach())
            inds_valid = sqrt_lams_1.squeeze() > 0.0
            u_w2n = pt.linalg.vector_norm(u[:, inds_valid] / sqrt_lams_1[:, inds_valid], dim=1, keepdims=True)
            return lam * u / pt.maximum(pt.tensor(1.0), u_w2n)
        else:
            return u.clamp(min=-lam, max=lam)

    def evaluate(self, x: pt.Tensor) -> pt.Tensor:
        """R(x) per batch element, shape (B,)."""
        axes = [*range(1, self.fb.n_dims + 2)]
        return (self.lambdas * self.fb.analyze(x).abs()).sum(dim=tuple(axes))

    @pt.no_grad()
    def print_params(self, freq_norm: int = 2, sort_by_freq: bool = False):
        n_p = sum(p.numel() for p in self.trainable_params())
        print(f"\nRegularizer: {self.__class__.__name__} (n. params: {n_p}):")

        if isinstance(self.fb, LearnableParsevalFilterBank):
            freqs = self.fb.get_filter_freq(ord=freq_norm)
        else:
            freqs = None
        params = self.get_params_vectors()
        print(f"  {'ch':>3}  l_{freq_norm}(f/f_N)" + "".join([f"  {n:>10}" for n, _ in params.items()]))
        inds = np.argsort(freqs) if freqs is not None and sort_by_freq else np.arange(self.fb.m)
        for ii in inds:
            tag = " [DC]" if (ii == 0 and self.fix_dc) else ""
            f = f"{freqs[ii]:.3}" if freqs is not None else "-"
            print(f"  {ii:>3}  {f:>10}" + "".join([f"  {p[ii]:>10.5f}" for _, p in params.items()]) + tag)


def huber_loss(v: pt.Tensor, lam: pt.Tensor, delta: pt.Tensor) -> pt.Tensor:
    v_abs = v.abs()
    l2_loss = v_abs**2 / (2 * delta)
    l1_loss = v_abs - (delta / 2)
    return lam * pt.where(v_abs <= delta, l2_loss, l1_loss)


def huber_prox(v: pt.Tensor, lam: pt.Tensor, delta: pt.Tensor) -> pt.Tensor:
    """
    Proximal operator of  lam * phi_delta  applied element-wise.

    prox_{lam*phi_delta}(v) =
        delta/(delta+lam) * v      if |v| <= delta + lam   (scaled shrinkage)
        v - lam*sign(v)            if |v| >  delta + lam   (soft threshold)

    All inputs broadcast freely.
    Differentiable w.r.t. v, lam, delta.
    """
    v_abs = v.abs()
    thresh = delta + lam
    # Scaled shrinkage branch (quadratic region of Huber)
    shrunk = (delta / thresh) * v
    # Soft-threshold branch (linear region of Huber)
    soft = (v_abs - lam).clamp(min=0.0) * v.sign()
    return pt.where(v_abs <= thresh, shrunk, soft)


def huber_moreau_prox(u: pt.Tensor, sigma: float, lam: pt.Tensor, delta: pt.Tensor) -> pt.Tensor:
    """
    Proximal operator of  sigma * (lam*phi_delta)^*  via Moreau decomposition:

        prox_{sigma*f^*}(u) = u - sigma * prox_{f/sigma}(u/sigma)

    Used in the PDHG dual update.
    Differentiable w.r.t. u, lam, delta.
    """
    return u - sigma * huber_prox(u / sigma, lam / sigma, delta)


class LearnableRegularizerHuber(LearnableRegularizerL1):
    """
    R(x) = \\sum_i \\sum_n  lambda_i * phi_{delta_i}((q_i * x)[n])

    with {q_i} forming a Parseval filterbank (T T^T = I).

    Learnable parameters:
        log_lam   : (1, m, 1, 1)  - log(lambda_i), all channels
        log_delta : (1, m, 1, 1)  - log(delta_i),  all channels

    The DC/constant filter (channel 0) is handled by fix_dc=True, which
    sets lambda_0 = 0 (no regularization of the mean coefficient).

    Parameters
    ----------
    filterbank   : ConvolutionalDecompositionBase
    lambda_init  : initial value for all lambda_i
    delta_init   : initial value for all delta_i
    fix_dc       : if True, lambda_0 = 0 always (DC channel unpenalized)
    """

    log_delta: pt.Tensor
    delta_floor: float

    def __init__(
        self,
        filterbank: ConvolutionalDecompositionBase,
        lambda_init: float | NDArray | pt.Tensor = 0.05,
        delta_init: float | NDArray | pt.Tensor = 0.1,
        delta_floor: float = eps,
        fix_dc: bool = True,
    ):
        super().__init__(filterbank=filterbank, lambda_init=lambda_init, fix_dc=fix_dc, isotropic=False)
        m = filterbank.m
        ones_k = (1,) * filterbank.n_dims

        if isinstance(delta_init, float):
            delta_init = pt.full((1, m, *ones_k), delta_init)
        elif isinstance(delta_init, (np.ndarray, pt.Tensor)):
            if isinstance(delta_init, np.ndarray):
                delta_init = pt.tensor(delta_init)
            if delta_init.numel() != m:
                raise ValueError(f"The number of `delta_init` should be: {m}, but {delta_init.numel()} found instead.")
            kernels = filterbank.get_kernels()
            delta_init = delta_init.to(kernels.device, dtype=kernels.dtype).view((1, m, *ones_k))
        else:
            raise ValueError("Parameter `init_lambda` should be one of: float | NDArray | pt.Tensor")
        self.log_delta = nn.Parameter(delta_init.log())
        self.delta_floor = delta_floor

    @property
    def deltas(self) -> pt.Tensor:
        """delta_i > 0, shape (1, m, 1, 1)."""
        return self.log_delta.exp().clamp(min=self.delta_floor)

    def get_params_vectors(self) -> dict[str, NDArray]:
        params = super().get_params_vectors()
        params.update({"deltas": self.deltas.detach().squeeze().cpu().numpy().copy()})
        return params

    def trainable_params(self) -> list:
        """Return only the genuinely trained parameters. This includes the fb.A matrix, if fb is a learnable filterbank."""
        return super().trainable_params() + [self.log_delta]

    # Primal prox
    def primal_prox(self, y: pt.Tensor, scale: float = 1.0) -> pt.Tensor:
        return huber_prox(y, self.lambdas * scale, self.deltas)

    #  ADMM / proximal-gradient prox
    def prox(self, x: pt.Tensor, scale: float = 1.0) -> pt.Tensor:
        """
        prox_{scale*R}(v) in IMAGE domain.

        For stride-k Parseval (T T^T = I):
            prox_{scale*R}(v) = T · prox_{scale*Phi}(T^T v)

        i.e. analyse into coefficient domain, apply per-channel Huber prox,
        synthesise back. Exact because T is an isometry.
        """
        Ttv = self.fb.analyze(x)  # (B, m, h, w)
        prxd = self.primal_prox(Ttv, scale)
        return self.fb.synthesize(prxd)  # (B, C, H, W)

    # PDHG's style dual prox
    def dual_prox(self, u: pt.Tensor, scale: float = 1.0) -> pt.Tensor:
        """
        prox_{sigma * (scale * R)^T}(u) = clamp(u, -scale * lambda, scale * lambda)

        This is the Moreau-dual proximal, used in the PDHG dual update:
            u <- dual_prox(u + sigma * Wx,  scale=1)    with lambda already encoded
        or equivalently clamp(u + sigma * Wx, -lambda, lambda) for the problem: lambda * ||Wx||_1.

        The clamp bound passed here is scale * lambda_i per channel i.
        """
        return huber_moreau_prox(u, scale, self.lambdas, self.deltas)

    def evaluate(self, x: pt.Tensor) -> pt.Tensor:
        """R(x) per batch element, shape (B,)."""
        axes = [*range(1, self.fb.n_dims + 2)]
        v = self.fb.analyze(x)
        return huber_loss(v, self.lambdas, self.deltas).sum(dim=tuple(axes))


def train_denoising_unroll(
    regularizer: LearnableRegularizerL1,
    data_trn: NDArray,  # clean images
    data_val: NDArray,  # clean images
    sigma: float = 25.0 / 255.0,
    n_epochs: int = 50,
    batch_size: int = 16,
    lr: float = 1e-3,
    sched_starts: int = 0,
    sparsity_penalty: float | None = None,
    flip_axes: Sequence[int] | None = None,
    use_interior: bool = True,
    solver: Solver = ProxSolver(),
    device: str = "cuda" if pt.cuda.is_available() else "cpu",
    verbose: bool = True,
) -> tuple[LearnableRegularizerL1, dict[str, NDArray]]:
    """
    Learn the weights lambda_i (and possibly the filters) by minimizing the MSE denoising loss:

        L = E[||prox_R(x + epsilon) - x||^2]     epsilon ~ N(0, sigma^2 * I)

    You could re-run this phase for different sigma values without relearning filters.

    Parameters
    ----------
    regularizer : ParsevalL1Regularizer
        The regularizer class to train.
    data_trn : NDArray
        Clean training images.
    data_val : NDArray
        Clean validation images.
    sigma : float, optional
        Noise standard deviation to calibrate for (default is 25.0 / 255.0).
    n_epochs : int, optional
        Number of training epochs (default is 50).
    batch_size : int, optional
        Batch size for training (default is 16).
    lr : float, optional
        Learning rate (default is 1e-3).
    sched_starts : int, optional
        Epoch at which the learning rate scheduler starts (default is 0).
    device : str, optional
        Device to use for training (default is "cuda" if available, else "cpu").
    verbose : bool, optional
        Whether to print training progress (default is True).

    Returns
    -------
    tuple[ParsevalL1Regularizer, NDArray]
        A tuple containing the trained regularizer and the training history.
    """
    reg = regularizer.to(device)

    trn_dset = DatasetNumpy(data_trn, device, pre_load_device=False)
    trn_dsets_list = DatasetsList([trn_dset, trn_dset], augmentation=["rot", AugmentationGaussianNoise(sigma)])  # "flip",

    val_dset = DatasetNumpy(data_val, device, pre_load_device=False)
    val_dsets_list = DatasetsList([val_dset, val_dset], augmentation=["rot", AugmentationGaussianNoise(sigma)])  # "flip",

    trn_dl = DataLoader(trn_dsets_list, batch_size=batch_size, shuffle=True, num_workers=0)
    # , pin_memory=(device == "cuda")
    val_dl = DataLoader(val_dsets_list, batch_size=batch_size, shuffle=False, num_workers=0)

    opt = pt.optim.Adam(reg.trainable_params(), lr=lr)
    if sched_starts > 0:
        sch = pt.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    else:
        sch = None

    reg_pars_names = [k for k, _ in reg.get_params_vectors().items()]
    history = {"loss_trn": [], "loss_val": []}
    history.update({n: [] for n in reg_pars_names})

    if verbose:
        n_p = sum(p.numel() for p in reg.trainable_params())
        print(f"Denoising-based training ({sigma=:.4f}) for filter bank: k={reg.fb.k}, m={reg.fb.m}, n. params: {n_p}")
        print(
            f"  Filters: {'learning' if isinstance(reg.fb, LearnableParsevalFilterBank) else 'FROZEN'}"
            f"  |  lambda_i: learning  |  fix_dc={reg.fix_dc}  |  Solver: {solver.info}"
        )

    slices = tuple([slice(0, 1)] * 2 + [slice(reg.fb.k, -reg.fb.k)] * reg.fb.n_dims) if use_interior else None

    flips = get_flip_dims(reg.fb.n_dims) if flip_axes is None else get_flip_axes(flip_axes)

    for epoch in trange(1, n_epochs + 1, desc="Training"):
        reg.train()
        total_trn = 0.0
        for noisy, clean in trn_dl:
            opt.zero_grad()

            for flip_dim in flips:
                noisy_flip = pt.flip(noisy, flip_dim)
                clean_flip = pt.flip(clean, flip_dim)

                denoised = solver.process(noisy_flip, reg=reg)
                # denoised = reg.prox(noisy_flip)
                if slices is not None:
                    clean_flip = clean_flip[slices]
                    denoised = denoised[slices]
                loss = F.mse_loss(denoised, clean_flip) / len(flips)

                if sparsity_penalty is not None:
                    Wx = reg.fb.analyze(clean_flip)[:, 1:]  # (B, m, H, W)
                    loss_trn = Wx.abs().mean()
                    loss += sparsity_penalty * pt.linalg.vector_norm(Wx) / (len(flips) * Wx.shape[0])

                loss.backward()
                total_trn += loss.item()
            opt.step()
        if sch is not None:
            sch.step()
        loss_trn = total_trn / len(trn_dl)

        # ── validate ────────────────────────────────────────────────────────
        reg.eval()
        total_val = 0.0
        with pt.no_grad():
            for noisy, clean in val_dl:
                for flip_dim in flips:
                    noisy_flip = pt.flip(noisy, flip_dim)
                    clean_flip = pt.flip(clean, flip_dim)

                    denoised = solver.process(noisy_flip, reg=reg)
                    # denoised = reg.prox(noisy_flip)
                    if slices is not None:
                        clean_flip = clean_flip[slices]
                        denoised = denoised[slices]
                    total_val += F.mse_loss(denoised, clean_flip).item() / len(flips)

        loss_val = total_val / max(len(val_dl), 1)

        history["loss_trn"].append(loss_trn)
        history["loss_val"].append(loss_val)
        all_pars = reg.get_params_vectors()
        for n, p in all_pars.items():
            history[n].append(p)

        if verbose and (epoch % 10 == 0 or epoch == 1):
            psnr = -10 * math.log10(loss_val + 1e-12)

            pars_strings = [f"{n[0]}_0={p[0]:.5f} {n[0]}=[{p[1:].min():.5f}, {p[1:].max():.5f}]" for n, p in all_pars.items()]

            print(
                f"  epoch {epoch:3d}/{n_epochs}:  "
                f"train={loss_trn:.5f}  val={loss_val:.5f}  val_PSNR={psnr:.4f}dB => " + " - ".join(pars_strings)
            )

    out_hist = {k: np.array(v) for k, v in history.items()}
    if verbose:
        best_trn_ind = np.argmin(out_hist["loss_trn"])
        best_val_ind = np.argmin(out_hist["loss_val"])
        print(f"  Best val loss: {out_hist['loss_val'][best_val_ind]:.6f} (epoch: {best_val_ind + 1})")

        fig, axs = plt.subplots(1, 1)
        axs.plot(out_hist["loss_trn"], label="Trn")
        axs.plot(out_hist["loss_val"], label="Val")
        axs.stem(best_trn_ind, out_hist["loss_trn"][best_trn_ind], linefmt="C0-")
        axs.stem(best_val_ind, out_hist["loss_val"][best_val_ind], linefmt="C1-")
        axs.set_yscale("log")
        axs.grid()
        axs.legend(fontsize=13)
        fig.tight_layout()
    return reg, out_hist


def estimate_lambda_scale(
    filterbank: ConvolutionalDecompositionBase,
    data_val: NDArray,  # clean images for calibration
    lams: Sequence[float] | NDArray,
    filter_weights: NDArray,
    sigma: float = 25.0 / 255.0,
    solver: Solver = ProxSolver(),
    batch_size: int = 16,
    plot_result: bool = True,
    device: str = "cuda" if pt.cuda.is_available() else "cpu",
) -> float:
    """
    Estimate per-filter thresholds lambda_i after sparsity-based training.

    'sweep': run a coarse grid search for the best lambda (a global lambda multiplier) on the validation images.

    Parameters
    ----------
    filterbank : ConvolutionalDecompositionBase
        The filterbank to estimate the thresholds for.
    data_val : NDArray
        Clean images for calibration.
    sigma : float, optional
        The standard deviation of the noise, by default 25.0 / 255.0.
    lams : Sequence[float] | NDArray | None, optional
        The list of lambdas to test in the sweep method, by default None.
    filter_weights : NDArray | None, optional
        Individual filter weights, by default None.
    plot_result : bool, optional
        Whether to plot the results, by default True.
    device : str, optional
        The device to use for computation, by default "cuda" if available, else "cpu".

    Returns
    -------
    NDArray
        The estimated thresholds for each filter.
    """
    filterbank = filterbank.to(device)

    dset_val = DatasetNumpy(data_val, device=device, pre_load_device=False)
    val_dsets_list = DatasetsList([dset_val, dset_val], augmentation=AugmentationGaussianNoise(sigma))
    val_dl = DataLoader(val_dsets_list, batch_size=batch_size, shuffle=False, num_workers=0)

    psnrs = np.zeros(len(lams))
    with pt.inference_mode():
        for ii, lam_val in enumerate(tqdm(lams, desc="Testing lambdas")):
            reg = LearnableRegularizerL1(filterbank=filterbank, lambda_init=lam_val * filter_weights)

            total_val = 0.0
            for noisy, clean in val_dl:
                denoised = solver.process(noisy, reg=reg)
                total_val += F.mse_loss(denoised, clean).item()
            total_val /= len(data_val)
            psnrs[ii] = -10 * math.log10(total_val + 1e-12)

    best_ind = int(np.argmax(psnrs))
    best_lam = float(lams[best_ind])
    print(f"  Best val PSNR: {psnrs[best_ind]:.6f} for lam={best_lam:.4e} (ind={best_ind})")

    if plot_result:
        fig, axs = plt.subplots(1, 1)
        axs.plot(lams, psnrs)
        axs.set_xscale("log")
        axs.set_yscale("log")
        axs.set_ylabel("PSNR [dB]")
        axs.stem(best_lam, psnrs[best_ind], linefmt="C1-.")
        axs.grid()
        axs.set_xlim(lams[0], lams[-1])
        axs.set_ylim(psnrs.min() * 0.95, psnrs.max() * 1.05)
        fig.tight_layout()

    return best_lam
