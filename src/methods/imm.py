"""
Inductive Moment Matching
https://openreview.net/forum?id=pwNSUo7yUb

Uses the OT interpolant:  x_t = (1 - t) * x_0 + t * eps
so  alpha_t = 1 - t,  sigma_t = t.

The denoiser network is an EDMUNet (preconditioning wrapper) that accepts
two timesteps (t, s).
"""

from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseMethod
from src.loss import MMDLoss


class IMM(BaseMethod):
    """
    Inductive Moment Matching.

    Key differences from DDPM / Flow Matching:
    - One parametrization only (velocity / denoiser via EDMUNet).
    - Each mini-batch of size B is split into B/M groups of M=4 particles
      that share the *same* (s, t) pair.
    - r is computed from s, t via the SNR mapping.
    - The loss is weighted by w(s, t) = 1 / (alpha_t^2 + sigma_t^2).
    - The model evaluation at r uses torch.no_grad() (target network).
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        num_timesteps: int = 4,
        num_particles: int = 4,
        kernel_bandwidth: float = 1.0,
        k: int = 12,
        a: float = 1.0,
        b: float = 5.0,
        use_delta_t: bool = False,
        sigma_data: float = 0.5,
        t_high: float = 0.994,
        t_lo: float = 0.006,
        P_mean: float = -1.1,
        P_std: float = 2.0,
    ):
        super().__init__(model, device)

        self.num_timesteps = num_timesteps
        self.num_particles = num_particles  # M
        self.k = k  # controls SNR step-size for r(s, t) mapping
        self.a = a  # exponent on alpha_t for loss weight
        self.b = b  # sigmoid gate parameter for loss weight
        self.use_delta_t = use_delta_t  # feed (t, t-s) instead of (t, s)
        self.sigma_data = sigma_data
        self.P_mean = P_mean  # lognormal mean for eta sampling
        self.P_std = P_std    # lognormal std for eta sampling

        # Noise-level boundaries
        self.t_high = t_high # max t value
        self.t_lo = t_lo # min t value

        # Compute eta boundaries (eta = t / (1-t) for FM schedule)
        self.eta_high = self._eta(torch.tensor(t_high)).item()
        print(f"eta_high: {self.eta_high:.4f}")
        self.eta_low = self._eta(torch.tensor(max(t_lo, 1e-10))).item()
        self.mmd_loss = MMDLoss(kernel_bandwidth)

    # =========================================================================
    # helpers
    # =========================================================================

    @staticmethod
    def _broadcast(scalar: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        (B,) -> (B, 1, 1, 1) for image tensors.
        """
        return scalar.view(-1, *([1] * (target.ndim - 1)))

    def _unwrap_model(self) -> nn.Module:
        """Return the raw model, bypassing DDP wrapper if present."""
        m = self.model
        if isinstance(m, torch.nn.parallel.DistributedDataParallel):
            return m.module
        return m

    @staticmethod
    def _eta(t: torch.Tensor) -> torch.Tensor:
        """
        Noise-to-signal ratio for the OT interpolant.
        eta(t) = sigma_t / alpha_t = t / (1 - t)
        """
        t = t.to(torch.float64)
        out = t / (1.0 - t + 1e-8)
        t = t.to(torch.float32)
        return out.to(torch.float32)

    @staticmethod
    def _eta_to_t(eta: torch.Tensor) -> torch.Tensor:
        """
        Convert eta (noise-to-signal ratio) back to t for FM schedule.
        t = eta / (1 + eta)
        """
        eta = eta.to(torch.float64)
        t = eta / (1.0 + eta)
        t = torch.nan_to_num(t, nan=1.0)
        return t.to(torch.float32)

    def _sample_eta(
        self,
        n: int,
        low: torch.Tensor,
        high: torch.Tensor,
    ) -> torch.Tensor:
        """
        Sample eta via uniform sampling in t-space.

        Converts eta bounds to t-space, samples t uniformly, then converts
        back to eta-space.

        Args:
            n:        number of samples
            low:  (n,) or scalar — lower eta bound
            high: (n,) or scalar — upper eta bound
        Returns:
            eta: (n,) sampled eta values
        """
        low = torch.as_tensor(low, device=self.device, dtype=torch.float64)
        high = torch.as_tensor(high, device=self.device, dtype=torch.float64)
        if low.ndim == 0:
            low = low.expand(n)
        if high.ndim == 0:
            high = high.expand(n)

        # Convert eta bounds to t-space: t = eta / (1 + eta)
        t_low = self._eta_to_t(low)
        t_high = self._eta_to_t(high)

        # Sample uniformly in t-space
        u = torch.rand(n, device=self.device, dtype=torch.float64)
        t = u * (t_high - t_low) + t_low

        # Convert back to eta-space: eta = t / (1 - t)
        eta = self._eta(t)

        return eta.to(torch.float32)

    def _get_r(self, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Compute the intermediate noise level r from (s, t).

        Matches the original nt_to_nr:
            u  = (eta_high - eta_low) * (1/2)^k
            eta_r = (eta_t - u).clamp(eta_low, eta_high)
            r = eta_r / (1 + eta_r)
            r = clamp(r, min=s)

        Args:
            s: (N,) target noise level
            t: (N,) current noise level,  s < t
        Returns:
            r: (N,) intermediate noise level,  s <= r <= t
        """
        s = s.to(torch.float64)
        t = t.to(torch.float64)

        eta_t = self._eta(t)

        u = (self.eta_high - self.eta_low) * (0.5 ** self.k)
        eta_r = (eta_t - u).clamp(min=self.eta_low, max=self.eta_high)

        r = eta_r / (1.0 + eta_r)

        s = s.to(torch.float32)
        r = r.to(torch.float32)
        t = t.to(torch.float32)
        return torch.clamp(r, min=s)

    def _weight(self, t: torch.Tensor) -> torch.Tensor:
        """
        Outer loss weight from the original IMM repo (get_kernel_weight, euler_fm).

        For OT-FM (alpha_t = 1-t, sigma_t = t):
            logsnr_t        = 2 * log((1-t) / t)
            neg_dlogsnr_dt  = 2 / (t * (1-t))
            wout = alpha_t^a / (alpha_t^2 + sigma_t^2) * 0.5 * neg_dlogsnr_dt
                   * sigmoid(b - logsnr_t)

        Args:
            t: (N,) current noise level
            s: (N,) target noise level (unused in formula, kept for API)
            a: exponent on alpha_t (default 2)
            b: sigmoid gate parameter (default 4)
        Returns:
            w: (N,)
        """
        t = t.to(torch.float64)

        alpha_t = 1.0 - t
        sigma_t = t

        logsnr_t = 2.0 * ((1.0 - t).log() - t.log())
        neg_dlogsnr_dt = 2.0 / t / (1.0 - t)

        wout = (
            alpha_t.pow(self.a)
            / (alpha_t ** 2 + sigma_t ** 2)
            * 0.5
            * neg_dlogsnr_dt
            * torch.sigmoid(self.b - logsnr_t)
        )

        t = t.to(torch.float32)
        wout = wout.to(torch.float32)
        return wout

    # =========================================================================
    # Forward process
    # =========================================================================

    def forward_process(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        eps: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        OT interpolant:  x_t = (1 - t) * x_0 + t * eps
        This matches the original IMMPrecond.add_noise which pre-scales the
        Gaussian noise by sigma_data before mixing.

        Args:
            x_0: (B, input_shape) clean data
            t: (B,) noise level in [0, 1]
            eps: (B, input_shape) optional pre-sampled noise
        Returns:
            x_t: (B, input_shape)
            eps: (B, input_shape) the noise used
        """
        if eps is None:
            eps = torch.randn_like(x_0) * self.sigma_data
        x_s = self._broadcast(1.0 - t, x_0) * x_0 + self._broadcast(t, x_0) * eps
        return x_s, eps

    # =========================================================================
    # Reverse process (single step transport)
    # =========================================================================

    def reverse_process(
        self,
        x_t: torch.Tensor,
        t_curr: torch.Tensor,
        t_next: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Transport x from noise level t_curr to noise level t_next using the model.

        The EDMUNet directly outputs the transported sample:
            x_{t_next} = model(x_t, t_curr, t_next)

        If use_delta_t is True, the second timestep is t_curr - t_next
        (the step size) instead of t_next.

        Args:
            x_t: (B, C, H, W) samples at noise level t_curr
            t_curr: (B,) current noise level
            t_next: (B,) target noise level
        Returns:
            x_{t_next}: (B, C, H, W) transported samples
        """
        s_input = (t_curr - t_next) if self.use_delta_t else t_next
        return self.model(x_t, t_curr, s_input)

    # =========================================================================
    # Training loss
    # =========================================================================

    def compute_loss(
        self, x_0: torch.Tensor, **kwargs
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        IMM training loss.

        - Split x_0 (B, C, H, W) into G = B / M groups of M particles.
        - For each group, sample eta_t ~ Uniform(eta_low, eta_high),
            eta_s ~ Uniform(eta_low, eta_t), convert to t-space,
            r = r(s, t) via the SNR mapping.
        - Construct x_t and x_r via the OT interpolant.
        - Online (with grad):  f_st = model(x_t, t, s)  (transport t -> s)
        - Target  (no grad):   f_sr = model(x_r, r, s)  (transport r -> s)
        - Loss = w(t) * MMD(f_st, f_sr) averaged over groups.
        """
        B = x_0.shape[0]
        M = self.num_particles
        assert B % M == 0, f"Batch size {B} must be divisible by num_particles {M}"
        G = B // M  # number of groups

        # eta_t ~ Unifrom(eta_low, eta_high)
        eta_t = self._sample_eta(G, self.eta_low, self.eta_high)

        # eta_s ~ Unifrom(eta_low, eta_t)
        eta_s = self._sample_eta(G, self.eta_low, eta_t)
        eta_s = torch.minimum(eta_s, eta_t).clamp(min=max(self.eta_low, 1e-10))

        # Convert from eta-space to t-space: t = eta / (1 + eta)
        t_group = self._eta_to_t(eta_t) # (G,)
        s_group = self._eta_to_t(eta_s)
        s_group = torch.clamp(s_group, max=t_group - 1e-5) # ensure s < t

        r_group = self._get_r(s_group, t_group) # (G,)
        t_lo = max(self.t_lo, 1e-5)
        r_group = torch.maximum(r_group, s_group).clamp(min=t_lo) # ensure s <= r

        w_group = self._weight(t_group) # (G,)
        w_kernel = 1.0 / (t_group - s_group).abs() / self.sigma_data # (G,)

        t = t_group.repeat_interleave(M) # (B,)
        s = s_group.repeat_interleave(M)
        r = r_group.repeat_interleave(M)

        eps = torch.randn_like(x_0) * self.sigma_data # (B, input_shape)
        x_t, _ = self.forward_process(x_0, t, eps=eps) # (B, input_shape)
        x_r, _ = self.forward_process(x_0, r, eps=eps)

        # save RNG state for DDP
        rng_state = torch.cuda.get_rng_state()

        f_st = self.reverse_process(x_t, t, s)

        # reset RNG state (for dropout)
        torch.cuda.set_rng_state(rng_state)

        # Target pass (no grad): transport x_r from r -> s
        # Bypass DDP to avoid "unused parameters" errors,
        # since this forward does not contribute gradients.
        raw_model = self._unwrap_model()
        with torch.no_grad():
            s_input_target = (r - s) if self.use_delta_t else s
            f_sr = raw_model(x_r, r, s_input_target)

        f_st_grouped = f_st.view(G, M, *f_st.shape[1:])
        f_sr_grouped = f_sr.view(G, M, *f_sr.shape[1:])
        per_group_mmd = self.mmd_loss.batched(f_st_grouped, f_sr_grouped, w=w_kernel)  # (G,)
        loss = (w_group * per_group_mmd).mean()

        with torch.no_grad():
            mse = F.mse_loss(f_st, f_sr)
            mae = F.l1_loss(f_st, f_sr)

        metrics = {
            "loss": loss.item(),
            "mse": mse.item(),
            "mae": mae.item(),
            "mmd": loss.item(),
        }
        return loss, metrics

    # =========================================================================
    # Sampling  (iterative denoising from t=1 to t=0)
    # =========================================================================

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        image_shape: Tuple[int, int, int],
        **kwargs,
    ) -> torch.Tensor:
        """
        Generate samples by iteratively transporting from t=1 (pure noise)
        to t=0 (clean data) using N uniform steps.

        At each step the model is called with s=0 (final target is clean data).
        """
        self.eval_mode()

        num_steps = kwargs.get("num_steps", self.num_timesteps)
        ts = torch.linspace(self.t_high, self.t_lo, num_steps + 1, device=self.device)

        x = torch.randn(batch_size, *image_shape, device=self.device) * self.sigma_data

        for i in range(num_steps):
            t_cur = torch.full((batch_size,), ts[i].item(), device=self.device)
            t_next = torch.full((batch_size,), ts[i + 1].item(), device=self.device)
            x = self.reverse_process(x, t_cur, t_next)

        return x

    # =========================================================================
    # Device / state
    # =========================================================================

    def to(self, device: torch.device) -> "IMM":
        super().to(device)
        self.device = device
        return self

    def state_dict(self) -> Dict:
        state = super().state_dict()
        state["num_timesteps"] = self.num_timesteps
        state["num_particles"] = self.num_particles
        state["k"] = self.k
        state["a"] = self.a
        state["b"] = self.b
        state["use_delta_t"] = self.use_delta_t
        state["sigma_data"] = self.sigma_data
        state["t_high"] = self.t_high
        state["t_lo"] = self.t_lo
        state["P_mean"] = self.P_mean
        state["P_std"] = self.P_std
        state["model"] = self.model.state_dict()
        return state

    @classmethod
    def from_config(
        cls, model: nn.Module, config: dict, device: torch.device
    ) -> "IMM":
        imm_config = config.get("imm", config)
        model_config = config.get("model", {})
        return cls(
            model=model,
            device=device,
            num_timesteps=imm_config.get("num_timesteps", 100),
            num_particles=imm_config.get("num_particles", 4),
            kernel_bandwidth=imm_config.get("kernel_bandwidth", 1.0),
            k=imm_config.get("k", 12),
            a=imm_config.get("a", 1.0),
            b=imm_config.get("b", 5.0),
            use_delta_t=imm_config.get("use_delta_t", False),
            sigma_data=model_config.get("sigma_data", 0.5),
            t_high=imm_config.get("t_high", 0.994),
            t_lo=imm_config.get("t_lo", 0.0),
            P_mean=imm_config.get("P_mean", -1.1),
            P_std=imm_config.get("P_std", 2.0),
        )
