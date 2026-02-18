"""
Denoising Diffusion Probabilistic Models
https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html
"""

from typing import Dict, Tuple, Literal

import torch
import lpips
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseMethod


class DDPM(BaseMethod):
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        num_timesteps: int,
        beta_start: float,
        beta_end: float,
        # TODO: Add your own arguments here
        parametrization: Literal["eps", "x0"] = "eps",
    ):
        super().__init__(model, device)

        self.num_timesteps = int(num_timesteps)
        self.beta_start = beta_start
        self.beta_end = beta_end
        # TODO: Implement your own init
        self.parametrization = parametrization
        self._prepare_buffers(self.num_timesteps)
        # LPIPS
        self.lpips_fn = lpips.LPIPS(net='alex', verbose=False).to(device)
        # Freeze LPIPS parameters so we don't accidentally train the metric model
        self.lpips_fn.eval()
        for param in self.lpips_fn.parameters():
            param.requires_grad = False

    # =========================================================================
    # You can add, delete or modify as many functions as you would like
    # =========================================================================

    # Pro tips: If you have a lot of pseudo parameters that you will specify for each
    # model run but will be fixed once you specified them (say in your config),
    # then you can use super().register_buffer(...) for these parameters

    # Pro tips 2: If you need a specific broadcasting for your tensors,
    # it's a good idea to write a general helper function for that

    def _broadcast_to_tensor(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Broadcast source tensor to the shape of target tensor for arithmetic operations.
        Args:
            source: Source tensor of shape (batch_size,)
            target: Target tensor of shape (batch_size, channels, height, width)

        Returns:
            broadcasted_source: Source tensor broadcasted to the shape of target tensor
        """
        return source.view(-1, *[1] * (len(target.shape) - 1))

    def _prepare_buffers(self, num_steps: int) -> None:
        """
        Prepare the time steps for sampling given the number of steps.
        Args:
            num_steps: Number of steps to use for sampling

        Returns:
            None, but sets up internal buffers for the specified time steps
        """
        betas = torch.linspace(self.beta_start, self.beta_end, num_steps).to(self.device)  # (num_steps,)
        alphas = 1.0 - betas  # (num_steps,)
        alpha_bars = torch.cumprod(alphas, dim=0)  # (num_steps,)
        # Some more precomputed values
        alphas_sqrt = torch.sqrt(alphas)
        one_minus_alphas_sqrt = torch.sqrt(1 - alphas)
        alpha_bars_sqrt = torch.sqrt(alpha_bars)
        one_minus_alpha_bars_sqrt = torch.sqrt(1 - alpha_bars)
        alpha_bars_prev = torch.cat([torch.tensor([1.0], device=self.device), alpha_bars[:-1]], dim=0)
        variance = betas * (1 - alpha_bars_prev) / (1 - alpha_bars)
        variance[0] = 0.0 # variance at t=0 is 0
        # Register as buffers
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("alphas_sqrt", alphas_sqrt)
        self.register_buffer("one_minus_alphas_sqrt", one_minus_alphas_sqrt)
        self.register_buffer("alpha_bars_sqrt", alpha_bars_sqrt)
        self.register_buffer("one_minus_alpha_bars_sqrt", one_minus_alpha_bars_sqrt)
        self.register_buffer("alpha_bars_prev", alpha_bars_prev)
        self.register_buffer("variance", variance)

    def _reconstruct_for_lpips(self, x_t: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct x_0 from x_t and noise for LPIPS computation.
        Args:
            x_t: Noisy samples at time t (batch_size, channels, height, width)
            noise: The noise added to x_0 to get x_t (batch_size, channels, height, width)
            t: time steps of shape (batch_size,)

        Returns:
            x_0: Reconstructed clean data samples of shape (batch_size, channels, height, width)
        """
        x_0 = x_t - self._broadcast_to_tensor(self.one_minus_alpha_bars_sqrt[t], x_t) * noise
        return x_0 / self._broadcast_to_tensor(self.alpha_bars_sqrt[t], x_t)

    # =========================================================================
    # Forward process
    # =========================================================================

    def forward_process(self, x_0: torch.Tensor, t: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]: # TODO: Add your own arguments here
        """
        Compute x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
        Args:
            x_0: Clean data samples of shape (batch_size, channels, height, width)
            t: time steps of shape (batch_size,)

        Returns:
            x_t: Noisy samples at time t (batch_size, channels, height, width)
            noise: The noise added to x_0 to get x_t (batch_size, channels, height, width)
        """
        # TODO: Implement the forward (noise adding) process of DDPM
        noise = torch.randn_like(x_0)
        x_t = self._broadcast_to_tensor(self.alpha_bars_sqrt[t], x_0) * x_0 + self._broadcast_to_tensor(self.one_minus_alpha_bars_sqrt[t], x_0) * noise
        return x_t, noise

    # =========================================================================
    # Training loss
    # =========================================================================

    def compute_loss(self, x_0: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        TODO: Implement your DDPM loss function here

        Args:
            x_0: Clean data samples of shape (batch_size, channels, height, width)
            **kwargs: Additional method-specific arguments

        Returns:
            loss: Scalar loss tensor for backpropagation
            metrics: Dictionary of metrics for logging (e.g., {'mse': 0.1})
        """
        t = torch.randint(0, self.num_timesteps, (x_0.size(0),), device=self.device)
        x_t, noise = self.forward_process(x_0, t)
        prediction = self.model(x_t, t)
        if self.parametrization == "eps":
            loss = F.mse_loss(prediction, noise)
            # compute LPIPS
            if kwargs.get('compute_lpips', True):
                with torch.no_grad():
                    x_0_reconstructed = self._reconstruct_for_lpips(x_t, prediction, t).clamp(-1, 1) # clamp to valid range
                    lpips_value = self.lpips_fn(x_0_reconstructed, x_0).mean().item()
            mae = F.l1_loss(prediction, noise)
        elif self.parametrization == "x0":
            loss = F.mse_loss(prediction, x_0)
            # compute LPIPS
            if kwargs.get('compute_lpips', True):
                with torch.no_grad():
                    x_0_reconstructed = prediction.clamp(-1, 1) # clamp to valid range
                    lpips_value = self.lpips_fn(x_0_reconstructed, x_0).mean().item()
            mae = F.l1_loss(prediction, x_0)
        else:
            raise ValueError(f"Unknown parametrization: {self.parametrization}")

        metrics = {'mse': loss.item(), 'mae': mae.item(), 'loss': loss.item(), 'lpips': lpips_value if kwargs.get('compute_lpips', True) else 0.0}
        return loss, metrics

    # =========================================================================
    # Reverse process (sampling)
    # =========================================================================

    @torch.no_grad()
    def reverse_process(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        TODO: Implement one step of the DDPM reverse process

        Args:
            x_t: Noisy samples at time t (batch_size, channels, height, width)
            t: the time step (batch_size,) OR scalar (same across the batch)
            **kwargs: Additional method-specific arguments

        Returns:
            x_prev: Noisy samples at time t-1 (batch_size, channels, height, width)
        """
        noise = torch.randn_like(x_t) * torch.sqrt(self._broadcast_to_tensor(self.variance[t], x_t))
        if self.parametrization == "eps":
            mean = x_t - self._broadcast_to_tensor(self.betas[t] / self.one_minus_alpha_bars_sqrt[t], x_t) * self.model(x_t, t)
            mean = mean / self._broadcast_to_tensor(self.alphas_sqrt[t], x_t)
        elif self.parametrization == "x0":
            mean = self._broadcast_to_tensor(torch.sqrt(self.alpha_bars_prev[t]) * self.betas[t], x_t) * self.model(x_t, t) + \
                    self._broadcast_to_tensor(self.alphas_sqrt[t] * (1 - self.alpha_bars_prev[t]) , x_t) * x_t
            mean = mean / self._broadcast_to_tensor(1 - self.alpha_bars[t], x_t)
        else:
            raise ValueError(f"Unknown parametrization: {self.parametrization}")
        return mean + noise

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        image_shape: Tuple[int, int, int],
        # TODO: add your arguments here
        **kwargs
    ) -> torch.Tensor:
        """
        TODO: Implement DDPM sampling loop: start from pure noise, iterate through all the time steps using reverse_process()

        Args:
            batch_size: Number of samples to generate
            image_shape: Shape of each image (channels, height, width)
            **kwargs: Additional method-specific arguments (e.g., num_steps)

        Returns:
            samples: Generated samples of shape (batch_size, *image_shape)
        """
        self.eval_mode()
        noise = torch.randn((batch_size, *image_shape), device=self.device)
        x_t = noise
        if 'num_steps' in kwargs and kwargs['num_steps'] is not None:
            num_steps = kwargs['num_steps']
            if num_steps != self.num_timesteps:
                self._prepare_buffers(num_steps)
        else:
            num_steps = self.num_timesteps
        for t in reversed(range(num_steps)):
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            x_t = self.reverse_process(x_t, t_batch)
        return x_t

    # =========================================================================
    # Device / state
    # =========================================================================

    def to(self, device: torch.device) -> "DDPM":
        super().to(device)
        self.device = device
        return self

    def state_dict(self) -> Dict:
        state = super().state_dict()
        state["num_timesteps"] = self.num_timesteps
        # TODO: add other things you want to save
        state["beta_start"] = self.beta_start
        state["beta_end"] = self.beta_end
        state["device"] = self.device
        state["model"] = self.model.state_dict()
        state["parametrization"] = self.parametrization
        return state

    @classmethod
    def from_config(cls, model: nn.Module, config: dict, device: torch.device) -> "DDPM":
        ddpm_config = config.get("ddpm", config)
        return cls(
            model=model,
            device=device,
            num_timesteps=ddpm_config["num_timesteps"],
            beta_start=ddpm_config["beta_start"],
            beta_end=ddpm_config["beta_end"],
            # TODO: add your parameters here
            parametrization=ddpm_config["parametrization"]
        )
