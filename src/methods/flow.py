"""
FLow Matching
https://openreview.net/forum?id=PqvMRDCJT9t
"""

from typing import Dict, Tuple

import torch
import lpips
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseMethod


class FlowMatching(BaseMethod):
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        num_timesteps: int = 10,
    ):
        super().__init__(model, device)

        self.num_timesteps = num_timesteps
        # LPIPS
        self.lpips_fn = lpips.LPIPS(net='alex', verbose=False).to(device)
        # Freeze LPIPS parameters so we don't accidentally train the metric model
        self.lpips_fn.eval()
        for param in self.lpips_fn.parameters():
            param.requires_grad = False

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

    def _reconstruct_for_lpips(self, x_t: torch.Tensor, velocity: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct x_0 from x_t and noise for LPIPS computation.
        Args:
            x_t: Noisy samples at time t (batch_size, channels, height, width)
            velocity: The velocity predicted by the model (batch_size, channels, height, width)
            t: time steps of shape (batch_size,)

        Returns:
            x_0: Reconstructed clean data samples of shape (batch_size, channels, height, width)
        """
        x_0 = x_t - self._broadcast_to_tensor(t, x_t) * velocity
        return x_0

    # =========================================================================
    # Forward process
    # =========================================================================

    def forward_process(self, x_0: torch.Tensor, t: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute x_t = (1-t) x_0 + t * noise
        Args:
            x_0: Clean data samples of shape (batch_size, channels, height, width)
            t: time steps of shape (batch_size,)

        Returns:
            x_t: Noisy samples at time t (batch_size, channels, height, width)
            noise: The noise added to x_0 to get x_t (batch_size, channels, height, width)
        """
        noise = torch.randn_like(x_0)
        x_t = self._broadcast_to_tensor(1 - t, x_0) * x_0 + self._broadcast_to_tensor(t, x_0) * noise
        return x_t, noise

    # =========================================================================
    # Training loss
    # =========================================================================

    def compute_loss(self, x_0: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the training loss for Flow Matching.

        Args:
            x_0: Clean data samples of shape (batch_size, channels, height, width)
            **kwargs: Additional method-specific arguments

        Returns:
            loss: Scalar loss tensor for backpropagation
            metrics: Dictionary of metrics for logging (e.g., {'mse': 0.1})
        """
        t = torch.rand(x_0.size(0), device=self.device) * (1 - 1e-5) + 1e-5  # uniform random t in (0, 1]
        x_t, noise = self.forward_process(x_0, t)
        prediction = self.model(x_t, t)
        # predict the velocity
        loss = F.mse_loss(prediction, noise - x_0)
        mae = F.l1_loss(prediction, noise - x_0)
        # compute LPIPS
        if kwargs.get('compute_lpips', True):
            with torch.no_grad():
                x_0_reconstructed = self._reconstruct_for_lpips(x_t, prediction, t).clamp(-1, 1) # clamp to valid range
                lpips_value = self.lpips_fn(x_0_reconstructed, x_0).mean().item()

        metrics = {'mse': loss.item(), 'mae': mae.item(), 'loss': loss.item(), 'lpips': lpips_value if kwargs.get('compute_lpips', True) else 0.0}
        return loss, metrics

    # =========================================================================
    # Reverse process (sampling)
    # =========================================================================

    @torch.no_grad()
    def reverse_process(self, x_t: torch.Tensor, t: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        One step of the reverse process: x_t -> x_{t-1}

        Args:
            x_t: Noisy samples at time t (batch_size, channels, height, width)
            t: the time step (batch_size,) as float in (0, 1]
            **kwargs: Additional method-specific arguments

        Returns:
            x_prev: Noisy samples at time t-1 (batch_size, channels, height, width)
        """
        velocity = self.model(x_t, t)
        x_prev = x_t - self._broadcast_to_tensor(kwargs.get("delta_t"), x_t) * velocity
        return x_prev

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        image_shape: Tuple[int, int, int],
        # TODO: add your arguments here
        **kwargs
    ) -> torch.Tensor:
        """
        Generate samples using the reverse process.

        Args:
            batch_size: Number of samples to generate
            image_shape: Shape of each image (channels, height, width)
            **kwargs: Additional method-specific arguments (e.g., num_steps)

        Returns:
            samples: Generated samples of shape (batch_size, *image_shape)
        """
        self.eval_mode()
        if kwargs.get("num_steps", None) is not None:
            num_steps = kwargs["num_steps"]
        else:
            num_steps = self.num_timesteps
        delta_t = torch.tensor(1.0 / num_steps, device=self.device, dtype=torch.float32)
        noise = torch.randn((batch_size, *image_shape), device=self.device)
        x_t = noise
        # Sample from t=1 down to t=delta_t (not t=0, as we want to end at x_0)
        for i in range(num_steps):
            t = 1.0 - i * delta_t  # t goes from 1.0 to delta_t
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.float32)
            x_t = self.reverse_process(x_t, t_batch, delta_t=delta_t)
        return x_t

    # =========================================================================
    # Device / state
    # =========================================================================

    def to(self, device: torch.device) -> "FlowMatching":
        super().to(device)
        self.device = device
        return self

    def state_dict(self) -> Dict:
        state = super().state_dict()
        state["num_timesteps"] = self.num_timesteps
        state["device"] = self.device
        state["model"] = self.model.state_dict()
        return state

    @classmethod
    def from_config(cls, model: nn.Module, config: dict, device: torch.device) -> "FlowMatching":
        flow_matching_config = config.get("flow_matching", config)
        return cls(
            model=model,
            device=device,
            num_timesteps=flow_matching_config["num_timesteps"]
        )
