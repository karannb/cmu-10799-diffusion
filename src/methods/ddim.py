"""
Denoising Diffusion Implicit Models (DDIM)
"""

import math
from typing import Dict, Tuple, Optional, Literal, List

import torch
import lpips
import torch.nn as nn
import torch.nn.functional as F

from .ddpm import DDPM


class DDIM(DDPM):
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        num_timesteps: int,
        beta_start: float,
        beta_end: float,
        eta: float = 0.0, # variation coefficient
        deterministic: bool = False, # whether to use deterministic sampling
    ):
        """
        Denoising Diffusion Implicit Models (DDIM)

        Args:
            model (nn.Module): The neural network model used for denoising.
            device (torch.device): The device to run the model on.
            num_timesteps (int): Number of diffusion timesteps.
            beta_start (float): Starting value of beta for the noise schedule.
            beta_end (float): Ending value of beta for the noise schedule.
            eta (float, optional): Variation coefficient. Defaults to 0.0.
            deterministic (bool, optional): Whether to use deterministic sampling. Defaults to False.
        """
        super().__init__(
            model,
            device,
            num_timesteps,
            beta_start,
            beta_end,
        )
        self.register_buffer('eta', torch.tensor(eta, device=self.device))
        self.deterministic = deterministic

    def _set_ddim_timesteps(self, num_steps: int) -> None:
        """
        Set DDIM timesteps based on skipping factor.
        """
        assert num_steps <= self.num_timesteps, "num_steps must be less than or equal to num_timesteps"
        assert num_steps > 0, "num_steps must be positive"
        # find out the new timesteps to use
        self.ddim_timesteps = []
        if num_steps == self.num_timesteps:
            self.ddim_timesteps = list(range(0, self.num_timesteps))
        else:
            pick_every = self.num_timesteps // num_steps
            for i in range(0, self.num_timesteps, pick_every):
                self.ddim_timesteps.append(i)

        self.num_ddim_timesteps = len(self.ddim_timesteps)
        print(f"DDIM sampling will use {self.num_ddim_timesteps} timesteps.")

    def forward_process(self, x_0, t_prev, model_output, var, **kwargs) -> torch.Tensor:
        """
        Forward diffusion process for DDIM

        Args:
            x_0 (torch.Tensor): Model produced /hat{x_0}
            t (torch.Tensor): Next timestep tensor.
            model_output (torch.Tensor): Model output at timestep t.

        Returns:
            torch.Tensor: Noisy data at timestep t.
        """
        mask = t_prev < 0
        alpha_bar_t_sqrt = self.alpha_bars_sqrt[t_prev]
        alpha_bar_t_sqrt = torch.where(mask, torch.tensor(1.0, device=self.device), alpha_bar_t_sqrt)
        sqrt_one_minus_alpha_bar_t = torch.sqrt(1 - alpha_bar_t_sqrt ** 2 - var)
        noise = torch.randn_like(x_0)

        return self._broadcast_to_tensor(alpha_bar_t_sqrt, x_0) * x_0 + \
                self._broadcast_to_tensor(sqrt_one_minus_alpha_bar_t, x_0) * model_output + \
                self._broadcast_to_tensor(torch.sqrt(var), x_0) * noise

    def compute_loss(self, x_0, **kwargs):
        raise NotImplementedError("DDIM does not support training. Use DDPM for training.")

    def reverse_process(self, x_t, idx) -> torch.Tensor:
        """
        Reverse diffusion process for DDIM

        Args:
            x_t (torch.Tensor): Noisy data at timestep t.
            idx (int): Current timestep index.
        """
        # get the actual timestep
        time = self.ddim_timesteps[idx]

        batch_size = x_t.shape[0]
        if idx == 0:
            t_batch = torch.full((batch_size,), 0, device=self.device, dtype=torch.long)
            t_prev_batch = torch.full((batch_size,), -1, device=self.device, dtype=torch.long)
        else:
            t_batch = torch.full((batch_size,), time, device=self.device, dtype=torch.long)
            t_prev_batch = torch.full((batch_size,), self.ddim_timesteps[idx - 1], device=self.device, dtype=torch.long)

        # predict x_0
        model_output = self.model(x_t, t_batch)
        alpha_bar_t_sqrt = self.alpha_bars_sqrt[t_batch]
        one_minus_alpha_bar_t_sqrt = self.one_minus_alpha_bars_sqrt[t_batch]
        x_0_hat = (x_t - self._broadcast_to_tensor(one_minus_alpha_bar_t_sqrt, x_t) * model_output) / self._broadcast_to_tensor(alpha_bar_t_sqrt, x_t)

        # compute variance
        if idx == 0 or self.deterministic:
            var = torch.tensor(0.0, device=self.device)
        else:
            alpha_bar_t = self.alpha_bars[t_batch]
            alpha_bar_t_prev = self.alpha_bars[t_prev_batch]
            var = (self.eta ** 2) * (1 - alpha_bar_t_prev) / (1 - alpha_bar_t) * (1 - alpha_bar_t / alpha_bar_t_prev)

        # get previous timestep
        x_t = self.forward_process(x_0_hat, t_prev_batch, model_output, var)

        return x_t

    def sample(self, batch_size: int, image_shape: Tuple[int, ...], **kwargs) -> torch.Tensor:
        """
        Generate samples using DDIM reverse process
        """

        # create timesteps
        if "num_steps" in kwargs:
            self._set_ddim_timesteps(kwargs["num_steps"])
        else:
            raise ValueError("num_steps must be provided for DDIM sampling.")

        x_t = torch.randn((batch_size, *image_shape), device=self.device)
        for idx in reversed(range(self.num_ddim_timesteps)):
            x_t = self.reverse_process(x_t, idx)

        return x_t

    def to(self, device: torch.device) -> "DDIM":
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
        state["eta"] = self.eta
        state["deterministic"] = self.deterministic
        return state

    @classmethod
    def from_config(cls, model: nn.Module, config: dict, device: torch.device) -> "DDIM":
        ddim_config = config.get("ddim", config)
        return cls(
            model=model,
            device=device,
            num_timesteps=ddim_config["num_timesteps"],
            beta_start=ddim_config["beta_start"],
            beta_end=ddim_config["beta_end"],
            # TODO: add your parameters here
            eta=ddim_config["eta"],
            deterministic=ddim_config["deterministic"]
        )


if __name__ == "__main__":
    # Quick debug: run with `python -m src.methods.ddim` from project root
    from src.models.unet import UNet
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Create dummy model
    model = UNet(
        in_channels=3, out_channels=3, base_channels=64,
        channel_mult=(1, 2), num_res_blocks=1,
        attention_resolutions=[16], num_heads=4, dropout=0.0
    ).to(device)
    
    # Create DDIM
    ddim = DDIM(model, device, num_timesteps=1000, beta_start=0.0001, beta_end=0.02, eta=1.0, deterministic=False)
    
    # Test sample
    samples = ddim.sample(batch_size=2, image_shape=(3, 32, 32))
    print(f"Sample shape: {samples.shape}, range: [{samples.min():.2f}, {samples.max():.2f}]")
