"""
UNet based on the EDM/IMM preconditioning scheme.

Wraps the base UNet with analytically-defined preconditioning scalars
(Euler FM parameterization, cf. Appendix C.5 / Table 4 of the IMM paper):

    f(x_t; t, s) = c_skip * x_t + c_out(t, s) * F_theta(c_in(t) * x_t; c_noise_t, c_noise_s)

For the OT-FM noise schedule (alpha_t = 1-t, sigma_t = t):
    c_in(t)    = 1 / (sigma_data * sqrt((1-t)^2 + t^2))
    c_skip     = 1  (identity)
    c_out(t,s) = -(t - s) * sigma_data
    c_noise    = t * 1000  (and s * 1000 for the second timestep)

s is the target timestep used in Inductive Moment Matching (IMM).
"""

import sys
sys.path.append('.')

import torch
import torch.nn as nn
from typing import List, Optional, Tuple

from .unet import UNet

class EDMUNet(nn.Module):
    """
    EDM preconditioning wrapper around a base UNet.

    Uses the Euler FM parameterization from the IMM paper:
        f(x_t; t, s) = x_t - (t - s) * sigma_data * F_theta(c_in(t) * x_t; t*1000, s*1000)

    where:
        c_in(t) = 1 / (sigma_data * sqrt(alpha_t^2 + sigma_t^2))

    For OT-FM: alpha_t = 1-t, sigma_t = t.

    Args:
        sigma_data: Data standard deviation (default: 0.5).
        time_scale: Multiplier for timestep -> noise label (default: 1000).
        All other kwargs are forwarded to UNet.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 128,
        channel_mult: Tuple[int, ...] = (1, 2, 2, 4),
        num_res_blocks: int = 2,
        attention_resolutions: List[int] = [16, 8],
        num_heads: int = 4,
        dropout: float = 0.1,
        use_scale_shift_norm: bool = True,
        use_s: bool = False,
        delta_t: bool = False,
        sigma_data: float = 0.5,
        time_scale: float = 1000.0,
    ):
        super().__init__()

        self.use_s = use_s
        self.delta_t = delta_t
        self.sigma_data = sigma_data
        self.time_scale = time_scale

        # Inner UNet
        self.unet = UNet(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            channel_mult=channel_mult,
            num_res_blocks=num_res_blocks,
            attention_resolutions=attention_resolutions,
            num_heads=num_heads,
            dropout=dropout,
            use_scale_shift_norm=use_scale_shift_norm,
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        s: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Euler FM parameterization (IMM paper, Table 4):
            f(x_t; t, s) = x_t - (t - s) * sigma_data * F_theta(c_in * x_t; c_noise_t, c_noise_s)

        Args:
            x: (B, C, H, W) noisy input
            t: (B,) primary timestep in [0, 1]
            s: (B,) target timestep (required when use_s=True)
        Returns:
            (B, C, H, W) transported prediction at noise level s
        """
        if self.use_s and s is None:
            raise ValueError("EDMUNet was built with use_s=True but s was not provided.")

        # OT-FM schedule: alpha_t = 1 - t, sigma_t = t
        alpha_t = 1.0 - t
        sigma_t = t

        c_in = ((alpha_t ** 2 + sigma_t ** 2).rsqrt() / self.sigma_data).view(-1, 1, 1, 1)

        c_noise_t = self.time_scale * t  # (B,)
        c_noise_s = self.time_scale * s if s is not None else None  # (B,) or None

        # Inner UNet forward – pass t and s as separate timestep inputs
        F_x = self.unet(c_in * x, c_noise_t, c_noise_s)

        if s is not None:
            if self.delta_t:
                c_out = (-s * self.sigma_data).view(-1, 1, 1, 1)
            else:
                c_out = (-(t - s) * self.sigma_data).view(-1, 1, 1, 1)
        else:
            c_out = (-t * self.sigma_data).view(-1, 1, 1, 1)

        return x + c_out * F_x


def create_edm_unet_from_config(config: dict) -> UNet:
    """
    Factory function to create a UNet from a configuration dictionary.
    
    Args:
        config: Dictionary containing model configuration
                Expected to have a 'model' key with the relevant parameters
    
    Returns:
        Instantiated UNet model
    """
    model_config = config['model']
    data_config = config['data']
    
    return EDMUNet(
        in_channels=data_config['channels'],
        out_channels=data_config['channels'],
        base_channels=model_config['base_channels'],
        channel_mult=tuple(model_config['channel_mult']),
        num_res_blocks=model_config['num_res_blocks'],
        attention_resolutions=model_config['attention_resolutions'],
        num_heads=model_config['num_heads'],
        dropout=model_config['dropout'],
        use_scale_shift_norm=model_config['use_scale_shift_norm'],
        use_s=model_config["use_s"],
        delta_t=model_config.get("delta_t", False),
        sigma_data=model_config["sigma_data"],
        time_scale=model_config["time_scale"],
    )
