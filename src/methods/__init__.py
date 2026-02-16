"""
Methods module for cmu-10799-diffusion.

This module contains implementations of generative modeling methods:
- DDPM (Denoising Diffusion Probabilistic Models)
"""

from .base import BaseMethod
from .ddpm import DDPM
from .ddim import DDIM
from .flow import FlowMatching
from .imm import IMM

__all__ = [
    'BaseMethod',
    'DDPM',
    'DDIM',
    'FlowMatching',
    'IMM',
]
