"""
Maximum Mean Discrepancy (MMD) loss for comparing two distributions.
This implementation uses a Laplacian kernel, which is a common choice for MMD.
"""


import torch
import torch.nn as nn


class MMDLoss(nn.Module):
    def __init__(self, kernel_bandwidth=1.0):
        """
        Multi-scale MMD Loss with Laplacian kernel.

        The kernel is:
            k(x, y; w) = exp( -sqrt(sum((x-y)^2)) / (D * sigma) * w )

        where D is the data dimensionality (number of elements per sample)
        and w is an optional per-group kernel weight.
        """
        super().__init__()
        self.kernel_bandwidth = kernel_bandwidth

    def _kernel_fn(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        flatten_dim: int,
        w: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Compute Laplacian kernel between x and y.

        Args:
            x, y: broadcastable tensors with data dims starting at flatten_dim.
            flatten_dim: first dimension of the data (spatial/channel dims).
            w: optional weight that scales the exponent.
        Returns:
            kernel values with the same leading dimensions.
        """
        D = 1
        for s in y.shape[flatten_dim:]:
            D *= s

        dist = torch.clamp_min(
            ((x - y) ** 2).flatten(flatten_dim).sum(-1), 1e-8
        ).sqrt() / D / self.kernel_bandwidth

        if w is not None:
            dist = dist * w

        return torch.exp(-dist)

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        w: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Unbatched MMD between two sets of samples.

        Args:
            x: (M, D) first set of samples
            y: (M, D) second set of samples
            w: optional scalar kernel weight
        """
        # (M, 1, D) vs (1, M, D)
        k_xx = self._kernel_fn(x.unsqueeze(1), x.unsqueeze(0), flatten_dim=2, w=w)
        k_yy = self._kernel_fn(y.unsqueeze(1), y.unsqueeze(0), flatten_dim=2, w=w)
        k_xy = self._kernel_fn(x.unsqueeze(1), y.unsqueeze(0), flatten_dim=2, w=w)

        return k_xx.mean() + k_yy.mean() - 2 * k_xy.mean()

    def batched(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        w: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Batched version for IMM (G groups of M particles).

        Args:
            x: (G, M, ...) predicted samples
            y: (G, M, ...) target samples
            w: (G,) optional per-group kernel weight
        Returns:
            (G,) MMD per group
        """
        # (G, M, 1, ...) vs (G, 1, M, ...)
        x_i = x.unsqueeze(2)
        y_j = y.unsqueeze(1)

        if w is not None:
            w = w[:, None, None]  # (G, 1, 1) for broadcasting

        k_xx = self._kernel_fn(x_i, x.unsqueeze(1), flatten_dim=3, w=w)
        k_yy = self._kernel_fn(y_j, y.unsqueeze(2), flatten_dim=3, w=w)
        k_xy = self._kernel_fn(x_i, y_j, flatten_dim=3, w=w)

        mmd = k_xx.mean(dim=(1, 2)) + k_yy.mean(dim=(1, 2)) - 2 * k_xy.mean(dim=(1, 2))
        return mmd
