"""Tabulated ``n``/``k`` data with linear interpolation in wavelength.

Unlike the µm coefficients of :mod:`~dispertorch.transparent`, the table's
wavelengths are in **nm**, the same unit as the ``wl`` passed to any method.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .base import DispersionModel
from .utils import register, register_model

__all__ = ["Tabulated"]

# Relative slack at the table edges, so float32/float64 rounding is not "out of range"
_EDGE_TOL = 1e-6


@register_model("Tabulated")
class Tabulated(DispersionModel):
    """Table of ``n`` and ``k``, interpolated linearly in wavelength.

    Permittivity is ``(n + i k)²`` of the interpolated values, so ``n(wl)`` and
    ``k(wl)`` pass through the table and are straight lines between its points.

    Parameters
    ----------
    wl:
        Wavelengths of the table **[nm]**: 1-D, strictly increasing, at least
        two points. Always fixed; cannot be an ``nn.Parameter``.
    n:
        Refractive index at each wavelength.
    k:
        Extinction coefficient at each wavelength; ``k >= 0`` for absorption.
        Default ``None`` is lossless (all zeros).
    dtype:
        Storage dtype of the table (default ``float32``).

    Notes
    -----
    There is no extrapolation: a wavelength outside the table raises
    ``ValueError``.

    ``n`` and ``k`` may be ``nn.Parameter`` to fit the index point by point.
    They are stored as ``n_table``/``k_table`` (also the ``state_dict`` keys),
    since the base class reserves ``n``/``k``.
    """

    def __init__(self, wl, n, k=None, dtype=torch.float32):
        super().__init__()
        if isinstance(wl, nn.Parameter):
            raise ValueError("Tabulated wavelengths are fixed; wl cannot be an nn.Parameter")
        register(self, "wl_table", wl, dtype, arg="wl")
        register(self, "n_table", n, dtype, arg="n")
        register(self, "k_table", torch.zeros_like(self.n_table) if k is None else k, dtype, arg="k")

        if self.wl_table.ndim != 1 or len(self.wl_table) < 2:
            raise ValueError(f"wl must be 1-D with at least 2 points; got shape {tuple(self.wl_table.shape)}")
        for name, values in (("n", self.n_table), ("k", self.k_table)):
            if values.shape != self.wl_table.shape:
                raise ValueError(f"{name} must have the same shape as wl, {tuple(self.wl_table.shape)}; "
                                 f"got {tuple(values.shape)}")
        if not (self.wl_table.diff() > 0).all():
            raise ValueError(f"wl must be strictly increasing (after conversion to {dtype})")

    def permittivity(self, wl: Tensor) -> Tensor:
        """Return ``(n + i k)²`` of the interpolated table. ``wl`` in **nm**."""
        dtype = torch.promote_types(wl.dtype, self.wl_table.dtype)
        wl, grid = wl.to(dtype), self.wl_table.to(dtype)

        lo, hi = grid[0], grid[-1]
        if ((wl < lo * (1 - _EDGE_TOL)) | (wl > hi * (1 + _EDGE_TOL))).any():
            raise ValueError(f"wavelength outside the table range [{lo.item():g}, {hi.item():g}] nm; "
                             f"got [{wl.min().item():g}, {wl.max().item():g}] nm")

        # Interval i -> i + 1 containing each wavelength
        i = (torch.searchsorted(grid, wl.detach().contiguous(), right=True) - 1).clamp(0, len(grid) - 2)
        t = (wl - grid[i]) / (grid[i + 1] - grid[i])
        n = torch.lerp(self.n_table.to(dtype)[i], self.n_table.to(dtype)[i + 1], t)
        k = torch.lerp(self.k_table.to(dtype)[i], self.k_table.to(dtype)[i + 1], t)

        N = n + 1j * k
        return N * N
