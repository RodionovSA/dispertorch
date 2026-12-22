"""Index-domain dispersion models for amorphous absorbing films.

``ForouhiBloomer`` models ``n`` and ``k`` directly (like
:class:`~dispertorch.CauchyUrbach`), so ``permittivity`` returns ``(n + i k)²``.
Parameters are in photon energy (eV); wavelength input is in **nm**.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .base import DispersionModel
from .oscillator import _energy
from .utils import register, register_model

__all__ = ["ForouhiBloomer"]


@register_model("ForouhiBloomer")
class ForouhiBloomer(DispersionModel):
    r"""Forouhi-Bloomer model in the "New Amorphous" form used by HORIBA.

    .. math::

        k(E) &= \begin{cases}
            \dfrac{f\,(E - E_g)^2}{(E - \omega_0)^2 + \gamma^2} & E > E_g \\[6pt]
            0 & E \le E_g
        \end{cases} \\
        n(E) &= n_\infty + \frac{B\,(E - \omega_0) + C}{(E - \omega_0)^2 + \gamma^2}

    with :math:`B = \frac{f}{\gamma}\left[\gamma^2 - (\omega_0 - E_g)^2\right]` and
    :math:`C = 2 f \gamma\,(\omega_0 - E_g)`.

    Parameters
    ----------
    n_inf:
        High-frequency refractive index (dimensionless).
    f:
        Absorption strength (dimensionless); ``f >= 0``.
    omega_0:
        Energy of the absorption peak [eV] (HORIBA: ``ω_j``).
    gamma:
        Broadening [eV]; must be non-zero (HORIBA: ``Γ_j``).
    E_g:
        Optical gap [eV]; ``k = 0`` below it (HORIBA: ``ω_g``).
    dtype:
        Storage dtype of the coefficients (default ``float32``).

    Notes
    -----
    The background is ``n_inf``, an *index*: do not add a ``ConstantEps``
    background. Summing with other terms via ``+`` adds permittivities, e.g.
    ``ForouhiBloomer(...) + Lorentz(...)`` is ``(n + i k)² + eps_Lorentz``.

    ``k`` tends to the constant ``f`` at high energy, so the model is not
    strictly Kramers-Kronig consistent. Use it inside the fitted range and do not
    extrapolate; prefer :class:`~dispertorch.TaucLorentz` when both fit equally well.
    """

    def __init__(self, n_inf, f, omega_0, gamma, E_g, dtype=torch.float32):
        super().__init__()
        register(self, "n_inf", n_inf, dtype)
        register(self, "f", f, dtype)
        register(self, "omega_0", omega_0, dtype)
        register(self, "gamma", gamma, dtype)
        register(self, "E_g", E_g, dtype)

    def permittivity(self, wl: Tensor) -> Tensor:
        """Return ``(n + i k)²``. ``wl`` in **nm**."""
        E = _energy(wl)
        dE = E - self.omega_0
        gap = self.omega_0 - self.E_g
        den = dE ** 2 + self.gamma ** 2

        B = self.f / self.gamma * (self.gamma ** 2 - gap ** 2)
        C = 2 * self.f * self.gamma * gap
        n = self.n_inf + (B * dE + C) / den
        k = self.f * torch.clamp(E - self.E_g, min=0.0) ** 2 / den

        N = n + 1j * k
        return N * N
