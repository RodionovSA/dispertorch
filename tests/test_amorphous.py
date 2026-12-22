"""Tests for index-domain amorphous models (ForouhiBloomer)."""

import pytest
import torch
import torch.nn as nn

from dispertorch import ForouhiBloomer, Lorentz, Measurement, fit
from dispertorch.utils import MODEL_REGISTRY

HC = 1239.841984
WL = torch.linspace(300.0, 1200.0, 181, dtype=torch.float64)   # nm
WL_REF = torch.tensor([300.0, 400.0, 500.0, 800.0], dtype=torch.float64)

NAMES = ("n_inf", "f", "omega_0", "gamma", "E_g")
SIN = (1.8312, 0.0516, 7.0353, 0.8819, 2.8073)    # LPCVD Si3N4, high stress
TIO2 = (2.1318, 0.1715, 4.1203, 0.6072, 2.5663)   # sputtered TiO2


def fb(p, dtype=torch.float64):
    return ForouhiBloomer(*p, dtype=dtype)


# n, k exported by the ellipsometry software for the same films
@pytest.mark.parametrize("params, n_ref, k_ref", [
    (SIN, [2.18881, 2.09707, 2.06090, 2.02157], [0.00986, 0.00027, 0.0, 0.0]),
    (TIO2, [2.98939, 2.77928, 2.54725, 2.39105], [1.14066, 0.03457, 0.0, 0.0]),
])
def test_matches_ellipsometry_export(params, n_ref, k_ref):
    n, k = fb(params).nk(WL_REF)
    torch.testing.assert_close(n, torch.tensor(n_ref, dtype=torch.float64), atol=1e-3, rtol=0)
    torch.testing.assert_close(k, torch.tensor(k_ref, dtype=torch.float64), atol=1e-3, rtol=0)


def test_sum_with_lorentz_matches_ellipsometry_export():
    """E-beam TiO2 'oscillator' film: ForouhiBloomer + Lorentz, summed in permittivity."""
    m = (fb((1.8532, 0.2862, 4.1679, 0.5315, 3.3332))
         + Lorentz(14.135, 4.8529, 1.0454, dtype=torch.float64))
    n, k = m.nk(WL_REF)
    n_ref = torch.tensor([3.05989, 2.40793, 2.23964, 2.13262], dtype=torch.float64)
    k_ref = torch.tensor([0.74985, 0.04596, 0.02630, 0.01209], dtype=torch.float64)
    torch.testing.assert_close(n, n_ref, atol=1e-3, rtol=0)
    torch.testing.assert_close(k, k_ref, atol=1e-3, rtol=0)


def test_k_zero_below_gap_positive_above():
    E = HC / WL
    k = fb(TIO2).k(WL)
    assert (k[E <= TIO2[4]] == 0).all()
    assert (k[E > TIO2[4]] > 0).all()


def test_k_at_peak_energy():
    """At E = omega_0, k = f (omega_0 - E_g)² / gamma²."""
    n_inf, f, w0, g, Eg = TIO2
    k = fb(TIO2).k(torch.tensor([HC / w0], dtype=torch.float64))
    torch.testing.assert_close(k, torch.tensor([f * (w0 - Eg) ** 2 / g ** 2], dtype=torch.float64))


def test_zero_strength_is_constant_index():
    n, k = fb((1.7, 0.0, 4.0, 0.5, 2.5)).nk(WL)
    torch.testing.assert_close(n, torch.full_like(WL, 1.7))
    torch.testing.assert_close(k, torch.zeros_like(WL))


def test_absorbing_sign_convention():
    assert (fb(TIO2).permittivity(WL).imag >= 0).all()


def test_dtype_and_broadcast():
    m = fb(TIO2, dtype=torch.float32)
    eps = m.permittivity(torch.full((3, 4), 500.0))
    assert eps.shape == (3, 4) and eps.dtype == torch.complex64


def test_gradients_match_finite_differences():
    wl = torch.tensor([310.0, 380.0, 450.0, 700.0], dtype=torch.float64)

    def nk(*p):
        return torch.cat(ForouhiBloomer(*(nn.Parameter(v) for v in p), dtype=torch.float64).nk(wl))

    m = ForouhiBloomer(*(nn.Parameter(torch.tensor(v, dtype=torch.float64)) for v in TIO2),
                       dtype=torch.float64)
    n, k = m.nk(wl)
    (n.sum() + 2 * k.sum()).backward()
    w = torch.cat([torch.ones(4), 2 * torch.ones(4)]).double()
    h = 1e-6
    for i, name in enumerate(NAMES):
        hi, lo = (torch.tensor(TIO2, dtype=torch.float64) for _ in range(2))
        hi[i] += h
        lo[i] -= h
        fd = ((nk(*hi) - nk(*lo)) * w).sum() / (2 * h)
        torch.testing.assert_close(getattr(m, name).grad, fd.detach(), rtol=1e-5, atol=1e-6)


def test_scalar_args_are_buffers():
    m = fb(TIO2)
    assert len(list(m.parameters())) == 0
    assert set(NAMES) == set(m.state_dict())


def test_fit_recovers_parameters():
    truth = fb(TIO2)
    n, k = truth.nk(WL)
    start = (2.0, 0.1, 4.4, 0.9, 2.3)
    m = ForouhiBloomer(*(nn.Parameter(torch.tensor(v, dtype=torch.float64)) for v in start),
                       dtype=torch.float64)
    fit(m, [Measurement("n", WL, n), Measurement("k", WL, k)],
        bounds={"f": (0, None), "gamma": (0.01, None)})
    for name, v in zip(NAMES, TIO2):
        assert getattr(m, name).item() == pytest.approx(v, rel=1e-4), name


def test_registry():
    assert MODEL_REGISTRY["ForouhiBloomer"] is ForouhiBloomer
