"""Tests for the Tabulated model."""

import pytest
import torch
import torch.nn as nn

from dispertorch import ConstantEps, Measurement, Tabulated, fit

WL = [400.0, 500.0, 800.0]
N = [2.0, 1.8, 1.5]
K = [0.3, 0.1, 0.0]


def table(**kw):
    return Tabulated(WL, N, K, dtype=torch.float64, **kw)


def close(a, b):
    torch.testing.assert_close(a, torch.as_tensor(b, dtype=a.dtype))


def test_passes_through_table_points():
    n, k = table().nk(torch.tensor(WL, dtype=torch.float64))
    close(n, N)
    close(k, K)


def test_linear_between_points():
    n, k = table().nk(torch.tensor([450.0, 650.0], dtype=torch.float64))
    close(n, [1.9, 1.65])
    close(k, [0.2, 0.05])


def test_lossless_by_default():
    assert torch.equal(Tabulated(WL, N).k(torch.tensor([450.0])), torch.zeros(1))


@pytest.mark.parametrize("shape", [(), (1,), (2, 3)])
def test_output_shape(shape):
    eps = table().permittivity(torch.full(shape, 600.0))
    assert eps.shape == shape and eps.is_complex()


def test_integer_and_noncontiguous_wavelengths():
    close(table().n(torch.tensor([450])), [1.9])
    close(table().n(torch.tensor([[450.0, 650.0]] * 2).T), [[1.9, 1.9], [1.65, 1.65]])


@pytest.mark.parametrize("wl", [399.0, 801.0])
def test_out_of_range_raises(wl):
    with pytest.raises(ValueError, match="outside the table range"):
        table().permittivity(torch.tensor([500.0, wl]))


@pytest.mark.parametrize("stored, query", [(torch.float32, torch.float64), (torch.float64, torch.float32)])
def test_edges_tolerate_dtype_rounding(stored, query):
    edges = [400.1, 800.3]
    model = Tabulated(edges, [2.0, 1.5], dtype=stored)
    torch.testing.assert_close(model.n(torch.tensor(edges, dtype=query)).float(), torch.tensor([2.0, 1.5]))


@pytest.mark.parametrize("args, match", [
    (([500.0], [1.5]), "at least 2 points"),
    (([[400.0, 500.0]], [[1.5, 1.5]]), "1-D"),
    ((WL, [1.5, 1.5]), "n must have the same shape"),
    ((WL, N, [0.0]), "k must have the same shape"),
    ((WL[::-1], N), "strictly increasing"),
    (([400.0, 400.0, 500.0], N), "strictly increasing"),
    ((nn.Parameter(torch.tensor(WL)), N), "cannot be an nn.Parameter"),
])
def test_invalid_tables_raise(args, match):
    with pytest.raises(ValueError, match=match):
        Tabulated(*args)


def test_gradients():
    n = nn.Parameter(torch.tensor(N, dtype=torch.float64))
    k = nn.Parameter(torch.tensor(K, dtype=torch.float64))
    wl = torch.tensor([450.0, 700.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda *_: torch.view_as_real(model.permittivity(wl)),
        (wl, (model := Tabulated(WL, n, k, dtype=torch.float64)).n_table, model.k_table))


def test_fit_recovers_table():
    wl = torch.linspace(400.0, 800.0, 41, dtype=torch.float64)
    model = Tabulated(WL, nn.Parameter(torch.full((3,), 1.6)), dtype=torch.float64)
    fit(model, Measurement("n", wl, table().n(wl)))
    torch.testing.assert_close(model.n_table.detach(), torch.tensor(N, dtype=torch.float64),
                               atol=1e-4, rtol=0)


def test_composes():
    wl = torch.tensor([450.0], dtype=torch.float64)
    close((table() + ConstantEps(1.0)).permittivity(wl), table().permittivity(wl) + 1.0)
