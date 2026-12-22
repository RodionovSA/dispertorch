"""Tests for from_spec / to_spec."""

import copy
import json

import pytest
import torch
import torch.nn as nn

from dispertorch import (MODEL_REGISTRY, Cauchy, CauchyUrbach, Composite, ConstantEps, ConstantIndex,
                         DispersionModel, Drude, ForouhiBloomer, Lorentz, Measurement, Sellmeier,
                         Tabulated, TaucLorentz, fit, from_spec, list_materials, material, to_spec)
from dispertorch.data.materials import _DB

WL = torch.linspace(400.0, 1200.0, 81)

MODELS = {
    "ConstantIndex": lambda **kw: ConstantIndex(1.5, 0.01, **kw),
    "ConstantEps": lambda **kw: ConstantEps(2.25, 0.1, **kw),
    "Drude": lambda **kw: Drude(7.9, 0.053, **kw),
    "Lorentz": lambda **kw: Lorentz(14.135, 4.8529, 1.0454, **kw),
    "TaucLorentz": lambda **kw: TaucLorentz(174.815, 3.505, 2.247, 1.452, **kw),
    "ForouhiBloomer": lambda **kw: ForouhiBloomer(2.0632, 0.1523, 4.5425, 1.592, 1.7653, **kw),
    "Cauchy": lambda **kw: Cauchy(1.5, 4e-3, 1e-5, **kw),
    "CauchyUrbach": lambda **kw: CauchyUrbach(2.1, 0.03, 1e-4, 0.05, 1.3, 2.5, **kw),
    "Sellmeier": lambda **kw: Sellmeier([0.6961663, 0.4079426], [0.00467914635, 0.013512063], **kw),
    "Tabulated": lambda **kw: Tabulated([400.0, 633.1, 1200.0], [2.1, 1.9, 1.8], [0.1, 0.01, 0.0], **kw),
}


def roundtrip(model, **kw):
    """Through JSON text, to prove the spec holds plain Python types only."""
    return from_spec(json.loads(json.dumps(to_spec(model))), **kw)


def assert_same_state(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    for key in sa:
        assert sa[key].dtype == sb[key].dtype and torch.equal(sa[key], sb[key]), key


def test_every_registered_model_is_covered():
    """A new model must be added to MODELS, so its round trip is tested."""
    builtin = {k for k, v in MODEL_REGISTRY.items() if v.__module__.startswith("dispertorch.")}
    assert builtin == set(MODELS)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("name", list(MODELS))
def test_roundtrip_is_exact(name, dtype):
    model = MODELS[name](dtype=dtype)
    loaded = roundtrip(model, dtype=dtype)
    assert type(loaded) is type(model)
    assert_same_state(model, loaded)
    assert torch.equal(model.permittivity(WL), loaded.permittivity(WL))


def test_roundtrip_composite():
    model = ConstantEps(1.0) + Drude(7.9, 0.05) + Lorentz(2.0, 0.4, 0.2)
    loaded = roundtrip(model)
    assert isinstance(loaded, Composite) and len(loaded.terms) == 3
    assert_same_state(model, loaded)


@pytest.mark.parametrize("name, source",
                         [(n, s) for n, sources in list_materials().items() for s in sources])
def test_roundtrip_presets(name, source):
    model = material(name, source)
    assert_same_state(model, roundtrip(model))


def test_random_float32_values_are_exact():
    values = torch.randn(200, generator=torch.Generator().manual_seed(0)) * 1e3
    for v in values:
        assert torch.equal(roundtrip(ConstantEps(v)).eps_re, v)


def test_float32_values_are_written_short():
    assert to_spec(Drude(0.1, 0.053)) == {"model": "Drude", "omega_p": 0.1, "gamma": 0.053}


def test_constant_index_uses_constructor_names():
    assert to_spec(ConstantIndex(1.5)) == {"model": "ConstantIndex", "n": 1.5, "k": 0.0}


def test_roundtrip_after_deepcopy():
    model = copy.deepcopy(ConstantIndex(1.5, 0.01) + Lorentz(2.0, 3.0, 0.2))
    assert_same_state(model, roundtrip(model))


def test_fitted_parameters_are_saved():
    target = Cauchy(1.5, 4e-3, dtype=torch.float64)
    wl = WL.double()
    model = Cauchy(nn.Parameter(torch.tensor(1.4)), nn.Parameter(torch.tensor(1e-3)))
    fit(model, Measurement("n", wl, target.n(wl)))
    loaded = roundtrip(model)
    assert_same_state(model, loaded)
    assert loaded.A.item() == pytest.approx(1.5, abs=1e-5)
    assert not list(loaded.parameters())


def test_metadata_ignored_and_spec_not_modified():
    spec = {"model": "ConstantEps", "eps_re": 2.0, "source": "me", "range_um": [0.4, 0.8]}
    before = copy.deepcopy(spec)
    assert from_spec(spec, dtype=torch.float64).eps_re.dtype == torch.float64
    assert spec == before
    material("Au")
    assert _DB["Au"]["rakic-ld"]["source"]


@pytest.mark.parametrize("spec, error, match", [
    ({"eps_re": 1.0}, ValueError, "no 'model' key"),
    ({"model": "Nope"}, ValueError, "Unknown model 'Nope'"),
    ({"model": "Composite", "term": []}, ValueError, "exactly 'terms'"),
    ({"model": "Composite", "terms": []}, ValueError, "at least one term"),
    ({"model": "Drude", "omega_p": 1.0, "gama": 1.0}, TypeError, "gama"),
])
def test_invalid_specs_raise(spec, error, match):
    with pytest.raises(error, match=match):
        from_spec(spec)


def test_to_spec_rejects_unregistered_and_nonfinite():
    class Custom(DispersionModel):
        pass

    with pytest.raises(TypeError, match="not a registered"):
        to_spec(Custom())
    with pytest.raises(ValueError, match="ConstantEps.eps_re is nan"):
        to_spec(ConstantEps(float("nan")))
