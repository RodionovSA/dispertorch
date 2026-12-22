"""Convert models to and from plain dictionaries ("specs").

A spec holds only strings, numbers, lists and dicts, so it can be stored as JSON
or YAML. It is the format of the bundled ``materials.json``::

    {"model": "Composite", "terms": [
        {"model": "ConstantEps", "eps_re": 1.5},
        {"model": "TaucLorentz", "A": 175.0, "omega_0": 3.5, "gamma": 2.2, "E_g": 1.45}]}

``model`` is a name in ``MODEL_REGISTRY`` (or ``"Composite"``); the other keys are
that class's constructor arguments.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

from .base import Composite, DispersionModel
from .utils import MODEL_REGISTRY

__all__ = ["from_spec", "to_spec"]

# Descriptive keys allowed in a spec but not passed to the model
_METADATA_KEYS = frozenset({"source", "range_um"})


def from_spec(spec: Mapping[str, Any], dtype: torch.dtype | None = None) -> DispersionModel:
    """Build a model from a spec dictionary.

    Parameters
    ----------
    spec:
        ``{"model": name, **constructor_arguments}``, or
        ``{"model": "Composite", "terms": [spec, ...]}``. The descriptive keys
        ``source`` and ``range_um`` are ignored; any other unknown key raises.
    dtype:
        Storage dtype of the coefficients; default is each model's own (``float32``).

    Returns
    -------
    DispersionModel
        Coefficients are plain buffers, not ``nn.Parameter``.
    """
    if "model" not in spec:
        raise ValueError(f"spec has no 'model' key; got keys {sorted(spec)}")
    name = spec["model"]
    kwargs = {k: v for k, v in spec.items() if k != "model" and k not in _METADATA_KEYS}

    if name == "Composite":
        if set(kwargs) != {"terms"}:
            raise ValueError(f"Composite spec takes exactly 'terms'; got {sorted(kwargs)}")
        return Composite([from_spec(term, dtype) for term in kwargs["terms"]])

    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}; available: {sorted(MODEL_REGISTRY)}")
    if dtype is not None:
        kwargs["dtype"] = dtype
    return MODEL_REGISTRY[name](**kwargs)


def to_spec(model: DispersionModel) -> dict[str, Any]:
    """Return the spec dictionary of a model; the inverse of :func:`from_spec`.

    Current coefficient values are stored, so this can be called right after
    :func:`~dispertorch.fit`. Which coefficients were trainable, their dtype and
    their device are not stored.

    Custom models work if they are registered with ``register_model`` and store
    every constructor argument with ``register``.
    """
    if type(model) is Composite:
        return {"model": "Composite", "terms": [to_spec(term) for term in model.terms]}

    cls = type(model)
    name = next((key for key, value in MODEL_REGISTRY.items() if value is cls), None)
    if name is None:
        raise TypeError(f"{cls.__name__} is not a registered dispersion model")

    spec: dict[str, Any] = {"model": name}
    for arg, attr in model.__dict__.get("_coefficients", {}).items():   # filled by register()
        spec[arg] = _to_python(getattr(model, attr), f"{name}.{arg}")
    return spec


def _to_python(value: Tensor, label: str) -> float | list:
    """Tensor to float / nested list, using the shortest decimals that round-trip."""
    value = value.detach().cpu()
    if value.ndim:
        return [_to_python(v, label) for v in value]
    x = value.item()
    if not math.isfinite(x):
        raise ValueError(f"{label} is {x}; only finite coefficients can be stored")
    # float32 0.1 is 0.10000000149011612 as a Python float: write 0.1 instead
    for digits in range(1, 17):
        short = float(f"{x:.{digits}g}")
        if torch.tensor(short, dtype=value.dtype).item() == x:
            return short
    return x
