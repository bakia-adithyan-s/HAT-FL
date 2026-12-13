"""Post-training model update scaling attack for federated backdoors."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping

import torch
import torch.nn as nn

from hatfl.models.model_utils import get_parameters, set_parameters


def scale_model_update(
    global_params: Mapping[str, torch.Tensor],
    local_params: Mapping[str, torch.Tensor],
    scale_factor: float = 5.0,
) -> OrderedDict[str, torch.Tensor]:
    """Compute W_malicious = W_global + scale_factor * (W_local - W_global).

    Validates parameter count, exact key ordering, tensor shapes, and floating-point dtypes.
    """
    if not math.isfinite(scale_factor) or scale_factor < 0.0:
        raise ValueError(f"scale_factor must be finite and >= 0.0, got {scale_factor}.")

    if not global_params or not local_params:
        raise ValueError("global_params and local_params must be non-empty.")

    global_keys = list(global_params.keys())
    local_keys = list(local_params.keys())

    if len(global_keys) != len(local_keys):
        raise ValueError(
            f"Parameter length mismatch: global has {len(global_keys)} keys, "
            f"local has {len(local_keys)} keys."
        )

    if global_keys != local_keys:
        raise ValueError("Parameter key set or ordering mismatch between global and local models.")

    scaled: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key in global_keys:
        g_tensor = global_params[key]
        l_tensor = local_params[key]

        if not isinstance(g_tensor, torch.Tensor) or not isinstance(l_tensor, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor values for parameter '{key}'.")

        if not torch.is_floating_point(g_tensor) or not torch.is_floating_point(l_tensor):
            raise ValueError(
                f"Non-floating-point tensor encountered for '{key}' "
                f"(global={g_tensor.dtype}, local={l_tensor.dtype}); "
                "integer buffers such as num_batches_tracked must be excluded."
            )

        if g_tensor.shape != l_tensor.shape:
            raise ValueError(
                f"Shape mismatch for '{key}': global={tuple(g_tensor.shape)}, "
                f"local={tuple(l_tensor.shape)}."
            )

        if g_tensor.dtype != l_tensor.dtype:
            raise ValueError(
                f"Dtype mismatch for '{key}': global={g_tensor.dtype}, local={l_tensor.dtype}."
            )

        g_cpu = g_tensor.detach().cpu()
        l_cpu = l_tensor.detach().cpu()
        delta = l_cpu - g_cpu
        scaled[key] = (g_cpu + scale_factor * delta).to(dtype=g_cpu.dtype)

    return scaled


def apply_model_poisoning_to_model(
    model: nn.Module,
    global_params: Mapping[str, torch.Tensor],
    scale_factor: float = 5.0,
    clamp_running_var: bool = True,
    scale_buffers: bool = False,
) -> OrderedDict[str, torch.Tensor]:
    """Scale a trained local model's update relative to received global parameters.

    When `scale_buffers=True`, scales all floating-point state_dict tensors (including
    BatchNorm `running_mean`/`running_var` buffers) and optionally clamps `running_var`
    to `>= 1e-6` to avoid negative-variance NaNs. When `scale_buffers=False`, applies
    exact scaling strictly to trainable parameters (`model.named_parameters()`) while
    preserving BatchNorm running statistics at their local values without clamping.
    """
    local_params = get_parameters(model)
    if scale_buffers:
        malicious_params = scale_model_update(
            global_params=global_params,
            local_params=local_params,
            scale_factor=scale_factor,
        )
        if clamp_running_var:
            for key, tensor in malicious_params.items():
                if key.endswith("running_var"):
                    malicious_params[key] = tensor.clamp(min=1e-6)
    else:
        trainable_keys = {name for name, _ in model.named_parameters()}
        missing = [k for k in trainable_keys if k not in global_params]
        if missing:
            raise ValueError(f"Missing trainable keys in global_params: {missing[:5]}")
        g_train = {k: global_params[k] for k in local_params if k in trainable_keys}
        l_train = {k: local_params[k] for k in local_params if k in trainable_keys}
        scaled_train = scale_model_update(
            global_params=g_train,
            local_params=l_train,
            scale_factor=scale_factor,
        )
        malicious_params = local_params.copy()
        for key, tensor in scaled_train.items():
            malicious_params[key] = tensor

    set_parameters(model, malicious_params, strict_float_keys=True)
    return malicious_params
