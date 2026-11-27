"""Choose compatible SDPA kernels per model call without changing HF's masks."""

from functools import wraps

from torch.nn.attention import SDPBackend, sdpa_kernel

SDPA_POLICY = "flash_prefill_cached_fallback_v1"
SDPA_DESCRIPTION = "sdpa: flash prefill; flash/efficient/math cached calls"


def allowed_backends(device_type, *, has_past):
    if device_type == "cpu":
        # Explicit CPU algebra/testing path; production runners require CUDA.
        return [SDPBackend.MATH]
    if device_type != "cuda":
        raise ValueError(f"Unsupported attention device: {device_type}")
    if not has_past:
        # Long full-context prefill must not silently allocate quadratic scores.
        return [SDPBackend.FLASH_ATTENTION]
    # HF's batched question after prefill has a rectangular, offset causal mask.
    # Preserve that mask. Torch 2.8 Flash rejects it; Efficient or Math can use it.
    # Only the newly supplied question/decode tokens are queries in this phase.
    return [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


def install_sdpa_policy(model):
    """Scope flags to each root forward, restoring them even when it raises.

    The shared adapter passes cache arguments by keyword. Q/K/V, masks, cache
    objects and positions pass to HF unchanged. One fresh model per process.
    """
    if getattr(model, "_quarot_sdpa_policy_installed", False):
        raise RuntimeError("SDPA policy already installed on this model")
    original = model.forward

    @wraps(original)
    def forward(*args, **kwargs):
        inputs = kwargs.get("input_ids", args[0] if args else None)
        if inputs is None:
            inputs = kwargs.get("inputs_embeds")
        if inputs is None:
            raise ValueError("SDPA policy requires model input_ids or inputs_embeds")
        backends = allowed_backends(
            inputs.device.type, has_past=kwargs.get("past_key_values") is not None
        )
        with sdpa_kernel(backends):
            return original(*args, **kwargs)

    model.forward = forward
    model._quarot_sdpa_policy_installed = True
