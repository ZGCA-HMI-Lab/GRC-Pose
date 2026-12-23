"""Small shared DINOv3 loading and preprocessing helpers."""

from __future__ import annotations

import sys

import cv2
import numpy as np
import torch


def convert_hf_dinov3_vit_state_dict(weights: str, model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Convert HF-style DINOv3 ViT safetensors into official repo keys."""
    from safetensors.torch import load_file

    hf = load_file(str(weights), device="cpu")
    depth = len([key for key in hf if key.startswith("layer.") and key.endswith(".norm1.weight")])
    out: dict[str, torch.Tensor] = {}

    def put(dst: str, src: str, *, squeeze0: bool = False) -> None:
        if src not in hf:
            raise KeyError(f"missing DINOv3 weight key {src!r} in {weights}")
        value = hf[src]
        out[dst] = value.squeeze(0) if squeeze0 else value

    put("cls_token", "embeddings.cls_token")
    put("storage_tokens", "embeddings.register_tokens")
    put("mask_token", "embeddings.mask_token", squeeze0=True)
    put("patch_embed.proj.weight", "embeddings.patch_embeddings.weight")
    put("patch_embed.proj.bias", "embeddings.patch_embeddings.bias")
    put("norm.weight", "norm.weight")
    put("norm.bias", "norm.bias")
    for index in range(depth):
        prefix = f"layer.{index}"
        dst = f"blocks.{index}"
        put(f"{dst}.norm1.weight", f"{prefix}.norm1.weight")
        put(f"{dst}.norm1.bias", f"{prefix}.norm1.bias")
        put(f"{dst}.norm2.weight", f"{prefix}.norm2.weight")
        put(f"{dst}.norm2.bias", f"{prefix}.norm2.bias")
        out[f"{dst}.attn.qkv.weight"] = torch.cat(
            [
                hf[f"{prefix}.attention.q_proj.weight"],
                hf[f"{prefix}.attention.k_proj.weight"],
                hf[f"{prefix}.attention.v_proj.weight"],
            ],
            dim=0,
        )
        k_bias = torch.zeros_like(hf[f"{prefix}.attention.q_proj.bias"])
        out[f"{dst}.attn.qkv.bias"] = torch.cat(
            [hf[f"{prefix}.attention.q_proj.bias"], k_bias, hf[f"{prefix}.attention.v_proj.bias"]],
            dim=0,
        )
        put(f"{dst}.attn.proj.weight", f"{prefix}.attention.o_proj.weight")
        put(f"{dst}.attn.proj.bias", f"{prefix}.attention.o_proj.bias")
        put(f"{dst}.ls1.gamma", f"{prefix}.layer_scale1.lambda1")
        put(f"{dst}.ls2.gamma", f"{prefix}.layer_scale2.lambda1")
        put(f"{dst}.mlp.fc1.weight", f"{prefix}.mlp.up_proj.weight")
        put(f"{dst}.mlp.fc1.bias", f"{prefix}.mlp.up_proj.bias")
        put(f"{dst}.mlp.fc2.weight", f"{prefix}.mlp.down_proj.weight")
        put(f"{dst}.mlp.fc2.bias", f"{prefix}.mlp.down_proj.bias")

    model_state = model.state_dict()
    filtered = {
        key: value
        for key, value in out.items()
        if key in model_state and tuple(model_state[key].shape) == tuple(value.shape)
    }
    if len(filtered) < len(out):
        bad = sorted(set(out) - set(filtered))
        raise ValueError(f"DINOv3 converted state has incompatible keys: {bad[:12]}")
    return filtered


def load_dino_model(repo: str, model_name: str, device: torch.device, weights: str = "") -> torch.nn.Module:
    # DINOv3's hubconf also imports unrelated segmentation and evaluation packages.
    sys.path.insert(0, str(repo))
    try:
        from dinov3.hub import backbones

        build = getattr(backbones, model_name)
    finally:
        sys.path.pop(0)
    weights = str(weights).strip()
    if weights:
        if weights.endswith(".safetensors"):
            model = build(pretrained=False)
            converted = convert_hf_dinov3_vit_state_dict(weights, model)
            result = model.load_state_dict(converted, strict=False)
            allowed_missing_prefixes = ("rope_embed.periods",)
            allowed_missing_suffixes = ("attn.qkv.bias_mask",)
            bad_missing = [
                key
                for key in result.missing_keys
                if key not in allowed_missing_prefixes
                and not any(key.endswith(suffix) for suffix in allowed_missing_suffixes)
            ]
            if bad_missing or result.unexpected_keys:
                raise RuntimeError(
                    f"failed to load DINOv3 safetensors cleanly; missing={bad_missing[:12]}, "
                    f"unexpected={result.unexpected_keys[:12]}"
                )
        else:
            model = build(pretrained=True, weights=weights)
    else:
        model = build(pretrained=True)
    model = model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def prepare_dino_batch(images: list[np.ndarray], size: int, device: torch.device) -> torch.Tensor:
    arrays = []
    for image in images:
        value = np.asarray(image, dtype=np.float32)
        if value.ndim != 3 or value.shape[-1] != 3:
            raise ValueError(f"expected HWC RGB image, got {value.shape}")
        if value.max(initial=0.0) > 2.0:
            value = value / 255.0
        value = cv2.resize(value, (int(size), int(size)), interpolation=cv2.INTER_AREA)
        arrays.append(torch.from_numpy(value.transpose(2, 0, 1)))
    batch = torch.stack(arrays, dim=0).to(device=device, dtype=torch.float32)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return (batch - mean) / std


# Backward-compatible private names used by the research scripts.
_convert_hf_dinov3_vit_state_dict = convert_hf_dinov3_vit_state_dict
_load_dino_model = load_dino_model
_prepare_dino_batch = prepare_dino_batch
