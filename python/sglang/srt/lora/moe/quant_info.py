from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import torch

if TYPE_CHECKING:
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE


class MoeLoraBf16QuantInfo(msgspec.Struct, kw_only=True):
    """W13: [E, S*I, H], gate first when S=2. W2: [E, H, I]."""

    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    num_local_experts: int
    intermediate_size: int
    hidden_size: int

    @classmethod
    def from_layer(cls, base_layer: FusedMoE) -> MoeLoraBf16QuantInfo:
        return cls(
            w13_weight=base_layer.w13_weight,
            w2_weight=base_layer.w2_weight,
            num_local_experts=int(base_layer.num_local_experts),
            intermediate_size=int(base_layer.w2_weight.shape[2]),
            hidden_size=int(base_layer.w2_weight.shape[1]),
        )


class MoeLoraFp8QuantInfo(msgspec.Struct, kw_only=True):
    """FP8 weights in standard layout, with FP32 inverse block scales."""

    w13_weight: torch.Tensor  # [E_local, S * I, H] float8_e4m3fn
    w13_scale: torch.Tensor  # [E_local, ceil(S*I/block_n), ceil(H/block_k)]
    w2_weight: torch.Tensor  # [E_local, H, I] float8_e4m3fn
    w2_scale: torch.Tensor  # [E_local, ceil(H/block_n), ceil(I/block_k)]
    block_shape: tuple[int, int]
    num_local_experts: int
    intermediate_size: int
    hidden_size: int

    @classmethod
    def from_layer(cls, base_layer: FusedMoE) -> MoeLoraFp8QuantInfo:
        quant_info = cls(
            w13_weight=base_layer.w13_weight,
            w13_scale=base_layer.w13_weight_scale_inv,
            w2_weight=base_layer.w2_weight,
            w2_scale=base_layer.w2_weight_scale_inv,
            block_shape=tuple(base_layer.quant_method.weight_block_size),
            num_local_experts=int(base_layer.num_local_experts),
            intermediate_size=int(base_layer.w2_weight.shape[2]),
            hidden_size=int(base_layer.w2_weight.shape[1]),
        )
        _admit_fp8_block_weights(quant_info)
        return quant_info


def _admit_fp8_block_weights(quant_info: MoeLoraFp8QuantInfo) -> None:
    """Validate 128x128 weight blocks and scales once when binding weights."""
    if tuple(quant_info.block_shape) != (128, 128):
        raise NotImplementedError(
            f"MoE LoRA FP8 supports [128, 128] weight blocks, got "
            f"{list(quant_info.block_shape)}"
        )
    for name, value in (
        ("hidden_size", quant_info.hidden_size),
        ("intermediate_size", quant_info.intermediate_size),
    ):
        if value % 128:
            raise NotImplementedError(
                f"MoE LoRA FP8 requires {name} % 128 == 0, got {value}"
            )
    for name, scale, rows, cols in (
        (
            "w13_scale",
            quant_info.w13_scale,
            quant_info.w13_weight.shape[1],
            quant_info.hidden_size,
        ),
        (
            "w2_scale",
            quant_info.w2_scale,
            quant_info.hidden_size,
            quant_info.intermediate_size,
        ),
    ):
        expected = (quant_info.num_local_experts, -(-rows // 128), -(-cols // 128))
        if scale.dtype != torch.float32 or tuple(scale.shape) != expected:
            raise ValueError(
                f"{name} must be fp32 {list(expected)}, got {scale.dtype} "
                f"{tuple(scale.shape)}"
            )


class MoeLoraMxFp4QuantInfo(msgspec.Struct, kw_only=True):
    """Two E2M1 weights per byte with DeepGEMM's packed UE8M0 scales."""

    w13_weight: torch.Tensor
    w13_scale: torch.Tensor
    w2_weight: torch.Tensor
    w2_scale: torch.Tensor
    num_local_experts: int
    intermediate_size: int
    hidden_size: int

    @classmethod
    def from_layer(cls, base_layer: FusedMoE) -> MoeLoraMxFp4QuantInfo:
        if base_layer.params_dtype != torch.bfloat16:
            raise NotImplementedError("MXFP4 MoE LoRA requires BF16 activations.")
        for name in ("w13", "w2"):
            weight = getattr(base_layer, f"{name}_weight")
            scale = getattr(base_layer, f"{name}_weight_scale_inv")
            if (
                weight.ndim != 3
                or weight.dtype != torch.int8
                or not weight.is_contiguous()
            ):
                raise ValueError(
                    f"MXFP4 {name} requires contiguous packed int8 weights"
                )
            experts, rows, packed_k = weight.shape
            if rows % 128 or packed_k % 64 or not rows or not packed_k:
                raise ValueError(f"MXFP4 {name} requires dimensions divisible by 128")
            if (
                not getattr(scale, "format_ue8m0", False)
                or scale.dtype != torch.int32
                or scale.shape != (experts, rows, packed_k // 64)
                or scale.stride(1) != 1
            ):
                raise ValueError(f"MXFP4 {name} requires DeepGEMM UE8M0 scales")
        return cls(
            w13_weight=base_layer.w13_weight,
            w13_scale=base_layer.w13_weight_scale_inv,
            w2_weight=base_layer.w2_weight,
            w2_scale=base_layer.w2_weight_scale_inv,
            num_local_experts=int(base_layer.num_local_experts),
            intermediate_size=base_layer.w2_weight.shape[2] * 2,
            hidden_size=base_layer.w2_weight.shape[1],
        )


# Marlin's packed weights do not use the standard row-domain layout.
StandardLayoutQuantInfo = (
    MoeLoraBf16QuantInfo | MoeLoraFp8QuantInfo | MoeLoraMxFp4QuantInfo
)


class MoeLoraNvFp4MarlinQuantInfo(msgspec.Struct, kw_only=True):
    """Prepared Marlin W4A16 for BF16 activations and global scales."""

    w13_qweight: torch.Tensor
    w2_qweight: torch.Tensor
    w13_scales: torch.Tensor
    w2_scales: torch.Tensor
    w13_global_scale: torch.Tensor
    w2_global_scale: torch.Tensor
    num_local_experts: int
    intermediate_size: int
    hidden_size: int
    gate_up_slices: int

    @classmethod
    def from_layer(cls, base_layer: FusedMoE) -> MoeLoraNvFp4MarlinQuantInfo:
        if base_layer.params_dtype != torch.bfloat16:
            raise NotImplementedError("NVFP4 MoE LoRA requires BF16 activations.")
        for name in ("w13_weight", "w2_weight"):
            if getattr(base_layer, name).dtype != torch.int32:
                raise ValueError(
                    f"NVFP4 MoE LoRA requires already-prepared Marlin {name}."
                )
        return cls(
            w13_qweight=base_layer.w13_weight,
            w2_qweight=base_layer.w2_weight,
            w13_scales=base_layer.w13_weight_scale,
            w2_scales=base_layer.w2_weight_scale,
            w13_global_scale=base_layer.w13_weight_scale_2,
            w2_global_scale=base_layer.w2_weight_scale_2,
            num_local_experts=int(base_layer.num_local_experts),
            intermediate_size=int(base_layer.intermediate_size_per_partition),
            hidden_size=int(base_layer.hidden_size),
            gate_up_slices=2 if base_layer.moe_runner_config.is_gated else 1,
        )
