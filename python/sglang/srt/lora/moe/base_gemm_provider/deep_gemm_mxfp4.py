"""Blackwell grouped MXFP4 expert GEMMs with BF16 LoRA insertion points."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.lora.moe.base_gemm_provider.base import MoeBaseProviderContract
from sglang.srt.lora.moe.base_gemm_provider.contiguous_row_domain import (
    ContiguousRowDomainProvider,
    ContiguousRowState,
)
from sglang.srt.lora.moe.base_gemm_provider.masked_row_domain import (
    MaskedRowDomainProvider,
    MaskedRowState,
)
from sglang.srt.lora.moe.quant_info import MoeLoraMxFp4QuantInfo

if TYPE_CHECKING:
    from sglang.srt.lora.workspace import LoraWorkspace

_M_ALIGNMENT = 128


def _contract(layout: str) -> MoeBaseProviderContract:
    return MoeBaseProviderContract(
        key=f"deep_gemm_mxfp4_{layout}",
        quant_info_cls=MoeLoraMxFp4QuantInfo,
        gate_first=True,
        interleaved=False,
        gate_up_output_dtype=torch.bfloat16,
        lora_delta_dtype=torch.bfloat16,
        lora_activation_dtype=torch.bfloat16,
    )


def _quantize(
    rows: torch.Tensor, masked_m: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    return sglang_per_token_group_quant_fp8(
        rows,
        group_size=128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
        masked_m=masked_m,
    )


class _ContiguousRows(ContiguousRowState, kw_only=True):
    expert_ids: torch.Tensor


class DeepGemmMxFp4ContiguousProvider(ContiguousRowDomainProvider):
    contract = _contract("contiguous")

    def __init__(self, quant_info: MoeLoraMxFp4QuantInfo) -> None:
        super().__init__(quant_info, m_alignment=_M_ALIGNMENT)

    def prepare(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        top_k: int,
        workspace: LoraWorkspace | None = None,
    ) -> _ContiguousRows:
        rows = super().prepare(hidden_states, topk_ids, top_k, workspace)
        starts = torch.arange(
            0,
            rows.m_pad_ceiling,
            _M_ALIGNMENT,
            device=hidden_states.device,
            dtype=torch.int32,
        )
        owners = torch.searchsorted(
            rows.seg_offsets[1:], starts, right=True, out_int32=True
        )
        owners.masked_fill_(owners == self.num_local_experts, -1)
        return _ContiguousRows(
            **msgspec.structs.asdict(rows),
            expert_ids=owners.repeat_interleave(_M_ALIGNMENT),
        )

    def gateup(self, row_state: _ContiguousRows, out: torch.Tensor) -> None:
        assert row_state.hidden_compact is not None
        deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_contig(
            _quantize(row_state.hidden_compact),
            (self.quant_info.w13_weight, self.quant_info.w13_scale),
            out,
            row_state.expert_ids,
            recipe_a=(1, 128),
            recipe_b=(1, 32),
        )

    def down(
        self, row_state: _ContiguousRows, act_out: torch.Tensor, out: torch.Tensor
    ) -> None:
        deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_contig(
            _quantize(act_out),
            (self.quant_info.w2_weight, self.quant_info.w2_scale),
            out,
            row_state.expert_ids,
            recipe_a=(1, 128),
            recipe_b=(1, 32),
        )


class DeepGemmMxFp4MaskedProvider(MaskedRowDomainProvider):
    contract = _contract("masked")
    _m_alignment = _M_ALIGNMENT

    def gateup(self, row_state: MaskedRowState, out: torch.Tensor) -> None:
        deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
            _quantize(row_state.hidden_permuted, row_state.masked_m),
            (self.quant_info.w13_weight, self.quant_info.w13_scale),
            out,
            row_state.masked_m,
            row_state.expected_m,
            recipe_a=(1, 128),
            recipe_b=(1, 32),
        )

    def down(
        self, row_state: MaskedRowState, act_out: torch.Tensor, out: torch.Tensor
    ) -> None:
        deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
            _quantize(act_out, row_state.masked_m),
            (self.quant_info.w2_weight, self.quant_info.w2_scale),
            out,
            row_state.masked_m,
            row_state.expected_m,
            recipe_a=(1, 128),
            recipe_b=(1, 32),
        )
