import pytest
import torch

from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_sm100 import select_mxfp8_small_m_config
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.fp8_utils import (
    flashinfer_mxfp8_blockscaled_linear,
    select_glm_loop_mxfp8_tactic,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_small_m_split_k_is_opt_in() -> None:
    shape = (8, 4096, 6144)
    assert select_mxfp8_small_m_config(*shape) == (8, 6, 4)
    assert select_mxfp8_small_m_config(*shape, batch_invariant=True) == (8, 8, 1)
    cfg = select_mxfp8_small_m_config(64, 6144, 256, batch_invariant=True)
    assert cfg == (64, 2, 1)
    for shape in [(65, 6144, 256), (16, 3072, 6144), (1, 4096, 96)]:
        assert select_mxfp8_small_m_config(*shape, batch_invariant=True) is None


@pytest.mark.parametrize(
    "m,n,tile",
    [
        (33, 2624, (128, 64)),
        (123, 6144, (128, 64)),
        (256, 4096, (128, 128)),
        (4096, 2624, (256, 128)),
        (4096, 6144, (256, 192)),
        (4096, 4096, (256, 256)),
    ],
)
def test_glm_loop_unsplit_tiles(m: int, n: int, tile: tuple[int, int]) -> None:
    actual, _, swap_ab, _, split_k = select_glm_loop_mxfp8_tactic(m, n)
    assert actual == tile and split_k == 1 and not swap_ab


@pytest.mark.parametrize(
    "m,tile_n", [(1, 8), (8, 8), (9, 16), (16, 16), (17, 32), (32, 32)]
)
def test_glm_loop_short_batches_swap_operands(m: int, tile_n: int) -> None:
    expected = (128, tile_n), (1, 1), True, False, 1
    assert select_glm_loop_mxfp8_tactic(m, 2624) == expected


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="Requires B300",
)
def test_glm_loop_compiled_linear_matches_cutlass() -> None:
    from flashinfer import mm_mxfp8, mxfp8_quantize
    from flashinfer.autotuner import autotune

    linear = torch.compile(
        flashinfer_mxfp8_blockscaled_linear, backend="eager", fullgraph=True
    )
    rng = torch.Generator(device="cuda").manual_seed(42)
    kwargs = dict(device="cuda", dtype=torch.bfloat16, generator=rng)
    with envs.SGLANG_OPT_GLM_LOOP_BATCH_INVARIANT.override(True):
        for m, n, k in [
            (8, 6144, 256),
            (1, 512, 6144),
            (17, 2624, 6144),
            (123, 2624, 6144),
        ]:
            x, sx = mxfp8_quantize(torch.randn(m, k, **kwargs))
            w, sw = mxfp8_quantize(torch.randn(n, k, **kwargs))
            with autotune(False, skip_ops={"mxfp8_gemm"}):
                ref = mm_mxfp8(x, w.t(), sx, sw, backend="cutlass")
            got = linear(x, w, sw, input_scale=sx, backend="cute-dsl")
            assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
