"""hipcc flags of AITER's custom all-reduce module, for kernels that reuse its reduce and RMSNorm helpers.

Mirrors module_custom_all_reduce in aiter/jit/core.py: the same flags keep the helpers' codegen, hence the bits,
identical to AITER's own kernels.
"""

AITER_HIP_FLAGS = [
    "-DENABLE_CK=1",
    "-D__HIP_PLATFORM_AMD__=1",
    "-D__HIP_PLATFORM_HCC__=1",
    "-DLEGACY_HIPBLAS_DIRECT",
    "-DUSE_PROF_API=1",
    "-D__Float4_e2m1fn_x2",
    "-U__HIP_NO_HALF_CONVERSIONS__",
    "-U__HIP_NO_HALF_OPERATORS__",
    "-Wno-macro-redefined",
    "-Wno-missing-template-arg-list-after-template-kw",
    "-Wno-switch-bool",
    "-Wno-undefined-func-template",
    "-Wno-unused-result",
    "-Wno-vla-cxx-extension",
    "-fgpu-flush-denormals-to-zero",
    "-fno-offload-uniform-block",
    "-mllvm",
    "--amdgpu-kernarg-preload-count=32",
    "-mllvm",
    "--lsr-drop-solution=1",
    "-mllvm",
    "-amdgpu-early-inline-all=true",
    "-mllvm",
    "-amdgpu-function-calls=false",
    "-mllvm",
    "-enable-post-misched=0",
]
