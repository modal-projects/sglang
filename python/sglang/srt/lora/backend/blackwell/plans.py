"""Launch planning for Blackwell BF16 fused multi-LoRA kernels."""

import torch

SM_SMEM = 233472  # 228 KB per SM, of which each resident CTA also reserves 1 KB

_CLUSTER_CAP = {}


def max_active_clusters(cluster, smem, threads=256):
    """Co-resident clusters of `cluster` CTAs from cuOccupancyMaxActiveClusters."""
    key = (cluster, smem, threads)
    if key in _CLUSTER_CAP:
        return _CLUSTER_CAP[key]
    cap = None
    prog = None
    mod = None
    cu = None
    nvrtc = None
    try:
        # Optional CUDA driver/NVRTC bindings may be absent on CPU-only test hosts.
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        torch.cuda.init()
        src = b'extern "C" __global__ void stub(){ extern __shared__ char s[]; s[threadIdx.x] = 0; }'
        err, prog = nvrtc.nvrtcCreateProgram(src, b"stub.cu", 0, [], [])
        major, minor = torch.cuda.get_device_capability()
        arch = f"--gpu-architecture=sm_{major}{minor}".encode()
        nvrtc.nvrtcCompileProgram(prog, 1, [arch])
        err, size = nvrtc.nvrtcGetCUBINSize(prog)
        cubin = b" " * size
        nvrtc.nvrtcGetCUBIN(prog, cubin)
        err, mod = cu.cuModuleLoadData(cubin)
        err, fn = cu.cuModuleGetFunction(mod, b"stub")
        cu.cuFuncSetAttribute(
            fn,
            cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            smem,
        )
        cu.cuFuncSetAttribute(
            fn,
            cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
            1,
        )
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = cluster, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = threads, 1, 1
        cfg.sharedMemBytes = smem
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        attr.value.clusterDim.x, attr.value.clusterDim.y, attr.value.clusterDim.z = (
            cluster,
            1,
            1,
        )
        cfg.attrs = [attr]
        cfg.numAttrs = 1
        err, n = cu.cuOccupancyMaxActiveClusters(fn, cfg)
        if err == cu.CUresult.CUDA_SUCCESS:
            cap = int(n)
    except Exception:
        cap = None
    finally:
        if mod is not None and cu is not None:
            cu.cuModuleUnload(mod)
        if prog is not None and nvrtc is not None:
            nvrtc.nvrtcDestroyProgram(prog)
    _CLUSTER_CAP[key] = cap
    return cap


def check_one_wave(name, grid, smem, sms, tmem_cols=256, threads=256, cluster=1):
    """Ensure every CTA of a launch fits in one wave so inter-CTA spin-waits cannot deadlock."""
    per_sm = min(SM_SMEM // (smem + 1024), 512 // tmem_cols, 2048 // threads)
    if grid > per_sm * sms:
        raise ValueError(
            f"{name}: grid {grid} exceeds one wave ({per_sm} CTAs/SM x {sms} SMs, "
            f"smem {smem}); spin-waits between CTAs could deadlock"
        )
    if cluster > 1:
        cap = max_active_clusters(cluster, smem, threads)
        if cap is not None and grid > cap * cluster:
            raise ValueError(
                f"{name}: grid {grid} in clusters of {cluster} exceeds the "
                f"{cap} co-resident clusters (smem {smem}); not one wave"
            )
    return per_sm
