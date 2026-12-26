import json
import os
import struct
import tempfile
import unittest

import numpy as np
import torch

from sglang.srt.lora.lora_prepare_process import (
    _BPXZ_MAGIC_V1,
    _BPXZ_MAGIC_V2,
    _SHARD_RAW_CACHE,
    _pread_file_tensors,
    list_file_tensors,
)


def _write_plain_safetensors(path: str, tensors: dict[str, torch.Tensor]) -> bytes:
    header = {}
    parts = []
    off = 0
    for name in sorted(tensors):
        t = tensors[name].contiguous()
        nbytes = t.numel() * t.element_size()
        dtype_map = {
            torch.bfloat16: "BF16",
            torch.float16: "F16",
            torch.float32: "F32",
        }
        header[name] = {
            "dtype": dtype_map[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [off, off + nbytes],
        }
        parts.append(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        off += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    prefix = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes
    with open(path, "wb") as f:
        f.write(prefix)
        for p in parts:
            f.write(p)
    return prefix


def _write_bpxz(
    path: str,
    prefix: bytes,
    base_rel: str | None,
    prev_u8: np.ndarray | None,
    curr_u8: np.ndarray,
    chunk_bytes: int = 16384,
    v2_sub_zz: bool = True,
) -> None:
    import zstandard as zstd

    cctx = zstd.ZstdCompressor(level=1)
    raw_sizes = []
    chunks = []
    is_keyframe = base_rel is None
    for off in range(0, curr_u8.nbytes, chunk_bytes):
        end = min(off + chunk_bytes, curr_u8.nbytes)
        c = curr_u8[off:end]
        even = c.nbytes & ~1
        planes = np.empty(c.nbytes, dtype=np.uint8)
        if even:
            half = even // 2
            if is_keyframe:
                w = c[:even].view(np.uint16)
            elif v2_sub_zz:
                assert prev_u8 is not None
                p = prev_u8[off:end]
                d = np.subtract(c[:even].view(np.uint16), p[:even].view(np.uint16)).view(np.int16)
                w = np.bitwise_xor(
                    np.left_shift(d, np.int16(1)).view(np.uint16),
                    np.right_shift(d, np.int16(15)).view(np.uint16),
                )
            else:
                assert prev_u8 is not None
                p = prev_u8[off:end]
                w = np.bitwise_xor(p[:even].view(np.uint16), c[:even].view(np.uint16))
            planes[:half] = (w >> 8).astype(np.uint8)
            planes[half:even] = (w & 0xFF).astype(np.uint8)
        if c.nbytes > even:
            if is_keyframe:
                planes[even] = c[even]
            else:
                assert prev_u8 is not None
                p = prev_u8[off:end]
                planes[even] = (
                    ((int(c[even]) - int(p[even])) & 0xFF)
                    if v2_sub_zz
                    else (int(p[even]) ^ int(c[even]))
                )
        raw_sizes.append(c.nbytes)
        chunks.append(cctx.compress(memoryview(planes)))

    meta = {
        "base_rel": base_rel,
        "header_len": len(prefix),
        "data_bytes": int(curr_u8.nbytes),
        "chunk_raw_bytes": raw_sizes,
        "chunk_enc_bytes": [len(c) for c in chunks],
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(_BPXZ_MAGIC_V2 if v2_sub_zz else _BPXZ_MAGIC_V1)
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        f.write(prefix)
        for c in chunks:
            f.write(c)


class TestLoRABpxzPrepare(unittest.TestCase):
    def setUp(self):
        _SHARD_RAW_CACHE.clear()

    def tearDown(self):
        _SHARD_RAW_CACHE.clear()

    def test_warm_cache_hit_and_cold_late_joiner_chain(self):
        for v2_sub_zz in (False, True):
            with self.subTest(v2_sub_zz=v2_sub_zz):
                _SHARD_RAW_CACHE.clear()
                torch.manual_seed(7)
                v0 = {
                    "layers.0.lora_A.weight": torch.randn(16, 128, dtype=torch.bfloat16),
                    "layers.0.lora_B.weight": torch.randn(128, 16, dtype=torch.bfloat16),
                    "layers.1.scale": torch.randn(32, dtype=torch.float32),
                }
                v1 = {k: (v + 0.01).to(v.dtype) for k, v in v0.items()}
                v2 = {k: (v - 0.02).to(v.dtype) for k, v in v1.items()}

                def flat_u8(ts):
                    return np.concatenate(
                        [
                            ts[k].contiguous().reshape(-1).view(torch.uint8).numpy()
                            for k in sorted(ts)
                        ]
                    )

                with tempfile.TemporaryDirectory() as tmp:
                    for name in ("v0", "v1", "v2"):
                        os.makedirs(os.path.join(tmp, name))
                    p0 = os.path.join(tmp, "v0", "adapter_model-00000.safetensors")
                    p1 = os.path.join(tmp, "v1", "adapter_model-00000.safetensors.bpxz")
                    p2 = os.path.join(tmp, "v2", "adapter_model-00000.safetensors.bpxz")
                    prefix = _write_plain_safetensors(p0, v0)
                    u0, u1, u2 = flat_u8(v0), flat_u8(v1), flat_u8(v2)
                    _write_bpxz(
                        p1, prefix, "../v0/adapter_model-00000.safetensors", u0, u1, v2_sub_zz=v2_sub_zz
                    )
                    _write_bpxz(
                        p2,
                        prefix,
                        "../v1/adapter_model-00000.safetensors.bpxz",
                        u1,
                        u2,
                        v2_sub_zz=v2_sub_zz,
                    )

                    # 1. Warm sequential load: v0 -> v1 (cache hit) -> v2 (cache hit)
                    for path, expected in ((p0, v0), (p1, v1), (p2, v2)):
                        listed = list_file_tensors([path])
                        self.assertIsNotNone(listed)
                        tensors, locations = listed
                        sources = _pread_file_tensors(tensors, locations)
                        self.assertEqual(len(sources), len(expected))
                        for (name, _, shape), src in zip(tensors, sources):
                            self.assertEqual(tuple(shape), tuple(expected[name].shape))
                            self.assertTrue(torch.equal(src.view(shape), expected[name]))

                    # 2. Cold late-joiner load of v2 directly (empty cache -> reads v0+v1+v2 chain)
                    _SHARD_RAW_CACHE.clear()
                    tensors, locations = list_file_tensors([p2])
                    sources = _pread_file_tensors(tensors, locations)
                    for (name, _, shape), src in zip(tensors, sources):
                        self.assertTrue(torch.equal(src.view(shape), v2[name]))

    def test_shard_raw_cache_scales_beyond_128_entries(self):
        from sglang.srt.lora.lora_prepare_process import _ShardRawCache

        cache = _ShardRawCache(max_bytes=64 << 20)
        for i in range(256):
            cache.put(f"/adapters/t{i // 8}/shard-{i % 8}.bpxz", np.full(1024, i % 251, dtype=np.uint8))
        for i in range(256):
            val = cache.get(f"/adapters/t{i // 8}/shard-{i % 8}.bpxz")
            self.assertIsNotNone(val)
            self.assertEqual(int(val[0]), i % 251)

    def test_compressed_keyframe_chain_and_needed_files_filtering(self):
        _SHARD_RAW_CACHE.clear()
        torch.manual_seed(13)
        s0_v0 = {"layers.0.lora_A.weight": torch.randn(32, 128, dtype=torch.bfloat16)}
        s1_v0 = {"layers.1.lora_B.weight": torch.randn(128, 32, dtype=torch.bfloat16)}
        s0_v1 = {k: (v + 0.01).to(v.dtype) for k, v in s0_v0.items()}
        s1_v1 = {k: (v - 0.01).to(v.dtype) for k, v in s1_v0.items()}

        def flat_u8(ts):
            return np.concatenate(
                [ts[k].contiguous().reshape(-1).view(torch.uint8).numpy() for k in sorted(ts)]
            )

        with tempfile.TemporaryDirectory() as tmp:
            for name in ("v0", "v1"):
                os.makedirs(os.path.join(tmp, name))
            p0_0 = os.path.join(tmp, "v0", "adapter_model-00000.safetensors.bpxz")
            p0_1 = os.path.join(tmp, "v0", "adapter_model-00001.safetensors.bpxz")
            p1_0 = os.path.join(tmp, "v1", "adapter_model-00000.safetensors.bpxz")
            p1_1 = os.path.join(tmp, "v1", "adapter_model-00001.safetensors.bpxz")
            # Build prefixes from temp plain writes then remove plain files.
            tmp_st0 = os.path.join(tmp, "_tmp0.safetensors")
            tmp_st1 = os.path.join(tmp, "_tmp1.safetensors")
            pref0 = _write_plain_safetensors(tmp_st0, s0_v0)
            pref1 = _write_plain_safetensors(tmp_st1, s1_v0)
            os.unlink(tmp_st0)
            os.unlink(tmp_st1)

            _write_bpxz(p0_0, pref0, None, None, flat_u8(s0_v0))
            _write_bpxz(p0_1, pref1, None, None, flat_u8(s1_v0))
            _write_bpxz(p1_0, pref0, "../v0/adapter_model-00000.safetensors.bpxz", flat_u8(s0_v0), flat_u8(s0_v1))
            _write_bpxz(p1_1, pref1, "../v0/adapter_model-00001.safetensors.bpxz", flat_u8(s1_v0), flat_u8(s1_v1))

            # Cold load of v1 filtering to shard 0 only: shard 1 must NOT be decoded or cached!
            tensors, locations = list_file_tensors([p1_0, p1_1])
            sources = _pread_file_tensors(tensors, locations, needed_files={p1_0})
            self.assertIsNotNone(sources[0])
            self.assertIsNone(sources[1])
            self.assertTrue(torch.equal(sources[0].view(s0_v1["layers.0.lora_A.weight"].shape), s0_v1["layers.0.lora_A.weight"]))
            self.assertIsNotNone(_SHARD_RAW_CACHE.get(os.path.realpath(p1_0)))
            self.assertIsNone(_SHARD_RAW_CACHE.get(os.path.realpath(p1_1)))

            # Warm load of both shards after v0 keyframe -> bit-exact on both.
            _SHARD_RAW_CACHE.clear()
            t0, l0 = list_file_tensors([p0_0, p0_1])
            src0 = _pread_file_tensors(t0, l0)
            self.assertTrue(torch.equal(src0[0].view(s0_v0["layers.0.lora_A.weight"].shape), s0_v0["layers.0.lora_A.weight"]))
            self.assertTrue(torch.equal(src0[1].view(s1_v0["layers.1.lora_B.weight"].shape), s1_v0["layers.1.lora_B.weight"]))
            src1 = _pread_file_tensors(tensors, locations)
            self.assertTrue(torch.equal(src1[0].view(s0_v1["layers.0.lora_A.weight"].shape), s0_v1["layers.0.lora_A.weight"]))
            self.assertTrue(torch.equal(src1[1].view(s1_v1["layers.1.lora_B.weight"].shape), s1_v1["layers.1.lora_B.weight"]))


if __name__ == "__main__":
    unittest.main()
