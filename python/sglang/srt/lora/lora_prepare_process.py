"""A process per node that reads LoRA adapters into slot order while serving."""

from __future__ import annotations

import argparse
import atexit
import collections
import concurrent.futures
import contextlib
import ctypes
import errno
import hashlib
import json
import logging
import math
import mmap
import os
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from multiprocessing.connection import Connection
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# The process runs this file in a clean interpreter: nothing from SGLang is imported.
import numpy as np
import torch

logger = logging.getLogger(__name__)

_SEGMENT_MIN = 256 << 20
_PREPARE_TIMEOUT_S = 600
_PREAD_CHUNK_BYTES = 2 << 20
_IO_WORKERS = 32
_COMPUTE_WORKERS = min(32, max(4, os.cpu_count() or 4))
_SERVE_WORKERS = 32
_PREFETCH_WORKERS = 8
_MAX_RECENT_UNHELD = 16
# One call maps every page of memfd segments.
_POPULATE = mmap.MAP_POPULATE
# Read as stored: like the install, scaled in the file's dtype and cast at the copy.
_FLOAT_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}

_POOLS_LOCK = threading.Lock()
_IO_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None
_PREFETCH_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None
_COMPUTE_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None
_SERVE_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None


def _get_io_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _IO_POOL
    if _IO_POOL is None:
        with _POOLS_LOCK:
            if _IO_POOL is None:
                _IO_POOL = concurrent.futures.ThreadPoolExecutor(
                    max_workers=_IO_WORKERS, thread_name_prefix="lora-io"
                )
                atexit.register(_IO_POOL.shutdown, wait=False)
    return _IO_POOL


def _get_prefetch_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _PREFETCH_POOL
    if _PREFETCH_POOL is None:
        with _POOLS_LOCK:
            if _PREFETCH_POOL is None:
                _PREFETCH_POOL = concurrent.futures.ThreadPoolExecutor(
                    max_workers=_PREFETCH_WORKERS, thread_name_prefix="lora-prefetch"
                )
                atexit.register(_PREFETCH_POOL.shutdown, wait=False)
    return _PREFETCH_POOL


def _get_compute_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _COMPUTE_POOL
    if _COMPUTE_POOL is None:
        with _POOLS_LOCK:
            if _COMPUTE_POOL is None:
                _COMPUTE_POOL = concurrent.futures.ThreadPoolExecutor(
                    max_workers=_COMPUTE_WORKERS, thread_name_prefix="lora-compute"
                )
                atexit.register(_COMPUTE_POOL.shutdown, wait=False)
    return _COMPUTE_POOL


def _get_serve_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _SERVE_POOL
    if _SERVE_POOL is None:
        with _POOLS_LOCK:
            if _SERVE_POOL is None:
                _SERVE_POOL = concurrent.futures.ThreadPoolExecutor(
                    max_workers=_SERVE_WORKERS, thread_name_prefix="lora-serve"
                )
                atexit.register(_SERVE_POOL.shutdown, wait=False)
    return _SERVE_POOL

# (name, file, shape), sorted by name.
FileTensor = Tuple[str, str, Tuple[int, ...]]
# lora_slot_weights._SlotCopy as sent: (tensor_index, src_offset, src_strides,
# dst_offset, dst_strides, shape, scaled).
SlotCopy = Tuple[int, int, Tuple[int, ...], int, Tuple[int, ...], Tuple[int, ...], bool]
# A GPU's slot: its buffer regions (offset, numel) in offset order, and the copies.
SlotLayout = Tuple[List[Tuple[int, int]], List[SlotCopy]]


def node_address(instance_id: str) -> str:
    digest = hashlib.blake2s(instance_id.encode(), digest_size=4).hexdigest()
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in instance_id)
    directory = os.path.join(
        tempfile.gettempdir(), f"sglang-lora-prepare-{os.getuid()}"
    )
    return os.path.join(directory, f"{safe}_{digest}.sock")


class LoRAPrepareClient:
    """A scheduler's side of the node's prepare process; poll() returns each reply."""

    def __init__(self, address: str):
        self._address = address
        # Names this scheduler to the process: its holds outlive a connection.
        self._client_id = uuid.uuid4().hex
        self._process: Optional[subprocess.Popen] = None
        self._listener: Optional[socket.socket] = None
        self._connection: Optional[Connection] = None
        self._socket: Optional[socket.socket] = None
        self._layouts_sent: set = set()
        self._inflight: Dict[str, Tuple[dict, float]] = {}
        self._pinning: Dict[str, Tuple[dict, List[_Segment], float]] = {}
        self._ready: Dict[str, dict] = {}
        self._segments: Dict[Tuple[str, int], _Segment] = {}
        self._buffer_id: Optional[str] = None
        self._holds: Dict[str, Tuple[str, List[int]]] = {}
        self._releases: List[Tuple[str, Any]] = []
        self._owner = False
        self._unavailable: Optional[str] = None
        try:
            _make_private_directory(os.path.dirname(address))
            self._owner = self._bind()
        except OSError as error:
            self._unavailable = f"no LoRA prepare socket at {address}: {error}"

    def prepin(self, nbytes: int) -> None:
        """Pre-allocates and pins a node-buffer segment of at least `nbytes` at startup."""
        if nbytes <= 0:
            return
        if self._unavailable is not None:
            raise RuntimeError(self._unavailable)
        assert not self._inflight and not self._pinning, (
            "prepin cannot run while LoRA prepare requests are in flight"
        )
        self._connect()
        self._connection.send_bytes(
            json.dumps({"op": "prepin", "nbytes": int(nbytes)}).encode()
        )
        reply = json.loads(self._connection.recv_bytes())
        if "error" in reply:
            raise RuntimeError(reply["error"])
        thread = self._receive_segments(reply)
        if thread is not None:
            thread.join()
        for segment, _ in reply["segments"]:
            error = self._segments[(reply["buffer"], segment)].error
            if error is not None:
                raise RuntimeError(f"pre-pinning the node buffer failed: {error}")

    def list_tensors(self, prepare_id: str, files: Sequence[str]) -> None:
        self._send({"op": "list", "prepare_id": prepare_id, "files": list(files)})

    def request_tensors(self, prepare_id: str) -> None:
        self._send({"op": "tensors", "prepare_id": prepare_id})

    def read(
        self,
        prepare_id: str,
        layout_id: str,
        layout: SlotLayout,
        dtype: torch.dtype,
        scaling: float,
    ) -> None:
        # A new connection holds no layouts: decide what to send once connected.
        self._connect()
        self._send(
            {
                "op": "read",
                "prepare_id": prepare_id,
                "layout_id": layout_id,
                "layout": None if layout_id in self._layouts_sent else layout,
                "dtype": str(dtype).removeprefix("torch."),
                "scaling": scaling,
            }
        )
        self._layouts_sent.add(layout_id)

    def poll(self, prepare_id: Optional[str] = None) -> Optional[dict]:
        """The reply once done, else None; a read once its segments are pinned."""
        for pid, (reply, pending, _started) in list(self._pinning.items()):
            if all(segment.pinned.is_set() for segment in pending):
                del self._pinning[pid]
                try:
                    self._hold(pid, reply)
                except Exception as error:
                    self._ready[pid] = {
                        "prepare_id": pid,
                        "error": f"LoRA prepare process: {error!r}",
                    }
                else:
                    self._ready[pid] = reply

        if self._connection is not None and self._inflight:
            current_pid: Optional[str] = None
            try:
                while self._inflight and self._connection.poll(0):
                    reply = json.loads(self._connection.recv_bytes())
                    pid = reply.get("prepare_id")
                    if pid is None:
                        pid = next(iter(self._inflight))
                    current_pid = pid
                    inflight_entry = self._inflight.pop(pid, None)
                    started = (
                        inflight_entry[1]
                        if inflight_entry is not None
                        else time.monotonic()
                    )
                    if "regions" in reply:
                        self._receive_segments(reply)
                        pending = self._pending_segments(reply)
                        if pending:
                            self._pinning[pid] = (reply, pending, started)
                            current_pid = None
                            continue
                        try:
                            self._hold(pid, reply)
                        except Exception as error:
                            self._ready[pid] = {
                                "prepare_id": pid,
                                "error": f"LoRA prepare process: {error!r}",
                            }
                            current_pid = None
                            continue
                    self._ready[pid] = reply
                    current_pid = None
            except Exception as error:
                self._fail_all_inflight(
                    error, extra_ids=(current_pid,) if current_pid is not None else ()
                )

        if self._inflight or self._pinning:
            now = time.monotonic()
            inflight_expired = any(
                now - started > _PREPARE_TIMEOUT_S
                for _, started in self._inflight.values()
            )
            pinning_expired = any(
                now - started > _PREPARE_TIMEOUT_S
                for _, _, started in self._pinning.values()
            )
            if inflight_expired or pinning_expired:
                self._fail_all_inflight(
                    TimeoutError(f"no reply in {_PREPARE_TIMEOUT_S} s")
                )

        if prepare_id is not None:
            return self._ready.pop(prepare_id, None)
        if self._ready:
            first_pid = next(iter(self._ready))
            return self._ready.pop(first_pid)
        return None

    def _fail_all_inflight(
        self, error: Exception, extra_ids: Sequence[str] = ()
    ) -> None:
        failed_ids = list(
            dict.fromkeys([*self._inflight.keys(), *self._pinning.keys(), *extra_ids])
        )
        self._disconnect()
        msg = f"LoRA prepare process: {error!r}"
        for pid in failed_ids:
            self._ready[pid] = {"prepare_id": pid, "error": msg}

    def region_views(self, reply: dict, sizes: Sequence[int]) -> List[torch.Tensor]:
        buffer_id = reply["buffer"]
        return [
            self._segments[(buffer_id, segment)].data[offset : offset + size]
            for (segment, offset), size in zip(reply["regions"], sizes)
        ]

    def release(self, prepare_id: str) -> None:
        """The process may reuse prepare_id's regions once the queued GPU work ran."""
        self._releases.append((prepare_id, _reads_fence()))

    def _receive_segments(self, reply: dict) -> Optional[threading.Thread]:
        new = reply["segments"]
        fds: List[int] = []
        if new:
            _, fds, _, _ = socket.recv_fds(self._socket, 1, len(new))
            if len(fds) != len(new):
                for fd in fds:
                    os.close(fd)
                raise RuntimeError("the node buffer's segments did not arrive")
        if reply["buffer"] != self._buffer_id:
            # A new process: the old one's segments go once no version uses them.
            self._buffer_id = reply["buffer"]
            self._drop_unused_segments()
        to_pin = []
        for (segment, size), fd in zip(new, fds):
            key = (reply["buffer"], segment)
            if key in self._segments:
                os.close(fd)
            else:
                self._segments[key] = _Segment(fd, size)
                to_pin.append(self._segments[key])
        if not to_pin:
            return None
        thread = threading.Thread(
            target=lambda: [segment.pin() for segment in to_pin], daemon=True
        )
        thread.start()
        return thread

    def _pending_segments(self, reply: dict) -> List[_Segment]:
        buffer_id = reply["buffer"]
        used = sorted({segment for segment, _ in reply["regions"]})
        return [
            self._segments[(buffer_id, s)]
            for s in used
            if not self._segments[(buffer_id, s)].pinned.is_set()
        ]

    def _hold(self, prepare_id: str, reply: dict) -> None:
        used = sorted({segment for segment, _ in reply["regions"]})
        segments = [self._segments[(reply["buffer"], s)] for s in used]
        self._holds[prepare_id] = (reply["buffer"], used)
        for segment in segments:
            segment.held_versions += 1
        errors = [segment.error for segment in segments if segment.error is not None]
        if errors:
            self._releases.append((prepare_id, None))
            raise RuntimeError(f"pinning the node buffer failed: {errors[0]}")

    def _send_releases(self) -> None:
        done = [p for p, fence in self._releases if fence is None or fence.query()]
        if not done:
            return
        self._releases = [(p, f) for p, f in self._releases if p not in done]
        current = []
        for prepare_id in done:
            buffer_id, used = self._holds.pop(prepare_id, (self._buffer_id, []))
            for segment in used:
                self._segments[(buffer_id, segment)].held_versions -= 1
            if buffer_id == self._buffer_id:
                current.append(prepare_id)
        self._drop_unused_segments()
        if current:
            self._connection.send_bytes(
                json.dumps({"op": "release", "prepare_ids": current}).encode()
            )

    def _drop_unused_segments(self) -> None:
        for key, segment in list(self._segments.items()):
            if key[0] != self._buffer_id and segment.held_versions == 0:
                segment.unpin()
                del self._segments[key]

    def _bind(self) -> bool:
        """Whether this scheduler owns the node's process: the first to bind does."""
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.bind(self._address)
            listener.listen(64)
        except OSError as error:
            listener.close()
            if error.errno == errno.EADDRINUSE:
                return False
            raise
        self._listener = listener
        atexit.register(_unlink_quietly, self._address)
        return True

    def _send(self, request: dict) -> None:
        prepare_id = request["prepare_id"]
        assert (
            prepare_id not in self._inflight
            and prepare_id not in self._pinning
            and prepare_id not in self._ready
        ), f"a LoRA prepare request for {prepare_id} is still running"
        if self._unavailable is not None:
            raise RuntimeError(self._unavailable)
        self._connect()
        self._send_releases()
        self._connection.send_bytes(json.dumps(request).encode())
        self._inflight[prepare_id] = (request, time.monotonic())

    def _connect(self) -> None:
        if self._owner and (self._process is None or self._process.poll() is not None):
            self._start_process()
        # Idle, the connection has nothing to read unless the process went away.
        if (
            self._connection is not None
            and not self._inflight
            and self._connection.poll(0)
        ):
            self._disconnect()
        if self._connection is not None:
            return
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        # The owner listens a moment after it binds, and binds again after its
        # process exits.
        deadline = time.monotonic() + 0.1
        while True:
            try:
                sock.connect(self._address)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() > deadline:
                    sock.close()
                    raise
                time.sleep(0.001)
        self._socket = sock
        self._connection = Connection(os.dup(sock.fileno()))
        self._connection.send_bytes(
            json.dumps(
                {"op": "hello", "client_id": self._client_id, "pid": os.getpid()}
            ).encode()
        )

    def _start_process(self) -> None:
        if self._process is not None:
            logger.warning(
                f"The LoRA prepare process exited with {self._process.returncode}; "
                "starting a new one."
            )
            self._disconnect()
        if self._listener is None:
            # The last process took the listening socket with it.
            with contextlib.suppress(FileNotFoundError):
                os.unlink(self._address)
            if not self._bind():
                raise RuntimeError(f"{self._address} was taken by another process")
        try:
            self._process = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    __file__,
                    "--listen-fd",
                    str(self._listener.fileno()),
                    "--parent-pid",
                    str(os.getpid()),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                pass_fds=(self._listener.fileno(),),
                start_new_session=True,
                env=os.environ | {"CUDA_VISIBLE_DEVICES": ""},
            )
        finally:
            # Only the process holds it now: when the process exits, connections
            # waiting to be accepted are reset instead of waiting forever.
            self._listener.close()
            self._listener = None

    def _disconnect(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._socket.close()
        self._connection = self._socket = None
        self._layouts_sent.clear()
        for prepare_id, (request, _) in self._inflight.items():
            if request["op"] == "read":
                # Its reply, and the hold it gave, may never be read here.
                self._releases.append((prepare_id, None))
        for prepare_id in self._pinning:
            self._releases.append((prepare_id, None))
        self._inflight.clear()
        self._pinning.clear()


class _Segment:
    def __init__(self, fd: int, size: int):
        self.fd = fd
        self.size = size
        self.data: Optional[torch.Tensor] = None
        self.error: Optional[str] = None
        self.held_versions = 0
        self.pinned = threading.Event()

    def pin(self) -> None:
        try:
            data = _map(self.fd, self.size, populate=True)
            _host_register(data)
            self.data = data
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
        finally:
            os.close(self.fd)
            self.pinned.set()

    def unpin(self) -> None:
        if self.data is not None:
            _host_unregister(self.data)
            self.data = None


def _host_register(data: torch.Tensor) -> None:
    err = int(torch.cuda.cudart().cudaHostRegister(data.data_ptr(), data.numel(), 0))
    if err != 0:
        raise RuntimeError(f"cudaHostRegister({data.numel()} bytes) failed: {err}")


def _host_unregister(data: torch.Tensor) -> None:
    err = int(torch.cuda.cudart().cudaHostUnregister(data.data_ptr()))
    if err != 0:
        logger.warning(f"cudaHostUnregister of the LoRA node buffer failed: {err}")


def _reads_fence():
    """Done once the queued GPU work, host-memory copies included, ran."""
    event = torch.cuda.Event()
    event.record()
    return event


def _unlink_quietly(path: str) -> None:
    with contextlib.suppress(OSError):
        os.unlink(path)


def _make_private_directory(directory: str) -> None:
    os.makedirs(directory, mode=0o700, exist_ok=True)
    info = os.stat(directory)
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise PermissionError(f"{directory} is not private to this user")


_BPXZ_MAGIC_V1 = b"BPXZ0001"
_BPXZ_MAGIC_V2 = b"BPXZ0002"
_BPXZ_MAGICS = (_BPXZ_MAGIC_V1, _BPXZ_MAGIC_V2)
_BPXZ_SUFFIX = ".bpxz"
_BPXZ_MAX_CHAIN = 64
_BPXZ_TLS = threading.local()
# Tiny cache of BPXZ file metadata from _list_one_file so _resolve_bpxz_chain
# avoids re-opening every leaf .bpxz shard on Modal Volume FUSE.
_BPXZ_META_LOCK = threading.Lock()
_BPXZ_META_CACHE: collections.OrderedDict[str, dict] = collections.OrderedDict()
_BPXZ_META_CACHE_MAX = 512


def _cache_bpxz_meta(file: str, meta: dict) -> None:
    key = os.path.realpath(file)
    with _BPXZ_META_LOCK:
        _BPXZ_META_CACHE[key] = meta
        _BPXZ_META_CACHE.move_to_end(key)
        while len(_BPXZ_META_CACHE) > _BPXZ_META_CACHE_MAX:
            _BPXZ_META_CACHE.popitem(last=False)


def _get_cached_bpxz_meta(file: str) -> Optional[dict]:
    key = os.path.realpath(file)
    with _BPXZ_META_LOCK:
        meta = _BPXZ_META_CACHE.get(key)
        if meta is not None:
            _BPXZ_META_CACHE.move_to_end(key)
        return meta


def _bpxz_decompressor():
    dctx = getattr(_BPXZ_TLS, "dctx", None)
    if dctx is None:
        import zstandard as zstd

        dctx = zstd.ZstdDecompressor()
        _BPXZ_TLS.dctx = dctx
    return dctx


def _default_raw_cache_bytes() -> int:
    override = os.environ.get("SGLANG_LORA_BPXZ_CACHE_GB")
    if override is not None:
        try:
            return max(0, int(float(override) * (1 << 30)))
        except ValueError:
            pass
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return min(64 << 30, max(1 << 30, total // 10))
    except (AttributeError, OSError, ValueError):
        return 4 << 30


def _bpxz_scratch(half: int) -> Tuple[np.ndarray, np.ndarray]:
    bufs = getattr(_BPXZ_TLS, "scratch", None)
    if bufs is None or bufs[0].size < half:
        bufs = (np.empty(half, dtype=np.uint16), np.empty(half, dtype=np.uint16))
        _BPXZ_TLS.scratch = bufs
    return bufs[0][:half], bufs[1][:half]


class _ShardRawCache:
    """Bounded per-node LRU of decoded raw shard data bytes for warm BPXZ delta hits."""

    def __init__(self, max_bytes: Optional[int] = None, max_entries: int = 16384):
        self._lock = threading.Lock()
        self._max_bytes = _default_raw_cache_bytes() if max_bytes is None else max_bytes
        self._max_entries = max_entries
        self._entries: collections.OrderedDict[str, np.ndarray] = (
            collections.OrderedDict()
        )
        self._total_bytes = 0

    def get(self, key: str) -> Optional[np.ndarray]:
        with self._lock:
            val = self._entries.get(key)
            if val is not None:
                self._entries.move_to_end(key)
            return val

    def put(self, key: str, arr: np.ndarray) -> None:
        nbytes = int(arr.nbytes)
        if nbytes == 0 or nbytes > self._max_bytes:
            return
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._total_bytes -= int(old.nbytes)
            while self._entries and (
                self._total_bytes + nbytes > self._max_bytes
                or len(self._entries) >= self._max_entries
            ):
                _, evicted = self._entries.popitem(last=False)
                self._total_bytes -= int(evicted.nbytes)
            self._entries[key] = arr
            self._total_bytes += nbytes

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0


_SHARD_RAW_CACHE = _ShardRawCache()


def _parse_bpxz_file_header(file: str) -> Tuple[dict, dict, int, int]:
    """Read BPXZ metadata and embedded safetensors header without decompressing chunks."""
    with open(file, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        preamble = f.read(12)
        if len(preamble) < 12 or preamble[:8] not in _BPXZ_MAGICS:
            raise ValueError(f"{file}: invalid BPXZ magic")
        (meta_len,) = struct.unpack("<I", preamble[8:12])
        if size < 12 + meta_len + 8:
            raise ValueError(f"{file}: truncated BPXZ metadata")
        meta = json.loads(f.read(meta_len))
        st_prefix_len = int(meta["header_len"])
        if size < 12 + meta_len + st_prefix_len:
            raise ValueError(f"{file}: truncated BPXZ safetensors header")
        st_prefix = f.read(st_prefix_len)
        (st_hdr_len,) = struct.unpack("<Q", st_prefix[:8])
        st_header = json.loads(st_prefix[8 : 8 + st_hdr_len])
    _cache_bpxz_meta(file, meta)
    chunks_off = 12 + meta_len + st_prefix_len
    return meta, st_header, chunks_off, size


def _list_one_file(
    file: str,
) -> Optional[List[Tuple[FileTensor, Tuple[torch.dtype, int]]]]:
    if file.endswith(_BPXZ_SUFFIX):
        meta, header, chunks_off, size = _parse_bpxz_file_header(file)
        expected_size = chunks_off + sum(int(x) for x in meta["chunk_enc_bytes"])
        if size < expected_size:
            raise ValueError(
                f"{file} is {size:,} bytes, shorter than expected {expected_size:,}"
            )
        data_bytes = int(meta["data_bytes"])
        file_entries: List[Tuple[FileTensor, Tuple[torch.dtype, int]]] = []
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dtype = _FLOAT_DTYPES.get(info["dtype"])
            if dtype is None:
                return None
            if info["data_offsets"][1] > data_bytes:
                raise ValueError(
                    f"{file}: tensor {name!r} exceeds BPXZ data_bytes ({data_bytes:,})"
                )
            entry = (name, file, tuple(info["shape"]))
            # BPXZ buffers hold decoded raw tensor bytes directly (0-based data offsets).
            file_entries.append((entry, (dtype, int(info["data_offsets"][0]))))
        return file_entries

    with open(file, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        (header_len,) = struct.unpack("<Q", f.read(8)) if size >= 8 else (size,)
        if size < 8 + header_len:
            raise ValueError(
                f"{file} is {size:,} bytes, shorter than its header: an "
                "incomplete file?"
            )
        header = json.loads(f.read(header_len))
    end = 8 + header_len
    file_entries = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = _FLOAT_DTYPES.get(info["dtype"])
        if dtype is None:
            return None
        entry = (name, file, tuple(info["shape"]))
        file_entries.append((entry, (dtype, 8 + header_len + info["data_offsets"][0])))
        end = max(end, 8 + header_len + info["data_offsets"][1])
    if size < end:
        raise ValueError(
            f"{file} is {size:,} bytes but its header needs {end:,}: an "
            "incomplete file?"
        )
    return file_entries


def list_file_tensors(
    files: Sequence[str],
) -> Optional[Tuple[List[FileTensor], List[Tuple[torch.dtype, int]]]]:
    """Tensors and their (dtype, offset) by name; None unless uniquely named floats."""
    if not files:
        return [], []
    if len(files) == 1:
        per_file = [_list_one_file(files[0])]
    else:
        pool = _get_io_pool()
        futures = [pool.submit(_list_one_file, file) for file in files]
        per_file = [future.result() for future in futures]
    entries = []
    for file_entries in per_file:
        if file_entries is None:
            return None
        entries.extend(file_entries)
    if len({entry[0] for entry, _ in entries}) != len(entries):
        return None
    entries.sort(key=lambda e: e[0])
    return [entry for entry, _ in entries], [location for _, location in entries]


def inventory_digest(tensors: Sequence[FileTensor]) -> str:
    """Names and shapes: what a placement depends on in the files."""
    inventory = [(name, shape) for name, _, shape in tensors]
    return hashlib.sha256(json.dumps(inventory).encode()).hexdigest()


# Building views is Python, one thread at a time anyway; taking turns keeps the GPUs'
# requests from convoying on the GIL between their copies.
_VIEWS_LOCK = threading.Lock()


def read_slot_weights(
    data: torch.Tensor,
    copies: Sequence[SlotCopy],
    sources: Sequence[torch.Tensor],
    scaling: float,
    fully_covered: bool = False,
) -> None:
    """Fill `data` as the copies place `sources`, cast as the install casts."""
    if not fully_covered:
        data.zero_()
    if not copies:
        return
    groups: Dict[Tuple[torch.dtype, bool], Tuple[list, list]] = {}
    with _VIEWS_LOCK:
        for (
            tensor_index,
            src_offset,
            src_strides,
            dst_offset,
            dst_strides,
            shape,
            scaled,
        ) in copies:
            source = sources[tensor_index]
            dsts, srcs = groups.setdefault((source.dtype, scaled), ([], []))
            dsts.append(strided_view(data, dst_offset, dst_strides, shape))
            srcs.append(strided_view(source, src_offset, src_strides, shape))
    # A foreach call per group: an op per copy would hold the GIL the GPUs share.
    scale_tensor: Optional[torch.Tensor] = None
    for (src_dtype, scaled), (dsts, srcs) in groups.items():
        if scaled and scaling != 1.0:
            if src_dtype == data.dtype:
                torch._foreach_copy_(dsts, srcs)
                if scale_tensor is None:
                    scale_tensor = torch.tensor(scaling, dtype=torch.float32)
                # Use a float32 tensor scalar (not a Python float) so bf16/fp16
                # in-place multiply matches `weight * scaling` bit-for-bit on CPU.
                torch._foreach_mul_(dsts, [scale_tensor] * len(dsts))
            else:
                # The install's op: weight * scaling on CPU, in the file's dtype.
                srcs = torch._foreach_mul(srcs, scaling)
                torch._foreach_copy_(dsts, srcs)
        else:
            torch._foreach_copy_(dsts, srcs)


def strided_view(
    flat: torch.Tensor, offset: int, strides: Sequence[int], shape: Sequence[int]
) -> torch.Tensor:
    return flat.as_strided(tuple(shape), tuple(strides), flat.storage_offset() + offset)


def _map(
    fd: int, length: Optional[int] = None, offset: int = 0, populate: bool = False
) -> torch.Tensor:
    if length is None:
        length = os.fstat(fd).st_size - offset
    if length == 0:
        return torch.empty(0, dtype=torch.uint8)
    flags = mmap.MAP_SHARED | (_POPULATE if populate else 0)
    return torch.frombuffer(
        mmap.mmap(fd, length, flags=flags, offset=offset), dtype=torch.uint8
    )


def _pages(nbytes: int) -> int:
    return -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE


class _Buffer:
    """Every version's regions, in memfd segments that each GPU maps and pins once."""

    def __init__(self):
        # Names this process's buffer: an earlier process's segments are other memory.
        self.id = uuid.uuid4().hex
        # (fd, bytes mapped here) per segment.
        self.segments: List[Tuple[int, torch.Tensor]] = []
        # Per segment, its free [offset, size] extents in offset order.
        self._free: List[List[List[int]]] = []
        self._lock = threading.Lock()

    def reserve(self, nbytes: int) -> List[int]:
        """Ensures total buffer capacity is at least `nbytes`; returns all segment indices."""
        nbytes = _pages(nbytes)
        with self._lock:
            total = sum(data.numel() for _, data in self.segments)
            if total < nbytes:
                size = _pages(max(nbytes - total, _SEGMENT_MIN))
                fd = os.memfd_create("sglang-lora-node-buffer")
                os.ftruncate(fd, size)
                self.segments.append((fd, _map(fd, size, populate=True)))
                self._free.append([[0, size]])
            return list(range(len(self.segments)))

    def allocate(self, nbytes: int) -> Tuple[int, int]:
        nbytes = _pages(nbytes)
        with self._lock:
            for segment, free in enumerate(self._free):
                for extent in free:
                    if extent[1] >= nbytes:
                        offset = extent[0]
                        extent[0] += nbytes
                        extent[1] -= nbytes
                        if extent[1] == 0:
                            free.remove(extent)
                        return segment, offset
            total = sum(data.numel() for _, data in self.segments)
            in_use = total - sum(size for free in self._free for _, size in free)
            # Twice what is in use, as the GPU-delta host arenas grow: every GPU
            # pins each new segment, which can stall serving.
            size = _pages(max(nbytes, 2 * (in_use + nbytes) - total, _SEGMENT_MIN))
            fd = os.memfd_create("sglang-lora-node-buffer")
            os.ftruncate(fd, size)
            self.segments.append((fd, _map(fd, size, populate=True)))
            self._free.append([[nbytes, size - nbytes]] if size > nbytes else [])
            return len(self.segments) - 1, 0

    def free(self, segment: int, offset: int, nbytes: int) -> None:
        with self._lock:
            extents = sorted(self._free[segment] + [[offset, _pages(nbytes)]])
            merged = [extents[0]]
            for start, size in extents[1:]:
                if merged[-1][0] + merged[-1][1] == start:
                    merged[-1][1] += size
                else:
                    merged.append([start, size])
            self._free[segment] = merged


class _Region:
    def __init__(self, segment: int, offset: int, nbytes: int):
        self.segment = segment
        self.offset = offset
        self.nbytes = nbytes
        self.built = threading.Event()
        self.error: Optional[str] = None


class _Version:
    def __init__(self, prepare_id: str, buffer: _Buffer):
        self.prepare_id = prepare_id
        self.buffer = buffer
        self.listed = threading.Event()
        self.tensors: Optional[List[FileTensor]] = None
        self.locations: List[Tuple[torch.dtype, int]] = []
        # Loaded via parallel pread into temporary host buffers; dropped once read finishes.
        self.sources: Optional[List[torch.Tensor]] = None
        self._prefetch_future: Optional[
            concurrent.futures.Future[List[torch.Tensor]]
        ] = None
        self.digest: Optional[str] = None
        self.error: Optional[str] = None
        self.regions: Dict[str, _Region] = {}
        self.lock = threading.Lock()
        # Requests using it now, and the clients whose GPUs hold its regions.
        self.users = 0
        self.holders: Set[str] = set()
        self.ever_held = False
        self.read_seen = False

    def claim(self, digest: str, nbytes: int) -> Tuple[_Region, bool]:
        """The region of `digest`, and whether the caller builds it."""
        with self.lock:
            region = self.regions.get(digest)
            if region is not None:
                return region, False
            region = _Region(*self.buffer.allocate(nbytes), nbytes)
            self.regions[digest] = region
            return region, True

    def start_prefetch(self, needed_files: Optional[Set[str]] = None) -> None:
        """Start parallel pread of shard files asynchronously."""
        with self.lock:
            if (
                self.sources is None
                and self._prefetch_future is None
                and self.tensors
            ):
                tensors, locations = self.tensors, self.locations
                self._prefetch_future = _get_prefetch_pool().submit(
                    _pread_file_tensors, tensors, locations, needed_files
                )

    def map_sources(
        self, required_indices: Optional[Set[int]] = None
    ) -> List[Optional[torch.Tensor]]:
        with self.lock:
            if self.sources is not None:
                sources = self.sources
                future = None
            elif not self.tensors:
                self.sources = []
                return self.sources
            else:
                future = self._prefetch_future
                if future is None:
                    tensors, locations = self.tensors, self.locations
                    needed_files = (
                        {tensors[i][1] for i in required_indices}
                        if required_indices is not None
                        else None
                    )
                    future = self._prefetch_future = _get_prefetch_pool().submit(
                        _pread_file_tensors, tensors, locations, needed_files
                    )
                sources = None
        if future is not None:
            try:
                sources = future.result()
            except BaseException:
                with self.lock:
                    if self._prefetch_future is future:
                        self._prefetch_future = None
                raise
            with self.lock:
                if self._prefetch_future is future:
                    self.sources = sources
                    self._prefetch_future = None
        assert sources is not None
        if required_indices is not None and self.tensors:
            missing_files = {
                self.tensors[i][1] for i in required_indices if sources[i] is None
            }
            if missing_files:
                extra = _pread_file_tensors(
                    self.tensors, self.locations, missing_files
                )
                with self.lock:
                    target = self.sources if self.sources is not None else sources
                    for i, tensor in enumerate(extra):
                        if tensor is not None and target[i] is None:
                            target[i] = tensor
                    sources = target
        return sources

    def drop_sources(self) -> None:
        with self.lock:
            self.sources = None
            self._prefetch_future = None

    def free(self) -> None:
        for region in self.regions.values():
            self.buffer.free(region.segment, region.offset, region.nbytes)
        self.regions.clear()
        self.drop_sources()


class _Node:
    def __init__(self):
        self.lock = threading.Lock()
        self.buffer = _Buffer()
        self.versions: Dict[str, _Version] = {}
        # Recent listed-but-not-yet-held versions so concurrent prepares do not evict
        # each other during the list -> read gap.
        self._recent: collections.deque[str] = collections.deque()
        # client_id -> (pid, open connections); a client gone with none loses its holds.
        self.clients: Dict[str, Tuple[int, int]] = {}
        # digest -> {client_id: needed_tensor_indices} learned from registered layouts so
        # warm steps on multi-node EP/PP skip reading and decoding remote-only shards.
        self._digest_client_indices: Dict[str, Dict[str, Set[int]]] = {}

    def record_layout_indices(
        self, digest: Optional[str], client_id: Optional[str], indices: Set[int]
    ) -> None:
        if digest is None or client_id is None:
            return
        with self.lock:
            per_client = self._digest_client_indices.setdefault(digest, {})
            per_client[client_id] = indices

    def needed_indices_for_digest(self, digest: Optional[str]) -> Optional[Set[int]]:
        if digest is None:
            return None
        with self.lock:
            active_clients = {
                cid for cid, (_, conns) in self.clients.items() if conns > 0
            }
            if not active_clients:
                return None
            per_client = self._digest_client_indices.get(digest)
            if not per_client or not active_clients.issubset(per_client):
                return None
            union: Set[int] = set()
            for cid in active_clients:
                union.update(per_client[cid])
            return union

    def connect(self, client_id: str, pid: int) -> None:
        with self.lock:
            _, connections = self.clients.get(client_id, (pid, 0))
            self.clients[client_id] = (pid, connections + 1)

    def disconnect(self, client_id: str) -> None:
        with self.lock:
            pid, connections = self.clients[client_id]
            self.clients[client_id] = (pid, connections - 1)

    def use(self, prepare_id: str, create: bool) -> Tuple[Optional[_Version], bool]:
        """The version of `prepare_id`, used until done(), and whether to list it."""
        with self.lock:
            version = self.versions.get(prepare_id)
            if version is not None:
                version.users += 1
                return version, False
            if not create:
                return None, False
            self._reap()
            version = self.versions[prepare_id] = _Version(prepare_id, self.buffer)
            version.users = 1
            self._recent.append(prepare_id)
            while len(self._recent) > _MAX_RECENT_UNHELD:
                evict_id = self._recent.popleft()
                evict_version = self.versions.get(evict_id)
                if evict_version is not None:
                    self._free_if_unused(evict_version)
            return version, True

    def done(
        self,
        version: _Version,
        holder: Optional[str],
        release_sources: bool = True,
    ) -> None:
        """A request on `version` ended; `holder`'s GPU now holds its regions."""
        with self.lock:
            version.users -= 1
            if release_sources:
                version.read_seen = True
            if version.users == 0 and version.read_seen:
                version.drop_sources()
            if holder is not None:
                version.holders.add(holder)
                if not version.ever_held:
                    version.ever_held = True
                    with contextlib.suppress(ValueError):
                        self._recent.remove(version.prepare_id)
            self._free_if_unused(version)

    def release(self, client_id: str, prepare_ids: Sequence[str]) -> None:
        with self.lock:
            for prepare_id in prepare_ids:
                version = self.versions.get(prepare_id)
                if version is not None:
                    version.holders.discard(client_id)
                    self._free_if_unused(version)

    def _reap(self) -> None:
        """Release the holds of clients gone without releasing them."""
        for client_id, (pid, connections) in list(self.clients.items()):
            if connections == 0 and not _alive(pid):
                del self.clients[client_id]
                for version in list(self.versions.values()):
                    version.holders.discard(client_id)
                    self._free_if_unused(version)

    def _free_if_unused(self, version: _Version) -> None:
        if (
            version.users == 0
            and not version.holders
            and (version.ever_held or version.prepare_id not in self._recent)
        ):
            version.free()
            self.versions.pop(version.prepare_id, None)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


class _Layout:
    """A GPU's regions, each with its copies rebased to the region and a digest."""

    def __init__(self, layout: SlotLayout):
        regions = [tuple(region) for region in layout[0]]
        copies = [
            (c[0], c[1], tuple(c[2]), c[3], tuple(c[4]), tuple(c[5]), c[6])
            for c in layout[1]
        ]
        by_region: List[List[SlotCopy]] = [[] for _ in regions]
        index = 0
        for copy in sorted(copies, key=lambda c: c[3]):
            while copy[3] >= sum(regions[index]):
                index += 1
            start = regions[index][0]
            by_region[index].append(copy[:3] + (copy[3] - start,) + copy[4:])
        self.regions = regions
        self.copies = by_region
        self.needed_tensor_indices: Set[int] = {
            c[0] for c_list in by_region for c in c_list
        }
        self.fully_covered = [
            sum(math.prod(c[5]) for c in c_list) == numel
            for (_, numel), c_list in zip(regions, by_region)
        ]
        self.digests = [
            hashlib.sha256(json.dumps([numel, sorted(c)]).encode()).hexdigest()
            for (_, numel), c in zip(regions, by_region)
        ]


def _serve(node: _Node, sock: socket.socket) -> None:
    """One GPU's requests; list/tensors/read execute concurrently across prepare_ids."""
    connection = Connection(os.dup(sock.fileno()))
    client_id: Optional[str] = None
    sent_segments: Set[int] = set()
    layouts: Dict[str, _Layout] = {}
    send_lock = threading.Lock()
    closed = [False]
    serve_pool = _get_serve_pool()

    def _handle_request(
        request: dict,
        req_client_id: Optional[str],
        layout: Optional[_Layout],
        layout_error: Optional[str],
    ) -> None:
        op = request["op"]
        prepare_id = request["prepare_id"]
        version, lists = node.use(prepare_id, create=op == "list")
        holder = None
        try:
            if layout_error is not None:
                raise RuntimeError(layout_error)
            if version is None:
                raise RuntimeError("the LoRA adapter was not listed for this request")
            if lists:
                _list(version, request["files"], node)
            version.listed.wait()
            if version.error is not None:
                raise RuntimeError(version.error)
            if op == "list":
                reply: dict = {"digest": version.digest}
            elif op == "tensors":
                reply = {"tensors": version.tensors}
            else:
                dtype = getattr(torch, request["dtype"])
                node.record_layout_indices(
                    version.digest, req_client_id, layout.needed_tensor_indices
                )
                reply = _read(
                    version=version,
                    layout=layout,
                    dtype=dtype,
                    scaling=request["scaling"],
                )
                holder = req_client_id
        except Exception as error:
            reply = {"error": f"{type(error).__name__}: {error}"}
        reply["prepare_id"] = prepare_id
        # Before the reply: a GPU that has it finds the sources released unless
        # another request reads them.
        if version is not None:
            node.done(version, holder, release_sources=(op == "read"))
        with send_lock:
            if closed[0]:
                return
            new: List[int] = []
            if "regions" in reply:
                new = sorted(
                    {segment for segment, _ in reply["regions"]} - sent_segments
                )
                reply["buffer"] = node.buffer.id
                reply["segments"] = [
                    (s, node.buffer.segments[s][1].numel()) for s in new
                ]
            try:
                connection.send_bytes(json.dumps(reply).encode())
                if new:
                    socket.send_fds(
                        sock, [b"\0"], [node.buffer.segments[s][0] for s in new]
                    )
                    sent_segments.update(new)
            except OSError:
                closed[0] = True

    while True:
        try:
            request = json.loads(connection.recv_bytes())
        except (EOFError, OSError):
            break
        op = request["op"]
        if op == "hello":
            client_id = request["client_id"]
            node.connect(client_id, request["pid"])
            continue
        if op == "release":
            node.release(client_id, request["prepare_ids"])
            continue
        if op == "prepin":
            with send_lock:
                if closed[0]:
                    break
                new: List[int] = []
                try:
                    all_segments = node.buffer.reserve(int(request["nbytes"]))
                    new = sorted(set(all_segments) - sent_segments)
                    reply = {
                        "buffer": node.buffer.id,
                        "segments": [
                            (s, node.buffer.segments[s][1].numel()) for s in new
                        ],
                    }
                except Exception as error:
                    reply = {"error": f"{type(error).__name__}: {error}"}
                try:
                    connection.send_bytes(json.dumps(reply).encode())
                    if new:
                        socket.send_fds(
                            sock, [b"\0"], [node.buffer.segments[s][0] for s in new]
                        )
                        sent_segments.update(new)
                except OSError:
                    closed[0] = True
                    break
            continue
        layout: Optional[_Layout] = None
        layout_error: Optional[str] = None
        if op == "read":
            # Register layouts synchronously on the recv thread so concurrent
            # reads sharing layout_id always see the layout sent by the first.
            try:
                if request["layout"] is not None:
                    layouts[request["layout_id"]] = _Layout(request["layout"])
                layout = layouts[request["layout_id"]]
            except Exception as error:
                layout_error = f"{type(error).__name__}: {error}"
        serve_pool.submit(_handle_request, request, client_id, layout, layout_error)

    with send_lock:
        closed[0] = True
        connection.close()
        sock.close()
    if client_id is not None:
        node.disconnect(client_id)


def _list(version: _Version, files: Sequence[str], node: Optional[_Node] = None) -> None:
    try:
        listed = list_file_tensors(files)
        if listed is not None:
            version.tensors, version.locations = listed
            version.digest = inventory_digest(version.tensors)
            needed_files: Optional[Set[str]] = None
            if node is not None:
                needed_idx = node.needed_indices_for_digest(version.digest)
                if needed_idx is not None:
                    needed_files = {version.tensors[i][1] for i in needed_idx}
            # Overlap shard-body pread with GPU digest lookup / placement tracing.
            version.start_prefetch(needed_files=needed_files)
    except Exception as error:
        version.error = f"{type(error).__name__}: {error}"
    version.listed.set()


def _pread_into(fd: int, mv: memoryview, offset: int, length: int) -> None:
    pos = 0
    while pos < length:
        chunk = os.pread(fd, length - pos, offset + pos)
        if not chunk:
            raise EOFError(
                f"unexpected EOF reading at offset {offset + pos} "
                f"(expected {offset + length})"
            )
        end = pos + len(chunk)
        mv[offset + pos : offset + end] = chunk
        pos = end


def _pread_files(files: Sequence[str]) -> Dict[str, bytearray]:
    """Read `files` via parallel chunked os.pread and close every FD immediately."""
    if not files:
        return {}
    buffers: Dict[str, bytearray] = {}
    fds: List[int] = []
    mvs: List[memoryview] = []
    tasks: List[Tuple[int, memoryview, int, int]] = []
    futures: List[concurrent.futures.Future] = []
    try:
        for file in files:
            fd = os.open(file, os.O_RDONLY)
            fds.append(fd)
            size = os.fstat(fd).st_size
            buf = bytearray(size)
            buffers[file] = buf
            if size == 0:
                continue
            mv = memoryview(buf)
            mvs.append(mv)
            for offset in range(0, size, _PREAD_CHUNK_BYTES):
                length = min(_PREAD_CHUNK_BYTES, size - offset)
                tasks.append((fd, mv, offset, length))
        if len(tasks) == 1:
            _pread_into(*tasks[0])
        elif tasks:
            pool = _get_io_pool()
            futures = [pool.submit(_pread_into, *task) for task in tasks]
            for future in futures:
                future.result()
    except BaseException:
        for future in futures:
            future.cancel()
        for future in futures:
            with contextlib.suppress(BaseException):
                future.result()
        raise
    finally:
        for mv in mvs:
            mv.release()
        for fd in fds:
            with contextlib.suppress(OSError):
                os.close(fd)
    return buffers


def _parse_bpxz_buf_header(buf: bytearray) -> Tuple[dict, int, bool]:
    mv = memoryview(buf)
    if len(mv) < 12 or bytes(mv[:8]) not in _BPXZ_MAGICS:
        raise ValueError("invalid BPXZ magic")
    is_v1_xor = bytes(mv[:8]) == _BPXZ_MAGIC_V1
    (meta_len,) = struct.unpack("<I", mv[8:12])
    meta_end = 12 + meta_len
    meta = json.loads(bytes(mv[12:meta_end]))
    chunks_off = meta_end + int(meta["header_len"])
    return meta, chunks_off, is_v1_xor


def _decode_bpxz_keyframe_chunk_into(
    enc_mv: memoryview,
    raw_nbytes: int,
    dst_slice: np.ndarray,
) -> None:
    planes = np.frombuffer(_bpxz_decompressor().decompress(enc_mv), dtype=np.uint8)
    if planes.nbytes != raw_nbytes:
        raise ValueError(
            f"BPXZ keyframe chunk size mismatch: got {planes.nbytes}, expected {raw_nbytes}"
        )
    even = raw_nbytes & ~1
    if even:
        half = even // 2
        if sys.byteorder == "little":
            dst_slice[0:even:2] = planes[half:even]
            dst_slice[1:even:2] = planes[:half]
        else:
            w, _ = _bpxz_scratch(half)
            np.left_shift(planes[:half].astype(np.uint16), np.uint16(8), out=w)
            np.bitwise_or(w, planes[half:even].astype(np.uint16), out=w)
            dst_slice[:even].view(np.uint16)[:] = w
    if raw_nbytes > even:
        dst_slice[even] = planes[even]


def _decode_bpxz_chunk_into(
    enc_mv: memoryview,
    raw_nbytes: int,
    src_slice: np.ndarray,
    dst_slice: np.ndarray,
    is_v1_xor: bool,
) -> None:
    planes = np.frombuffer(_bpxz_decompressor().decompress(enc_mv), dtype=np.uint8)
    if planes.nbytes != raw_nbytes:
        raise ValueError(
            f"BPXZ chunk size mismatch: got {planes.nbytes}, expected {raw_nbytes}"
        )
    even = raw_nbytes & ~1
    if even:
        half = even // 2
        w, m = _bpxz_scratch(half)
        if sys.byteorder == "little":
            w_u8 = w.view(np.uint8)
            w_u8[0::2] = planes[half:even]
            w_u8[1::2] = planes[:half]
        else:
            np.left_shift(planes[:half].astype(np.uint16), np.uint16(8), out=w)
            np.bitwise_or(w, planes[half:even].astype(np.uint16), out=w)
        src_u16 = src_slice[:even].view(np.uint16)
        dst_u16 = dst_slice[:even].view(np.uint16)
        if is_v1_xor:
            np.bitwise_xor(src_u16, w, out=dst_u16)
        else:
            # In-place un-zigzag mod 2^16: d = (w >> 1) ^ -(w & 1).
            np.bitwise_and(w, np.uint16(1), out=m)
            m_i16 = m.view(np.int16)
            np.negative(m_i16, out=m_i16)
            np.right_shift(w, np.uint16(1), out=w)
            np.bitwise_xor(w, m, out=w)
            np.add(src_u16, w, out=dst_u16)
    if raw_nbytes > even:
        if is_v1_xor:
            dst_slice[even] = int(src_slice[even]) ^ int(planes[even])
        else:
            dst_slice[even] = (int(src_slice[even]) + int(planes[even])) & 0xFF


def _read_bpxz_meta_fast(file: str) -> dict:
    cached = _get_cached_bpxz_meta(file)
    if cached is not None:
        return cached
    with open(file, "rb") as f:
        preamble = f.read(12)
        if len(preamble) < 12 or preamble[:8] not in _BPXZ_MAGICS:
            raise ValueError(f"{file}: invalid BPXZ magic")
        (meta_len,) = struct.unpack("<I", preamble[8:12])
        meta = json.loads(f.read(meta_len))
    _cache_bpxz_meta(file, meta)
    return meta


def _resolve_bpxz_chain(
    bpxz_file: str,
) -> Tuple[Optional[np.ndarray], Optional[str], List[str]]:
    """Walk base_rel backward until hitting _SHARD_RAW_CACHE, a standalone BPXZ keyframe, or plain .safetensors."""
    deltas_rev: List[str] = []
    cur = bpxz_file
    seen: Set[str] = set()
    for _ in range(_BPXZ_MAX_CHAIN):
        real_cur = os.path.realpath(cur)
        if real_cur in seen:
            raise ValueError(f"BPXZ base_rel cycle involving {cur}")
        seen.add(real_cur)
        deltas_rev.append(cur)
        meta = _read_bpxz_meta_fast(cur)
        base_rel = meta.get("base_rel")
        if base_rel is None:
            deltas_rev.reverse()
            return None, None, deltas_rev
        base_path = os.path.join(os.path.dirname(cur), base_rel)
        real_base = os.path.realpath(base_path)
        cached = _SHARD_RAW_CACHE.get(real_base)
        if cached is not None:
            deltas_rev.reverse()
            return cached, None, deltas_rev
        if not base_path.endswith(_BPXZ_SUFFIX):
            deltas_rev.reverse()
            return None, base_path, deltas_rev
        cur = base_path
    raise ValueError(f"BPXZ chain exceeded {_BPXZ_MAX_CHAIN} hops starting at {bpxz_file}")


def _pread_file_tensors(
    tensors: Sequence[FileTensor],
    locations: Sequence[Tuple[torch.dtype, int]],
    needed_files: Optional[Set[str]] = None,
) -> List[Optional[torch.Tensor]]:
    unique_files = list(dict.fromkeys(file for _, file, _ in tensors))
    if needed_files is not None:
        unique_files = [f for f in unique_files if f in needed_files]
    plain_files = [f for f in unique_files if not f.endswith(_BPXZ_SUFFIX)]
    bpxz_files = [f for f in unique_files if f.endswith(_BPXZ_SUFFIX)]

    # Resolve BPXZ chains in parallel (0 disk opens on warm cache hits via _BPXZ_META_CACHE).
    plans: Dict[str, Tuple[Optional[np.ndarray], Optional[str], List[str]]] = {}
    if len(bpxz_files) == 1:
        plans[bpxz_files[0]] = _resolve_bpxz_chain(bpxz_files[0])
    elif bpxz_files:
        io_pool = _get_io_pool()
        futs = [(bf, io_pool.submit(_resolve_bpxz_chain, bf)) for bf in bpxz_files]
        for bf, fut in futs:
            plans[bf] = fut.result()

    files_to_read: List[str] = list(plain_files)
    seen_read: Set[str] = set(plain_files)
    for bf in bpxz_files:
        _, keyframe_path, delta_chain = plans[bf]
        for path in ([keyframe_path] if keyframe_path is not None else []) + delta_chain:
            if path not in seen_read:
                seen_read.add(path)
                files_to_read.append(path)

    raw_file_bufs = _pread_files(files_to_read)
    buffers: Dict[str, Any] = {}

    for pf in plain_files:
        buf = raw_file_bufs[pf]
        buffers[pf] = buf
        if len(buf) >= 8:
            (hdr_len,) = struct.unpack("<Q", buf[:8])
            data_off = 8 + hdr_len
            if data_off <= len(buf):
                _SHARD_RAW_CACHE.put(
                    os.path.realpath(pf),
                    np.frombuffer(buf, dtype=np.uint8, offset=data_off),
                )

    if bpxz_files:
        compute_pool = _get_compute_pool()
        shard_states: List[Tuple[str, Optional[np.ndarray], np.ndarray, List[str]]] = []
        max_hops = 0
        for bf in bpxz_files:
            cached_base, keyframe_path, delta_chain = plans[bf]
            if cached_base is not None:
                base_u8: Optional[np.ndarray] = cached_base
                data_bytes = cached_base.nbytes
            elif keyframe_path is not None:
                kf_buf = raw_file_bufs[keyframe_path]
                (kf_hdr_len,) = struct.unpack("<Q", kf_buf[:8])
                base_u8 = np.frombuffer(kf_buf, dtype=np.uint8, offset=8 + kf_hdr_len)
                _SHARD_RAW_CACHE.put(os.path.realpath(keyframe_path), base_u8)
                data_bytes = base_u8.nbytes
            else:
                # delta_chain[0] is a standalone compressed BPXZ keyframe (base_rel=None).
                base_u8 = None
                kf_meta, _, _ = _parse_bpxz_buf_header(raw_file_bufs[delta_chain[0]])
                data_bytes = int(kf_meta["data_bytes"])
            acc = np.empty(data_bytes, dtype=np.uint8)
            shard_states.append((bf, base_u8, acc, delta_chain))
            max_hops = max(max_hops, len(delta_chain))

        # Decode ALL shards concurrently per hop so multi-shard adapters saturate every CPU core.
        for hop in range(max_hops):
            wave_tasks = []
            for _, base_u8, acc, delta_chain in shard_states:
                if hop >= len(delta_chain):
                    continue
                delta_path = delta_chain[hop]
                d_buf = raw_file_bufs[delta_path]
                meta, chunks_off, is_v1_xor = _parse_bpxz_buf_header(d_buf)
                data_bytes = int(meta["data_bytes"])
                if acc.nbytes != data_bytes:
                    raise ValueError(
                        f"{delta_path}: BPXZ base size mismatch ({acc.nbytes} != {data_bytes})"
                    )
                is_keyframe = meta.get("base_rel") is None
                src_u8 = None if is_keyframe else (base_u8 if hop == 0 else acc)
                if not is_keyframe and src_u8 is None:
                    raise ValueError(f"{delta_path}: missing BPXZ base buffer for delta hop {hop}")
                mv = memoryview(d_buf)
                raw_pos = 0
                enc_pos = chunks_off
                for rsz, esz in zip(meta["chunk_raw_bytes"], meta["chunk_enc_bytes"]):
                    rsz_i, esz_i = int(rsz), int(esz)
                    if is_keyframe:
                        wave_tasks.append(
                            (
                                _decode_bpxz_keyframe_chunk_into,
                                (mv[enc_pos : enc_pos + esz_i], rsz_i, acc[raw_pos : raw_pos + rsz_i]),
                            )
                        )
                    else:
                        assert src_u8 is not None
                        wave_tasks.append(
                            (
                                _decode_bpxz_chunk_into,
                                (
                                    mv[enc_pos : enc_pos + esz_i],
                                    rsz_i,
                                    src_u8[raw_pos : raw_pos + rsz_i],
                                    acc[raw_pos : raw_pos + rsz_i],
                                    is_v1_xor,
                                ),
                            )
                        )
                    raw_pos += rsz_i
                    enc_pos += esz_i
            if len(wave_tasks) == 1:
                fn, args = wave_tasks[0]
                fn(*args)
            elif wave_tasks:
                futs = [compute_pool.submit(fn, *args) for fn, args in wave_tasks]
                for fut in futs:
                    fut.result()

        for bf, _, acc, _ in shard_states:
            _SHARD_RAW_CACHE.put(os.path.realpath(bf), acc)
            buffers[bf] = acc

    sources: List[Optional[torch.Tensor]] = []
    for (_, file, shape), (dtype, offset) in zip(tensors, locations):
        if file not in buffers:
            sources.append(None)
            continue
        count = math.prod(shape)
        if count == 0:
            sources.append(torch.empty(0, dtype=dtype))
            continue
        sources.append(
            torch.frombuffer(buffers[file], dtype=dtype, count=count, offset=offset)
        )
    return sources


def _read(
    version: _Version, layout: _Layout, dtype: torch.dtype, scaling: float
) -> dict:
    """Build this GPU's regions no request built yet; wait for the others."""
    claimed: List[Tuple[_Region, bool, int, List[SlotCopy], bool]] = []
    for (_, numel), copies, digest, fully_covered in zip(
        layout.regions, layout.copies, layout.digests, layout.fully_covered
    ):
        nbytes = numel * dtype.itemsize
        region, builds = version.claim(digest, nbytes)
        claimed.append((region, builds, nbytes, copies, fully_covered))

    to_build = [item for item in claimed if item[1]]
    if to_build:
        try:
            sources = version.map_sources(layout.needed_tensor_indices)
        except Exception as error:
            msg = f"{type(error).__name__}: {error}"
            for region, _, _, _, _ in to_build:
                region.error = msg
                region.built.set()
            raise

        def _build_one(
            region: _Region,
            nbytes: int,
            copies: List[SlotCopy],
            fully_covered: bool,
        ) -> None:
            try:
                data = version.buffer.segments[region.segment][1]
                read_slot_weights(
                    data=data[region.offset : region.offset + nbytes].view(dtype),
                    copies=copies,
                    sources=sources,
                    scaling=scaling,
                    fully_covered=fully_covered,
                )
            except Exception as error:
                region.error = f"{type(error).__name__}: {error}"
            finally:
                region.built.set()

        if len(to_build) == 1:
            region, _, nbytes, copies, fully_covered = to_build[0]
            _build_one(region, nbytes, copies, fully_covered)
        else:
            pool = _get_compute_pool()
            futures = [
                pool.submit(_build_one, region, nbytes, copies, fully_covered)
                for region, _, nbytes, copies, fully_covered in to_build
            ]
            for future in futures:
                future.result()

    regions = []
    for region, builds, _, _, _ in claimed:
        if not builds:
            region.built.wait()
        if region.error is not None:
            raise RuntimeError(region.error)
        regions.append((region.segment, region.offset))
    return {"regions": regions}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--listen-fd", type=int, required=True)
    parser.add_argument("--parent-pid", type=int, required=True)
    args = parser.parse_args()
    # PR_SET_PDEATHSIG: exit with the scheduler that started this process.
    ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL)
    if os.getppid() != args.parent_pid:
        return
    # The GPUs' requests run in parallel threads; op threads would take cores.
    torch.set_num_threads(1)
    listener = socket.socket(fileno=args.listen_fd)
    node = _Node()
    while True:
        sock, _ = listener.accept()
        threading.Thread(target=_serve, args=(node, sock), daemon=True).start()


if __name__ == "__main__":
    main()
