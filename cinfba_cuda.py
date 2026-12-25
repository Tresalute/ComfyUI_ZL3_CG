"""Standalone async CUDA c∞ba decoder.

Contract for the hot path (``decode_cuda``):

* all five inputs are CUDA tensors on the same device as ``out``, already in
  the exact dtype the kernel expects (``payload`` u8, ``centers`` u8,
  ``escbase`` u32, ``esc_id`` u8, ``esc_val`` i16), contiguous, and long
  enough for the declared ``n_tiles``/``k_steps``;
* no implicit dtype conversion, device transfer or host round-trip is done;
* inputs may be shared storage views.  They only need to stay alive until the
  stream has consumed the launch; the caller owns that lifetime contract;
* the output is the native row-major ``(N, K)`` int16 BF16-bit layout that
  Z-L3 needs.  It is preallocated and checked for non-overlap with every
  input;
* the launch runs on an explicit CUDA stream (a ``torch.cuda.Stream`` or a
  raw stream pointer).  Dependency ordering is the caller's responsibility:
  record an event after the producer's H2D/previous op and wait on it from
  the decode stream; record an event after decode and make the consumer
  stream wait on it.  Raw pointers are not device-checked by this module
  (a ``torch.cuda.Stream`` is checked); the caller owns that guarantee;
* there is no CPU synchronization and no fallback allocation.

The kernel is compiled once for the detected compute capability.  The
original tuned target (and the only one benchmarked on hardware during
development) is sm120 / RTX 5090; other NVIDIA capabilities use the same
Triton source with their own target, and ``libcuda`` resolves to
``nvcuda.dll`` on Windows.  Those other targets are functionally supported
by the code path but have not been hardware-verified here.
"""
from __future__ import annotations

import ctypes
import sys

try:  # pragma: no cover - triton is optional for the CPU codec tests
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore

try:  # pragma: no cover
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as _triton_compile
except Exception:  # pragma: no cover
    triton = None  # type: ignore
    tl = None  # type: ignore

_KERNELS: dict[int, object] = {}
_MODULES: dict[tuple[int, int], tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
_KEEPALIVE: list = []
_LAUNCH_LIB = None

_REQUIRED = (
    ("payload", "u8"),
    ("centers", "u8"),
    ("escbase", "u32"),
    ("esc_id", "u8"),
    ("esc_val", "i16"),
)


if triton is not None:

    @triton.jit
    def _decode_macro_kernel(
        payload_ptr, centers_ptr, escbase_ptr, esc_id_ptr, esc_val_ptr,
        out_ptr, n_tiles, k_steps,
    ):
        N_ELEMS: tl.constexpr = 1024
        pid = tl.program_id(0)
        if pid >= n_tiles * k_steps:
            return
        n64 = pid % n_tiles
        k16 = pid // n_tiles
        offs = tl.arange(0, N_ELEMS)
        rec = offs // 8
        e = offs % 8
        p = rec // 32
        rem = rec % 32
        g = rem // 16
        col = rem % 16
        rec_off = (((p * 2 + g) * 16 + col) * 12).to(tl.int64)
        base = pid.to(tl.int64) * 1536 + rec_off
        lo = tl.load(payload_ptr + base + e).to(tl.uint32)
        code = (
            tl.load(payload_ptr + base + 8).to(tl.uint32)
            | (tl.load(payload_ptr + base + 9).to(tl.uint32) << 8)
            | (tl.load(payload_ptr + base + 10).to(tl.uint32) << 16)
            | (tl.load(payload_ptr + base + 11).to(tl.uint32) << 24)
        )
        h = tl.load(centers_ptr + n64 * 64 + p * 16 + col).to(tl.uint32)
        e_lsb = (lo >> 7) & 1
        mant = lo & 0x7F
        j = e % 4
        byte_j = (code >> (j * 8)) & 0xFF
        q = tl.where(e < 4, byte_j & 7, (byte_j >> 4) & 7)
        s = tl.where(
            e < 4,
            (byte_j >> 7) & 1,
            (code >> ((((e - 4 + 1) & 3) * 8 + 3))) & 1,
        )
        expv = ((q + h) << 1) | e_lsb
        w = (s << 15) | (expv << 7) | mant
        out = w.to(tl.int16)
        is_esc = code == 0xFFFFFFFF
        e0 = tl.load(escbase_ptr + pid)
        e1 = tl.load(escbase_ptr + pid + 1)
        if e0 != e1:
            for sidx in range(e0, e1):
                rid = tl.load(esc_id_ptr + sidx).to(tl.uint32)
                match_rec = rec == rid
                ev = tl.load(esc_val_ptr + sidx * 8 + e).to(tl.int16)
                out = tl.where(match_rec & is_esc, ev, out)
        # Write the row-major (N, K) destination directly:
        #   n = n64*64 + p*16 + col,  k = k16*16 + g*8 + e
        n = n64 * 64 + p * 16 + col
        row = n.to(tl.int64)
        k = (k16 * 16 + g * 8 + e).to(tl.int64)
        dst = row * (k_steps * 16) + k
        tl.store(out_ptr + dst, out)

    def _compile_kernel(arch: int):
        major, minor = divmod(int(arch), 10)
        target = GPUTarget("cuda", major * 10 + minor, 32)
        src = ASTSource(
            fn=_decode_macro_kernel,
            signature={
                "payload_ptr": "*u8",
                "centers_ptr": "*u8",
                "escbase_ptr": "*u32",
                "esc_id_ptr": "*u8",
                "esc_val_ptr": "*i16",
                "out_ptr": "*i16",
                "n_tiles": "i32",
                "k_steps": "i32",
            },
            constexprs={},
        )
        return _triton_compile(src, target=target, options={"num_warps": 4})


def _get_kernel(arch: int | None = None):
    if torch is None or triton is None:  # pragma: no cover
        raise RuntimeError("torch/triton are required for the CUDA decoder")
    if arch is None:
        arch = torch.cuda.get_device_capability()[0] * 10 + torch.cuda.get_device_capability()[1]
    key = int(arch)
    ker = _KERNELS.get(key)
    if ker is None:
        ker = _compile_kernel(key)
        _KERNELS[key] = ker
    return ker


def _cuda_driver_library():
    global _LAUNCH_LIB
    if _LAUNCH_LIB is None:
        name = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
        lib = ctypes.CDLL(name)
        lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        lib.cuModuleLoadData.restype = ctypes.c_int
        lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        lib.cuModuleGetFunction.restype = ctypes.c_int
        lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.cuLaunchKernel.restype = ctypes.c_int
        _LAUNCH_LIB = lib
    return _LAUNCH_LIB


def _get_fn(ker, device_idx: int):
    key = (id(ker), int(device_idx))
    hit = _MODULES.get(key)
    if hit is not None:
        return hit
    lib = _cuda_driver_library()
    cubin = ker.asm["cubin"]
    buf = ctypes.create_string_buffer(cubin)
    mod = ctypes.c_void_p()
    rc = lib.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p))
    if rc:
        raise RuntimeError(f"cuModuleLoadData failed: {rc}")
    fn = ctypes.c_void_p()
    rc = lib.cuModuleGetFunction(ctypes.byref(fn), mod, ker.metadata.name.encode())
    if rc:
        raise RuntimeError(f"cuModuleGetFunction failed: {rc}")
    hit = (mod, fn)
    _MODULES[key] = hit
    # The module/function handles are values, but keep the cubin source buffer
    # and the module alive for the process lifetime as well.
    _KEEPALIVE.append((mod, fn, buf))
    return hit


def _is_cuda(t) -> bool:
    return getattr(getattr(t, "device", None), "type", None) == "cuda"


def _check_launch_args(payload, centers, escbase, esc_id, esc_val, out,
                       n_tiles, k_steps, device):
    """Enforce the strict async-path contract; raise instead of converting."""
    if torch is None:  # pragma: no cover
        raise RuntimeError("torch is required")
    if out is None:
        raise ValueError("decode_cuda requires a preallocated out tensor")
    if not _is_cuda(out):
        raise ValueError("out must be a CUDA tensor")
    if out.dtype != torch.int16:
        raise ValueError("out must be int16")
    if not out.is_contiguous():
        raise ValueError("out must be contiguous")
    if int(n_tiles) <= 0 or int(k_steps) <= 0:
        raise ValueError("n_tiles and k_steps must be positive")
    macros = int(n_tiles) * int(k_steps)
    N, K = int(n_tiles) * 64, int(k_steps) * 16
    if out.shape != (N, K) and out.shape != (macros, 1024):
        raise ValueError(f"out shape {tuple(out.shape)} does not match {(N, K)}")
    if out.device != device:
        raise ValueError("out device changed between checks")

    expected = (
        ("payload", payload, torch.uint8, macros * 1536),
        ("centers", centers, torch.uint8, N),
        ("escbase", escbase, torch.uint32, macros + 1),
        ("esc_id", esc_id, torch.uint8, None),
        ("esc_val", esc_val, torch.int16, None),
    )
    tensors = []
    for name, t, dtype, min_elems in expected:
        if not isinstance(t, torch.Tensor) or not _is_cuda(t):
            raise ValueError(f"{name} must be a CUDA tensor")
        if t.device != device:
            raise ValueError(f"{name} must be on {device}, got {t.device}")
        if t.dtype != dtype:
            raise ValueError(f"{name} must have dtype {dtype}, got {t.dtype}")
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if min_elems is not None and t.numel() < min_elems:
            raise ValueError(f"{name} has {t.numel()} elements, need >= {min_elems}")
        tensors.append(t)

    if esc_val.numel() % 8 != 0:
        raise ValueError(
            f"esc_val must hold whole 8-value records, got {esc_val.numel()} elements"
        )
    if esc_id.numel() != esc_val.numel() // 8:
        raise ValueError("esc_id length must equal esc_val rows (esc_val.numel() / 8)")
    # escbase is device-resident work metadata: endpoints are validated by
    # the caller's encoder.  Reading them here would introduce a D2H copy and
    # a host sync into the hot path, so only shapes are checked on the host.
    # The kernel still bounds its loop by the two endpoints it loads from
    # device memory.
    if escbase.numel() < 2:
        raise ValueError("escbase must contain at least two entries")

    # Input/output overlap would alias stores and reads inside the kernel.
    out_lo, out_hi = out.data_ptr(), out.data_ptr() + out.numel() * out.element_size()
    for name, t in (("payload", payload), ("centers", centers),
                    ("escbase", escbase), ("esc_id", esc_id), ("esc_val", esc_val)):
        lo, hi = t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()
        if lo < out_hi and out_lo < hi:
            raise ValueError(f"out overlaps {name}; in-place decode is not supported")
    return macros


def _resolve_stream(stream, device):
    if stream is None:
        return torch.cuda.current_stream(device).cuda_stream, None
    if isinstance(stream, torch.cuda.Stream):
        if stream.device != device:
            raise ValueError(f"stream device {stream.device} != {device}")
        return stream.cuda_stream, stream
    # Raw pointer: the caller owns stream-device and lifetime checks.  An int
    # has no device attribute to verify; document the limitation instead of
    # silently guessing.
    return int(stream), None


def decode_cuda(
    payload,
    centers,
    escbase,
    esc_id,
    esc_val,
    n_tiles: int,
    k_steps: int,
    *,
    out,
    stream=None,
):
    """Decode one c∞ba tensor into a preallocated row-major CUDA int16 buffer.

    ``out`` is ``(N, K)`` int16 (or the legacy ``(macros, 1024)`` view).  All
    inputs must already be CUDA, contiguous and of the exact kernel dtype;
    anything else raises instead of converting.  The launch is queued on
    ``stream`` with no CPU synchronization.  Inputs must remain alive until
    the stream has consumed the launch.  Returns ``out``.
    """
    if torch is None:  # pragma: no cover
        raise RuntimeError("torch is required")
    device = out.device if out is not None and isinstance(out, torch.Tensor) else None
    if device is None or not _is_cuda(out):
        raise ValueError("out must be a CUDA tensor")
    if n_tiles is None or k_steps is None:
        raise ValueError("n_tiles/k_steps are required")
    macros = _check_launch_args(payload, centers, escbase, esc_id, esc_val,
                                out, n_tiles, k_steps, device)
    cuda_stream, stream_obj = _resolve_stream(stream, device)
    _launch(payload, centers, escbase, esc_id, esc_val, out,
            n_tiles, k_steps, macros, cuda_stream, stream_obj)
    return out


def _launch(payload, centers, escbase, esc_id, esc_val, out,
            n_tiles, k_steps, macros, cuda_stream, stream_obj) -> None:
    """Issue the driver launch; no argument validation or allocation."""
    device = out.device
    s0, s1 = torch.cuda.get_device_capability(device)
    arch = s0 * 10 + s1
    ker = _KERNELS.get(arch)
    if ker is None:
        ker = _compile_kernel(arch)
        _KERNELS[arch] = ker
    with torch.cuda.device(device):
        _, fn = _get_fn(ker, device.index or 0)

        ptrs = [
            payload.data_ptr(), centers.data_ptr(), escbase.data_ptr(),
            esc_id.data_ptr(), esc_val.data_ptr(), out.data_ptr(),
        ]
        vals = [ctypes.c_void_p(p) for p in ptrs] + [
            ctypes.c_int(int(n_tiles)), ctypes.c_int(int(k_steps)),
        ]
        # Triton appends hidden global_scratch and profile_scratch pointers even
        # when their sizes are zero; the generated PTX expects both.
        vals += [ctypes.c_void_p(0), ctypes.c_void_p(0)]
        params = (ctypes.c_void_p * len(vals))(
            *[ctypes.addressof(v) for v in vals]
        )
        # The driver resolves the function and launches on the *current*
        # context, so both calls stay inside the target device context.
        rc = _cuda_driver_library().cuLaunchKernel(
            fn, macros, 1, 1, 128, 1, 1,
            int(getattr(ker.metadata, "shared", 0) or 0),
            ctypes.c_void_p(int(cuda_stream)), params, None,
        )
    if rc:
        raise RuntimeError(f"cuLaunchKernel failed: {rc}")
    # ``stream_obj`` is intentionally unused after the launch: it is passed in
    # only so the caller's Stream wrapper stays alive while cuLaunchKernel
    # reads the raw handle.
    _ = stream_obj


def decode_cuda_row_major(
    payload, centers, escbase, esc_id, esc_val, *, n_tiles, k_steps, out, stream
):
    """Explicit-row-major entry point; delegates to :func:`decode_cuda`."""
    return decode_cuda(
        payload, centers, escbase, esc_id, esc_val, n_tiles, k_steps,
        out=out, stream=stream,
    )
