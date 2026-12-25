"""Experimental NVIDIA c∞ba decode-GEMM. No decoded weight tensor is allocated.

The validated, explicit-id CINFBA01 container stays immutable on the GPU.
Each CTA decodes a [BK, BN] weight tile inside the GEMM reduction loop.
This experimental backend is selected explicitly by ZL3_CINFBA_EXECUTION=fused.
"""
from dataclasses import dataclass
import ctypes
import importlib
import json
from pathlib import Path
from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as compile_triton

_KERNELS = {}
_CONFIGURED_FUNCTIONS = set()
_TUNING_PATH = Path(__file__).with_name('fused_tuning.json')
_TUNING = json.loads(_TUNING_PATH.read_text()) if _TUNING_PATH.exists() else {}


def _m_family(m):
    for boundary in (1, 2, 32, 128, 1024, 8192):
        if m <= boundary:
            return boundary
    return 2147483647


@lru_cache(maxsize=4096)
def select_config(m, n, k, lora_count=0, lora_ranks=()):
    """Offline choices; M tails reuse a tested family, unseen N/K/rank stays conservative."""
    category = min(int(lora_count), 2)
    key = f'{m},{n},{k},{category}'
    rank_key = key + ',' + ','.join(map(str, lora_ranks))
    entry = _TUNING.get(rank_key) if lora_ranks else None
    if entry is None:
        entry = _TUNING.get(key)
    if entry is None:
        candidates = []
        for candidate, value in _TUNING.items():
            fields = tuple(map(int, candidate.split(',')))
            wanted = (n, k, category, *lora_ranks)
            if fields[1:] == wanted and _m_family(fields[0]) == _m_family(m):
                candidates.append((abs(fields[0] - m), fields[0], value))
        if candidates:
            entry = min(candidates, key=lambda item: (item[0], item[1]))[2]
    if entry is None:
        return (16, 64, 16), (4, 1)
    return tuple(entry['tile']), tuple(entry['launch'])


@lru_cache(maxsize=4096)
def _tuning_entry(m, n, k, lora_count=0, lora_ranks=()):
    category = min(int(lora_count), 2)
    key = f"{m},{n},{k},{category}"
    rank_key = key + "," + ",".join(map(str, lora_ranks))
    entry = _TUNING.get(rank_key) if lora_ranks else None
    if entry is None:
        entry = _TUNING.get(key)
    if entry is None:
        candidates = []
        for candidate, value in _TUNING.items():
            fields = tuple(map(int, candidate.split(",")))
            wanted = (n, k, category, *lora_ranks)
            if fields[1:] == wanted and _m_family(fields[0]) == _m_family(m):
                candidates.append((abs(fields[0] - m), fields[0], value))
        if candidates:
            entry = min(candidates, key=lambda item: (item[0], item[1]))[2]
    return entry


def select_group(m, n, k, lora_count=0, lora_ranks=()):
    """Offline grouped-CTA order; 0 keeps the original M-fastest order."""
    entry = _tuning_entry(m, n, k, lora_count, lora_ranks)
    if entry is None:
        return 0
    return int(entry.get("group_m", 0))


def _launch_jit(fn, tensors, pointer_types, constants, grid, *, num_warps=4, num_stages=1):
    """Use the existing CUDA-driver loader; this host has no C compiler."""
    driver = importlib.import_module(f"{__package__}.cinfba_cuda" if __package__ else "cinfba_cuda")
    _get_fn, _cuda_driver_library = driver._get_fn, driver._cuda_driver_library
    device = tensors[0].device
    major, minor = torch.cuda.get_device_capability(device)
    arch = major * 10 + minor
    if num_warps not in (4, 8) or num_stages not in (1, 2, 3):
        raise ValueError('unsupported launch configuration')
    key = (fn, arch, tuple(pointer_types), num_warps, num_stages, tuple(constants.items()))
    kernel = _KERNELS.get(key)
    if kernel is None:
        signature = dict(zip(fn.arg_names, pointer_types))
        signature.update({name: "constexpr" for name in constants})
        kernel = compile_triton(ASTSource(fn, signature=signature, constexprs=constants),
                                 target=GPUTarget("cuda", arch, 32),
                                 options={"num_warps": num_warps, "num_stages": num_stages})
        _KERNELS[key] = kernel
    for field in ("global_scratch_size", "profile_scratch_size"):
        if getattr(kernel.metadata, field, 0):
            raise RuntimeError(f"unexpected nonzero {field}; explicit scratch handling required")
    with torch.cuda.device(device):
        _, function = _get_fn(kernel, device.index or 0)
        function_key = (id(kernel), device.index or 0)
        if int(kernel.metadata.shared) > 48 * 1024 and function_key not in _CONFIGURED_FUNCTIONS:
            lib = _cuda_driver_library()
            lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.cuFuncSetAttribute.restype = ctypes.c_int
            rc = lib.cuFuncSetAttribute(function, 8, int(kernel.metadata.shared))
            if rc:
                raise RuntimeError(f'could not opt in to dynamic shared memory: {rc}')
            _CONFIGURED_FUNCTIONS.add(function_key)
        stream = torch.cuda.current_stream(device)
        for tensor in tensors:
            tensor.record_stream(stream)
        values = [ctypes.c_void_p(t.data_ptr()) for t in tensors]
        values += [ctypes.c_void_p(0), ctypes.c_void_p(0)]
        params = (ctypes.c_void_p * len(values))(*[ctypes.addressof(v) for v in values])
        rc = _cuda_driver_library().cuLaunchKernel(
            function, *grid, num_warps * 32, 1, 1, int(kernel.metadata.shared),
            ctypes.c_void_p(stream.cuda_stream), params, None)
    if rc:
        raise RuntimeError(f"cuLaunchKernel failed: {rc}")
    return kernel


@triton.jit
def _weight_bits(P, C, E, I, V, n, k, N: tl.constexpr, K: tl.constexpr,
                 HAS_ESC: tl.constexpr):
    valid = (n < N) & (k < K)
    macro = (k // 16) * (N // 64) + n // 64
    rec = ((n % 64) // 16) * 32 + ((k % 16) // 8) * 16 + n % 16
    e = k % 8
    base = macro.to(tl.int64) * 1536 + rec * 12
    low = tl.load(P + base + e, valid, 0).to(tl.uint32)
    # Every 12-byte record starts at a four-byte boundary. Load its code
    # once as u32 instead of issuing four byte gathers per weight lane.
    code = tl.load((P + base + 8).to(tl.pointer_type(tl.uint32)), valid, 0)
    h = tl.load(C + n, n < N, 0).to(tl.uint32)
    bj = (code >> ((e % 4) * 8)) & 255
    q = tl.where(e < 4, bj & 7, (bj >> 4) & 7)
    sign = tl.where(e < 4, (bj >> 7) & 1,
                    (code >> ((((e - 4 + 1) & 3) * 8 + 3))) & 1)
    bits = ((sign << 15) | ((((q + h) << 1) | (low >> 7)) << 7)
            | (low & 127)).to(tl.uint16)
    if HAS_ESC:
        escaped = valid & (code == 0xFFFFFFFF)
        lo = tl.load(E + macro, valid, 0).to(tl.int32)
        hi = tl.load(E + macro + 1, valid, 0).to(tl.int32)
        # At most 128 records per macro, sorted by record id. Eight bounded
        # lower-bound steps also handle a completely escaped macro.
        for _ in tl.static_range(8):
            active = escaped & (lo < hi)
            mid = (lo + hi) // 2
            rid = tl.load(I + mid, active, 255).to(tl.int32)
            go_right = rid < rec
            lo = tl.where(active & go_right, mid + 1, lo)
            hi = tl.where(active & ~go_right, mid, hi)
        replacement = tl.load(V + lo * 8 + e, escaped, 0).to(tl.uint16)
        bits = tl.where(escaped, replacement, bits)
    return tl.where(valid, bits, 0).to(tl.uint16)


@triton.jit
def _weight_tile(P, C, E, I, V, n, start, N: tl.constexpr, K: tl.constexpr,
                 HAS_ESC: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 LORA: tl.constexpr = 0):
    # A code and escape search belong to an eight-value record. Express the
    # record axis explicitly so these values are broadcast after lookup.
    kg = start + tl.arange(0, BK // 8) * 8
    valid = (n[:, None] < N) & (kg[None, :] < K)
    macro = (kg[None, :] // 16) * (N // 64) + n[:, None] // 64
    rec = ((n[:, None] % 64) // 16) * 32 + ((kg[None, :] % 16) // 8) * 16 + n[:, None] % 16
    base = macro.to(tl.int64) * 1536 + rec * 12
    code = tl.load((P + base + 8).to(tl.pointer_type(tl.uint32)), valid, 0)
    lo32 = (P + base).to(tl.pointer_type(tl.uint32))
    l0 = tl.load(lo32, valid, 0)
    l1 = tl.load(lo32 + 1, valid, 0)
    e = tl.arange(0, 8)
    low = (tl.where(e[None, None, :] < 4, l0[:, :, None], l1[:, :, None])
           >> ((e[None, None, :] & 3) * 8)) & 0xFF
    c = code[:, :, None]
    h = tl.load(C + n, n < N, 0).to(tl.uint32)[:, None, None]
    bj = (c >> ((e[None, None, :] % 4) * 8)) & 255
    q = tl.where(e[None, None, :] < 4, bj & 7, (bj >> 4) & 7)
    sign = tl.where(e[None, None, :] < 4, (bj >> 7) & 1,
                    (c >> ((((e[None, None, :] - 4 + 1) & 3) * 8 + 3))) & 1)
    bits = ((sign << 15) | ((((q + h) << 1) | (low >> 7)) << 7) | (low & 127)).to(tl.uint16)
    if HAS_ESC:
        escaped = valid & (code == 0xFFFFFFFF)
        lo = tl.load(E + macro, valid, 0).to(tl.int32)
        hi = tl.load(E + macro + 1, valid, 0).to(tl.int32)
        # A macro with at most one escape needs no search: the escaped tag
        # already proves the record and ``lo`` is its index.
        hi = tl.where((hi - lo) <= 1, lo, hi)
        if LORA == 0:
            if tl.max(tl.max((escaped & (lo < hi)).to(tl.int32), axis=1), axis=0) > 0:
                while tl.max(tl.max((escaped & (lo < hi)).to(tl.int32), axis=1), axis=0) > 0:
                    active = escaped & (lo < hi)
                    mid = (lo + hi) // 2
                    rid = tl.load(I + mid, active, 255).to(tl.int32)
                    go_right = rid < rec
                    lo = tl.where(active & go_right, mid + 1, lo)
                    hi = tl.where(active & ~go_right, mid, hi)
            V64 = V.to(tl.pointer_type(tl.uint64))
            v0 = tl.load(V64 + lo * 2, escaped, 0)
            v1 = tl.load(V64 + lo * 2 + 1, escaped, 0)
            word = tl.where(e[None, None, :] < 4, v0[:, :, None], v1[:, :, None])
            replacement = ((word >> ((e[None, None, :] & 3) * 16)) & 0xFFFF).to(tl.uint16)
            bits = tl.where(escaped[:, :, None], replacement, bits)
        else:
            while tl.max(tl.max((escaped & (lo < hi)).to(tl.int32), axis=1), axis=0) > 0:
                active = escaped & (lo < hi)
                mid = (lo + hi) // 2
                rid = tl.load(I + mid, active, 255).to(tl.int32)
                go_right = rid < rec
                lo = tl.where(active & go_right, mid + 1, lo)
                hi = tl.where(active & ~go_right, mid, hi)
            replacement = tl.load(V + lo[:, :, None] * 8 + e[None, None, :], escaped[:, :, None], 0).to(tl.uint16)
            bits = tl.where(escaped[:, :, None], replacement, bits)
    bits = tl.where(valid[:, :, None], bits, 0)
    return tl.trans(tl.reshape(bits, (BN, BK)))


@triton.jit
def _gemm(X, P, C, E, I, V, B, Y, RAW_W, L_PTRS, L_META, L_SCALE,
          M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          HAS_ESC: tl.constexpr, HAS_BIAS: tl.constexpr,
          IS_RAW: tl.constexpr, LORA_COUNT: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
          GROUP_M: tl.constexpr = 0):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    if GROUP_M == 0:
        # Original order: M varies fastest, so one weight tile is reused
        # across all M tiles in L2 before moving to the next N tile.
        pid_m = pid % num_pid_m
        pid_n = pid // num_pid_m
    else:
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
    m = pid_m * BM + tl.arange(0, BM)
    n = pid_n * BN + tl.arange(0, BN)
    kr = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + kr
        a = tl.load(X + m[:, None] * K + k[None, :],
                    (m[:, None] < M) & (k[None, :] < K), 0)
        if IS_RAW:
            w = tl.load(RAW_W + n[None, :] * K + k[:, None],
                        (n[None, :] < N) & (k[:, None] < K), 0)
        else:
            bits = _weight_tile(P, C, E, I, V, n, start * BK, N, K, HAS_ESC, BN, BK, LORA_COUNT)
            w = bits.to(tl.bfloat16, bitcast=True)
        # Preserve patch-then-BF16-round semantics inside the weight tile.
        # No separate X@down@up output branch and no full delta matrix.
        for patch in tl.static_range(LORA_COUNT):
            up = tl.load(L_PTRS + patch * 2).to(tl.pointer_type(tl.bfloat16))
            down = tl.load(L_PTRS + patch * 2 + 1).to(tl.pointer_type(tl.bfloat16))
            rank = tl.load(L_META + patch * 5)
            ns = tl.load(L_META + patch * 5 + 1)
            ks = tl.load(L_META + patch * 5 + 2)
            rows = tl.load(L_META + patch * 5 + 3)
            cols = tl.load(L_META + patch * 5 + 4)
            alpha = tl.load(L_SCALE + patch * 2)
            beta = tl.load(L_SCALE + patch * 2 + 1)
            delta = tl.full((BK, BN), 0, tl.float32)
            for rb in range(tl.cdiv(rank, 16)):
                r = rb * 16 + tl.arange(0, 16)
                d = tl.load(down + r[None, :] * cols + (k[:, None] - ks),
                    (r[None, :] < rank) & (k[:, None] >= ks) & (k[:, None] < ks + cols), 0)
                u = tl.load(up + (n[None, :] - ns) * rank + r[:, None],
                    (r[:, None] < rank) & (n[None, :] >= ns) & (n[None, :] < ns + rows), 0)
                delta = tl.dot(d, u, delta)
            changed = (w.to(tl.float32) * beta + delta * alpha).to(tl.bfloat16)
            w = tl.where((n[None, :] >= ns) & (n[None, :] < ns + rows)
                         & (k[:, None] >= ks) & (k[:, None] < ks + cols), changed, w)
        acc = tl.dot(a, w, acc)
    if HAS_BIAS:
        acc += tl.load(B + n, n < N, 0).to(tl.float32)[None, :]
    tl.store(Y + m[:, None] * N + n[None, :], acc.to(tl.bfloat16),
             (m[:, None] < M) & (n[None, :] < N))


@dataclass(frozen=True)
class PackedWeight:
    storage: torch.Tensor
    shape: tuple[int, int]
    raw: bool
    parts: tuple
    escapes: int

    @classmethod
    def from_storage(cls, storage, shape, meta=None):
        """Views over an already CPU-validated, uploaded ring container.

        The caller owns source immutability and stream dependency ordering.
        No data transfer, decompression, CPU inspection or allocation occurs.
        """
        n, k = map(int, shape)
        if meta is None:
            if storage.numel() != n * k * 2:
                raise ValueError("RAW storage length does not match matrix")
            return cls(storage, (n, k), True, (storage.view(torch.bfloat16).reshape(n, k),), 0)
        if (meta.n_tiles * 64, meta.k_steps * 16) != (n, k) or storage.numel() != meta.data_len:
            raise ValueError("validated container metadata does not match storage/shape")
        def part(name, dtype):
            offset = getattr(meta, name + "_off")
            length = getattr(meta, name + "_len")
            return storage[offset:offset + length].view(dtype)
        return cls(storage, (n, k), False,
            (part("payload", torch.uint8), part("centers", torch.uint8),
             part("escbase", torch.uint32), part("esc_id", torch.uint8), part("esc_val", torch.int16)),
            int(meta.n_esc))

    @classmethod
    def from_blob(cls, blob, codec, device="cuda"):
        """Validate on CPU once, upload only container bytes, retain views."""
        parsed = codec.parse_container(blob)
        if parsed["raw"]:
            rows, cols = int(parsed["rows"]), int(parsed["cols"])
            if rows <= 0 or cols <= 0:
                raise ValueError("a nonempty 2-D weight is required")
        else:
            rows, cols = int(parsed["n_tiles"]) * 64, int(parsed["k_steps"]) * 16
            if parsed["flags"] & codec.FLAG_IMPLICIT_ESC_ID:
                explicit = codec._pack_encoded_container(parsed, store_esc_id=True)
                if explicit is None:
                    raise ValueError("could not materialize explicit escape ids")
                blob, parsed = explicit, codec.parse_container(explicit)
        storage = torch.from_numpy(np.frombuffer(blob, dtype=np.uint8).copy()).to(device)
        if parsed["raw"]:
            raw = storage[codec.HEADER_SIZE:].view(torch.bfloat16).reshape(rows, cols)
            return cls(storage, (rows, cols), True, (raw,), 0)
        def part(name, count, dtype):
            offset = int(parsed[name + "_off"])
            size = torch.empty((), dtype=dtype).element_size()
            return storage[offset:offset + count * size].view(dtype)
        macros = (rows // 64) * (cols // 16)
        ne = int(parsed["n_esc"])
        parts = (part("payload", macros * 1536, torch.uint8),
                 part("centers", rows, torch.uint8),
                 part("escbase", macros + 1, torch.uint32),
                 part("esc_id", ne, torch.uint8),
                 part("esc_val", ne * 8, torch.int16))
        return cls(storage, (rows, cols), False, parts, ne)


@dataclass(frozen=True)
class LoraChain:
    pointers: torch.Tensor
    metadata: torch.Tensor
    scales: torch.Tensor
    keepalive: tuple
    count: int

    @classmethod
    def from_plans(cls, plans, shape, device):
        ptrs, meta, scales, tensors = [], [], [], []
        n, k = shape
        for plan in plans:
            up = plan["up"].to(device=device, dtype=torch.bfloat16, non_blocking=True).contiguous()
            down = plan["down"].to(device=device, dtype=torch.bfloat16, non_blocking=True).contiguous()
            if up.ndim != 2 or down.ndim != 2 or up.shape[1] != down.shape[0] or not up.shape[1]:
                raise ValueError("invalid standard LoRA factor shapes")
            ns = ks = 0
            region_n, region_k = n, k
            offset = plan.get("offset")
            if offset is not None:
                axis, start, length = map(int, offset)
                if axis == 0:
                    ns, region_n = start, length
                elif axis == 1:
                    ks, region_k = start, length
                else:
                    raise ValueError("fused LoRA offset axis must be 0 or 1")
            rows, cols = min(region_n, up.shape[0]), min(region_k, down.shape[1])
            if ns < 0 or ks < 0 or rows <= 0 or cols <= 0 or ns + rows > n or ks + cols > k:
                raise ValueError("LoRA patch region is outside the matrix")
            up = up[:rows].contiguous()
            down = down[:, :cols].contiguous()
            ptrs.extend((up.data_ptr(), down.data_ptr()))
            meta.extend((down.shape[0], ns, ks, rows, cols))
            scales.extend((float(plan["scale"]), float(plan["beta"])))
            tensors.extend((up, down))
        if not plans:
            raise ValueError("empty LoRA chain")
        return cls(torch.tensor(ptrs, dtype=torch.uint64, device=device),
                   torch.tensor(meta, dtype=torch.int32, device=device),
                   torch.tensor(scales, dtype=torch.float32, device=device), tuple(tensors), len(plans))


def linear(x, weight, bias=None, *, out=None, tile=None, lora=None, launch=None, group=None):
    """BF16 inference, current CUDA stream; only output storage is allocated.

    RAW uses native Linear over the RAW container's existing storage view.
    Compressed matrices never take a standalone decode or native GEMM path.
    There is deliberately no tolerance-based acceptance or silent fallback.
    """
    if torch.is_grad_enabled():
        raise RuntimeError("experimental fused Linear requires no_grad/inference_mode")
    n, k = weight.shape
    if (x.ndim < 1 or x.shape[-1] != k or x.dtype != torch.bfloat16
            or x.device.type != "cuda" or x.device != weight.storage.device
            or not x.is_contiguous()):
        raise ValueError("expected contiguous CUDA BF16 input with matching K and device")
    if bias is not None and (bias.shape != (n,) or bias.dtype != x.dtype
                             or bias.device != x.device or not bias.is_contiguous()):
        raise ValueError("bias must be contiguous BF16 [N] on the input device")
    shape = (*x.shape[:-1], n)
    if out is not None and (tuple(out.shape) != shape or out.dtype != x.dtype
                            or out.device != x.device or not out.is_contiguous()):
        raise ValueError("invalid output shape, dtype, device or layout")
    if out is None:
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
    for source in (x, weight.storage, bias):
        if source is not None and (out.data_ptr() < source.data_ptr() + source.numel() * source.element_size()
                and source.data_ptr() < out.data_ptr() + out.numel() * out.element_size()):
            raise ValueError("output must not overlap inputs or immutable packed storage")
    if weight.raw and lora is None:
        torch.mm(x.reshape(-1, k), weight.parts[0].T, out=out.reshape(-1, n)) if bias is None else torch.addmm(
            bias, x.reshape(-1, k), weight.parts[0].T, out=out.reshape(-1, n))
        return out
    m = x.numel() // k
    ranks = () if lora is None else tuple(t.shape[1] for t in lora.keepalive[::2])
    selected_tile, selected_launch = select_config(m, n, k, 0 if lora is None else lora.count, ranks)
    if group is None:
        group = select_group(m, n, k, 0 if lora is None else lora.count, ranks)
    bm, bn, bk = selected_tile if tile is None else tile
    num_warps, num_stages = selected_launch if launch is None else launch
    if bm not in (16, 32, 64, 128, 256) or bn not in (32, 64, 128) or bk not in (16, 32, 64):
        raise ValueError("unsupported experimental tile")
    if m:
        if weight.raw:
            parts = (weight.storage,) * 5
            raw_w = weight.parts[0]
        else:
            parts, raw_w = weight.parts, x
        lora_tensors = (x, x, x) if lora is None else (lora.pointers, lora.metadata, lora.scales)
        if lora is not None:
            if any(t.device != x.device for t in (*lora_tensors, *lora.keepalive)):
                raise ValueError("LoRA tensors must share the input device")
            for tensor in lora.keepalive:
                tensor.record_stream(torch.cuda.current_stream(x.device))
        _launch_jit(_gemm, (x, *parts, bias if bias is not None else x, out, raw_w, *lora_tensors),
                    ("*bf16", "*u8", "*u8", "*u32", "*u8", "*i16", "*bf16", "*bf16",
                     "*bf16", "*u64", "*i32", "*fp32"),
                    dict(M=m, N=n, K=k, HAS_ESC=weight.escapes > 0,
                         HAS_BIAS=bias is not None, IS_RAW=weight.raw,
                         LORA_COUNT=0 if lora is None else lora.count, BM=bm, BN=bn, BK=bk, GROUP_M=int(group)),
                    (triton.cdiv(m, bm) * triton.cdiv(n, bn), 1, 1),
                    num_warps=num_warps, num_stages=num_stages)
    return out
