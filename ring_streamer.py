# Contains code derived from ComfyUI-StrataRing (Copyright 2026 Alexey Volkov),
# licensed under the Apache License, Version 2.0. Modified by ComfyUI-Z-L3
# contributors for three-tier (VRAM/RAM/disk) offload and dynamic scheduling.
# See LICENSE and NOTICE for attribution details.
"""Zero-stall 2-slot contiguous pinned ring-buffer streamer for PyTorch DiT models.

Pure PyTorch + CUDA module with zero framework lock-in (ComfyUI integration lives
in `nodes.py`). Designed to stream full-precision (BF16/FP16) DiT weights whose
footprint exceeds GPU VRAM (e.g. 12–30 GB models on 8–12 GB GPUs) with near-100%
PCIe DMA hiding and bit-exact parity.

Key architectural properties:
  1. Contiguous 256-byte-aligned pinned host slabs: packs every DiT block's
     parameters and buffers into ONE pinned host buffer -> 1 coalesced
     `cudaMemcpyAsync` per block instead of 20–40 fragmented tensor copies.
  2. Pre-allocated 2-slot ping-pong GPU VRAM arena: zero `cudaMalloc`/`free`
     during sampling -> eliminates allocator fragmentation and stalls.
  3. Cross-step lookahead prefetch: while the last streamed block of step t
     computes, the first streamed block of step t+1 is already transferred over
     PCIe (handles both even and odd block counts via dynamic start-slot parity).
  4. Interleaved hybrid VRAM caching: when spare VRAM is available, pins evenly
     spaced blocks permanently on GPU so DMA gets 2x compute windows between
     streamed blocks.
  5. Immutable base host slabs + on-slot GPU LoRA patching: pinned host RAM
     never duplicates (1x model size even on 32 GB RAM machines), and switching
     LoRAs or strengths takes milliseconds without repacking.
  6. Safe GPU slab lifecycle: `release_gpu()` frees 100% of VRAM while keeping
     pinned host slabs warm in RAM for 0.00s startup on subsequent generations.
"""
from __future__ import annotations

import dataclasses
import gc
import logging
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

import struct
import torch
import torch.nn as nn

from .tier_allocator import detect_vram_tier

logger = logging.getLogger("ComfyUI-Z-L3")


@dataclass(frozen=True)
class _QuantParamField:
    field_name: str
    shape: torch.Size
    dtype: torch.dtype
    offset: int
    nbytes: int


@dataclass(frozen=True)
class _QuantMeta:
    """Zero-dependency descriptor for ComfyUI `QuantizedTensor` subclasses
    (int8_convrot, fp8_e4m3/e5m2, mxfp8, nvfp4, w4a8, w4a4_convrot)."""

    qt_cls: type
    layout_cls: str
    params_cls: type
    scalar_fields: tuple[tuple[str, Any], ...]
    tensor_fields: tuple[_QuantParamField, ...]

    @property
    def orig_dtype(self) -> torch.dtype:
        for k, v in self.scalar_fields:
            if k == "orig_dtype" and isinstance(v, torch.dtype):
                return v
        return torch.bfloat16


@dataclass(frozen=True)
class _SlabEntry:
    name: str
    shape: torch.Size
    dtype: torch.dtype
    offset: int
    nbytes: int
    is_param: bool
    quant: Optional[_QuantMeta] = None


def _is_quantized_tensor(t: Any) -> bool:
    return (
        type(t) is not torch.Tensor
        and isinstance(t, torch.Tensor)
        and hasattr(t, "_qdata")
        and hasattr(t, "_layout_cls")
        and hasattr(t, "_params")
        and type(t._qdata) is torch.Tensor
        and isinstance(t._layout_cls, str)
        and dataclasses.is_dataclass(t._params)
    )


def _slab_bytes_view(slab, off: int, length: int) -> bytes:
    """Copy a byte range of a uint8 CPU slab without per-byte Python ints.

    ``slab[off:off+length].tolist()`` materialises one Python int per byte;
    for multi-megabyte containers that is a large temporary.  A numpy view
    over the slice converts in bulk instead.
    """
    length = max(0, int(length))
    if length == 0:
        return b""
    t = slab[off:off + length]
    t = t.detach().cpu()
    arr = t.numpy()
    return arr.tobytes()


def _state_dict_entry_view(self, slab, e, layer_idx: int, cache=None) -> torch.Tensor:
    """State-dict view of one entry.

    In the plain BF16 layout the entry sits at ``e.offset``.  With a
    compact c∞ba host slab the weight bytes are compressed containers
    keyed by the layer's own compact layout, so a view of ``e.nbytes`` at
    ``e.offset`` would read the wrong bytes.  Return a lazy view that only
    exposes shape/dtype until it is actually read; on read it decodes the
    container (compressed entries) or copies the raw bytes from the
    per-layer compact source offset.
    """
    compact = bool(getattr(self, "_host_slabs_compact", False))
    worker = getattr(self, "_cinfba_worker", None)
    if compact and worker is not None and getattr(e, "quant", None) is None:
        return _CompactStateDictTensor(self, slab, e, layer_idx, cache=cache)
    if cache is not None:
        return _materialize_entry_view(None, e, cache=cache, base=layer_idx * int(self.slab_bytes))
    return _materialize_entry_view(slab, e)


class _CompactStateDictTensor(torch.Tensor):
    """Lazy CPU state_dict entry backed by a compact c∞ba host slab.

    Construction only records the location; shape and dtype queries never
    decode anything and never map the cache file.  ``_value`` materializes
    the original BF16/parameter bits: compressed entries decode their
    container through the c∞ba codec, raw entries copy their bytes from
    the layer's compact source offset.  Writes operate on the materialized
    copy, never on the immutable host slabs.
    """

    __torch_function__ = torch._C._disabled_torch_function_impl

    @staticmethod
    def __new__(cls, ring, slab, entry, layer_idx, *, cache=None):
        result = torch.Tensor._make_wrapper_subclass(
            cls, tuple(entry.shape), dtype=entry.dtype, device="cpu"
        )
        result._ring = ring
        result._slab = slab
        result._entry = entry
        result._layer_idx = int(layer_idx)
        result._cache = cache
        result._mapped = None
        result._lock = threading.Lock()
        return result

    def _compact_source(self):
        """Return ``(layout, worker, metas, raw_names)`` for this layer."""
        ring = self._ring
        worker = getattr(ring, "_cinfba_worker", None)
        meta_list = getattr(ring, "_cinfba_block_meta", None) or []
        metas = meta_list[self._layer_idx] if self._layer_idx < len(meta_list) else None
        if not hasattr(metas, "get"):
            metas = None
        raw_list = getattr(ring, "_cinfba_raw_names", None) or []
        raw_names = (
            frozenset(raw_list[self._layer_idx])
            if self._layer_idx < len(raw_list)
            else frozenset()
        )
        layouts = getattr(worker, "_layer_layouts", None)
        if layouts is not None and self._layer_idx < len(layouts) and layouts[self._layer_idx]:
            layout = layouts[self._layer_idx]
        else:
            layout = worker.per_layer_layout(metas or None, raw_names)
        return layout, worker, metas, raw_names

    def _compact_slab_len(self) -> int:
        """Length of one compact slab slot (the store's slab, not the BF16 slab)."""
        ring = self._ring
        store = getattr(ring, "_host_slabs", None)
        store_len = int(getattr(store, "slab_bytes", 0) or 0)
        return store_len if store_len > 0 else int(ring.slab_bytes)

    def _slab_bytes(self) -> torch.Tensor:
        """Read this layer's compact host slab without mapping the cache."""
        if self._slab is not None:
            return self._slab
        cache = self._cache
        if cache is None:
            return self._ring._host_slabs[self._layer_idx]
        n = self._compact_slab_len()
        return cache.window(self._layer_idx * n, n)

    def _decode(self) -> torch.Tensor:
        entry = self._entry
        layout, worker, metas, raw_names = self._compact_source()
        slab = self._slab_bytes()
        parts = getattr(worker, "_parts", {}) or {}
        if entry.name in parts and entry.name not in raw_names:
            off = int(layout[entry.name])
            meta = None
            if metas is not None and hasattr(metas, "get"):
                meta = metas.get(entry.name)
            if meta is None:
                # No per-layer metadata for this layer: the container's own
                # header word at offset 64 is the authoritative length.  The
                # template's data_len may be shorter or longer than this
                # layer's container (escape tables differ per layer).
                avail = max(0, int(slab.numel()) - off)
                head = _slab_bytes_view(slab, off, min(avail, 68))
                if head[:8] == b"CINFBA01" and len(head) >= 68:
                    data_len = int(struct.unpack_from("<I", head, 64)[0])
                    if not (8 <= data_len <= avail):
                        data_len = int(getattr(parts[entry.name], "meta", None).data_len or 0)
                else:
                    data_len = int(getattr(parts[entry.name], "meta", None).data_len or 0)
            else:
                data_len = int(getattr(meta, "data_len", 0))
            raw = _slab_bytes_view(slab, off, data_len)
            from .cinfba_codec import unpack_tensor
            import numpy as _np
            arr = unpack_tensor(raw)
            if arr.dtype != _np.uint16:
                arr = arr.astype(_np.uint16)
            n, k = (int(entry.shape[0]), int(entry.shape[1]))
            if arr.size != n * k:
                raise ValueError(
                    f"decoded size {arr.size} does not match {entry.name} shape "
                    f"{tuple(entry.shape)}"
                )
            bits = torch.from_numpy(_np.ascontiguousarray(arr).reshape(n, k))
            return bits.view(entry.dtype).clone()
        off = int(layout[entry.name])
        return slab[off:off + int(entry.nbytes)].view(entry.dtype).view(tuple(entry.shape)).clone()

    def _value(self, retain=True):
        if self._mapped is None:
            with self._lock:
                if self._mapped is None:
                    value = self._decode()
                    if not retain:
                        return value
                    self._mapped = value
        return self._mapped

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        from torch.utils._pytree import tree_map_only
        schema = func._schema
        retain = schema.is_mutable or any(r.alias_info is not None for r in schema.returns)
        args, kwargs = tree_map_only(cls, lambda x: x._value(retain), (args, kwargs or {}))
        return func(*args, **kwargs)

    def __repr__(self):
        return repr(self._value(False))

    def data_ptr(self):
        return self._value().data_ptr()

    def untyped_storage(self):
        return self._value().untyped_storage()

    def numpy(self, *args, **kwargs):
        return self._value().numpy(*args, **kwargs)

    def tolist(self):
        return self._value(False).tolist()

    def __reduce_ex__(self, protocol):
        return self._value().__reduce_ex__(protocol)


def _materialize_entry_view(slab: torch.Tensor, e: _SlabEntry, *, cache=None, base=0) -> torch.Tensor:
    qdata = (cache.field(base, e) if cache is not None else
             slab[e.offset : e.offset + e.nbytes].view(e.dtype).view(e.shape))
    if e.quant is None:
        return qdata
    q = e.quant
    p_kwargs = dict(q.scalar_fields)
    for tf in q.tensor_fields:
        p_kwargs[tf.field_name] = (cache.field(base, tf) if cache is not None else
                                   slab[tf.offset : tf.offset + tf.nbytes].view(tf.dtype).view(tf.shape))
    return q.qt_cls(qdata, q.layout_cls, q.params_cls(**p_kwargs))


def _pack_entry_into_slab(slab: torch.Tensor, raw: torch.Tensor, e: _SlabEntry) -> None:
    if e.quant is None:
        slab[e.offset : e.offset + e.nbytes].view(e.dtype).view(e.shape).copy_(raw.detach().cpu())
        return
    slab[e.offset : e.offset + e.nbytes].view(e.dtype).view(e.shape).copy_(raw._qdata.detach().cpu())
    for tf in e.quant.tensor_fields:
        src_t = getattr(raw._params, tf.field_name)
        slab[tf.offset : tf.offset + tf.nbytes].view(tf.dtype).view(tf.shape).copy_(src_t.detach().cpu())


def _get_parent_and_leaf(module: nn.Module, qualname: str) -> tuple[nn.Module, str]:
    parts = qualname.split(".")
    parent = module
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def _set_nested_tensor(
    module: nn.Module,
    qualname: str,
    new_tensor: torch.Tensor,
    is_param: bool,
) -> None:
    parent, leaf = _get_parent_and_leaf(module, qualname)
    if is_param:
        old = getattr(parent, leaf)
        if isinstance(old, nn.Parameter) and type(old.data) is torch.Tensor and type(new_tensor) is torch.Tensor:
            if old.requires_grad:
                old.requires_grad_(False)
            old.data = new_tensor
        else:
            setattr(parent, leaf, nn.Parameter(new_tensor, requires_grad=False))
    else:
        parent._buffers[leaf] = new_tensor


def _probe_growth(device, size, count, reserve, cuda_free, coverage_gap=0, *, profile=None):
    """Windows: verify both the compute reserve and extra slabs on the device."""
    if sys.platform != "win32" or count <= 0 or size <= 0 or cuda_free <= 0:
        return []
    gib = 1 << 30
    try:
        total = torch.cuda.mem_get_info(device)[1]
        tier = detect_vram_tier(total / gib)
        if profile is not None:
            if profile.probe_margin_mib is None or not profile.matches(total):
                return []
        elif tier not in ("24g", "32g"):
            return []
        used = torch.cuda.device_memory_used(device)
        if not 0 < used < total or total - used - cuda_free < max(2*gib, 2*size):
            return []
        # Leave additional room for the desktop and driver outside this probe.
        ceiling = total - max(2*gib, total // (8 if tier == "24g" else 10))
        if profile is not None:
            ceiling = total - profile.probe_margin_mib * 2**20
        # Only relax the additional desktop margin for a physical 32 GiB card
        # and only as far as needed to cover the remaining H3 blocks.
        if 31*gib <= total <= 33*gib and coverage_gap > 0:
            goal = min(count, coverage_gap)
            ceiling = total - 1536 * 2**20
            count = goal
            logger.info("[L3] 32g coverage probe: request +%d, reserve %.2f GiB, "
                        "extra margin 1.50 GiB", goal, reserve/gib)
        count = min(count, (ceiling - used - reserve) // size)
        if count <= max(0, (cuda_free - reserve) // size):
            return []
    except Exception:
        return []

    guard, extra = [], []
    with torch.cuda.device(device):
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        try:
            baseline = torch.cuda.device_memory_used(device)
            if not 0 < baseline < ceiling:
                return []
            committed = 0
            def acquire(n):
                nonlocal committed
                if baseline + committed + n > ceiling:
                    return None
                buf = torch.empty(n, dtype=torch.uint8, device=device)
                buf.zero_()
                torch.cuda.synchronize(device)
                actual = torch.cuda.device_memory_used(device)
                # Refuse allocations if board residency does not track writes.
                if actual > ceiling or actual - baseline + min(size // 2, gib // 4) < committed + n:
                    return None
                committed += n
                return buf
            while committed < reserve:
                block = acquire(min(gib // 2, reserve - committed))
                if block is None:
                    return []
                guard.append(block)
                del block
            for _ in range(count):
                block = acquire(size)
                if block is None:
                    break
                extra.append(block)
                del block
        except torch.cuda.OutOfMemoryError:
            logger.warning("[L3] CUDA probe stopped at %d additional slabs", len(extra))
        except Exception as exc:
            logger.warning("[L3] Device probe unavailable: %s", exc)
            extra.clear()
        finally:
            guard.clear()
            torch.cuda.empty_cache()
    logger.info("[L3] guarded probe %s: CUDA free %.2f GiB, board free %.2f GiB, "
                "reserve %.2f GiB, verified extra blocks %d",
                tier, cuda_free/gib, (total-used)/gib, reserve/gib, len(extra))
    return extra


def _chunk_h3_mlp(mlp, tokens):
    """Override only the private ring shell. Never touch the shared model class."""
    if not tokens or "forward" in vars(mlp):
        return False
    original = mlp.forward

    def chunked(x):
        if x.ndim != 2 or x.shape[0] <= tokens or torch.is_grad_enabled():
            return original(x)
        # MiniMax MLP preserves token order and has no cross-token reduction.
        first = original(x[:tokens])
        result = first.new_empty((x.shape[0], *first.shape[1:]))
        result[:tokens].copy_(first)
        del first
        for i in range(tokens, x.shape[0], tokens):
            result[i:i+tokens].copy_(original(x[i:i+tokens]))
        return result

    mlp.forward = chunked
    return True


def _stream_slot_count(target_resident: int) -> int:
    """``min(2, streamed)`` ring slots for a target resident count."""
    return 2  # conservative: reservation path only runs with a ring


def _allocate_arena(device, slab_bytes, layers, target, reserve, slots=2):
    """Acquire real slabs before binding templates. Only L1 slabs are optional."""
    minimum = min(slots, layers)
    slabs = [torch.empty(slab_bytes, dtype=torch.uint8, device=device) for _ in range(minimum)]
    for _ in range(min(layers, target + minimum) - minimum):
        if reserve is not None:
            free = torch.cuda.mem_get_info(device)[0]
            unused = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
            if free + unused < reserve + slab_bytes:
                break
        try:
            slabs.append(torch.empty(slab_bytes, dtype=torch.uint8, device=device))
        except torch.cuda.OutOfMemoryError:
            if reserve is None:
                raise
            logger.warning("[L3] CUDA OOM acquiring optional L1 slab, keeping streaming slots")
            break
    if reserve is not None and len(slabs) > minimum:
        # Async pools and driver accounting can advance in larger increments
        # than a slab. Verify the real remainder before binding any views.
        with torch.cuda.device(device):
            # Force backing storage to be committed on WDDM before measuring.
            for slab in slabs:
                slab.zero_()
            del slab
            torch.cuda.synchronize(device)
            while len(slabs) > minimum:
                remaining = torch.cuda.mem_get_info(device)[0]
                if remaining >= reserve:
                    break
                torch.cuda.empty_cache()
                deficit = reserve - torch.cuda.mem_get_info(device)[0]
                if deficit <= 0:
                    break
                remove = min(len(slabs) - minimum, (deficit + slab_bytes - 1) // slab_bytes)
                del slabs[-remove:]
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
    actual = target if len(slabs) == layers else len(slabs) - minimum
    if actual < target:
        logger.warning("[L3] L1 allocation reduced from %d to %d blocks", target, actual)
    return actual, slabs


def _compute_interleaved_resident_indices(n_layers: int, num_resident: int) -> set[int]:
    """Select `num_resident` evenly interleaved block indices across [0, n_layers).

    Interleaving beats contiguous prefix caching because each GPU-resident block
    sits between streamed blocks, giving the DMA stream an extra compute window
    to hide PCIe transfers and jitter.
    """
    num_resident = max(0, min(num_resident, n_layers))
    if num_resident == 0:
        return set()
    if num_resident >= n_layers:
        return set(range(n_layers))
    # Leave block 0 streamed unless nearly everything fits so slot 0 priming stays uniform
    step = n_layers / num_resident
    indices: set[int] = set()
    for k in range(num_resident):
        idx = int(round((k + 0.5) * step)) % n_layers
        while idx in indices:
            idx = (idx + 1) % n_layers
        indices.add(idx)
    return indices


def _build_entry(name: str, raw: torch.Tensor, is_param: bool, offset: int) -> Optional[tuple[_SlabEntry, int]]:
    if type(raw) is torch.Tensor:
        offset = (offset + 255) & ~255
        nbytes = raw.numel() * raw.element_size()
        return _SlabEntry(name, raw.shape, raw.dtype, offset, nbytes, is_param, quant=None), offset + nbytes

    if _is_quantized_tensor(raw):
        qdata = raw._qdata
        offset = (offset + 255) & ~255
        q_nbytes = qdata.numel() * qdata.element_size()
        q_off = offset
        offset += q_nbytes

        scalar_fields: list[tuple[str, Any]] = []
        tensor_fields: list[_QuantParamField] = []
        params = raw._params
        for f in dataclasses.fields(params):
            val = getattr(params, f.name)
            if isinstance(val, torch.Tensor):
                if type(val) is not torch.Tensor:
                    return None
                offset = (offset + 255) & ~255
                f_nbytes = val.numel() * val.element_size()
                tensor_fields.append(_QuantParamField(f.name, val.shape, val.dtype, offset, f_nbytes))
                offset += f_nbytes
            else:
                scalar_fields.append((f.name, val))

        qmeta = _QuantMeta(
            qt_cls=type(raw),
            layout_cls=raw._layout_cls,
            params_cls=type(params),
            scalar_fields=tuple(scalar_fields),
            tensor_fields=tuple(tensor_fields),
        )
        return _SlabEntry(name, qdata.shape, qdata.dtype, q_off, q_nbytes, is_param, quant=qmeta), offset

    return None


def _matches_entry(raw: torch.Tensor, e: _SlabEntry) -> bool:
    if e.quant is None:
        return type(raw) is torch.Tensor and raw.shape == e.shape and raw.dtype == e.dtype
    if not _is_quantized_tensor(raw):
        return False
    q = e.quant
    if type(raw) is not q.qt_cls or raw._layout_cls != q.layout_cls or type(raw._params) is not q.params_cls:
        return False
    if raw._qdata.shape != e.shape or raw._qdata.dtype != e.dtype:
        return False
    params = raw._params
    for k, expected_v in q.scalar_fields:
        if getattr(params, k, None) != expected_v:
            return False
    for tf in q.tensor_fields:
        v = getattr(params, tf.field_name, None)
        if type(v) is not torch.Tensor or v.shape != tf.shape or v.dtype != tf.dtype:
            return False
    return True


def inspect_homogeneous_module_list(
    blocks: nn.ModuleList,
    min_blocks: int = 4,
    min_total_bytes: int = 128 * 1024 * 1024,
) -> Optional[tuple[list[_SlabEntry], int, int]]:
    """Inspect whether `blocks` is a homogeneous DiT ModuleList suitable for slab streaming.

    Returns `(entries, slab_bytes, total_bytes)` if compatible, else `None`.
    Supports BOTH plain `torch.Tensor` weights (BF16/FP16/FP32) AND ComfyUI
    `QuantizedTensor` weights (int8_convrot, fp8, mxfp8, nvfp4, w4a8, w4a4_convrot)
    whose underlying `_qdata` and scale/metadata tensors match across blocks `0..N-1`.
    """
    n = len(blocks)
    if n < min_blocks:
        return None

    entries: list[_SlabEntry] = []
    offset = 0
    for name, p in blocks[0].named_parameters():
        built = _build_entry(name, p.data, True, offset)
        if built is None:
            return None
        entry, offset = built
        entries.append(entry)
    for name, b in blocks[0].named_buffers():
        if b is None:
            continue
        built = _build_entry(name, b, False, offset)
        if built is None:
            return None
        entry, offset = built
        entries.append(entry)

    if not entries:
        return None

    # Pad total slab size to OS 4 KB page boundary for clean page-locked DMA transfers
    slab_bytes = (offset + 4095) & ~4095
    total_bytes = slab_bytes * n
    if total_bytes < min_total_bytes:
        return None

    # Verify structural homogeneity across all N blocks
    expected_n_params = sum(1 for e in entries if e.is_param)
    for i in range(1, n):
        blk = blocks[i]
        p_map = dict(blk.named_parameters())
        b_map = dict(blk.named_buffers())
        if len(p_map) != expected_n_params:
            return None
        for e in entries:
            src = p_map.get(e.name) if e.is_param else b_map.get(e.name)
            if src is None:
                return None
            raw = src.data if e.is_param else src
            if not _matches_entry(raw, e):
                return None

    return entries, slab_bytes, total_bytes


class _RingBlockCallable:
    """Lazy proxy yielded by `StrataRingModuleList.__iter__` / `__getitem__`.

    Deferring DMA scheduling until `__call__` guarantees that inspection patterns
    such as `list(self.blocks)` (used by ComfyUI's `make_prefetch_queue` in MiniMax H3
    and LTX-2) or slicing `self.blocks[:k]` trigger ZERO premature transfers or step
    increments. Exposes empty `.modules()` / `.parameters()` iterators so host prefetch
    walkers safely treat StrataRing-managed blocks as a no-op.
    """

    __slots__ = ("_ring", "_idx")

    def __init__(self, ring: "StrataRingModuleList", idx: int):
        self._ring = ring
        self._idx = idx

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._ring._exec_block(self._idx, args, kwargs)

    def modules(self) -> Iterator[nn.Module]:
        return iter(())

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]:
        return iter(())

    def named_parameters(self, prefix: str = "", recurse: bool = True) -> Iterator[tuple[str, nn.Parameter]]:
        return iter(())

    def __getattr__(self, name: str) -> Any:
        ring = object.__getattribute__(self, "_ring")
        idx = object.__getattribute__(self, "_idx")
        # During active block execution (e.g. ComfyUI Model Sparse Attention / VSA calling
        # `block.attn`), always resolve to the live GPU slot (slot 0, slot 1, or resident)!
        if ring._active_idx == idx and ring._active_blk is not None:
            return getattr(ring._active_blk, name)
        res_blk = ring._resident_blocks.get(idx)
        if res_blk is not None:
            return getattr(res_blk, name)
        return getattr(ring._slot_templates[0], name)


class StrataRingModuleList(nn.Module):
    """Drop-in replacement for a DiT's homogeneous `nn.ModuleList`.

    All GPU slabs, pinned host slabs, and template block shells are intentionally
    kept outside PyTorch's `_modules` / `_parameters` / `_buffers` registries so
    host frameworks (like ComfyUI's ModelPatcher) manage small head/tail layers
    normally while leaving the streaming ring completely untouched.
    """

    def __init__(
        self,
        orig_blocks: nn.ModuleList,
        device: str | torch.device = "cuda",
        enable_timing: bool = True,
        host_slabs: Optional[Any] = None,
        n_buffers: int = 4,
        precomputed_spec: Optional[Any] = None,
    ):
        super().__init__()
        # Disk-backed path packs (and frees) the weights before super().__init__,
        # so re-inspecting `orig_blocks` would see emptied 0-byte tensors. Use
        # the spec captured before packing instead.
        if precomputed_spec is not None:
            entries, slab_bytes, total_bytes = precomputed_spec
        else:
            spec = inspect_homogeneous_module_list(orig_blocks, min_blocks=2, min_total_bytes=0)
            if spec is None:
                raise TypeError("orig_blocks is not a homogeneous ModuleList")
            entries, slab_bytes, total_bytes = spec

        self._n_layers: int = len(orig_blocks)
        self._device: torch.device = torch.device(device)
        self._enable_timing: bool = enable_timing
        self._entries: list[_SlabEntry] = entries
        self._entry_by_name: dict[str, _SlabEntry] = {e.name: e for e in entries}
        self.slab_bytes: int = slab_bytes
        self.total_bytes: int = total_bytes
        self.total_gb: float = total_bytes / 1e9
        self.has_quantized_weights: bool = any(e.quant is not None for e in entries)

        # 1. Pack all N blocks into immutable 256-byte-aligned pinned host slabs,
        #    releasing each original unpinned block IMMEDIATELY after copying so
        #    peak host RAM stays ~1.0x model size instead of spiking to 2.0x!
        import copy as _copy

        # Windows has no libc.so.6 / malloc_trim. Skip the Linux-only heap trim
        # cleanly instead of attempting a CDLL load that always fails on Win32.
        _libc_trim = None
        if sys.platform.startswith("linux"):
            try:
                import ctypes as _ctypes

                _libc = _ctypes.CDLL("libc.so.6")
                if hasattr(_libc, "malloc_trim"):
                    _libc_trim = _libc.malloc_trim
            except Exception:
                pass

        t0 = time.perf_counter()
        pin_host = True
        self._host_slabs: list[torch.Tensor] = []
        self._slot_templates: list[nn.Module] = []
        self._host_slabs_compact = False

        if host_slabs is not None:
            # Disk-backed host: weights were already packed to disk and the
            # original block weights freed by pack_blocks_to_disk(). Keep the
            # first 2 blocks as empty GPU slot shells and use the injected
            # list-like store as the slab source; all downstream GPU-ring,
            # prefetch and LoRA-patch logic is identical.
            self._host_slabs = host_slabs
            self._slot_templates.append(orig_blocks[0])
            self._slot_templates.append(orig_blocks[1])
            # The compact packer preserves source weights while building and
            # verifying the disk cache. Now that the store owns their contents,
            # turn the execution templates into genuine empty shells BEFORE
            # deepcopying the blueprint. This also handles shared block objects.
            for tmpl in self._slot_templates:
                for e in self._entries:
                    parent, leaf = _get_parent_and_leaf(tmpl, e.name)
                    empty = torch.empty(0, dtype=e.dtype)
                    if e.is_param:
                        setattr(parent, leaf, nn.Parameter(empty, requires_grad=False))
                    else:
                        parent._buffers[leaf] = empty
            for i in range(2, self._n_layers):
                orig_blocks[i] = nn.Identity()
            # The GPU execution slot and every `_SlabEntry` offset keep the
            # BF16 slab geometry from the spec.  A c∞ba-compressed store is
            # shorter than that slab; its compact length only describes the
            # H2D source (worker.source_bytes), never the decode destination.
            host_slab_bytes = int(getattr(host_slabs, "slab_bytes", 0) or 0)
            if host_slab_bytes and host_slab_bytes > self.slab_bytes:
                self.slab_bytes = host_slab_bytes
                self.total_bytes = host_slab_bytes * self._n_layers
                self.total_gb = self.total_bytes / 1e9
            self.pack_s = float(getattr(host_slabs, "pack_s", time.perf_counter() - t0))
            self.is_pinned_dma = bool(getattr(host_slabs, "pinned", False))
            self.is_page_aligned = True

        for i in range(self._n_layers):
            if host_slabs is not None:
                break
            blk = orig_blocks[i]
            p_map = dict(blk.named_parameters())
            b_map = dict(blk.named_buffers())
            slab = None
            if pin_host:
                try:
                    # On Windows cudaHostAlloc page-lock can fail when the
                    # model is large relative to RAM / locked-page quota.
                    slab = torch.empty(self.slab_bytes, dtype=torch.uint8, pin_memory=True)
                except (RuntimeError, OSError) as exc:
                    # Earlier blocks are already packed and their original
                    # weights freed, so raising here would leave the model
                    # gutted. Keep going in pageable RAM: H2D copies no longer
                    # overlap compute, but sampling and outputs stay correct.
                    pin_host = False
                    logger.warning(
                        "[L3] Pinned host allocation failed at block %d/%d (%s); "
                        "falling back to pageable RAM for the remaining slabs. "
                        "DMA/compute overlap is disabled for this ring.",
                        i,
                        self._n_layers,
                        exc,
                    )
            if slab is None:
                slab = torch.empty(self.slab_bytes, dtype=torch.uint8)
            for e in self._entries:
                src = p_map[e.name].data if e.is_param else b_map[e.name]
                _pack_entry_into_slab(slab, src, e)
                del src
                # Free original CPU weight immediately to keep host RAM strictly ~1x
                parent, leaf = _get_parent_and_leaf(blk, e.name)
                empty = torch.empty(0, dtype=e.dtype)
                if e.is_param:
                    setattr(parent, leaf, nn.Parameter(empty, requires_grad=False))
                else:
                    parent._buffers[leaf] = empty
            self._host_slabs.append(slab)
            if i < 2:
                self._slot_templates.append(blk)
            else:
                orig_blocks[i] = nn.Identity()
            p_map.clear()
            b_map.clear()
            if self.slab_bytes >= 64 * 1024 * 1024 or (i & 3) == 3:
                gc.collect()
                if _libc_trim is not None:
                    _libc_trim(0)
        if host_slabs is None:
            self.pack_s: float = time.perf_counter() - t0
            self.is_pinned_dma: bool = bool(self._host_slabs) and all(s.is_pinned() for s in self._host_slabs)
            self.is_page_aligned: bool = bool(self._host_slabs and (self._host_slabs[0].data_ptr() % 4096 == 0))
        if _libc_trim is not None:
            _libc_trim(0)

        # 2. Strip any ComfyUI DynamicVRAM (comfy-aimdo) C-pointer handles (_v, _pin_state,
        #    _pins, _prefetch, _comfy_graph, etc.) from template shells BEFORE deepcopy so
        #    ModelVBAR/HostBuffer C pointers are NEVER duplicated and double-freed in tcache!
        #    Also enable `comfy_cast_weights = True` so mixed-precision layers (e.g. FP32 t_emb
        #    into BF16/FP16 adaln_proj under DynamicVRAM) auto-cast cleanly.
        _AIMDO_TRANSIENT_ATTRS = (
            "_v",
            "_v_block",
            "_v_block_faulted",
            "_pin_state",
            "_pins",
            "_prefetch",
            "_comfy_graph",
            "weight_lowvram_function",
            "bias_lowvram_function",
        )
        for tmpl in self._slot_templates:
            for sub in tmpl.modules():
                for a in _AIMDO_TRANSIENT_ATTRS:
                    if hasattr(sub, a):
                        try:
                            delattr(sub, a)
                        except Exception:
                            pass
                if hasattr(sub, "comfy_cast_weights"):
                    sub.comfy_cast_weights = True

        # Keep a clean 0-byte blueprint shell OUTSIDE PyTorch's `_modules` registry (via
        # `object.__setattr__`) so host frameworks like ComfyUI DynamicVRAM/aimdo NEVER walk
        # into it or attach `_v` / `_pin_state` HostBuffer C pointers that deepcopy would duplicate!
        object.__setattr__(self, "_blueprint_shell", _copy.deepcopy(self._slot_templates[0]))

        # Detach empty original shells from orig_blocks
        for i in range(self._n_layers - 1, -1, -1):
            del orig_blocks[i]
        gc.collect()

        # 3. GPU arena state (allocated lazily by `ensure_gpu_ready()`)
        self._gpu_ready: bool = False
        self._slot_limit = 2
        self._mlp_tokens = 0
        self._chunked_mlps = []
        self._dev_slabs: list[torch.Tensor] = []
        self._resident_indices: set[int] = set()
        self._resident_slabs: dict[int, torch.Tensor] = {}
        self._resident_blocks: dict[int, nn.Module] = {}
        self._stream_order: list[int] = list(range(self._n_layers))
        self._stream_pos: dict[int, int] = {i: i for i in range(self._n_layers)}

        # Dedicated DMA stream + ping-pong CUDA events
        self._dma_stream: Optional[torch.cuda.Stream] = None
        self._dma_done: list[torch.cuda.Event] = []
        self._comp_done: list[torch.cuda.Event] = []
        self._slot_loaded_idx: list[int] = [-1, -1]
        self._slot_patched: list[bool] = [False, False]
        self._start_slot: int = 0
        self._initialized_events: bool = False

        # c∞ba decode path: when compressed weights were registered for this
        # ring, the DMA stream decodes a compact host slab into the execution
        # slot instead of copying the full BF16 slab.  ``_slot_hexplain`` marks
        # slots whose content came from the compressed (decode) path.
        self._cinfba_worker: Optional[Any] = None
        # Per-layer c∞ba container metadata (offsets/lengths vary per
        # layer because escape tables differ) and ids used for that lookup.
        self._cinfba_block_meta: Optional[list[dict[str, Any]]] = None
        # Layers whose host slab currently carries baked-in weight patches.
        self._cinfba_parts: tuple[int, int] = (0, 0)
        self._slot_hexplain: list[bool] = [False, False]

        # Active per-block GPU patch hooks: layer_idx -> list[(entry, patch_fn)]
        # Plain tensors mutate transient GPU slab view in-place; QuantizedTensor entries
        # attach transiently via ComfyUI's `weight_function` / `bias_function` hooks.
        self._active_patch_fingerprint: Any = None
        self._layer_patch_fns: dict[int, list[tuple[_SlabEntry, Callable[[torch.Tensor], None]]]] = {}
        self._quant_layer_patch_fns: dict[int, list[tuple[_SlabEntry, Callable[[torch.Tensor], torch.Tensor]]]] = {}
        self._resident_patched_fingerprint: Any = None

        # Runtime execution / interrupt / telemetry state
        self._active_idx: int = -1
        self._active_blk: Optional[nn.Module] = None
        self._check_interrupt: Optional[Callable[[], None]] = None
        self._step_count: int = 0
        self._l3_status_callback = None
        self._comp_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._dma_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

        # Stable per-block lazy proxies (zero DMA on list(self.blocks) / indexing)
        self._proxies: list[_RingBlockCallable] = [
            _RingBlockCallable(self, i) for i in range(self._n_layers)
        ]

    def __len__(self) -> int:
        return self._n_layers

    def _save_to_state_dict(
        self,
        destination: dict[str, torch.Tensor],
        prefix: str,
        keep_vars: bool,
    ) -> None:
        """Expose zero-copy CPU views into immutable host slabs for `state_dict()` callers.

        This allows ComfyUI's `model_lora_keys_unet()` and `ModelPatcher.add_patches()` to
        discover and attach LoRAs to cached models even AFTER StrataRing has already packed
        the transformer blocks, while `named_parameters()` / `_load_list()` remain empty so
        ComfyUI never tries to move the 20+ GB blocks to GPU.
        """
        cache = getattr(self._host_slabs, "cache_views", None)
        if cache is not None:
            # LoRA discovery usually needs only keys. Mapping all slabs here would
            # charge Windows commit for the entire model even without writes.
            for i in range(len(self._host_slabs)):
                for e in self._entries:
                    destination[f"{prefix}{i}.{e.name}"] = _state_dict_entry_view(
                        self, None, e, i, cache=cache)
            return
        for i, slab in enumerate(self._host_slabs):
            p_idx = f"{prefix}{i}."
            for e in self._entries:
                destination[p_idx + e.name] = _state_dict_entry_view(self, slab, e, i)

    @property
    def num_resident_blocks(self) -> int:
        return len(self._resident_indices)

    @property
    def compressed_path(self) -> bool:
        """True when the ring decodes compact c∞ba slabs on the DMA stream."""
        return self._cinfba_worker is not None

    def _worker_landing_bytes(self) -> int:
        """Bytes the worker's own landing buffer actually occupies.

        ``prepare()`` sizes it to ``max(source_layout, slab_bytes)``, i.e. at
        least one BF16 slab -- it does NOT shrink to ``source_bytes``.
        """
        worker = self._cinfba_worker
        if worker is None:
            return 0
        return max(int(worker.source_layout()[1]), int(worker._slab_bytes))

    def _ring_landing_bytes(self) -> int:
        """Bytes of one per-execution-slot landing buffer."""
        worker = self._cinfba_worker
        if worker is None:
            return 0
        need = int(self._cinfba_landing_bytes(worker))
        # ``source_layout()[1]``/``_slab_bytes`` describe the compact containers;
        # the per-slot landing only has to hold those containers.
        return int(need)

    def _worker_owned_bytes(self) -> int:
        """Bytes the worker itself holds on the GPU, straight from the tensors.

        ``prepare()`` allocates both ``_landing`` and ``_dest``; they stay
        alive until ``release_gpu()`` drops them (or the worker is replaced),
        so the estimator must count what is actually present rather than infer
        it from the slot count.  ``_dest`` (and a worker-held ``_landing``)
        can alias tensors the ring already counts (an execution-slot slab,
        a resident slab or one of this ring's slot landings), so aliased
        buffers are counted once, not twice.

        Aliasing is decided on the underlying storage, not on the tensor
        object: a view keeps a different ``data_ptr`` but shares the
        storage (and casting/reshaping keeps the same storage).  Buffers
        are de-duplicated by their storage's address range.
        """
        worker = self._cinfba_worker
        if worker is None:
            return 0
        ring_ranges = self._ring_storage_ranges()
        seen = set()
        total = 0
        for attr in ("_landing", "_dest"):
            buf = getattr(worker, attr, None)
            if not isinstance(buf, torch.Tensor) or buf.device.type != "cuda":
                continue
            rng = self._storage_range(buf)
            if rng is None:
                continue
            if any(self._ranges_overlap(rng, r) for r in ring_ranges):
                # Aliases a buffer the ring already counts: count it once.
                continue
            if rng in seen:
                continue
            seen.add(rng)
            total += int(rng[1])
        return total

    @staticmethod
    def _storage_range(t: torch.Tensor):
        """``(storage_ptr, storage_nbytes)`` of a tensor, or None if unknown.

        ``untyped_storage().data_ptr()`` is the base of the underlying
        allocation (what ``cudaMemory`` sees); fall back to the tensor's own
        pointer range when a fake/test tensor has no real storage.
        """
        try:
            storage = t.untyped_storage()
            base = int(storage.data_ptr())
            nbytes = int(storage.nbytes())
            if base and nbytes:
                return (base, nbytes)
        except Exception:
            pass
        try:
            base = int(t.data_ptr())
            if base:
                return (base, int(t.numel()) * int(t.element_size()))
        except Exception:
            pass
        return None

    def _ring_storage_ranges(self) -> list[tuple[int, int]]:
        """Storage ranges of every GPU buffer the ring already counts."""
        candidates = list(getattr(self, "_dev_slabs", []) or [])
        candidates += list((getattr(self, "_resident_slabs", {}) or {}).values())
        candidates += [
            t for t in (getattr(self, "_slot_landings", None) or []) if t is not None
        ]
        ranges = []
        for t in candidates:
            if not isinstance(t, torch.Tensor) or t.numel() == 0:
                continue
            if t.device.type != "cuda":
                continue
            rng = self._storage_range(t)
            if rng is not None:
                ranges.append(rng)
        return ranges

    @staticmethod
    def _ranges_overlap(a, b) -> bool:
        a0, a1 = int(a[0]), int(a[0]) + int(a[1])
        b0, b1 = int(b[0]), int(b[0]) + int(b[1])
        return a0 < b1 and b0 < a1

    def _landing_target_bytes(self, n_slots: int) -> int:
        """Steady-state c∞ba GPU buffers for a target ring layout.

        Unique ownership (never double-counted):
          * ring slot landings: ``n_slots * ring_landing``;
          * the worker's own GPU buffers (``_landing`` + ``_dest``), which
            stay allocated while the worker is alive.
        """
        worker = self._cinfba_worker
        if worker is None:
            return 0
        ring_landing = self._ring_landing_bytes()
        total = max(0, int(n_slots)) * ring_landing + self._worker_owned_bytes()
        return int(total)

    def _landing_init_peak_bytes(self, n_slots: int) -> int:
        """Extra transient bytes held while populating resident slabs.

        ``_populate_resident_slab`` allocates a temporary landing and frees
        it before returning, so this is a PEAK, not steady-state occupancy.
        It is zero when there is no resident work to populate.
        """
        worker = self._cinfba_worker
        if worker is None:
            return 0
        if n_slots > 0:
            # Resident initialization borrows the first existing slot landing
            # on the same serial DMA stream; it allocates no extra storage.
            return 0
        if not self._resident_slabs and not self._resident_indices and n_slots > 0:
            return 0
        # At init the resident count is not bound yet; only charge when a
        # resident block will actually be populated.
        return int(self._ring_landing_bytes())

    def _landing_reserve_bytes(self, n_slots: int) -> int:
        """Target-config transient bytes (kept for budget callers)."""
        return self._landing_target_bytes(n_slots)

    @property
    def active_vram_bytes(self) -> int:
        """Steady-state GPU bytes currently held (no transient peaks)."""
        operator = getattr(self, "_operator_executor", None)
        if operator is not None:
            return operator.active_bytes()
        slots = len(self._dev_slabs) if self._gpu_ready else 0
        # Worker-owned GPU buffers (``_landing``/``_dest``) are allocated by
        # ``prepare()`` before the arena exists and outlive ``release_gpu()``
        # only if the worker does; count the ones actually present.
        return int(
            (slots + len(self._resident_slabs)) * self.slab_bytes
            + max(0, slots) * self._ring_landing_bytes()
            + self._worker_owned_bytes()
        )

    def init_vram_peak_bytes(self) -> int:
        """Transient GPU bytes on top of ``active_vram_bytes`` at init."""
        if getattr(self, "_operator_executor", None) is not None:
            return 0
        if not self._gpu_ready:
            return 0
        slots = len(self._dev_slabs)
        if not self._resident_slabs:
            return 0
        return self._landing_init_peak_bytes(slots)

    def estimate_vram_bytes(self, num_resident: int = 0) -> int:
        """Target-config bytes (slabs + steady-state landing), no init peak."""
        operator = getattr(self, "_operator_executor", None)
        if operator is not None:
            return operator.cost(max(0, min(num_resident, self._n_layers)))
        num_resident = max(0, min(num_resident, self._n_layers))
        n_streamed = self._n_layers - num_resident
        n_ring_slots = min(2, n_streamed)
        return int(
            (n_ring_slots + num_resident) * self.slab_bytes
            + self._landing_target_bytes(n_ring_slots)
        )

    def _clone_shell_for_slab(self, slab: torch.Tensor) -> nn.Module:
        import copy

        # Deep-copy 0-byte blueprint shell (zero GPU memory allocation), then bind slab views
        shell = copy.deepcopy(self._blueprint_shell)
        for e in self._entries:
            view = _materialize_entry_view(slab, e)
            _set_nested_tensor(shell, e.name, view, is_param=e.is_param)
        return shell

    def _bind_template(self, slot: int, slab: torch.Tensor) -> None:
        blk = self._slot_templates[slot]
        for e in self._entries:
            view = _materialize_entry_view(slab, e)
            _set_nested_tensor(blk, e.name, view, is_param=e.is_param)

    def ensure_gpu_ready(
        self,
        device: Optional[str | torch.device] = None,
        cache_vram_gb: float = 0.0,
        vram_headroom_gb: float = 2.5,
        enable_timing: Optional[bool] = None,
        force_resident_blocks: Optional[int] = None,
        free_bytes_override: Optional[int] = None,
        launch_reserve_bytes: int = 0,
    ) -> int:
        """Allocate the 2-slot GPU ring arena and optional interleaved resident slabs.

        Args:
            device: Target CUDA device (defaults to init device).
            cache_vram_gb:
                `0.0`  -> pure 2-slot streaming (minimum VRAM).
                `> 0`  -> pin up to `floor(cache_vram_gb / slab_gb)` interleaved blocks in VRAM.
                `< 0`  -> auto-hybrid: use spare free VRAM above `2 * slab + vram_headroom_gb`.
            vram_headroom_gb: VRAM reserved for activations, attention, and VAE in auto mode.
            enable_timing: Optional override for CUDA event profiling.
        force_resident_blocks: If set, use exactly this many resident blocks
            (from the unified tier allocator) and skip the local auto-hybrid
            calculation. Still capped by available VRAM for safety.
        free_bytes_override: Caller-supplied usable VRAM in bytes. When given,
            the unified allocator's measurement口径 is reused for the hard cap
            instead of raw torch.cuda.mem_get_info(), which does not see
            reclaimable aimdo VBAR space.

        Returns:
            Number of GPU-resident blocks allocated.
        """
        operator = getattr(self, "_operator_executor", None)
        if operator is not None:
            return operator.ensure(device, cache_vram_gb, vram_headroom_gb,
                                   enable_timing, force_resident_blocks,
                                   free_bytes_override, launch_reserve_bytes)
        if device is not None:
            new_dev = torch.device(device)
            if new_dev != self._device and self._gpu_ready:
                self.release_gpu()
            self._device = new_dev
        if enable_timing is not None:
            self._enable_timing = enable_timing

        slots = getattr(self, "_slot_limit", 2)
        # Transient VRAM that cannot be accounted as slabs: c∞ba per-slot
        # landing buffers, the worker's own landing/destination when it has
        # no ring, and the temporary landing used while populating a resident
        # block.  It is reserved on top of the slot slabs everywhere below.
        # Worker-less callers (and test doubles) have no c∞ba accounting.
        landing_fn = getattr(self, "_landing_target_bytes", None)
        landing_reserve = (
            int(landing_fn(slots))
            + max(0, int(launch_reserve_bytes))
            if landing_fn is not None
            else max(0, int(launch_reserve_bytes))
        )
        init_peak = 0
        # Determine target resident block count
        target_resident = 0
        if cache_vram_gb < 0.0:
            # Auto-hybrid: inspect free VRAM on target device (including PyTorch's unused cached reserve)
            free_bytes, _ = torch.cuda.mem_get_info(self._device)
            cached_unused = max(
                0,
                torch.cuda.memory_reserved(self._device) - torch.cuda.memory_allocated(self._device),
            )
            effective_free = free_bytes + cached_unused + self.active_vram_bytes
            base_needed = (
                slots * self.slab_bytes
                + landing_reserve
                + int(vram_headroom_gb * (1024 ** 3))
            )
            spare = max(0, effective_free - base_needed)
            target_resident = min(self._n_layers, int(spare // self.slab_bytes))
            # If all blocks except 1 fit, check whether all N fit (saves a ring slot!)
            if target_resident == self._n_layers - 1:
                if effective_free >= self._n_layers * self.slab_bytes + int(vram_headroom_gb * (1024 ** 3)):
                    target_resident = self._n_layers
        elif cache_vram_gb > 0.0:
            budget_bytes = int(cache_vram_gb * (1024 ** 3))
            # Safety cap against actual free VRAM so manual_gb never OOMs
            free_bytes, _ = torch.cuda.mem_get_info(self._device)
            cached_unused = max(
                0,
                torch.cuda.memory_reserved(self._device) - torch.cuda.memory_allocated(self._device),
            )
            effective_free = free_bytes + cached_unused + self.active_vram_bytes
            safety_headroom = int(max(1.5, min(vram_headroom_gb, 2.0)) * (1024 ** 3))
            max_safe_spare = max(0, effective_free - (
                slots * self.slab_bytes + landing_reserve + safety_headroom))
            safe_budget = min(budget_bytes, max_safe_spare)
            target_resident = min(self._n_layers, int(safe_budget // self.slab_bytes))

        # Unified tier allocator overrides the local heuristic. Still apply a
        # hard VRAM safety cap so a stale plan can never OOM the sampling stage.
        if force_resident_blocks is not None:
            requested = max(0, min(self._n_layers, int(force_resident_blocks)))
            free_bytes, _ = torch.cuda.mem_get_info(self._device)
            cached_unused = max(
                0,
                torch.cuda.memory_reserved(self._device) - torch.cuda.memory_allocated(self._device),
            )
            raw_effective = free_bytes + cached_unused + self.active_vram_bytes
            if free_bytes_override is not None:
                # The planner's figure may include reclaimable aimdo VBAR. L3
                # allocates with plain torch.empty, which does not trigger a
                # VBAR pageout, so never let the plan exceed what torch can
                # actually see right now.
                effective_free = min(max(0, int(free_bytes_override)) + self.active_vram_bytes,
                                     raw_effective)
            else:
                effective_free = raw_effective
            # Account for the active staging layout as well as compute headroom.
            hard_cap = max(
                0,
                int((effective_free - slots * self.slab_bytes - landing_reserve
                     - int(vram_headroom_gb * (1024 ** 3)))
                    // self.slab_bytes),
            )
            target_resident = min(requested, self._n_layers, hard_cap)
            if target_resident < requested:
                logger.warning(
                    "[L3] L1 plan of %d resident blocks trimmed to %d by VRAM safety cap.",
                    requested, target_resident,
                )

        # Fast path: already allocated with identical resident count and the
        # same init-peak accounting (transient landing only when resident).
        if (
            self._gpu_ready
            and len(self._resident_indices) == target_resident
        ):
            return target_resident

        # Reconfigure cleanly if changing resident count
        if self._gpu_ready:
            release = getattr(self, "release_gpu", None)
            if release is not None:
                release()

        init_peak_fn = getattr(self, "_landing_init_peak_bytes", None)
        resident_peak = (
            init_peak_fn(_stream_slot_count(target_resident))
            if target_resident > 0 and init_peak_fn is not None else 0
        )
        reserve = (
            int(vram_headroom_gb * 2**30) + landing_reserve + resident_peak
            if force_resident_blocks is not None and free_bytes_override is not None
            else None
        )
        target_resident, arena = _allocate_arena(
            self._device, self.slab_bytes, self._n_layers, target_resident, reserve, slots)
        bind = getattr(self, "_bind_arena", None)
        if bind is None:
            return target_resident
        return bind(target_resident, arena)

    def grow_verified(self, limit, reserve, cuda_free, *, h3_auto=False, profile=None):
        """Retain existing GPU storage and bind only after the probe succeeds."""
        if getattr(self, "_operator_executor", None) is not None:
            return False
        # Keep the actual DMA arena layout, including the 12 GiB single slot.
        slots = profile.ring_slots if profile is not None else 2
        if not self._gpu_ready or len(self._dev_slabs) != slots:
            return False
        current = len(self._resident_indices)
        maximum = min(self._n_layers - slots, limit if limit > 0 else self._n_layers)
        store = getattr(self, "_tiered_store", None)
        cached = len(store._cache) if store is not None else 0
        # Keep the established 24-block H3 goal even when RAM cannot hold 26.
        # _probe_growth applies this goal only on physical 31-33 GiB boards.
        gap = 0
        if self._n_layers == 50 and (cached == 26 or (h3_auto and cached < 26)):
            gap = max(0, 24 - current)
        landing_fn = getattr(self, "_landing_target_bytes", None)
        peak_fn = getattr(self, "_landing_init_peak_bytes", None)
        landing_reserve = (
            int(landing_fn(slots)) + int(peak_fn(slots))
            if landing_fn is not None and peak_fn is not None
            else 0
        )
        if profile is not None:
            extra = _probe_growth(self._device, self.slab_bytes, maximum - current,
                                  reserve + landing_reserve, cuda_free,
                                  profile=profile)
        else:
            extra = _probe_growth(self._device, self.slab_bytes, maximum - current,
                                  reserve + landing_reserve, cuda_free, gap)
        if not extra:
            return False
        arena = list(self._dev_slabs) + list(self._resident_slabs.values()) + extra
        self.release_gpu()
        self._bind_arena(current + len(extra), arena)
        return True

    def _bind_arena(self, target_resident, arena):
        self._resident_indices = _compute_interleaved_resident_indices(self._n_layers, target_resident)
        self._stream_order = [i for i in range(self._n_layers) if i not in self._resident_indices]
        self._stream_pos = {idx: k for k, idx in enumerate(self._stream_order)}

        # Allocate ring slots (0 if all resident, 1 if 1 streamed, 2 otherwise)
        n_slots = min(self._slot_limit, len(self._stream_order))
        self._dev_slabs = arena[:n_slots]
        for slot in range(n_slots):
            self._bind_template(slot, self._dev_slabs[slot])

        # Allocate and populate interleaved resident GPU slabs
        self._dma_stream = torch.cuda.Stream(device=self._device)
        self._dma_done = [torch.cuda.Event() for _ in range(max(n_slots, 1))]
        self._h2d_done = [torch.cuda.Event() for _ in range(max(n_slots, 1))]
        self._comp_done = [torch.cuda.Event() for _ in range(max(n_slots, 1))]
        self._slot_loaded_idx = [-1] * max(n_slots, 1)
        self._slot_patched = [False] * max(n_slots, 1)
        self._slot_hexplain = [False] * max(n_slots, 1)
        self._slot_landings: list[Optional[torch.Tensor]] = []
        worker = self._cinfba_worker
        if worker is not None and n_slots > 0:
            # Each execution slot owns its landing buffer: a shared one would
            # let the next slot's H2D overwrite containers the previous slot's
            # decode kernel is still reading.  Size it for the widest
            # per-layer compact layout, not just the template's source_bytes.
            # With no streaming slots (all-resident) nothing ever decodes on a
            # slot, so allocate none; resident fills use a temporary landing.
            need = self._cinfba_landing_bytes(worker)
            self._slot_landings = [
                torch.empty(need, dtype=torch.uint8, device=self._device)
                for _ in range(n_slots)
            ]

        self._resident_slabs = {}
        self._resident_blocks = {}
        for idx, r_slab in zip(sorted(self._resident_indices), arena[n_slots:], strict=True):
            self._populate_resident_slab(r_slab, idx)
            self._resident_slabs[idx] = r_slab
            self._resident_blocks[idx] = self._clone_shell_for_slab(r_slab)

        # Layers whose compact host slab currently carries baked-in patches.
        # Kept per ring (not per slot) because a host slab can move between
        # slots; a restore re-reads the pristine source on demand.

        self._start_slot = 0
        self._initialized_events = False
        self._resident_patched_fingerprint = None
        self._gpu_ready = True

        if self._mlp_tokens:
            for shell in [*self._slot_templates[:n_slots], *self._resident_blocks.values()]:
                mlp = getattr(shell, "mlp", None)
                if (type(mlp).__module__ == "comfy.ldm.minimax.model" and type(mlp).__name__ == "MLP"
                        and _chunk_h3_mlp(mlp, self._mlp_tokens)):
                    self._chunked_mlps.append(mlp)
            logger.info("[L3] 12g H3: %d MLP shells, chunk limit %d tokens",
                        len(self._chunked_mlps), self._mlp_tokens)

        # Re-apply active patches to freshly allocated resident slabs if any
        if self._layer_patch_fns:
            self._sync_resident_patches()

        return len(self._resident_indices)

    def release_gpu(self) -> None:
        """Free all GPU VRAM slabs while keeping pinned host slabs warm in CPU RAM."""
        operator = getattr(self, "_operator_executor", None)
        if operator is not None:
            operator.release()
            return
        # Worker-owned GPU buffers can outlive an already-not-ready ring
        # (e.g. the worker was attached before ``ensure_gpu_ready``): drop
        # them even when there is no arena to tear down.
        if not self._gpu_ready:
            worker = self._cinfba_worker
            if worker is not None:
                if hasattr(worker, "release_gpu"):
                    worker.release_gpu()
                else:
                    worker._dest = None
                    worker._landing = None
                self._cinfba_worker_landing_freed = True
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return
        try:
            torch.cuda.synchronize(self._device)
        except Exception:
            pass
        for mlp in self._chunked_mlps:
            del mlp.forward
        self._chunked_mlps.clear()
        for blk in self._slot_templates:
            for e in self._entries:
                _set_nested_tensor(blk, e.name, torch.empty(0, dtype=e.dtype), is_param=e.is_param)
        self._dev_slabs = []
        self._slot_landings = []
        self._resident_slabs.clear()
        self._resident_blocks.clear()
        self._resident_indices.clear()
        self._dma_done = []
        self._comp_done = []
        self._dma_stream = None
        self._slot_loaded_idx = [-1, -1]
        self._slot_patched = [False, False]
        self._start_slot = 0
        self._initialized_events = False
        self._resident_patched_fingerprint = None
        self._h2d_done = []
        self._slot_hexplain = [False, False]
        self._slot_landings = []
        worker = self._cinfba_worker
        if worker is not None:
            # install_into keeps the last ring slab in worker._dest and
            # prepare() owns a landing buffer; both belong to the worker and
            # are dropped by its own release so release_gpu() really frees
            # the execution slot and the landing.
            if hasattr(worker, "release_gpu"):
                worker.release_gpu()
            else:
                worker._dest = None
                worker._landing = None
            self._cinfba_worker_landing_freed = True
        self._gpu_ready = False
        self._comp_events.clear()
        self._dma_events.clear()
        self._active_idx = -1
        self._active_blk = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def reset_stream_state(self) -> None:
        """Cleanly synchronize and reset ring event/slot state (safe recovery after mid-step interrupt)."""
        self._active_idx = -1
        self._active_blk = None
        if not self._gpu_ready:
            return
        try:
            torch.cuda.synchronize(self._device)
        except Exception:
            pass
        self._slot_loaded_idx = [-1] * max(len(self._dev_slabs), 1)
        self._slot_patched = [False] * max(len(self._dev_slabs), 1)
        self._slot_hexplain = [False] * max(len(self._dev_slabs), 1)
        self._start_slot = 0
        self._initialized_events = False

    def release_all(self) -> None:
        """Free both GPU VRAM slabs and pinned host slabs."""
        self.release_gpu()
        self._host_slabs = []
        self._layer_patch_fns.clear()
        self._quant_layer_patch_fns.clear()
        self._active_patch_fingerprint = None
        gc.collect()

    def set_layer_patches(
        self,
        fingerprint: Any,
        layer_patch_fns: dict[int, list[tuple[str, Callable[[torch.Tensor], None]]]],
    ) -> None:
        """Bind active per-layer GPU patch callables (e.g. LoRAs) without mutating base host slabs.

        Args:
            fingerprint: Hashable identity for the current patch configuration (e.g. `patches_uuid`).
            layer_patch_fns: Mapping `layer_idx -> [(param_name, fn(weight_view))]`.
        """
        if fingerprint == self._active_patch_fingerprint and self._resident_patched_fingerprint == fingerprint:
            return

        resolved: dict[int, list[tuple[_SlabEntry, Callable[[torch.Tensor], None]]]] = {}
        resolved_quant: dict[int, list[tuple[_SlabEntry, Callable[[torch.Tensor], torch.Tensor]]]] = {}
        for idx, items in layer_patch_fns.items():
            resolved_items: list[tuple[_SlabEntry, Callable[[torch.Tensor], None]]] = []
            resolved_q_items: list[tuple[_SlabEntry, Callable[[torch.Tensor], torch.Tensor]]] = []
            for param_name, fn in items:
                entry = self._entry_by_name.get(param_name)
                if entry is None:
                    continue
                if entry.quant is not None:
                    def _make_qwrap(inner_fn: Callable[[torch.Tensor], None]) -> Callable[[torch.Tensor], torch.Tensor]:
                        def _wrap(w: torch.Tensor) -> torch.Tensor:
                            inner_fn(w)
                            return w
                        return _wrap

                    resolved_q_items.append((entry, _make_qwrap(fn)))
                else:
                    resolved_items.append((entry, fn))
            if resolved_items:
                resolved[idx] = resolved_items
            if resolved_q_items:
                resolved_quant[idx] = resolved_q_items

        self._layer_patch_fns = resolved
        self._quant_layer_patch_fns = resolved_quant
        self._active_patch_fingerprint = fingerprint
        # Invalidate any already-prefetched streamed slot so it gets freshly patched
        self._slot_loaded_idx = [-1] * len(self._slot_loaded_idx)
        self._slot_patched = [False] * len(self._slot_patched)
        if self._gpu_ready:
            self._sync_resident_patches()

    def _convert_host_slabs_to_compact(self, worker: Any) -> None:
        """Repack plain RAM host slabs from the BF16 slab layout into the
        worker's compact source layout (containers + raw bytes).

        The compact source is what ``MixedBlockWorker.install_into`` reads:
        its offsets come from ``worker.per_layer_layout(metas)`` for each
        layer's own containers (container lengths differ per layer).  A
        disk/tiered store already holds compact slabs
        (``pack_blocks_to_disk_compact``), so only the plain list-of-tensors
        host path needs conversion.  The slab length stays ``self.slab_bytes``
        (other ring code relies on that geometry); bytes beyond the layer's
        compact source are zeroed.
        """
        host = self._host_slabs
        if not isinstance(host, list) or not host:
            return
        # Only a worker prepared with real compressed containers repacks the
        # plain host slabs.  A worker whose compact layout folds some weights
        # (e.g. down-projections packed behind another weight) has no raw
        # counterpart for that weight in the slab layout, so conversion would
        # silently zero it.
        by_name = getattr(worker, "_by_name", {})
        for spec in by_name.values():
            if int(getattr(spec, "nbytes", 0)) == 0:
                continue
            if not any(getattr(e, "name", None) == spec.name for e in self._entries):
                return
        if getattr(self, "_host_slabs_compact", False):
            return
        if getattr(self, "_host_slabs_original", None) is None:
            # Keep the pristine BF16 slabs so a later worker switch (or a
            # plain-mode switch) can restore them instead of compacting
            # already-compacted slabs a second time.
            self._host_slabs_original = [
                s.clone() if isinstance(s, torch.Tensor) else s for s in host
            ]
        parts = getattr(worker, "_parts", {})
        # A host slab may already carry a per-layer container at the BF16
        # offset of the compressed weight (a ring built from per-layer
        # containers hands them over this way).  The registration is stamped
        # in only when the slab still holds raw BF16 bytes there.
        registered = {
            name: bytes(parts[name].data) for name in parts
        }
        # Per-layer container metadata + RAW fallback names (actual length
        # differs per layer, so every slab's compact layout must use that
        # layer's own lengths and explicit raw/c∞ba classification).
        self._cinfba_block_meta = None
        self._cinfba_raw_names = None
        from . import cinfba_codec as _codec
        meta_list: list[dict[str, Any]] = []
        raw_list: list[frozenset[str]] = []
        for i, slab in enumerate(host):
            if int(slab.numel()) == 0:
                meta_list.append({})
                raw_list.append(frozenset())
                continue
            # A pinned source is required by MixedBlockWorker.install_into
            # (the ring path is DMA); empty_like inherits neither pinning nor
            # the page alignment, so allocate a pinned slab explicitly.
            if slab.is_pinned():
                new = torch.empty(
                    int(slab.numel()), dtype=torch.uint8, pin_memory=True
                )
            else:
                new = torch.empty_like(slab)
            new.zero_()
            metas: dict[str, Any] = {}
            raw_names: set[str] = set()
            containers: dict[str, bytes] = {}
            for name in parts:
                template = registered[name]
                entry = by_name.get(name)
                if entry is None:
                    containers[name] = template
                    continue
                raw_view = _slab_bytes_view(slab, entry.offset, entry.nbytes)
                data = None
                is_container = False
                if len(raw_view) >= 8 and raw_view[:8] == b"CINFBA01":
                    # Per-layer container at the entry's BF16 offset; its
                    # header size (possibly longer than the template) is
                    # the authoritative container length.  A CINFBA01 prefix
                    # claims a container: a malformed or truncated one is a
                    # cache corruption error, never a silent RAW fallback.
                    from . import cinfba_codec as _codec
                    if len(raw_view) < 68:
                        raise ValueError(
                            f"layer {i} weight {name!r}: CINFBA01 container is "
                            f"too short ({len(raw_view)} bytes)"
                        )
                    actual = struct.unpack_from("<I", raw_view, 64)[0]
                    if not (8 <= actual <= len(raw_view)):
                        raise ValueError(
                            f"layer {i} weight {name!r}: CINFBA01 container has "
                            f"invalid length {actual} (slot {len(raw_view)} bytes)"
                        )
                    candidate = raw_view[:actual]
                    info = _codec.container_info(candidate)
                    if info["format"] == "cinfba":
                        meta = worker.parse_container_meta(candidate, name)
                        data = candidate
                        metas[name] = meta
                        is_container = True
                    else:
                        # A valid RAW container wraps the BF16 payload after
                        # its header; the compact layout stores raw BF16 bytes
                        # for a RAW fallback (not the wrapper).
                        parsed_raw = _codec.parse_container(candidate)
                        payload = bytes(parsed_raw["data"])
                        if len(payload) != int(entry.nbytes):
                            raise ValueError(
                                f"layer {i} weight {name!r}: RAW container "
                                f"payload {len(payload)} B != weight slot "
                                f"{entry.nbytes} B"
                            )
                        data = payload
                if data is None:
                    # The slab holds raw BF16 bits for this weight.  Encode this
                    # layer's own weights; when the codec returns a valid RAW
                    # format, keep the raw BF16 bytes explicitly -- never paste
                    # the template container of another layer.
                    data = raw_view
                    import numpy as _np
                    from . import cinfba_codec as _codec2
                    shape = tuple(entry.shape)
                    try:
                        src_t = slab[
                            entry.offset:entry.offset + entry.nbytes
                        ].view(torch.int16).view(shape)
                    except (RuntimeError, ValueError) as exc:
                        raise ValueError(
                            f"layer {i} weight {name!r}: slab bytes cannot be "
                            f"viewed as {shape} int16: {exc}"
                        ) from exc
                    arr = _np.ascontiguousarray(
                        src_t.detach().cpu().numpy().view(_np.uint16)
                    )
                    candidate = bytes(_codec2.pack_tensor(arr))
                    info = _codec2.container_info(candidate)
                    if info["format"] == "cinfba":
                        meta = worker.parse_container_meta(candidate, name)
                        data = candidate
                        metas[name] = meta
                        is_container = True
                containers[name] = data
                if not is_container:
                    raw_names.add(name)
            layer_layout = worker.per_layer_layout(metas, raw_names)
            extent = 0
            for name, off in layer_layout.items():
                spec = by_name.get(name)
                if spec is None:
                    continue
                if name in parts and name not in raw_names:
                    length = int(metas[name].data_len)
                else:
                    length = int(spec.nbytes)
                extent = max(extent, int(off) + length)
            if self.slab_bytes < extent:
                raise ValueError(
                    f"compact source exceeds the host slab "
                    f"({self.slab_bytes}B)"
                )
            for name, part in parts.items():
                data = containers[name]
                off = layer_layout[name]
                if data:
                    new[off:off + len(data)].copy_(
                        torch.frombuffer(bytearray(data), dtype=torch.uint8)
                    )
            for name, off in layer_layout.items():
                if name in parts:
                    continue
                spec = by_name.get(name)
                if spec is None:
                    continue
                if spec.nbytes == 0:
                    continue
                new[off:off + spec.nbytes].copy_(
                    slab[spec.offset:spec.offset + spec.nbytes]
                )
            host[i] = new
            meta_list.append(metas)
            raw_list.append(frozenset(raw_names))
            del slab
        self._cinfba_block_meta = meta_list
        self._cinfba_raw_names = raw_list
        self._host_slabs_compact = True

    def _record_cinfba_block_meta(self, worker: Any) -> None:
        """Parse each layer's own compressed containers into per-layer metadata.

        A ring hosts many layers whose compressed containers can differ in
        length (escape table counts), so the worker's registered template
        metadata may not describe layer ``i``'s container.  Parse the
        container bytes in each compact host slab and hand the resulting
        metadata back to ``install_into(..., block=i)``.
        """
        if worker is None:
            self._cinfba_block_meta = None
            self._cinfba_raw_names = None
            return
        n_layers = int(getattr(self, "_n_layers", len(self._host_slabs) if isinstance(self._host_slabs, (list, tuple)) else 0))
        if not isinstance(self._host_slabs, list):
            # A disk/tiered store already carries per-layer container metadata
            # and per-layer RAW fallback names (set by the packer); parsing it
            # here would need the slab bytes.  Keep any records already set
            # for this geometry -- only when BOTH lists are complete (an
            # absent raw list must never imply "all compressed").
            raw_list = getattr(self, "_cinfba_raw_names", None)
            if (self._cinfba_block_meta is not None
                    and len(self._cinfba_block_meta) == n_layers
                    and raw_list is not None
                    and len(raw_list) == n_layers):
                return
            self._cinfba_block_meta = None
            self._cinfba_raw_names = None
            return
        raw_recorded = getattr(self, "_cinfba_raw_names", None)
        if (getattr(self, "_host_slabs_compact", False)
                and self._cinfba_block_meta is not None
                and len(self._cinfba_block_meta) == len(self._host_slabs)
                and isinstance(raw_recorded, (list, tuple))
                and len(raw_recorded) == len(self._host_slabs)):
            # ``_convert_host_slabs_to_compact`` just repacked the slabs and
            # recorded each layer's own container metadata + RAW fallback
            # names; re-parsing the compact slabs with the template's BF16
            # offsets would corrupt it.
            return
        parts = getattr(worker, "_parts", {}) or {}
        by_name = getattr(worker, "_by_name", {}) or {}
        compact = bool(getattr(self, "_host_slabs_compact", False))
        layouts = getattr(worker, "_layer_layouts", None)
        meta_list: list[dict[str, Any]] = []
        raw_list_out: list[frozenset[str]] = []
        for idx, slab in enumerate(self._host_slabs):
            per: dict[str, Any] = {}
            raw: set[str] = set()
            layout: Optional[dict[str, int]] = None
            if compact:
                # Compact slabs: each layer carries its containers at the
                # layer layout for that layer's own container lengths / RAW
                # fallbacks.
                if layouts is not None and len(layouts) == len(self._host_slabs):
                    layout = layouts[idx]
                else:
                    try:
                        layout = worker.per_layer_layout(None)
                    except Exception:
                        layout = None
                if not layout:
                    layout = worker.source_layout()[0]
            else:
                layout = worker.source_layout()[0]
            for name in parts:
                spec = by_name.get(name)
                if spec is None or int(spec.nbytes) == 0:
                    continue
                off = layout.get(name)
                if off is None:
                    continue
                template = getattr(parts[name], "meta", None)
                if compact:
                    # Remaining slab room bounds the container; the header
                    # tail word is the real container length.
                    remain = int(slab.numel()) - int(off)
                    bound = remain if remain > 0 else int(getattr(template, "data_len", 0))
                else:
                    data_len = int(getattr(template, "data_len", 0))
                    entry = self._entry_by_name.get(name)
                    bound = (int(entry.nbytes) if entry is not None else data_len)
                    if bound <= 0:
                        continue
                if bound <= 0:
                    raw.add(name)
                    continue
                buf = _slab_bytes_view(slab, off, bound)
                parsed = None
                if buf.startswith(b"CINFBA01"):
                    # A CINFBA01 prefix claims a container: a malformed or
                    # truncated one is a cache corruption error, never a silent
                    # RAW fallback (which would reinterpret container bytes as
                    # BF16 and produce garbage weights).
                    if len(buf) < 68:
                        raise ValueError(
                            f"layer {idx} weight {name!r}: CINFBA01 container is "
                            f"too short ({len(buf)} bytes)"
                        )
                    import struct as _struct
                    actual = _struct.unpack_from("<I", buf, 64)[0]
                    if not (8 <= actual <= len(buf)):
                        raise ValueError(
                            f"layer {idx} weight {name!r}: CINFBA01 container has "
                            f"invalid length {actual} (slot {len(buf)} bytes)"
                        )
                    parsed = worker.parse_container_meta(buf[:actual], name)
                if parsed is not None:
                    per[name] = parsed
                else:
                    # Template-compressed weight stored as plain BF16 bytes in
                    # this layer (RAW fallback): record it explicitly.
                    raw.add(name)
            meta_list.append(per)
            raw_list_out.append(frozenset(raw))
        self._cinfba_block_meta = meta_list
        self._cinfba_raw_names = raw_list_out

    def set_cinfba_worker(self, worker: Any) -> None:
        """Enable the compressed c∞ba decode path for streamed and resident blocks.

        ``worker`` is a shared :class:`cinfba_h2d.MixedBlockWorker` built from
        the ring's entries; every layer has the same compressed layout.  Pass
        ``None`` to disable.  Must be called before ``ensure_gpu_ready``
        rebuilds resident slabs (resident slabs are decoded immediately when
        this call finds them present).
        """
        self._cinfba_worker = worker
        self._cinfba_parts = worker.count_parts() if worker is not None else (0, 0)
        if worker is None:
            # Back to the plain BF16 host path; compact slabs would not match
            # the ring templates any more, and a later worker switch must
            # recompact from the original slabs.
            self._host_slabs_compact = False
            self._host_slabs_original = None
            self._cinfba_block_meta = None
            self._cinfba_raw_names = None
            self._l3_cache_entries = None
        if worker is not None:
            if getattr(self, "_cinfba_worker_landing_freed", False):
                if hasattr(worker, "re_prepare"):
                    worker.re_prepare(int(getattr(self, "slab_bytes", 0)))
                self._cinfba_worker_landing_freed = False
            self._convert_host_slabs_to_compact(worker)
        self._record_cinfba_block_meta(worker)
        # Any already-prefetched slot must be reloaded (its decoded weights
        # may predate this switch); resident slabs are rebuilt from scratch.
        if hasattr(self, "_slot_loaded_idx") and self._slot_loaded_idx:
            self._slot_loaded_idx[:] = [-1] * len(self._slot_loaded_idx)
            self._slot_patched[:] = [False] * len(self._slot_patched)
        if getattr(self, "_slot_landings", None) is not None and worker is not None:
            # Re-size landing buffers if the worker's source geometry changed
            # (cheap when the geometry is unchanged; GPU buffers only when
            # the ring is actually allocated).
            need = self._cinfba_landing_bytes(worker)
            if any(t is None or int(t.numel()) < need for t in self._slot_landings):
                n = max(len(self._slot_landings), len(self._dev_slabs), 0)
                self._slot_landings = [
                    torch.empty(need, dtype=torch.uint8, device=self._device)
                    for _ in range(n)
                ]
        if self._gpu_ready and self._resident_slabs:
            with torch.inference_mode():
                self._sync_resident_patches()

    def _cinfba_landing_bytes(self, worker: Any) -> int:
        """Bytes a per-slot landing buffer must hold for the worker's layers.

        The template compact layout (``worker.source_bytes``) can be shorter
        than a layer-specific layout: a layer whose container carries an
        escape table is longer, which shifts the raw weights past the
        template's total.  Buffer each landing to the longest layout extent
        across the ring's layers (256-byte aligned).
        """
        need = int(worker.source_bytes)
        meta_list = self._cinfba_block_meta or []
        raw_list = getattr(self, "_cinfba_raw_names", None) or []
        by_name = getattr(worker, "_by_name", {})
        for idx in range(self._n_layers):
            metas = meta_list[idx] if idx < len(meta_list) else None
            if isinstance(metas, dict) and "which" in metas:
                metas = metas.get("which") or {}
            raw_names = frozenset(raw_list[idx]) if idx < len(raw_list) else frozenset()
            layout = (
                worker.per_layer_layout(metas, raw_names)
                if (metas or raw_names)
                else None
            )
            if not layout:
                continue
            extent = 0
            for name, off in layout.items():
                spec = by_name.get(name)
                if spec is None:
                    continue
                part = getattr(worker, "_parts", {}).get(name)
                if part is not None and name not in raw_names:
                    meta = (
                        metas.get(name, part.meta) if metas else part.meta
                    )
                    length = int(meta.data_len)
                else:
                    length = int(spec.nbytes)
                extent = max(extent, off + length)
            need = max(need, (extent + 255) & ~255)
        return need

    def _populate_resident_slab(self, r_slab: torch.Tensor, idx: int) -> None:
        """Fill a resident GPU slab from its host source (raw copy or c∞ba decode).

        The host source is an immutable base slab: patches (LoRA etc.) are
        applied on the GPU slab after this fill, never on the host.
        """
        source = self._host_slabs[idx]
        worker = self._cinfba_worker
        if worker is None:
            r_slab.copy_(source, non_blocking=False)
            return
        # Resident blocks decode once, on the DMA stream, then wait before
        # binding views; this is not a hot path.  Give it its own landing
        # buffer so it can never race a streamed-slot decode that is still
        # reading a shared scratch buffer.
        assert self._dma_stream is not None
        done = torch.cuda.Event()
        # All ring decodes use this DMA stream. Its earlier decode reads have
        # completed before this fill; reuse slot 0 when an arena owns it.
        landings = getattr(self, "_slot_landings", None) or []
        landing = landings[0] if landings else torch.empty(
            self._cinfba_landing_bytes(worker), dtype=torch.uint8, device=self._device
        )
        meta_list = self._cinfba_block_meta or []
        raw_list = getattr(self, "_cinfba_raw_names", None) or []
        r_metas = meta_list[idx] if idx < len(meta_list) else None
        r_raw = frozenset(raw_list[idx]) if idx < len(raw_list) else frozenset()
        worker.install_into(
            r_slab, source, stream=self._dma_stream,
            after_event=None, ready_event=done, landing=landing,
            metas=r_metas,
            raw_names=r_raw,
            layout=worker.layer_layout(r_metas, r_raw),
        )
        done.synchronize()
        del landing

    def _sync_resident_patches(self) -> None:
        """Refresh GPU-resident blocks from immutable base host slabs + active patches."""
        if not self._resident_slabs:
            self._resident_patched_fingerprint = self._active_patch_fingerprint
            return
        with torch.inference_mode():
            for idx, r_slab in self._resident_slabs.items():
                self._populate_resident_slab(r_slab, idx)
                patch_list = self._layer_patch_fns.get(idx)
                if patch_list:
                    for entry, fn in patch_list:
                        view = r_slab[
                            entry.offset : entry.offset + entry.nbytes
                        ].view(entry.dtype).view(entry.shape)
                        fn(view)
        self._resident_patched_fingerprint = self._active_patch_fingerprint

    def reset_stats(self) -> None:
        self._step_count = 0
        self._comp_events.clear()
        self._dma_events.clear()

    def _enqueue_prefetch(self, slot: int, layer_idx: int) -> None:
        assert self._dma_stream is not None
        worker = self._cinfba_worker
        source = None
        with torch.cuda.stream(self._dma_stream):
            self._dma_stream.wait_event(self._comp_done[slot])
            if self._enable_timing:
                ds = torch.cuda.Event(enable_timing=True)
                de = torch.cuda.Event(enable_timing=True)
                ds.record(self._dma_stream)
            source = self._host_slabs[layer_idx]
            if worker is not None:
                # Compressed path: one compact H2D + decode into the execution
                # slot on the unified DMA stream.  The per-slot event protects
                # the next decode of this slot; ``_h2d_done[slot]`` is the
                # host-read edge the reader layer may wait on before recycling
                # the source buffer.
                meta_list = self._cinfba_block_meta or []
                raw_list = getattr(self, "_cinfba_raw_names", None) or []
                layer_metas = (
                    meta_list[layer_idx]
                    if layer_idx < len(meta_list) and layer_idx >= 0
                    else None
                )
                layer_raw = (
                    frozenset(raw_list[layer_idx])
                    if layer_idx < len(raw_list) and layer_idx >= 0
                    else frozenset()
                )
                worker.install_into(
                    self._dev_slabs[slot],
                    source,
                    stream=self._dma_stream,
                    after_event=None,  # _comp_done[slot] already waited above
                    ready_event=self._dma_done[slot],
                    landing=self._slot_landings[slot],
                    metas=layer_metas,
                    raw_names=layer_raw,
                    layout=worker.layer_layout(layer_metas, layer_raw),
                )
            else:
                self._dev_slabs[slot].copy_(source, non_blocking=True)
            if self._enable_timing:
                de.record(self._dma_stream)
                self._dma_events.append((ds, de))
            self._h2d_done[slot].record(self._dma_stream)
            track = getattr(self._host_slabs, "record_host_copy", None)
            if track is not None:
                try:
                    track(source, self._dma_stream, slot)
                except TypeError:
                    track(source, self._dma_stream)
            self._dma_done[slot].record(self._dma_stream)
        self._slot_hexplain[slot] = worker is not None
        self._slot_loaded_idx[slot] = layer_idx
        self._slot_patched[slot] = False

    def _apply_slot_patches(self, slot: int, layer_idx: int) -> None:
        if self._slot_patched[slot]:
            return
        patch_list = self._layer_patch_fns.get(layer_idx)
        self._slot_patched[slot] = True
        if not patch_list:
            return
        slab = self._dev_slabs[slot]
        # The c∞ba decode is ordered before this call (``wait_event(_dma_done)``),
        # so compressed and raw weights share the pre-existing GPU patch route.
        with torch.inference_mode():
            for entry, fn in patch_list:
                view = slab[entry.offset : entry.offset + entry.nbytes].view(entry.dtype).view(entry.shape)
                fn(view)

    def _apply_hexplain_patches(
        self,
        slab: torch.Tensor,
        patch_list: list[tuple[_SlabEntry, Callable[[torch.Tensor], None]]],
    ) -> None:
        """Apply patches to the raw (uncompressed) weights of a slot.

        Compressed weights are decoded on the GPU first and patched by
        :meth:`_apply_slot_patches`; this only handles the raw entries that
        are copied straight from the host slab.
        """
        worker = self._cinfba_worker
        if worker is None:
            return
        names = set(worker.compressed_names())
        with torch.inference_mode():
            for entry, fn in patch_list:
                if entry.name in names:
                    continue
                view = slab[entry.offset : entry.offset + entry.nbytes].view(entry.dtype).view(entry.shape)
                fn(view)

    def _restore_host_slab(self, idx: int) -> None:
        """Re-read the block's pristine compact host slab (legacy helper)."""
        store = self._host_slabs
        for hh in getattr(self, "_h2d_done", ()):
            if hh is not None:
                hh.synchronize()
        reader = getattr(store, "read_layer_raw", None) or getattr(store, "read_layer", None)
        if reader is None:
            saved = getattr(self, "_host_slabs_original", None)
            if saved is not None and idx < len(saved):
                self._host_slabs[idx].copy_(saved[idx])
            return
        reader(idx)

    def __getitem__(self, idx: int | slice) -> _RingBlockCallable | list[_RingBlockCallable]:
        """Return lazy block proxy (or slice of proxies) with zero premature DMA."""
        return self._proxies[idx]

    def __iter__(self) -> Iterator[_RingBlockCallable]:
        """Yield lazy block proxies with zero premature DMA (safe for `list(self.blocks)`)."""
        return iter(self._proxies)

    def _exec_block(self, idx: int, args: tuple, kwargs: dict) -> Any:
        """Schedule async lookahead DMA and execute block `idx` on GPU."""
        operator = getattr(self, "_operator_executor", None)
        if operator is not None:
            return operator.execute(idx, args, kwargs)
        if self._check_interrupt is not None:
            self._check_interrupt()

        if not self._gpu_ready:
            self.ensure_gpu_ready()

        compute_stream = torch.cuda.current_stream(self._device)
        if not self._initialized_events:
            for ev in self._comp_done:
                ev.record(compute_stream)
            self._initialized_events = True

        if idx == 0:
            self._step_count += 1
            if self._l3_status_callback is not None:
                self._l3_status_callback()

        m = len(self._stream_order)

        if idx in self._resident_indices:
            # Opportunistically prime the first streamed block while resident block 0 computes
            if idx == 0 and m > 0:
                first_idx = self._stream_order[0]
                slot0 = 0 if m == 1 else self._start_slot
                if self._slot_loaded_idx[slot0] != first_idx:
                    self._enqueue_prefetch(slot0, first_idx)
            return self._exec_resident(idx, args, kwargs)

        k = self._stream_pos[idx]

        if self._slot_limit == 1 or m == 1:
            if self._slot_limit == 1:
                # Never overwrite the sole slot while a kernel still reads it.
                # Bound CPU read-ahead so rotating host buffers can be reused.
                self._comp_done[0].synchronize()
                if self._check_interrupt is not None:
                    self._check_interrupt()
            if self._slot_loaded_idx[0] != idx:
                self._enqueue_prefetch(0, idx)
            compute_stream.wait_event(self._dma_done[0])
            return self._exec_streamed(0, idx, args, kwargs)

        # General 2-slot ping-pong ring (supports BOTH even and odd M!)
        cur = (self._start_slot + k) & 1
        nxt = (cur + 1) & 1

        # Host backpressure on slot `cur`'s PREVIOUS compute (2 blocks ago):
        # Adds 0 ms GPU stall (block k-1 is still executing on GPU) while preventing Python
        # from queueing 50 blocks ahead so ComfyUI's Cancel/Interrupt responds within ~1 block!
        self._comp_done[cur].synchronize()
        if self._check_interrupt is not None:
            self._check_interrupt()

        if self._slot_loaded_idx[cur] != idx:
            self._enqueue_prefetch(cur, idx)

        # Wait for current block DMA to finish before patching/computing
        compute_stream.wait_event(self._dma_done[cur])

        # Cross-step lookahead prefetch into the OTHER slot (`nxt != cur` always holds!)
        next_idx = self._stream_order[(k + 1) % m]
        self._enqueue_prefetch(nxt, next_idx)

        out = self._exec_streamed(cur, idx, args, kwargs)

        # Advance start slot after last streamed block so odd M finds stream_order[0] already prefetched!
        if k == m - 1:
            self._start_slot = (self._start_slot + m) & 1

        return out

    def _call_block_with_quant_patches(self, blk: nn.Module, idx: int, args: tuple, kwargs: dict) -> Any:
        q_patches = self._quant_layer_patch_fns.get(idx)
        if not q_patches:
            return blk(*args, **kwargs)
        restores: list[tuple[nn.Module, str, list]] = []
        try:
            for entry, wf in q_patches:
                parent, leaf = _get_parent_and_leaf(blk, entry.name)
                attr = "bias_function" if leaf == "bias" else "weight_function"
                if hasattr(parent, attr):
                    prev = getattr(parent, attr)
                    restores.append((parent, attr, prev))
                    setattr(parent, attr, [*prev, wf])
            return blk(*args, **kwargs)
        finally:
            for parent, attr, prev in reversed(restores):
                setattr(parent, attr, prev)

    def _exec_resident(self, idx: int, args: tuple, kwargs: dict) -> Any:
        compute_stream = torch.cuda.current_stream(self._device)
        blk = self._resident_blocks[idx]
        self._active_idx = idx
        self._active_blk = blk
        try:
            if self._enable_timing:
                cs = torch.cuda.Event(enable_timing=True)
                ce = torch.cuda.Event(enable_timing=True)
                cs.record(compute_stream)
                out = self._call_block_with_quant_patches(blk, idx, args, kwargs)
                ce.record(compute_stream)
                self._comp_events.append((cs, ce))
                return out
            return self._call_block_with_quant_patches(blk, idx, args, kwargs)
        finally:
            self._active_idx = -1
            self._active_blk = None

    def _exec_streamed(self, slot: int, idx: int, args: tuple, kwargs: dict) -> Any:
        compute_stream = torch.cuda.current_stream(self._device)
        blk = self._slot_templates[slot]
        self._active_idx = idx
        self._active_blk = blk
        try:
            if self._enable_timing:
                cs = torch.cuda.Event(enable_timing=True)
                ce = torch.cuda.Event(enable_timing=True)
                cs.record(compute_stream)
                if self._layer_patch_fns:
                    self._apply_slot_patches(slot, idx)
                out = self._call_block_with_quant_patches(blk, idx, args, kwargs)
                ce.record(compute_stream)
                self._comp_events.append((cs, ce))
            else:
                if self._layer_patch_fns:
                    self._apply_slot_patches(slot, idx)
                out = self._call_block_with_quant_patches(blk, idx, args, kwargs)
            return out
        finally:
            self._active_idx = -1
            self._active_blk = None
            self._comp_done[slot].record(compute_stream)

    def get_stats(self, wall_sampling_s: float) -> dict[str, Any]:
        if not self._gpu_ready and not self._comp_events:
            return {
                "num_layers": self._n_layers,
                "resident_blocks": len(self._resident_indices),
                "streamed_blocks": len(self._stream_order),
                "steps_executed": self._step_count,
                "slab_mb": round(self.slab_bytes / (1024 ** 2), 2),
                "total_model_gb": round(self.total_gb, 2),
                "pack_s": round(self.pack_s, 2),
            }
        torch.cuda.synchronize(self._device)
        comp_ms = [s.elapsed_time(e) for s, e in self._comp_events]
        dma_ms = [s.elapsed_time(e) for s, e in self._dma_events]
        avg_comp = sum(comp_ms) / max(len(comp_ms), 1)
        avg_dma = sum(dma_ms) / max(len(dma_ms), 1)
        total_blocks = max(len(comp_ms), 1)
        ms_per_block_wall = (wall_sampling_s * 1000.0) / total_blocks
        exposed = max(0.0, ms_per_block_wall - avg_comp)
        hidden_pct = (
            100.0
            if not dma_ms
            else max(0.0, min(100.0, (1.0 - exposed / max(avg_dma, 1e-6)) * 100.0))
        )
        return {
            "num_layers": self._n_layers,
            "resident_blocks": len(self._resident_indices),
            "streamed_blocks": len(self._stream_order),
            "steps_executed": self._step_count,
            "total_block_calls": len(comp_ms),
            "slab_mb": round(self.slab_bytes / (1024 ** 2), 2),
            "total_model_gb": round(self.total_gb, 2),
            "ring_vram_mb": round(self.active_vram_bytes / (1024 ** 2), 1),
            "pack_s": round(self.pack_s, 2),
            "avg_dma_ms": round(avg_dma, 3),
            "avg_compute_ms": round(avg_comp, 3),
            "total_dma_ms": round(sum(dma_ms), 3),
            "total_compute_ms": round(sum(comp_ms), 3),
            "ms_per_block_wall": round(ms_per_block_wall, 3),
            "exposed_dma_ms": round(exposed, 3),
            "hidden_dma_pct": round(hidden_pct, 1),
        }
