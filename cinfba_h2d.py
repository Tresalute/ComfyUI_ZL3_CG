"""Mixed-block c∞ba worker: compact pinned source -> GPU landing -> decode /
raw copy -> BF16 block slab -> patch -> compute.

This is the phase-2 integration point on top of the standalone CUDA decoder
(``cinfba_cuda.py``).

Two layouts
-----------
*Destination layout* (``entries``): the original ring layout of the block —
each weight at its own 256-byte-aligned offset, BF16 bytes at full size.
This is the block slab the compute code sees.

*Source layout*: computed by :meth:`MixedBlockWorker.source_layout` from the
registered compressed weights.  Raw weights are stored verbatim; a compressed
weight is stored as its c∞ba container of ``data_len`` bytes only.  The source
is therefore *compact*: the H2D transfer is the sum of compressed container
sizes plus the raw weights, not the full block slab.

Dataflow of one block
---------------------
    pinned host source slab (immutable, built once in source layout)
        --one H2D of source_bytes-->  GPU landing slab
        --device copy + decode------->  compute block slab (decoded BF16 bits
                                          in destination layout)
        --LoRA patch (compute stream)-->  in-place view rewrite
        --compute--------------------->  block output

Invariants on the hot path (after :meth:`MixedBlockWorker.prepare`):

* no host synchronization, no allocation;
* compilation, driver module load and a first *valid* decode all happen in
  ``prepare`` (before sampling);
* container structural validation happens on the CPU in
  :meth:`register_compressed`; the hot path only consumes validated metadata;
* H2D, decode and the compute-and-patch closure all run on explicit CUDA
  streams with event edges in both directions (previous compute -> next
  overwrite of the destination; host buffer read -> next rewrite of a host
  slot).
"""
from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch

logger = logging.getLogger("ComfyUI-Z-L3")

_ALIGN = 256


def _codec():
    # Package-relative import: inside ComfyUI the plugin directory is loaded
    # as a package, and a plugin-local ``nodes.py`` must never shadow host
    # modules through top-level lookups.  Tests load the files standalone
    # (not as a package), so fall back to sibling-file loading there.
    package = __package__ or ""
    if package:
        return importlib.import_module(f"{package}.cinfba_codec")
    try:
        return importlib.import_module("cinfba_codec")
    except ModuleNotFoundError:
        import importlib.util as _ilu
        import os as _os
        path = _os.path.join(_os.path.dirname(__file__), "cinfba_codec.py")
        spec = _ilu.spec_from_file_location("cinfba_codec", path)
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def _cuda():
    package = __package__ or ""
    if package:
        return importlib.import_module(f"{package}.cinfba_cuda")
    try:
        return importlib.import_module("cinfba_cuda")
    except ModuleNotFoundError:
        import importlib.util as _ilu
        import os as _os
        path = _os.path.join(_os.path.dirname(__file__), "cinfba_cuda.py")
        spec = _ilu.spec_from_file_location("cinfba_cuda", path)
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def _align(n: int) -> int:
    return (n + _ALIGN - 1) & ~(_ALIGN - 1)


def _page_align(n: int) -> int:
    return (n + 4095) & ~4095


def _same_device(a: torch.device, b: torch.device) -> bool:
    """Device equality treating ``cuda`` and the current ``cuda:N`` as equal."""
    a = torch.device(a)
    b = torch.device(b)
    if a.type != b.type:
        return False
    if a.type != "cuda":
        return a == b
    if a.index is None or b.index is None:
        return True
    return a.index == b.index


@dataclass(frozen=True)
class WeightSpec:
    """One weight entry of the destination (BF16) block slab."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    offset: int
    nbytes: int

    @property
    def row_major_shape(self) -> tuple[int, int]:
        if len(self.shape) != 2:
            raise ValueError(f"{self.name}: not a 2-D weight")
        return int(self.shape[0]), int(self.shape[1])

    @property
    def is_compressed_candidate(self) -> bool:
        return (
            self.dtype == torch.bfloat16
            and len(self.shape) == 2
            and self.shape[0] % 64 == 0
            and self.shape[1] % 16 == 0
        )


def slab_entries_from_module(
    module: Any,
) -> list[tuple[str, tuple[int, ...], torch.dtype, int, int]]:
    """Return ``(name, shape, dtype, offset, nbytes)`` for a block's weights.

    Parameters and buffers are packed in declaration order with the same
    256-byte alignment as :mod:`ring_streamer` (``_build_entry``), so the
    destination layout matches the packed BF16 block slab.
    """
    entries: list[tuple[str, tuple[int, ...], torch.dtype, int, int]] = []
    offset = 0
    for name, p in module.named_parameters():
        offset = _align(offset)
        nbytes = p.numel() * p.element_size()
        entries.append((name, tuple(p.shape), p.dtype, offset, nbytes))
        offset += nbytes
    for name, b in module.named_buffers():
        if b is None:
            continue
        offset = _align(offset)
        nbytes = b.numel() * b.element_size()
        entries.append((name, tuple(b.shape), b.dtype, offset, nbytes))
        offset += nbytes
    return entries


@dataclass(frozen=True)
class _ContainerMeta:
    """CPU-validated metadata of one encoded c∞ba container.

    All offsets are container-relative (``parse_container`` enforces 8-byte
    alignment).  The whole container is H2D-copied into the landing slab and
    the kernel reads views of it.
    """

    n_tiles: int
    k_steps: int
    n_esc: int
    data_len: int
    centers_off: int
    payload_off: int
    escbase_off: int
    esc_id_off: int
    esc_val_off: int
    centers_len: int
    payload_len: int
    escbase_len: int
    esc_id_len: int
    esc_val_len: int


def _demote_implicit_id(
    blob: bytes, parsed: dict, codec: Any
) -> bytes:
    """Rewrite an implicit-escape-id container to the explicit-id format.

    The CUDA decoder indexes ``esc_id`` explicitly, so an implicit-id
    container cannot be launched as-is.  ``parse_container`` rebuilds the ids
    from the payload tags; re-serialise with both ``store_esc_id=True`` and
    the reconstructed id bytes so the checksum matches the explicit layout.
    """
    packed = {
        "n_tiles": int(parsed["n_tiles"]),
        "k_steps": int(parsed["k_steps"]),
        "centers": parsed["centers"],
        "payload": parsed["payload"],
        "escbase": parsed["escbase"],
        "esc_id": parsed["esc_id"],
        "esc_val": parsed["esc_val"],
    }
    out = codec._pack_encoded_container(packed, store_esc_id=True)
    if out is None:
        raise ValueError(
            "implicit-escape-id container cannot be converted to explicit ids"
        )
    return out


def _validate_container(blob: bytes, spec: WeightSpec) -> tuple[_ContainerMeta, bytes]:
    """CPU-side structural validation of a c∞ba container (no GPU touch).

    Returns the metadata and the container bytes to upload.  Implicit-id
    containers are converted to explicit ids here, before any GPU work, so
    the worker never registers a container the CUDA decoder cannot execute.
    """
    codec = _codec()
    parsed = codec.parse_container(blob)
    if parsed.get("raw"):
        raise ValueError(f"{spec.name}: container is RAW, expected encoded c∞ba")
    if parsed["flags"] & codec.FLAG_IMPLICIT_ESC_ID:
        blob = _demote_implicit_id(blob, parsed, codec)
        parsed = codec.parse_container(blob)
    n_tiles, k_steps = int(parsed["n_tiles"]), int(parsed["k_steps"])
    n, k = spec.row_major_shape
    if (n_tiles * 64, k_steps * 16) != (n, k):
        raise ValueError(
            f"{spec.name}: container {n_tiles}x{k_steps} tiles does not match "
            f"shape {tuple(spec.shape)}"
        )
    if parsed["flags"] & codec.FLAG_IMPLICIT_ESC_ID:
        raise ValueError(f"{spec.name}: implicit escape ids did not convert")
    macros = n_tiles * k_steps
    n_esc = int(parsed["n_esc"])
    if n_esc < 0:
        raise ValueError(f"{spec.name}: negative escape count")
    if spec.nbytes % 2 or len(blob) > spec.nbytes:
        raise ValueError(
            f"{spec.name}: container {len(blob)} B does not fit weight slot "
            f"{spec.nbytes} B"
        )
    if spec.nbytes != n * k * 2:
        raise ValueError(
            f"{spec.name}: slot {spec.nbytes} B != BF16 size {n * k * 2} B"
        )
    meta = _ContainerMeta(
        n_tiles=n_tiles,
        k_steps=k_steps,
        n_esc=n_esc,
        data_len=len(blob),
        centers_off=int(parsed["centers_off"]),
        payload_off=int(parsed["payload_off"]),
        escbase_off=int(parsed["escbase_off"]),
        esc_id_off=int(parsed["esc_id_off"]),
        esc_val_off=int(parsed["esc_val_off"]),
        centers_len=n_tiles * 64,
        payload_len=macros * codec.MACRO_PAYLOAD,
        escbase_len=(macros + 1) * 4,
        esc_id_len=n_esc,
        esc_val_len=n_esc * 16,
    )
    return meta, blob


@dataclass
class _Part:
    spec: WeightSpec
    meta: _ContainerMeta
    data: bytes


class MixedBlockWorker:
    """One block: compact pinned source -> landing -> BF16 slab -> compute.

    ``entries`` describes the destination block layout (the original BF16
    weight offsets).  The *source* layout is compact and is exposed by
    :meth:`source_layout` once the compressed weights are registered:

        source slab = concatenation of
            raw weight bytes,
            compressed c∞ba containers (data_len each), at PHY offsets.

    Every source byte is transferred exactly once per run.
    """

    def __init__(
        self,
        entries: list[tuple[str, tuple[int, ...], torch.dtype, int, int]],
        *,
        device: Any = None,
        decode_stream: Any = None,
        compute_stream: Any = None,
        block_slab: Optional[torch.Tensor] = None,
    ):
        self._entries = list(entries)
        self._by_name: dict[str, WeightSpec] = {
            name: WeightSpec(name, tuple(shape), dtype, int(offset), int(nbytes))
            for name, shape, dtype, offset, nbytes in self._entries
        }
        self._device = torch.device(device) if device is not None else None
        self._decode_stream_in = decode_stream
        self._compute_stream_in = compute_stream
        # Destination block slab (BF16 layout), 4 KB page padded like the ring.
        self._slab_bytes = _page_align(
            max((e.offset + e.nbytes for e in self._by_name.values()), default=0)
        )
        # ``prepare()`` may widen the destination slab to a ring's packed slab
        # length; remember the construction-time (layout) width separately so
        # release/re-prepare can rebuild the same geometry.
        self._init_slab_bytes = int(self._slab_bytes)
        self._source_nbytes_override = 0
        self._parts: dict[str, _Part] = {}
        # Optional per-block compressed metadata: a ring hosts many blocks
        # with the same weight names, and each block's container can differ
        # in length (escape table counts), so install_into needs that
        # block's own metadata instead of the registered template.
        self._block_meta: Optional[dict[int, dict[str, _ContainerMeta]]] = None
        self._src_off: dict[str, int] = {}
        self._plan_cache: Optional[tuple[tuple[str, int, int, int], ...]] = None
        self._dest: Optional[torch.Tensor] = None
        self._landing: Optional[torch.Tensor] = None
        if block_slab is not None:
            self._dest = block_slab
        self._decode_stream: Optional[Any] = None
        self._compute_stream: Optional[Any] = None
        # Event edges.  "producer -> H2D": the host source slot is complete.
        # "decode -> compute": the BF16 slab is decoded.
        # "compute -> next decode": the destination is free to be overwritten.
        self._h2d_ready: Optional[torch.cuda.Event] = None
        self._h2d_done: Optional[torch.cuda.Event] = None
        self._decode_done: Optional[torch.cuda.Event] = None
        self._compute_done: Optional[torch.cuda.Event] = None
        self._prepared = False
        # Lifecycle: once prepare() has allocated landing/destination buffers,
        # the layout is frozen (a new registration would change source_bytes
        # and silently invalidate the landing buffer).
        self._layout_frozen = False
        self._layer_layouts: Optional[list[dict[str, int]]] = None
        # True when a multi-layer cache was packed with per-layer compact
        # layouts (containers + raw fallbacks) instead of the single template
        # BF16 layout.  ``compact_packing`` then keeps every BF16 destination
        # at its registered ``spec.offset`` so ring views stay valid.
        self._layered_slab: bool = False
        self._warmed = False
        self._has_run = False
        self.stats = {
            "blocks": 0,
            "h2d_bytes": 0,
            "compressed_bytes": 0,
            "decoded_bytes": 0,
            "raw_bytes": 0,
            "padding_bytes": 0,
        }

    # ---- registration (CPU, before sampling) ----------------------------
    def _layer_raw_names(
        self, raw_names: Any
    ) -> set[str]:
        """Names stored as plain RAW bytes in this layer even though the template
        registered a compressed container for them (per-block RAW fallback)."""
        if not raw_names:
            return set()
        if isinstance(raw_names, dict):
            return {str(n) for n in (raw_names.keys() or ())}
        return {str(n) for n in raw_names}

    def per_layer_layout(
        self,
        metas: Optional[dict[str, _ContainerMeta]],
        raw_names: Any = None,
    ) -> dict[str, int]:
        """Compact source layout for a layer whose containers differ in size.

        A layer's container can be shorter than the registered template
        (e.g. no escape table), so the compact offsets must follow the
        layer's own ``data_len``.  Raw weights keep their registered size;
        all weights stay 256-byte aligned as in :meth:`source_layout`.

        ``raw_names`` lists the weights that the template registered as
        compressed but this layer stored as RAW BF16 bytes: those occupy
        their full ``spec.nbytes`` at a per-layer offset.
        """
        metas = metas or {}
        raw = self._layer_raw_names(raw_names)
        layout: dict[str, int] = {}
        off = 0
        for name, spec in self._by_name.items():
            if spec.nbytes == 0:
                continue
            if name in self._parts and name not in raw:
                meta = metas.get(name, self._parts[name].meta)
                length = int(meta.data_len)
            else:
                length = spec.nbytes
            layout[name] = off
            off = _align(off + length)
        return layout

    def layer_layout(
        self,
        metas: Optional[dict[str, _ContainerMeta]],
        raw_names: Any = None,
    ) -> Optional[dict[str, int]]:
        """Per-layer compact layout, or ``None`` when it equals the template.

        ``metas`` may be ``None`` or miss entries (only some containers known);
        those fall back to the registered template.  When every container has
        the template's ``data_len`` -- and no template-compressed weight
        fell back to RAW -- the compact layout is identical to
        :meth:`source_layout` and "no layout" is both correct and fastest.
        """
        metas = metas or {}
        raw = self._layer_raw_names(raw_names)
        for name, _spec in self._by_name.items():
            if name in raw:
                return self.per_layer_layout(metas, raw)
            if name in self._parts:
                meta = metas.get(name, self._parts[name].meta)
                if int(meta.data_len) != int(self._parts[name].meta.data_len):
                    return self.per_layer_layout(metas, raw)
        return None

    def layer_layout_for(self, metas: Optional[dict[str, _ContainerMeta]]) -> dict[str, int]:
        """Per-layer layout for owners that already sized for the widest layer."""
        return self.per_layer_layout(metas)

    def set_layer_layouts(
        self, layouts: list[dict[str, int]], layered: bool = True
    ) -> None:
        """Register per-layer compact layouts (e.g. from a compact disk file)."""
        self._layer_layouts = list(layouts)
        self._layered_slab = bool(layered)

    def compact_packing(
        self, metas: Optional[dict[str, _ContainerMeta]]
    ) -> dict[str, int]:
        """``name -> BF16 dst offset`` for a compact slab in per-layer layout.

        The destination is the ring's BF16 slab: every weight keeps its
        registered ``spec.offset`` (ring views/LoRA patches are bound at those
        offsets), and a template-compressed weight that fell back to RAW in
        this layer is copied verbatim into its full BF16 slot.  (The former
        re-packing at compacted offsets did not match ``spec.offset``.)
        """
        return {name: int(spec.offset) for name, spec in self._by_name.items()}

    def parse_container_meta(self, blob: bytes, name: str) -> _ContainerMeta:
        """Validate one container against weight ``name`` and return its metadata.

        Like :meth:`register_compressed` this is CPU-only and performs the
        implicit-escape-id demotion the CUDA decoder requires; it does not
        mutate the worker state.
        """
        if name not in self._by_name:
            raise KeyError(f"unknown weight {name!r}")
        spec = self._by_name[name]
        if not spec.is_compressed_candidate:
            raise ValueError(
                f"{name}: shape {tuple(spec.shape)} / dtype {spec.dtype} is not a "
                "compressed candidate (need 2-D BF16 with N%64==0, K%16==0)"
            )
        meta, _data = _validate_container(blob, spec)
        return meta

    def set_block_containers(
        self, block: int, containers: Optional[dict[str, bytes]]
    ) -> None:
        """Record an explicit per-block container set for ``install_into``.

        ``containers`` maps compressed weight names to their c∞ba container
        bytes for this block; ``None`` clears the override (the registered
        template is used).  Every registered compressed weight must be
        present, and a container's length may not exceed the registered
        template's ``data_len`` (the compact layout is derived from the first
        block).  Must be called before the container is installed.
        """
        if containers is None:
            if self._block_meta is not None:
                self._block_meta.pop(int(block), None)
            return
        metas: dict[str, _ContainerMeta] = {}
        for name in self._parts:
            if name not in containers:
                raise KeyError(
                    f"block {block}: missing compressed container for {name!r}"
                )
            meta = self.parse_container_meta(containers[name], name)
            if meta.data_len > self._parts[name].meta.data_len:
                raise ValueError(
                    f"block {block}: container for {name!r} is {meta.data_len} B, "
                    f"exceeding the registered template ({self._parts[name].meta.data_len} B)"
                )
            metas[name] = meta
        if self._block_meta is None:
            self._block_meta = {}
        self._block_meta[int(block)] = metas

    def register_compressed(self, name: str, blob: bytes) -> _ContainerMeta:
        """Validate ``blob`` on the CPU and register it for weight ``name``.

        The container must be an encoded c∞ba container (not RAW) whose tile
        grid matches the weight's 2-D BF16 shape.  Implicit-escape-id
        containers are converted to explicit ids here so the CUDA decoder can
        execute them.  The container occupies ``data_len`` bytes in the
        compact source layout and is decoded into the full weight slot of the
        destination layout.
        """
        if name not in self._by_name:
            raise KeyError(f"unknown weight {name!r}")
        if name in self._parts:
            raise ValueError(f"weight {name!r} already registered")
        if self._layout_frozen:
            raise RuntimeError(
                "layout is frozen after prepare(); register compressed "
                "weights before calling prepare()"
            )
        spec = self._by_name[name]
        if not spec.is_compressed_candidate:
            raise ValueError(
                f"{name}: shape {tuple(spec.shape)} / dtype {spec.dtype} is not a "
                "compressed candidate (need 2-D BF16 with N%64==0, K%16==0)"
            )
        meta, data = _validate_container(blob, spec)
        self._parts[name] = _Part(spec, meta, data)
        self._plan_cache = None
        return meta

    @property
    def nbytes(self) -> int:
        return self._slab_bytes

    @property
    def entries(self) -> list[WeightSpec]:
        return [self._by_name[name] for name, *_ in self._entries]

    @property
    def compressed_entries(self) -> dict[str, _ContainerMeta]:
        return {name: part.meta for name, part in self._parts.items()}

    def source_layout(self) -> tuple[dict[str, int], int]:
        """Compact source layout: ``(name -> offset, source_bytes)``.

        Raw weights are placed verbatim; compressed weights own exactly their
        container's ``data_len`` bytes.  Offsets are 256-byte aligned.  This
        is the layout the pinned host source slab must use, and its total is
        what one H2D transfers.
        """
        layout: dict[str, int] = {}
        off = 0
        for name, spec in self._by_name.items():
            if spec.nbytes == 0:
                continue
            if name in self._parts:
                length = self._parts[name].meta.data_len
            else:
                length = spec.nbytes
            layout[name] = off
            off = _align(off + length)
        return layout, off

    def build_source_layout(self) -> tuple[dict[str, int], int]:
        """Alias of :meth:`source_layout` for call sites building host slabs."""
        return self.source_layout()

    def packing_plan(self) -> tuple[tuple[str, int, int, int], ...]:
        """``(name, dst_offset, dst_nbytes, src_offset)`` for slab builders.

        ``dst_*`` is the destination BF16 layout; ``src_offset`` is the
        compact source offset to read from.  Raw weights copy verbatim;
        compressed weights decode from a container placed at ``src_offset``.
        Returned as an immutable tuple; callers cannot mutate worker state.
        """
        if self._plan_cache is not None:
            return self._plan_cache
        layout, _ = self.source_layout()
        plan = tuple(
            (name, spec.offset, spec.nbytes, layout[name])
            for name, spec in self._by_name.items()
            if spec.nbytes > 0
        )
        self._plan_cache = plan
        return plan

    @property
    def source_bytes(self) -> int:
        return self.source_layout()[1]

    # ---- prepared resources (before sampling) ----------------------------
    def prepare(self, slab_bytes: Optional[int] = None, *, external_buffers: bool = False) -> None:
        """Allocate reusable buffers and warm compile/driver/first decode.

        ``prepare()`` is one-shot: calling it twice raises, and after it the
        source layout is frozen (registering a new compressed weight would
        change ``source_bytes`` and invalidate the landing buffer).  To
        reconfigure, construct a new :class:`MixedBlockWorker`; the old one
        must be drained first via :meth:`wait_idle`.

        ``slab_bytes`` (optional) widens the destination slab to a ring's
        packed slab length when that exceeds the model's last-entry extent;
        the ring's templates view their weights at the packed offsets.
        """
        if self._device is None:
            raise RuntimeError("MixedBlockWorker requires a device")
        if self._prepared:
            raise RuntimeError(
                "MixedBlockWorker is already prepared; reconfigure by "
                "constructing a new worker (drain this one with wait_idle())"
            )
        if slab_bytes is not None and int(slab_bytes) > self._slab_bytes:
            self._slab_bytes = int(slab_bytes)
        self._external_buffers = bool(external_buffers)
        if external_buffers:
            # The ring owns all live decode targets. Warm one valid matrix at
            # a time, then drop scratch before allocating the execution arena.
            self._layout_frozen = True
            self._decode_stream = self._decode_stream_in or torch.cuda.Stream(device=self._device)
            self._compute_stream = self._compute_stream_in or torch.cuda.current_stream(self._device)
            self._h2d_ready = torch.cuda.Event()
            self._h2d_done = torch.cuda.Event()
            self._decode_done = torch.cuda.Event()
            self._compute_done = torch.cuda.Event()
            self._prepared = True
            if not self._warmed and not getattr(self, '_fused_only', False):
                for part in self._parts.values():
                    host = torch.frombuffer(bytearray(part.data), dtype=torch.uint8)
                    container = host.to(self._device)
                    target = torch.empty(part.spec.row_major_shape, dtype=torch.int16, device=self._device)
                    stream = torch.cuda.current_stream(self._device)
                    self.decode_weight(part.spec.name, container, target, meta=part.meta, stream=stream)
                    stream.synchronize()
                    del container, target, host
                self._warmed = True
            self._dest = self._landing = None
            return
        self._dest = (
            torch.empty(self._slab_bytes, dtype=torch.uint8, device=self._device)
            if self._dest is None
            else self._dest
        )
        # The worker's own landing buffer (used when a caller passes no
        # per-slot landing) holds a compact source slab; a ring may send one
        # longer than the template source layout (see set_layer_layouts).
        landing_bytes = max(int(self.source_layout()[1]), int(self._slab_bytes))
        self._source_nbytes_override = landing_bytes
        self._landing = torch.empty(
            landing_bytes, dtype=torch.uint8, device=self._device
        )
        self._layout_frozen = True
        if self._decode_stream_in is not None:
            self._decode_stream = self._decode_stream_in
        else:
            self._decode_stream = torch.cuda.Stream(device=self._device)
        if self._compute_stream_in is not None:
            self._compute_stream = self._compute_stream_in
        else:
            self._compute_stream = torch.cuda.current_stream(self._device)
        self._h2d_ready = torch.cuda.Event()
        self._h2d_done = torch.cuda.Event()
        self._decode_done = torch.cuda.Event()
        self._compute_done = torch.cuda.Event()
        self._prepared = True
        self._warm()

    def wait_idle(self) -> None:
        """Wait until every queued operation of this worker has completed.

        Host-side drain only: it does not reset, unfreeze or re-prepare the
        worker (which stays one-shot); reconfigure by building a new one.
        """
        if self._prepared:
            torch.cuda.synchronize(self._device)

    def release_gpu(self) -> None:
        """Drop the worker-owned GPU buffers until ``re_prepare()``."""
        self.wait_idle()
        self._dest = None
        self._landing = None
        self._dbg = None
        self._prepared = False

    def re_prepare(self, slab_bytes: Optional[int] = None) -> None:
        """Re-allocate the worker-owned GPU buffers after ``release_gpu()``.

        Layouts and registrations are kept frozen; only the freshly
        allocated buffers and their streams/events are rebuilt.
        """
        if not self._prepared:
            if getattr(self, "_external_buffers", False):
                self.prepare(slab_bytes, external_buffers=True)
                return
            if self._landing is not None or self._dest is not None:
                raise RuntimeError(
                    "MixedBlockWorker still holds buffers; call release_gpu() first"
                )
            self._slab_bytes = self._init_slab_bytes
            if slab_bytes is not None and int(slab_bytes) > self._slab_bytes:
                self._slab_bytes = int(slab_bytes)
            self._dest = torch.empty(
                self._slab_bytes, dtype=torch.uint8, device=self._device
            )
            landing_bytes = max(
                int(self.source_layout()[1]), int(self._slab_bytes)
            )
            self._source_nbytes_override = landing_bytes
            self._landing = torch.empty(
                landing_bytes, dtype=torch.uint8, device=self._device
            )
            self._decode_stream = (
                self._decode_stream_in
                if self._decode_stream_in is not None
                else torch.cuda.Stream(device=self._device)
            )
            self._compute_stream = (
                self._compute_stream_in
                if self._compute_stream_in is not None
                else torch.cuda.current_stream(self._device)
            )
            self._h2d_ready = torch.cuda.Event()
            self._h2d_done = torch.cuda.Event()
            self._decode_done = torch.cuda.Event()
            self._compute_done = torch.cuda.Event()
            self._prepared = True
            self._warm()

    @property
    def _source_nbytes(self) -> int:
        override = getattr(self, "_source_nbytes_override", 0)
        return max(int(override), self.source_layout()[1])

    @_source_nbytes.setter
    def _source_nbytes(self, value: int) -> None:
        self._source_nbytes_override = int(value)

    def _slot_view(self, part: _Part) -> torch.Tensor:
        """Container view inside the landing slab (compact source layout)."""
        off = self._src_off[part.spec.name]
        return self._landing.narrow(0, off, part.meta.data_len)

    def _dest_view(
        self, spec: WeightSpec, dest_off: Optional[int] = None
    ) -> torch.Tensor:
        n, k = spec.row_major_shape
        off = int(spec.offset) if dest_off is None else int(dest_off)
        return self._dest[off:off + spec.nbytes].view(
            torch.int16
        ).view(n, k)

    def _warm(self) -> None:
        """Compile, load the driver module and run a real *valid* first decode.

        The landing buffer is filled with the actual registered containers and
        a bounded raw copy, then decoded into the destination slab.  Nothing
        on the warm path reads uninitialised device memory.
        """
        if self._warmed:
            return
        cuda = _cuda()
        major, minor = torch.cuda.get_device_capability(self._device)
        arch = major * 10 + minor
        with torch.cuda.device(self._device):
            ker = cuda._KERNELS.get(arch)
            if ker is None:
                ker = cuda._get_kernel(arch)
            cuda._get_fn(ker, self._device.index or 0)
        if self._parts:
            # Valid containers, uploaded from the CPU copies registered above.
            self._src_off, _ = self.source_layout()
            for part in self._parts.values():
                host = torch.frombuffer(bytearray(part.data), dtype=torch.uint8)
                self._slot_view(part).copy_(host.to(self._device))
            self._decode_stream.wait_stream(
                torch.cuda.current_stream(self._device)
            )
            for part in self._parts.values():
                with torch.cuda.stream(self._decode_stream):
                    self._launch_part(part, self._slot_view(part))
            self._decode_stream.synchronize()
        self._warmed = True

    # ---- views ------------------------------------------------------------
    def weight_view(
        self, name: str, dtype: Optional[torch.dtype] = None
    ) -> torch.Tensor:
        """View a decoded weight in the destination slab (compute stream)."""
        spec = self._by_name[name]
        view = self._dest[spec.offset:spec.offset + spec.nbytes]
        if dtype is not None and dtype != torch.uint8:
            return view.view(dtype)
        return view

    def _launch_part(
        self,
        part: _Part,
        container: torch.Tensor,
        meta: Optional[_ContainerMeta] = None,
        dest_off: Optional[int] = None,
    ) -> None:
        self.decode_weight(part.spec.name, container, self._dest_view(part.spec, dest_off),
                           meta=meta, stream=self._decode_stream)

    def decode_weight(self, name, container, out, *, meta=None, stream=None):
        if getattr(self, '_fused_only', False):
            raise RuntimeError('fused-only worker cannot decode a complete weight matrix')
        """Decode into caller-owned storage without retaining any GPU views.

        Container metadata has already been checked against the immutable
        cache. The caller orders reuse of input and output on ``stream``.
        """
        part = self._parts[name]
        cuda = _cuda()
        meta = part.meta if meta is None else meta
        centers = container[meta.centers_off:meta.centers_off + meta.centers_len]
        payload = container[
            meta.payload_off:meta.payload_off + meta.payload_len
        ]
        escbase = container[
            meta.escbase_off:meta.escbase_off + meta.escbase_len
        ].view(torch.uint32)
        esc_id = container[meta.esc_id_off:meta.esc_id_off + meta.esc_id_len]
        esc_val = container[
            meta.esc_val_off:meta.esc_val_off + meta.esc_val_len
        ].view(torch.int16)
        cuda.decode_cuda(
            payload,
            centers,
            escbase,
            esc_id,
            esc_val,
            meta.n_tiles,
            meta.k_steps,
            out=out.view(torch.int16).view(part.spec.row_major_shape),
            stream=stream,
        )

    # ---- hot path ---------------------------------------------------------
    def run(
        self,
        source: torch.Tensor,
        compute: Optional[Callable[[torch.Tensor], None]] = None,
        *,
        compute_stream: Optional[Any] = None,
        producer_stream: Optional[Any] = None,
    ) -> dict[str, int]:
        """H2D one compact source slab, decode it, then compute.

        ``source`` is a pinned host slab (uint8, or any dtype viewed as
        uint8) in :meth:`source_layout` order.  ``compute(dest)`` runs on the
        compute stream and receives the uint8 BF16 block slab; weight patches
        are applied inside it before the block computes (the caller views the
        weights it patches).

        Stream edges
        ------------
        producer -> H2D         the source host slot has been written.
        decode -> compute       every decoded weight has landed.
        previous compute ->
            decode (this run)   the destination slab is free to be overwritten.
        """
        if not self._prepared:
            self.re_prepare()
        consumer = (
            compute_stream if compute_stream is not None else self._compute_stream
        )
        producer = producer_stream if producer_stream is not None else consumer
        if not source.is_contiguous():
            raise ValueError(
                "source slab must be contiguous; a strided view cannot be "
                "copied as one contiguous H2D block"
            )
        src = source if source.dtype == torch.uint8 else source.view(torch.uint8)
        if src.device.type == "cpu" and not src.is_pinned():
            raise ValueError(
                "source must be a pinned (page-locked) host tensor for async "
                "H2D; use .pin_memory()"
            )
        if src.device.type == "cuda":
            if not _same_device(src.device, self._device):
                raise ValueError("source must be on the worker device")
        layout, source_bytes = self.source_layout()
        if src.dim() != 1 or src.numel() < source_bytes:
            raise ValueError(
                f"source slab has {int(src.numel())} bytes, compact block "
                f"needs {source_bytes}"
            )
        if getattr(self, "_layered_slab", False) and getattr(self, "_layer_layouts", None):
            # A multi-layer cache uses per-layer layouts (containers + RAW
            # fallbacks); run() only has one template layout, so refuse rather
            # than decode with the wrong offsets.
            raise ValueError(
                "this cache uses per-layer compact layouts; pass the layer's "
                "block index to install_into() instead of run()"
            )
        self._src_off = layout

        # The previous run's compute must finish before the destination slab
        # is overwritten by this run's decode.  Event ordering only; no host
        # synchronization.
        if self._has_run:
            self._decode_stream.wait_event(self._compute_done)

        # Order the H2D after whatever the producer stream last wrote to the
        # source slab, then issue one compact H2D on the decode stream.
        self._h2d_ready.record(producer)
        self._decode_stream.wait_event(self._h2d_ready)
        with torch.cuda.stream(self._decode_stream):
            self._landing[:source_bytes].copy_(src[:source_bytes], non_blocking=True)
            # Host slot read complete: a producer may rewrite the source only
            # after this edge (see ``wait_source_read``).
            self._h2d_done.record(self._decode_stream)
            # Raw bytes are copied into their destination slots; compressed
            # weights are decoded from the landing containers.
            plan = {name: (dst, nb, so)
                    for name, dst, nb, so in self.packing_plan()}
            dst_pack = self.compact_packing(None)
            for name, spec in self._by_name.items():
                if name in self._parts or spec.nbytes == 0:
                    continue
                dst, nb, so = plan[name]
                pdst = dst_pack[name]
                self._dest[pdst:pdst + nb].copy_(self._landing[so:so + nb])
            for part in self._parts.values():
                self._launch_part(part, self._slot_view(part),
                                  dest_off=dst_pack[part.spec.name])
            self._decode_done.record(self._decode_stream)

        # The consumer computes only once every decoded weight has landed.
        consumer.wait_event(self._decode_done)
        if compute is not None:
            with torch.cuda.stream(consumer):
                compute(self._dest)
        self._compute_done.record(consumer)
        self._has_run = True

        compressed = sum(p.meta.data_len for p in self._parts.values())
        decoded = sum(p.spec.nbytes for p in self._parts.values())
        raw = sum(
            spec.nbytes for name, spec in self._by_name.items()
            if name not in self._parts
        )
        self.stats["blocks"] += 1
        self.stats["h2d_bytes"] += source_bytes
        self.stats["compressed_bytes"] += compressed
        self.stats["decoded_bytes"] += decoded
        self.stats["raw_bytes"] += raw
        # Bytes in the compact source layout beyond actual data (alignment).
        self.stats["padding_bytes"] += source_bytes - compressed - raw
        return {
            "h2d_bytes": source_bytes,
            "compressed_bytes": compressed,
            "raw_bytes": raw,
            "padding_bytes": source_bytes - compressed - raw,
        }

    def wait_source_read(self, stream: Any = None) -> None:
        """Block ``stream`` (default: current) until the last H2D has read its
        host source slab.  This is a *stream* wait, not a CPU wait; a host
        thread rewriting a source slot must call :meth:`wait_source_read_host`
        (or synchronize the stream) before touching the bytes.  CUDA
        stream/event ordering does not protect a CPU write.
        """
        if self._h2d_done is None:
            return
        target = stream if stream is not None else torch.cuda.current_stream(self._device)
        target.wait_event(self._h2d_done)

    def wait_source_read_host(self, timeout: Optional[float] = 30.0) -> bool:
        """CPU-block until the last H2D has finished reading the host source.

        Intended for the host producer thread that rewrites a pinned source
        slot.  Returns True when the read is complete within ``timeout``
        seconds; returns False on timeout.  ``timeout=None`` blocks without a
        limit.  Does not synchronize compute work; only the H2D edge is
        awaited (polling ``event.query()``, which becomes host-visible once
        the copy has been read).
        """
        if self._h2d_done is None:
            return True
        ev = self._h2d_done
        if hasattr(ev, "query") and ev.query():
            return True
        if timeout is None:
            ev.synchronize()
            return True
        import time as _time

        deadline = _time.monotonic() + float(timeout)
        if hasattr(ev, "query"):
            while not ev.query():
                if _time.monotonic() >= deadline:
                    return False
                _time.sleep(1e-4)
            return True
        ev.synchronize()
        return True

    # ---- ring integration -------------------------------------------------
    def count_parts(self) -> tuple[int, int]:
        """Number of compressed weights and the sum ``data_len`` for one block."""
        return len(self._parts), sum(p.meta.data_len for p in self._parts.values())

    def compressed_names(self) -> frozenset[str]:
        """Names of the weights registered as compressed containers."""
        return frozenset(self._parts)

    def patch_into_cpu_slab(
        self,
        patch_list: list[tuple[str, Callable[[torch.Tensor], None]]],
        *,
        layout: Optional[dict[str, int]] = None,
    ) -> Any:
        """Apply layer patches to a *compact* host source (CPU, bit-exact).

        Called before the host slab is handed to the ring so LoRA / weight-
        patch functions run on every weight as plain BF16/FP32 CPU tensors
        and the patched bytes are part of the compact H2D + decode.  Raw
        patches rewrite the compact slab in place; compressed patches decode
        the container to BF16, patch it, then re-encode it (the tail of the
        compact slot is zeroed on apply).

        Returns an opaque callback that writes the patched containers into the
        compact slab (call once, before H2D); the layout must be frozen.
        """
        layout = self.source_layout()[0] if layout is None else layout
        if not self._prepared:
            raise RuntimeError("patch_into_cpu_slab requires a prepared worker")
        codec = _codec()
        import numpy as np

        patched: list[tuple[str, int, int, bytes]] = []
        raw_patches: list[tuple[str, Callable[[torch.Tensor], None]]] = []
        for name, fn in patch_list:
            spec = self._by_name.get(name)
            if spec is None:
                continue
            part = self._parts.get(name)
            if part is None:
                raw_patches.append((name, fn))
                continue
            n, k = spec.row_major_shape
            parsed = codec.parse_container(part.data)
            dec = codec.decode_to_bf16(parsed)
            arr = np.ascontiguousarray(dec.view(np.uint16).reshape(n, k))
            wt = torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
            with torch.inference_mode():
                fn(wt)
            blob = codec.pack_tensor(wt.contiguous().numpy())
            if len(blob) > part.meta.data_len:
                raise ValueError(
                    f"{name}: patched container {len(blob)} B overflows compact "
                    f"slot {part.meta.data_len} B"
                )
            patched.append((name, layout[name], spec.nbytes, blob))
        if not patched and not raw_patches:
            return None

        def _apply(cpu_slab: torch.Tensor) -> None:
            if not cpu_slab.is_contiguous():
                raise ValueError("compact host slab must be contiguous")
            with torch.inference_mode():
                for name, fn in raw_patches:
                    spec = self._by_name[name]
                    view = cpu_slab[layout[name]:layout[name] + spec.nbytes]
                    view = view.view(spec.dtype).view(spec.shape)
                    fn(view)
                for name, off, _dst_nbytes, blob in patched:
                    src = torch.frombuffer(bytearray(blob), dtype=torch.uint8)
                    cpu_slab[off:off + len(blob)].copy_(src)
                    slot = self._parts[name].meta.data_len
                    # Zero the tail so the decoder never reads stale bytes
                    # beyond a (possibly shorter) repacked container.
                    if len(blob) < slot:
                        cpu_slab[off + len(blob):off + slot].zero_()

        return _apply

    def install_into(
        self,
        dest: torch.Tensor,
        source: torch.Tensor,
        *,
        stream: Any,
        after_event: Any = None,
        ready_event: Optional[Any] = None,
        producer_stream: Optional[Any] = None,
        landing: Optional[torch.Tensor] = None,
        block: Optional[int] = None,
        metas: Optional[dict[str, _ContainerMeta]] = None,
        layout: Optional[dict[str, int]] = None,
        raw_names: Any = None,
    ) -> Any:
        """Decode one compact host slab into an existing device slab.

        ``source`` is the pinned compact slab of one block (already read by
        the caller's host layer); ``dest`` is the ring's device slab that
        becomes the block's BF16 weights.  All decode work is enqueued on
        ``stream`` (the ring's unified DMA stream) and ordered *after*
        ``after_event`` (the per-slot compute-done event, so a previous
        block that read this slot has finished).  The returned event marks
        the end of the decode and is recorded on ``stream`` as well, so the
        caller can wait on it or hand it to :meth:`record_host_copy`.

        One compact H2D + c∞ba decode replaces the full-slab H2D copy.  The
        source slab layout is the worker's compact :meth:`source_layout`.

        ``landing`` is an optional per-slot GPU landing buffer (ring callers
        pass one per execution slot): a shared landing buffer would let the
        next slot's H2D overwrite containers the previous slot's decode is
        still reading.  When omitted the worker's own preallocated landing
        buffer is used (single-slot ``run()`` paths).
        """
        if not self._prepared:
            self.re_prepare()
        if dest.numel() != self._slab_bytes:
            raise ValueError(
                f"destination slab is {int(dest.numel())} bytes, worker needs "
                f"{self._slab_bytes}"
            )
        if source.device.type == "cpu" and not source.is_pinned():
            raise ValueError("source must be a pinned host tensor for the ring path")
        if not source.is_contiguous():
            raise ValueError("source slab must be contiguous")
        template_bytes = int(self.source_layout()[1])
        if source.dim() != 1 or source.numel() < template_bytes:
            raise ValueError(
                f"source slab has {int(source.numel())} bytes, compact block "
                f"needs {template_bytes}"
            )
        if not _same_device(dest.device, self._device):
            raise ValueError("destination slab must be on the worker device")
        _, source_bytes = self.source_layout()
        raw = self._layer_raw_names(raw_names)
        if layout is None:
            explicit = getattr(self, "_layer_layouts", None)
            if explicit is not None and block is not None and int(block) < len(explicit):
                layout = explicit[int(block)]
            else:
                layout, _ = self.source_layout()
        if landing is not None:
            if not _same_device(landing.device, self._device) or not landing.is_contiguous():
                raise ValueError("landing buffer must be a contiguous tensor on the worker device")
            need_bytes = source_bytes
            for name, off in layout.items():
                if name in self._parts and name not in raw:
                    length = (
                        int(metas[name].data_len)
                        if metas is not None and name in metas
                        else int(self._parts[name].meta.data_len)
                    )
                else:
                    length = int(self._by_name[name].nbytes)
                need_bytes = max(need_bytes, _align(off + length))
            if landing.numel() < need_bytes:
                raise ValueError(
                    f"landing buffer has {int(landing.numel())} bytes, worker needs "
                    f"{need_bytes}"
                )
            scratch = landing
        else:
            scratch = self._landing
        self._dest = dest
        self._src_off = layout
        rec = stream if stream is not None else self._decode_stream
        if rec is None:
            raise ValueError("install_into requires a stream (or worker.decode_stream)")
        # The kernel launch writes into whatever stream the caller names; keep
        # the worker's notion of its decode stream in step with that stream.
        self._decode_stream = rec
        # One worker is shared by every ring slot, but each slot must have its
        # own fence event: a single re-recordable event would let the next
        # slot's launch overwrite the edge the previous slot is still waiting on.
        # Callers that drive several slots pass their per-slot ``ready_event``.
        ev = ready_event if ready_event is not None else torch.cuda.Event()
        with torch.cuda.device(self._device):
            if after_event is not None:
                rec.wait_event(after_event)
            if producer_stream is not None:
                self._h2d_ready.record(producer_stream)
                rec.wait_event(self._h2d_ready)
            with torch.cuda.stream(rec):
                # The compact bytes of this layer may end past the template
                # ``source_bytes`` when its container is longer; copy the
                # layout's full extent (bounded by the landing buffer).
                copy_bytes = source_bytes
                if layout:
                    extent = 0
                    for name, off in layout.items():
                        if name in self._parts and name not in raw:
                            length = (
                                int(metas[name].data_len)
                                if metas is not None and name in metas
                                else int(self._parts[name].meta.data_len)
                            )
                        else:
                            length = int(self._by_name[name].nbytes)
                        extent = max(extent, off + length)
                    copy_bytes = max(source_bytes, _align(extent))
                # A per-layer layout can be longer than the template (wider
                # container, e.g. an escape table present in one layer only);
                # the caller's pinned host slab is sized to the ring's compact
                # slab, not the template's shorter ``source_bytes``.  The
                # landing buffer is ``_source_nbytes`` wide in that case.
                ring_source = int(source.numel())
                if ring_source > copy_bytes:
                    copy_bytes = ring_source
                copy_bytes = min(copy_bytes, int(scratch.numel()))
                scratch[:copy_bytes].copy_(source[:copy_bytes], non_blocking=True)
                self._h2d_done.record(rec)
                # Raw weights copy verbatim.  With a per-layer layout the
                # source offset comes from ``layout`` and the destination
                # offset from the layer's own compact->BF16 ``packing`` map;
                # otherwise fall back to the template packing plan.
                plan = {name: (dst, nb, so)
                        for name, dst, nb, so in self.packing_plan()}
                layer_pack = (
                    self.compact_packing(metas) if layout is not None else None
                )
                for name, spec in self._by_name.items():
                    # Template-raw weights always copy verbatim; a weight whose
                    # template registered a container but this layer stored as
                    # RAW (``raw_names``) is copied verbatim too, never decoded.
                    if (name in self._parts and name not in raw) or spec.nbytes == 0:
                        continue
                    dst, nb, so = plan[name]
                    if layer_pack is not None:
                        so = layout[name]
                        dst = layer_pack[name]
                    assert 0 <= dst and dst + nb <= self._dest.numel(), ("dst range", name, dst, nb, self._dest.numel())
                    assert 0 <= so and so + nb <= scratch.numel(), ("src range", name, so, nb, scratch.numel(), layout, layer_pack)
                    self._dest[dst:dst + nb].copy_(scratch[so:so + nb])
                block_metas = metas
                if block_metas is None and block is not None and self._block_meta is not None:
                    block_metas = self._block_meta.get(int(block))
                for part in self._parts.values():
                    if part.spec.name in raw:
                        continue
                    part_meta = (
                        block_metas.get(part.spec.name, part.meta)
                        if block_metas is not None
                        else part.meta
                    )
                    c_off = layout[part.spec.name]
                    self._launch_part(
                        part,
                        scratch[c_off:c_off + part_meta.data_len],
                        meta=part_meta,
                    )
                ev.record(rec)
        return ev


@dataclass(frozen=True)
class EncodedWeight:
    """Container paired with the exact CPU source identity used to encode it."""
    shape: tuple[int, ...]
    dtype: Any
    digest: bytes
    container: bytes


def _source_digest(src: "torch.Tensor") -> bytes:
    import hashlib
    return hashlib.blake2b(
        memoryview(src.detach().contiguous().view(torch.uint8).numpy()).cast("B"),
        digest_size=32,
    ).digest()


def encode_weight(src: "torch.Tensor") -> EncodedWeight:
    """Encode a CPU BF16 weight once for registration and subsequent packing.

    The caller must not mutate the source concurrently with this operation or
    packing. Reuse is verified against content, shape and dtype, never just
    tensor address or version counter.
    """
    import numpy as np
    if src.device.type != "cpu" or src.dtype != torch.bfloat16:
        raise ValueError("encode_weight requires a CPU BF16 tensor")
    # Own a stable snapshot while the codec runs, including noncontiguous input.
    snapshot = src.detach().contiguous().clone()
    arr = snapshot.view(torch.int16).numpy().view(np.uint16)
    return EncodedWeight(tuple(src.shape), src.dtype, _source_digest(snapshot),
                         _codec().pack_tensor(arr))


def _pack_compact_slab(
    worker: "MixedBlockWorker", block: Any, *,
    encoded: Optional[dict[str, EncodedWeight]] = None,
    pinned: bool = False,
):
    """Encode one transformer block into its compact source slab.

    Returns ``(slab_bytes, metas, raw_names)`` where ``metas`` holds every
    compressed weight's own container metadata for this block (keyed by
    weight name), and ``raw_names`` lists the weights whose template
    registered a c∞ba container but this block is stored as plain RAW BF16
    bytes (incompressible weights fall back to RAW per tensor and per layer).
    Callers size per-layer layouts and decode containers from these, not
    from the worker's registered template (container length differs per
    layer when escape tables differ).
    """
    codec = _codec()
    import numpy as np

    p_map = dict(block.named_parameters())
    b_map = dict(block.named_buffers())
    chunks = []
    if encoded is not None and set(encoded) - set(worker._parts):
        raise ValueError("encoded contains unknown or unregistered weights")
    raw_names: set[str] = set()
    for name, spec in worker._by_name.items():
        if spec.nbytes == 0:
            continue
        src = p_map.get(name)
        if src is None:
            src = b_map.get(name)
        if src is None:
            raise ValueError(f"missing source weight {name!r}")
        if src.device.type != "cpu" or tuple(src.shape) != tuple(spec.shape) or src.dtype != spec.dtype:
            raise ValueError(f"source shape, dtype or device mismatch for {name!r}")
        blob = None
        if name in worker._parts:
            cached = encoded.get(name) if encoded is not None else None
            if cached is not None:
                if (cached.shape != tuple(src.shape) or cached.dtype != src.dtype
                        or cached.digest != _source_digest(src)):
                    raise ValueError(f"encoded source identity mismatch for {name!r}")
                candidate = cached.container
            else:
                arr = np.ascontiguousarray(
                    src.detach().contiguous().view(torch.int16).numpy()
                    .view(np.uint16).reshape(tuple(spec.shape))
                )
                candidate = codec.pack_tensor(arr)
            if codec.container_info(candidate)["format"] == "cinfba":
                blob = bytes(candidate)
            else:
                raw = src.detach().contiguous().view(torch.uint8).numpy()
                blob = memoryview(raw).cast("B")
                raw_names.add(name)
        else:
            raw = src.detach().contiguous().view(torch.uint8).numpy()
            blob = memoryview(raw).cast("B")
        chunks.append((name, blob))
    metas: dict[str, _ContainerMeta] = {}
    for name, blob in chunks:
        part = worker._parts.get(name)
        if part is None or name in raw_names:
            continue
        if blob[:8] != b"CINFBA01":
            raise ValueError(
                f"packed container for {name!r} has no c∞ba header; "
                "an encoded weight must carry CINFBA01 metadata"
            )
        if len(blob) < 68:
            raise ValueError(
                f"packed container for {name!r} is too short: {len(blob)} bytes"
            )
        import struct
        actual = struct.unpack_from("<I", blob, 64)[0]
        if not (8 <= actual <= len(blob)):
            raise ValueError(
                f"packed container for {name!r} has invalid length {actual} "
                f"(blob {len(blob)} bytes)"
            )
        meta = worker.parse_container_meta(blob[:actual], name)
        metas[name] = meta
    layout = worker.per_layer_layout(metas, raw_names)
    size = 0
    for name, blob in chunks:
        size = max(size, layout[name] + len(blob))
    size = _align(size)
    slab = torch.zeros(size, dtype=torch.uint8, pin_memory=pinned)
    destination = slab.numpy()
    for name, blob in chunks:
        off = layout[name]
        if blob:
            destination[off:off + len(blob)] = np.frombuffer(blob, dtype=np.uint8)
    if pinned:
        return slab, metas, frozenset(raw_names)
    return slab.numpy().tobytes(), metas, frozenset(raw_names)


def pack_cinfba_compact_slab(
    worker: "MixedBlockWorker", block: Any, *,
    encoded: Optional[dict[str, EncodedWeight]] = None,
    pinned: bool = False,
):
    """Pack a block, optionally reusing source-verified encoded containers.

    ``pinned=True`` returns a contiguous pinned CPU uint8 tensor filled
    directly, avoiding whole-slab bytes/bytearray/pin_memory copies. Default
    behavior still returns bytes. Sources must remain stable until return.
    """
    return _pack_compact_slab(worker, block, encoded=encoded, pinned=pinned)


__all__ = [
    "WeightSpec",
    "MixedBlockWorker",
    "slab_entries_from_module",
    "pack_cinfba_compact_slab",
    "EncodedWeight",
    "encode_weight",
]
